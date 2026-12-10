"""
extratools.py — Programming, File & Terminal Toolset for Bobert
---------------------------------------------------------------
Maintainer's Guide:
  - _STATE["cwd"] tracks the active working directory across tool calls so
    `cd <folder>` persists between commands.
  - set_terminal_hook(fn) mirrors every command in the visual terminal.
  - set_graph_hook(fn) is called with a PNG path each time a chart is ready.
    The GUI embeds that file in the chat. consume_pending_graphs() returns
    the same paths so the reply can reference them.
  - run_python keeps a live interpreter. Open matplotlib figures are saved
    and shown. Shell `python` commands use Bobert's interpreter, and any
    figure they save or show() is captured via bobert_hooks/sitecustomize.py.
"""

import io
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

from agents import function_tool


IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "bobert_plots",
    "bobert_hooks",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
PALETTE = ["#235E63", "#9E2A2B", "#C59B27", "#3D5A80", "#588157", "#6D2E46"]

_STATE: Dict[str, Path] = {
    "cwd": Path.cwd().resolve(),
}

_TERMINAL_HOOK: Optional[Callable[[str, str], None]] = None
_GRAPH_HOOK: Optional[Callable[[str], None]] = None
_PENDING_GRAPHS: List[str] = []
_PY_NS: Dict[str, object] = {"__name__": "__main__"}
_LOCK = threading.Lock()
_PLOT_COUNTER = 0

PLOTS_DIR = Path(__file__).resolve().parent / "bobert_plots"
HOOK_DIR = Path(__file__).resolve().parent / "bobert_hooks"
_SIDECAR = PLOTS_DIR / ".saved_paths.txt"


def set_terminal_hook(hook: Optional[Callable[[str, str], None]]) -> None:
    """Registers a callback(text, tag) to mirror terminal activity in the GUI."""
    global _TERMINAL_HOOK
    _TERMINAL_HOOK = hook


def set_graph_hook(hook: Optional[Callable[[str], None]]) -> None:
    """Registers a callback(png_path) fired as soon as a chart file is ready."""
    global _GRAPH_HOOK
    _GRAPH_HOOK = hook


def get_current_cwd() -> Path:
    return _STATE["cwd"]


def get_plots_dir() -> Path:
    return PLOTS_DIR


def consume_pending_graphs() -> List[str]:
    """Returns chart paths produced since the last call and clears the queue."""
    pending = list(_PENDING_GRAPHS)
    _PENDING_GRAPHS.clear()
    return pending


def _emit_terminal(text: str, tag: str = "term_out") -> None:
    if _TERMINAL_HOOK is not None:
        try:
            _TERMINAL_HOOK(text, tag)
        except Exception:
            pass


def _resolve_path(target_path: str) -> Path:
    p = Path(target_path)
    if p.is_absolute():
        return p.resolve()
    return (_STATE["cwd"] / p).resolve()


def _truncate(text: str, max_chars: int = 12000) -> str:
    """Prevents massive command or file outputs from overflowing model context."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return (
        f"{text[:half]}\n\n"
        f"... [{omitted} characters truncated] ...\n\n"
        f"{text[-half:]}"
    )


def _publish_graph(path: Path, summary: str) -> str:
    """Records a chart and notifies the GUI. Returns markdown the model can quote."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    resolved_text = str(resolved)
    if resolved_text not in _PENDING_GRAPHS:
        _PENDING_GRAPHS.append(resolved_text)
    if _GRAPH_HOOK is not None:
        try:
            _GRAPH_HOOK(resolved_text)
        except Exception:
            pass
    return f"{summary}\n![graph]({resolved_text})"


def _next_plot_path() -> Path:
    global _PLOT_COUNTER
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _PLOT_COUNTER += 1
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return PLOTS_DIR / f"graph_{stamp}_{_PLOT_COUNTER:03d}.png"


def _image_snapshot() -> Dict[Path, int]:
    found: Dict[Path, int] = {}
    roots = [_STATE["cwd"], PLOTS_DIR]
    for root in roots:
        if not root.is_dir():
            continue
        try:
            children = list(root.iterdir())
        except OSError:
            continue
        for item in children:
            if not item.is_file() or item.suffix.lower() not in IMAGE_EXTS:
                continue
            if item.name.startswith("."):
                continue
            try:
                if item.stat().st_size > 12_000_000:
                    continue
                found[item.resolve()] = item.stat().st_mtime_ns
            except OSError:
                continue
    return found


def _clear_sidecar() -> None:
    try:
        if _SIDECAR.exists():
            _SIDECAR.write_text("", encoding="utf-8")
    except OSError:
        pass


def _sidecar_paths() -> List[Path]:
    if not _SIDECAR.is_file():
        return []
    paths: List[Path] = []
    try:
        lines = _SIDECAR.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        raw = line.strip()
        if not raw:
            continue
        candidate = Path(raw)
        if candidate.is_file():
            try:
                paths.append(candidate.resolve())
            except OSError:
                paths.append(candidate)
    return paths


def _publish_new_images(before: Dict[Path, int]) -> List[str]:
    messages: List[str] = []
    seen = {str(Path(p)) for p in _PENDING_GRAPHS}
    candidates: List[Path] = []
    for path, mtime in _image_snapshot().items():
        if before.get(path) != mtime:
            candidates.append(path)
    candidates.extend(_sidecar_paths())
    _clear_sidecar()
    for path in candidates:
        key = str(path)
        if key in seen or path.suffix.lower() not in IMAGE_EXTS or path.name.startswith("."):
            continue
        seen.add(key)
        messages.append(_publish_graph(path, f"Displayed image `{path.name}` from the command."))
    return messages


def _rewrite_python_cmd(cmd: str) -> str:
    """Runs bare `python` / `py` with the same interpreter that is running Bobert."""
    exe = f'"{sys.executable}"'
    pieces = re.split(r"(\s*(?:&&|\|\||;)\s*)", cmd)
    pattern = re.compile(
        r"^(?:py(?:\s+-3(?:\.\d+)?)?|python3|python)(?=\s|$)",
        re.IGNORECASE,
    )
    rewritten: List[str] = []
    for piece in pieces:
        if re.fullmatch(r"\s*(?:&&|\|\||;)\s*", piece):
            rewritten.append(piece)
        else:
            rewritten.append(pattern.sub(lambda _m: exe, piece, count=1))
    return "".join(rewritten)


def _shell_env() -> Dict[str, str]:
    env = os.environ.copy()
    hook = str(HOOK_DIR)
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = hook + (os.pathsep + previous if previous else "")
    env["BOBERT_CAPTURE_PLOTS"] = "1"
    env["BOBERT_PLOT_DIR"] = str(PLOTS_DIR)
    env["MPLBACKEND"] = "Agg"
    return env


def _cd_target(argument: str) -> str:
    target = argument.strip()
    if target.lower().startswith("/d "):
        target = target[3:].strip()
    if len(target) >= 2 and target[0] == target[-1] and target[0] in "\"'":
        target = target[1:-1]
    return target


def execute_shell(cmd: str, cwd: str = "", timeout: int = 60, source: str = "BOBERT") -> str:
    """Core shell runner shared by Bobert's tool and the GUI's interactive terminal."""
    stripped = cmd.strip()
    if not stripped:
        return "Error: Empty command."

    stripped = _rewrite_python_cmd(stripped)
    work_dir = _resolve_path(cwd) if cwd.strip() else _STATE["cwd"]
    if not work_dir.is_dir():
        err = f"Error: Working directory '{work_dir}' does not exist."
        _emit_terminal(f"[{source}] {work_dir}> {stripped}\n{err}\n", "term_err")
        return err

    _emit_terminal(f"[{source}] {work_dir}> {stripped}\n", "term_cmd")

    if re.fullmatch(r"cd(?:\s+.*)?", stripped, flags=re.IGNORECASE):
        target_arg = _cd_target(stripped[2:])
        if not target_arg:
            msg = f"Current directory: {_STATE['cwd']}"
            _emit_terminal(f"{msg}\n", "term_out")
            return msg
        new_dir = (work_dir / target_arg).resolve()
        if new_dir.is_dir():
            _STATE["cwd"] = new_dir
            msg = f"Changed directory to: {new_dir}"
            _emit_terminal(f"{msg}\n", "term_out")
            return msg
        err = f"Error: Directory not found: '{new_dir}'"
        _emit_terminal(f"{err}\n", "term_err")
        return err

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    _clear_sidecar()
    before_images = _image_snapshot()

    try:
        completed = subprocess.run(
            stripped,
            shell=True,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1, timeout),
            env=_shell_env(),
        )

        stdout = completed.stdout.strip()
        stderr = completed.stderr.strip()

        if stdout:
            _emit_terminal(f"{_truncate(stdout, 4000)}\n", "term_out")
        if stderr:
            _emit_terminal(f"{_truncate(stderr, 4000)}\n", "term_err")
        if not stdout and not stderr:
            _emit_terminal(f"(exit code {completed.returncode})\n", "term_muted")

        graph_notes = _publish_new_images(before_images)
        graph_text = ("\n" + "\n".join(graph_notes)) if graph_notes else ""
        return _truncate(
            f"Exit Code: {completed.returncode}\n"
            f"Working Dir: {work_dir}\n"
            f"--- STDOUT ---\n{stdout or '(empty)'}\n"
            f"--- STDERR ---\n{stderr or '(empty)'}"
            f"{graph_text}"
        )
    except subprocess.TimeoutExpired as exc:
        partial_out = (exc.stdout or "").strip() if isinstance(exc.stdout, str) else ""
        _publish_new_images(before_images)
        err = (
            f"Error: Command timed out after {timeout}s: '{stripped}'\n"
            f"Partial STDOUT:\n{partial_out or '(empty)'}"
        )
        _emit_terminal(f"{err}\n", "term_err")
        return err
    except Exception as exc:
        err = f"Error executing '{stripped}': {exc}"
        _emit_terminal(f"{err}\n", "term_err")
        return err


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _read_normalized(path: Path) -> str:
    return _normalize_newlines(path.read_text(encoding="utf-8", errors="replace"))


def _import_pyplot():
    import matplotlib

    try:
        if matplotlib.get_backend().lower() != "agg":
            matplotlib.use("Agg", force=True)
    except Exception:
        pass
    import matplotlib.pyplot as plt

    plt.show = lambda *_args, **_kwargs: None
    return plt


def _parse_number_list(raw: str) -> List[float]:
    tokens = re.findall(
        r"[-+]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)(?:[eE][-+]?\d+)?",
        raw,
    )
    if not tokens:
        raise ValueError(f"no numbers in {raw!r}")
    return [float(token) for token in tokens]


def _split_series(raw: str) -> List[str]:
    if "|" in raw:
        return [part.strip() for part in raw.split("|") if part.strip()]
    stripped = raw.strip()
    return [stripped] if stripped else []


def _is_numeric_list(raw: str) -> bool:
    parts = [part.strip() for part in re.split(r"[,|]+", raw) if part.strip()]
    if not parts:
        return False
    for part in parts:
        try:
            float(part)
        except ValueError:
            return False
    return True


def _category_labels(raw: str) -> List[str]:
    return [part.strip() for part in re.split(r"[,|\n]+", raw) if part.strip()]


def render_chart(
    y_values: str,
    x_values: str = "",
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    kind: str = "line",
    series_names: str = "",
) -> str:
    """Builds one chart PNG and publishes it for the chat."""
    kind_key = (kind or "line").strip().lower()
    aliases = {
        "line": "line",
        "plot": "line",
        "bar": "bar",
        "column": "bar",
        "scatter": "scatter",
        "pie": "pie",
        "hist": "hist",
        "histogram": "hist",
        "area": "area",
    }
    chart_kind = aliases.get(kind_key, "line")
    try:
        chunks = _split_series(y_values)
        if not chunks:
            return "Error: y_values is empty. Pass comma-separated numbers, like \"1, 4, 9\"."
        series = [_parse_number_list(chunk) for chunk in chunks]
    except ValueError as exc:
        return f"Error: Could not read y_values ({exc}). Example: \"1, 3, 2\" or \"1,2,3 | 4,1,5\"."

    if any(len(values) == 0 for values in series):
        return "Error: Every series in y_values needs at least one number."

    x_raw = (x_values or "").strip()
    labels: List[str] = []
    x_nums: List[float] = []
    if x_raw:
        if _is_numeric_list(x_raw):
            try:
                x_nums = _parse_number_list(x_raw)
            except ValueError as exc:
                return f"Error: Could not read x_values ({exc})."
        else:
            labels = _category_labels(x_raw)

    names = _category_labels(series_names) if series_names.strip() else []

    if chart_kind == "pie":
        if any(value < 0 for value in series[0]):
            return "Error: Pie charts need non-negative y_values."
        if sum(series[0]) == 0:
            return "Error: Pie chart values sum to zero."

    try:
        with _LOCK:
            plt = _import_pyplot()
            style = "seaborn-v0_8-whitegrid"
            if style not in plt.style.available:
                style = "ggplot"
            with plt.style.context(style):
                fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=130)
                fig.patch.set_facecolor("white")
                if chart_kind == "pie":
                    pie_labels = labels or [str(i + 1) for i in range(len(series[0]))]
                    ax.pie(
                        series[0],
                        labels=pie_labels[: len(series[0])],
                        colors=PALETTE[: len(series[0])],
                        autopct="%1.0f%%",
                        textprops={"color": "#26180D"},
                    )
                    ax.set_title(title or "Pie chart")
                elif chart_kind == "hist":
                    samples = [value for values in series for value in values]
                    ax.hist(samples, bins="auto", color=PALETTE[0], edgecolor="white")
                    ax.set_title(title or "Histogram")
                elif chart_kind == "bar":
                    _draw_bars(ax, series, labels, names)
                    ax.set_title(title or "Bar chart")
                else:
                    _draw_xy(ax, series, x_nums, names, chart_kind)
                    ax.set_title(title or ("Scatter plot" if chart_kind == "scatter" else "Line chart"))
                if chart_kind != "pie":
                    if xlabel:
                        ax.set_xlabel(xlabel)
                    if ylabel:
                        ax.set_ylabel(ylabel)
                    if names and len(series) > 1:
                        ax.legend()
                fig.tight_layout()
                path = _next_plot_path()
                fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
                plt.close(fig)
            summary = f"Displayed a {chart_kind} chart" + (f" titled '{title}'." if title else ".")
            return _publish_graph(path, summary)
    except Exception as exc:
        return f"Error drawing chart: {exc}"


def _series_x(values: List[float], x_nums: List[float]) -> List[float]:
    if x_nums and len(x_nums) >= len(values):
        return x_nums[: len(values)]
    return [float(i) for i in range(len(values))]


def _draw_xy(ax, series: List[List[float]], x_nums: List[float], names: List[str], kind: str) -> None:
    for index, values in enumerate(series):
        xs = _series_x(values, x_nums)
        color = PALETTE[index % len(PALETTE)]
        label = names[index] if index < len(names) else (f"series {index + 1}" if len(series) > 1 else None)
        if kind == "scatter":
            ax.scatter(xs, values, color=color, s=36, label=label, zorder=3)
        elif kind == "area":
            ax.fill_between(xs, values, color=color, alpha=0.35, label=label)
            ax.plot(xs, values, color=color, linewidth=2)
        else:
            marker = "o" if len(values) <= 40 else None
            ax.plot(xs, values, color=color, linewidth=2.2, marker=marker, label=label)


def _draw_bars(ax, series: List[List[float]], labels: List[str], names: List[str]) -> None:
    import numpy as np

    width_count = max(len(values) for values in series)
    centers = np.arange(width_count)
    width = 0.8 / max(1, len(series))
    for index, values in enumerate(series):
        padded = list(values) + [0.0] * (width_count - len(values))
        offset = (index - (len(series) - 1) / 2) * width
        label = names[index] if index < len(names) else (f"series {index + 1}" if len(series) > 1 else None)
        ax.bar(
            centers + offset,
            padded,
            width=width,
            color=PALETTE[index % len(PALETTE)],
            label=label,
        )
    ax.set_xticks(centers)
    if labels:
        ax.set_xticklabels(labels[:width_count])


def _strip_code_fence(code: str) -> str:
    text = code.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def _harvest_open_figures() -> List[str]:
    plt = _import_pyplot()
    notes: List[str] = []
    for num in list(plt.get_fignums()):
        fig = plt.figure(num)
        path = _next_plot_path()
        try:
            face = fig.get_facecolor() or "white"
            fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=face)
            notes.append(_publish_graph(path, "Displayed a matplotlib figure."))
        except Exception as exc:
            notes.append(f"Error saving figure: {exc}")
        finally:
            plt.close(fig)
    return notes


def execute_python(code: str, timeout: int = 30) -> str:
    """Runs Python in Bobert's persistent interpreter and publishes any figures."""
    source = _strip_code_fence(code)
    if not source.strip():
        return "Error: Empty Python code."

    holder: Dict[str, str] = {}

    def worker() -> None:
        holder["result"] = _execute_python_inner(source)

    thread = threading.Thread(target=worker, daemon=True, name="BobertPython")
    thread.start()
    thread.join(max(1, int(timeout)))
    if thread.is_alive():
        return (
            f"Error: Python timed out after {timeout}s. "
            "That call is still running in the background, so later Python calls may wait on it."
        )
    return holder.get("result", "Error: Python produced no result.")


def _execute_python_inner(code: str) -> str:
    import contextlib

    stdout = io.StringIO()
    stderr = io.StringIO()
    graph_notes: List[str] = []
    with _LOCK:
        try:
            os.chdir(_STATE["cwd"])
        except OSError:
            pass
        before_images = _image_snapshot()
        try:
            _import_pyplot()
        except Exception:
            pass
        try:
            compiled = compile(code, "<bobert>", "exec")
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compiled, _PY_NS)
        except Exception:
            stderr.write(traceback.format_exc())
        finally:
            try:
                _STATE["cwd"] = Path.cwd().resolve()
            except OSError:
                pass
        try:
            graph_notes.extend(_harvest_open_figures())
        except Exception as exc:
            graph_notes.append(f"Error capturing figures: {exc}")
        try:
            graph_notes.extend(_publish_new_images(before_images))
        except Exception as exc:
            graph_notes.append(f"Error capturing saved images: {exc}")

    out = stdout.getvalue().strip()
    err = stderr.getvalue().strip()
    preview = code if len(code) < 600 else code[:600] + "\n..."
    _emit_terminal("[BOBERT] python\n", "term_cmd")
    _emit_terminal(preview + "\n", "term_muted")
    if out:
        _emit_terminal(_truncate(out, 4000) + "\n", "term_out")
    if err:
        _emit_terminal(_truncate(err, 4000) + "\n", "term_err")

    # Drop duplicate publishes when a figure was both saved by name and harvested.
    unique_notes: List[str] = []
    seen_notes = set()
    for note in graph_notes:
        if note in seen_notes:
            continue
        seen_notes.add(note)
        unique_notes.append(note)

    parts = [
        f"Working Dir: {_STATE['cwd']}",
        f"--- STDOUT ---\n{out or '(empty)'}",
        f"--- STDERR ---\n{err or '(empty)'}",
    ]
    if unique_notes:
        parts.append("Charts:\n" + "\n".join(unique_notes))
    return _truncate("\n".join(parts))


# ==============================================================================
# FILE INSPECTION & EDITING TOOLS
# ==============================================================================

@function_tool(strict_mode=False)
def read_file(file_name: str, start_line: int = 1, end_line: int = 400) -> str:
    """Reads a file with line numbers. Use start_line and end_line for large files.

    The number prefix (for example "12 | ") is not part of the file. Do not include it in edit_file.
    """
    try:
        path = _resolve_path(file_name)
        if not path.exists():
            return f"Error: File '{file_name}' does not exist."
        if not path.is_file():
            return f"Error: '{file_name}' is a directory, not a file."

        lines = _read_normalized(path).splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return f"'{file_name}' is empty (0 lines)."

        start = max(1, int(start_line))
        end = min(total_lines, max(start, int(end_line)))
        numbered = [f"{idx:>4} | {lines[idx - 1]}" for idx in range(start, end + 1)]
        header = f"File: {path} (showing lines {start}-{end} of {total_lines})"
        return f"{header}\n" + "\n".join(numbered)
    except Exception as exc:
        return f"Error reading '{file_name}': {exc}"


@function_tool(strict_mode=False)
def write_file(file_name: str, content: str) -> str:
    """Creates or overwrites a file with content, creating parent folders if needed."""
    try:
        path = _resolve_path(file_name)
        existed = path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="")
        line_count = len(content.splitlines())
        verb = "Overwrote" if existed else "Created"
        return f"{verb} {path} ({line_count} lines, {len(content)} chars)."
    except Exception as exc:
        return f"Error writing '{file_name}': {exc}"


@function_tool(strict_mode=False)
def edit_file(file_name: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Replaces an exact snippet of file text. old_text must match the file, not read_file's line numbers.

    Set replace_all to true to replace every occurrence. Otherwise old_text must be unique.
    """
    try:
        if old_text == "":
            return "Error: old_text is empty. Use insert_text to add new lines."
        path = _resolve_path(file_name)
        if not path.is_file():
            return f"Error: File '{file_name}' does not exist."

        original = path.read_text(encoding="utf-8", errors="replace")
        newline = "\r\n" if "\r\n" in original else "\n"
        content = _normalize_newlines(original)
        old_norm = _normalize_newlines(old_text)
        new_norm = _normalize_newlines(new_text)
        matches = content.count(old_norm)

        if matches == 0:
            hint = ""
            first_line = next((line.strip() for line in old_norm.splitlines() if line.strip()), "")
            if first_line:
                for line_no, line_text in enumerate(content.splitlines(), start=1):
                    if first_line in line_text:
                        hint = f" A similar line is {line_no}: {line_text.strip()[:180]}"
                        break
            return (
                f"Error: Exact old_text not found in '{file_name}'.{hint} "
                "Copy the raw file text from read_file, without the '123 | ' prefix."
            )
        if matches > 1 and not replace_all:
            return (
                f"Error: old_text matched {matches} locations in '{file_name}'. "
                "Include 2-3 surrounding lines so the match is unique, or set replace_all true."
            )

        updated = content.replace(old_norm, new_norm) if replace_all else content.replace(old_norm, new_norm, 1)
        if newline == "\r\n":
            updated = updated.replace("\n", "\r\n")
        path.write_text(updated, encoding="utf-8", newline="")
        count = matches if replace_all else 1
        return f"Updated {path} ({count} replacement{'s' if count != 1 else ''})."
    except Exception as exc:
        return f"Error editing '{file_name}': {exc}"


@function_tool(strict_mode=False)
def insert_text(file_name: str, line: int, text: str) -> str:
    """Inserts text before a 1-based line number. Use the line numbers from read_file. line 0 appends."""
    try:
        path = _resolve_path(file_name)
        if not path.is_file():
            return f"Error: File '{file_name}' does not exist. Use write_file to create it."
        original = path.read_text(encoding="utf-8", errors="replace")
        newline = "\r\n" if "\r\n" in original else "\n"
        lines = _normalize_newlines(original).splitlines()
        payload_lines = _normalize_newlines(text).splitlines()
        if int(line) <= 0 or int(line) > len(lines):
            lines.extend(payload_lines)
            placed = len(lines) - len(payload_lines) + 1
        else:
            index = int(line) - 1
            lines[index:index] = payload_lines
            placed = int(line)
        rendered = newline.join(lines)
        if original.endswith(("\n", "\r\n")) or text.endswith("\n"):
            rendered += newline
        path.write_text(rendered, encoding="utf-8", newline="")
        return f"Inserted {len(payload_lines)} line(s) into {path} at line {placed}."
    except Exception as exc:
        return f"Error inserting into '{file_name}': {exc}"


# ==============================================================================
# CODEBASE NAVIGATION & SEARCH TOOLS
# ==============================================================================

@function_tool(strict_mode=False)
def list_dir(directory: str = ".", recursive: bool = False) -> str:
    """Lists files and folders in directory. Set recursive true to inspect subtrees."""
    try:
        target = _resolve_path(directory)
        if not target.exists():
            return f"Error: Directory '{directory}' does not exist."
        if not target.is_dir():
            return f"Error: '{directory}' is not a directory."

        entries: List[str] = []
        file_count = 0
        dir_count = 0

        if not recursive:
            children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for item in children:
                if item.name in IGNORE_DIRS:
                    continue
                if item.is_dir():
                    dir_count += 1
                    entries.append(f"[DIR]  {item.name}/")
                else:
                    file_count += 1
                    entries.append(f"[FILE] {item.name} ({item.stat().st_size} B)")
        else:
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS)
                rel_root = Path(root).relative_to(target)
                for dirname in dirs:
                    dir_count += 1
                    entries.append(f"[DIR]  {(rel_root / dirname).as_posix()}/")
                for fname in sorted(files):
                    file_count += 1
                    entries.append(f"[FILE] {(rel_root / fname).as_posix()}")
                if len(entries) >= 300:
                    entries.append("... [listing truncated at 300 entries]")
                    break

        if not entries:
            return f"Directory '{target}' is empty."
        header = f"Contents of '{target}' ({dir_count} folders, {file_count} files):"
        return header + "\n" + "\n".join(entries)
    except Exception as exc:
        return f"Error listing '{directory}': {exc}"


@function_tool(strict_mode=False)
def find_files(pattern: str, directory: str = ".") -> str:
    """Finds files by glob, for example '*.py' or '**/*.json'."""
    try:
        target = _resolve_path(directory)
        if not target.is_dir():
            return f"Error: Directory '{directory}' does not exist."
        matches: List[str] = []
        for path in target.glob(pattern):
            if any(part in IGNORE_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            try:
                matches.append(path.relative_to(target).as_posix())
            except ValueError:
                matches.append(str(path))
            if len(matches) >= 100:
                matches.append("... [capped at 100 matches]")
                break
        if not matches:
            return f"No files matched '{pattern}' in '{target}'."
        return f"Matches for '{pattern}' in '{target}':\n" + "\n".join(sorted(matches))
    except Exception as exc:
        return f"Error finding '{pattern}': {exc}"


@function_tool(strict_mode=False)
def search_code(pattern: str, directory: str = ".", file_extension: str = "") -> str:
    """Searches file contents for text or a regex. file_extension limits the search, for example '.py'."""
    try:
        target = _resolve_path(directory)
        if not target.is_dir():
            return f"Error: Directory '{directory}' does not exist."

        try:
            regex = re.compile(pattern)
        except re.error:
            regex = re.compile(re.escape(pattern))

        ext = file_extension.strip()
        if ext and not ext.startswith("."):
            ext = f".{ext}"

        results: List[str] = []
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORE_DIRS)
            for fname in sorted(files):
                if ext and not fname.endswith(ext):
                    continue
                fpath = Path(root) / fname
                try:
                    if fpath.stat().st_size > 1_000_000:
                        continue
                    raw = fpath.read_bytes()
                    if b"\x00" in raw[:1024]:
                        continue
                    lines = raw.decode("utf-8", errors="replace").splitlines()
                except OSError:
                    continue

                rel_file = fpath.relative_to(target).as_posix()
                for line_no, line_text in enumerate(lines, start=1):
                    if regex.search(line_text):
                        snippet = line_text if len(line_text) <= 240 else line_text[:240] + "..."
                        results.append(f"{rel_file}:{line_no}: {snippet}")
                        if len(results) >= 80:
                            results.append("... [search capped at 80 matches]")
                            return "\n".join(results)

        if not results:
            return f"No matches found for '{pattern}' in '{target}'."
        return "\n".join(results)
    except Exception as exc:
        return f"Error searching '{directory}': {exc}"


# ==============================================================================
# TERMINAL, PYTHON, AND CHARTS
# ==============================================================================

@function_tool(strict_mode=False)
def run_command(cmd: str, cwd: str = "", timeout: int = 60) -> str:
    """Runs a shell command and returns stdout, stderr, and the exit code.

    python/py use Bobert's interpreter. PNG files the command saves, and matplotlib
    figures it shows, are displayed in the chat. cd persists between calls.
    """
    return execute_shell(cmd=cmd, cwd=cwd, timeout=timeout, source="BOBERT")


@function_tool(strict_mode=False)
def run_python(code: str, timeout: int = 30) -> str:
    """Runs Python. Variables persist between calls. Open matplotlib figures are displayed in the chat.

    Do not call plt.show(). Leave the figure open, or savefig a png, and it will appear in the chat.
    """
    return execute_python(code=code, timeout=timeout)


@function_tool(strict_mode=False)
def show_graph(
    y_values: str,
    x_values: str = "",
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    kind: str = "line",
    series_names: str = "",
) -> str:
    """Draws a chart and displays it in the chat. Use this for every graph, plot, or chart request.

    y_values: comma-separated numbers. Separate series with |, for example "1,3,2 | 2,2,5".
    x_values: optional x numbers, or category labels for bar and pie charts.
    kind: line, bar, scatter, pie, hist, or area.
    title, xlabel, ylabel, series_names: optional labels. series_names uses the same | split.
    """
    return render_chart(
        y_values=y_values,
        x_values=x_values,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        kind=kind,
        series_names=series_names,
    )


EXTRA_TOOLS = [
    show_graph,
    run_python,
    run_command,
    # File read/write tools are intentionally not offered to the model:
    # read_file, write_file, edit_file, insert_text, list_dir, find_files, search_code
]
