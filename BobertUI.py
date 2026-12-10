"""
LeAgent.py — Treasure Map GUI & CLI for Bobert
             (Streaming + Rich Markdown/LaTeX + Photo Map & Terminal)
-----------------------------------------------------------------------
Maintainer's Guide:
  1. AGENT_CONFIG          : Model name, local server URL, API key, system prompt.
  2. MAP_THEME             : Colors & optional custom 'background_photo' path.
  3. AGENT_TOOLS           : Web search + programming/terminal tools (extratools.py).
  4. BobertBackend         : Streams responses via Runner.run_streamed() with fallback.
  5. TreasureMapPhotoEngine: Loads or generates an actual high-res treasure map photo.
  6. RichMarkdownRenderer  : Renders Markdown, [Copy] code blocks, & LaTeX math images.
  7. TreasureMapApp        : Pure Tkinter UI with Captain's Log + Ship's Terminal.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import os
import re
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:                                    # Tk is only needed for the desktop GUI; the web app works without it
    import tkinter as tk
    from tkinter import filedialog, font as tkfont
except ImportError:                     # pragma: no cover
    tk = filedialog = tkfont = None

import agents
import ddgs
from agents import Agent, ModelSettings, MultiProvider, RunConfig, Runner, function_tool
from openai import AsyncOpenAI
from openai.types.shared import Reasoning

from extratools import (
    EXTRA_TOOLS,
    consume_pending_graphs,
    execute_shell,
    get_current_cwd,
    set_graph_hook,
    set_terminal_hook,
)

# Optional imaging & math-typesetting libraries (graceful fallback if absent)
try:
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageTk
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# ==============================================================================
# 1. CONFIGURATION & THEME (Edit these dictionaries to customize behavior/look)
# ==============================================================================
import os


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parent / ".env"
    if not env.is_file():
        return
    for raw in env.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
_API_KEY = (os.getenv("API_KEY") or "").strip()
if _API_KEY.startswith("dummy"):      # leftover test placeholder, not a real key
    _API_KEY = ""
AGENT_CONFIG: Dict[str, Any] = {
    "name": "Bobert",
    "instructions": (
        "You are Bobert, an expert programming and debugging assistant that can do anything. "
        "You have these tools: run_command, run_python, show_graph and web_search. You cannot read "
        "or write files with dedicated tools. Use run_python and run_command to run code and "
        "verify it works. "
        "To show a graph, call show_graph (simple data) or run_python with matplotlib "
        "(leave the figure open, no plt.show()); the chart then appears in the chat "
        "automatically. Never claim you displayed a graph without calling one of those tools. "
        "Format explanations cleanly using Markdown and LaTeX math ($...$ or $$...$$) where helpful."
    ),
    # With an API_KEY (environment variable or a .env file next to this script) Bobert uses OpenRouter.
    # Without one it falls back to the local llama.cpp server so it still works offline.
    "model": "thinkingmachines/inkling-2-mini" if _API_KEY else os.getenv("LOCAL_MODEL", "mradermacher/Starlight-Flash-i1-GGUF:Q4_K_M"),
    "base_url": "https://openrouter.ai/api/v1" if _API_KEY else os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:9931/v1"),
    "api_key": _API_KEY or "local",
    "keep_history": True,
    # How hard the model thinks (chat-completions reasoning_effort). none|low|medium|high|max
    "effort": "medium",
}

EFFORT_LEVELS = ("none", "low", "medium", "high", "max")


def _effort_settings(effort: str) -> ModelSettings:
    level = effort if effort in EFFORT_LEVELS else "medium"
    return ModelSettings(reasoning=Reasoning(effort=level))

MAP_THEME: Dict[str, str] = {
    "background_photo": "",        # Optional path to a custom .png/.jpg treasure map photo
    "generated_photo": "treasure_map_photo.png",  # Auto-saved high-res map photo file
    "sea_border": "#241811",       # Outer dark oak/leather frame
    "parchment_dark": "#D4BA8C",   # Aged map edge shading
    "parchment": "#EDE0C4",        # Main map parchment
    "parchment_light": "#F7F0DF",  # Captain's Log parchment background
    "ink_dark": "#26180D",         # Primary sepia/charcoal ink
    "ink_muted": "#6B523B",        # Secondary captions & metadata
    "crimson": "#9E2A2B",          # "X Marks the Spot" & wax seal red
    "crimson_hover": "#7D1F20",    # Darker crimson on button hover
    "gold": "#C59B27",             # Compass rose & brass rivets
    "teal_sea": "#235E63",         # Bobert's nautical ink color
    "code_bg": "#211A14",          # Dark espresso code block background
    "code_header": "#31261D",      # Code block language header bar
    "code_fg": "#F2E6CE",          # Warm cream code text
    "inline_code_bg": "#E5D5B5",   # Inline code highlight
    "quote_bg": "#EFE3C8",         # Blockquote background
    "term_bg": "#1B1612",          # Ship's terminal background
    "term_bar": "#282019",         # Terminal header/input bar
    "term_fg": "#E6D7B9",          # Warm parchment terminal text
    "term_cmd": "#E5B54F",         # Gold command prompt highlight
    "term_err": "#E06C65",         # Coral red stderr highlight
    "term_muted": "#8F7E68",       # Muted terminal status text
}


# ==============================================================================
# 2. AGENT TOOLS (Web search + programming/terminal tools from extratools.py)
# ==============================================================================

@function_tool()
def web_search(query: str) -> str:
    """Searches the web"""
    try:
        results = ddgs.DDGS().text(query)
        if not results:
            return "No results found across the seven seas."
        return "\n".join(
            result.get("body", "") for result in results if result.get("body")
        )
    except Exception as exc:
        return f"Web search encountered rough waters: {exc}"


AGENT_TOOLS = [web_search, *EXTRA_TOOLS]


# ==============================================================================
# 3. AGENT BACKEND (Streaming + Automatic Fallback + Persistent Async Loop)
# ==============================================================================

class BobertBackend:
    """Manages the OpenAI Agents SDK client, streaming runs, and async event loop."""

    def __init__(self, config: Dict[str, Any], tools: List[Any]) -> None:
        self.config = config
        self.tools = tools
        self.history: List[Dict[str, Any]] = []
        self._future: Any = None       # the running answer (concurrent.futures.Future)
        self._stream: Any = None       # the SDK's streaming result, so it can be cancelled

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._start_background_loop,
            daemon=True,
            name="BobertAsyncWorker",
        )
        self._loop_thread.start()

        self.client = AsyncOpenAI(
            base_url=self.config["base_url"],
            api_key=self.config["api_key"],
        )
        agents.set_default_openai_client(self.client)

        effort = str(self.config.get("effort", "medium"))
        if effort not in EFFORT_LEVELS:
            effort = "medium"
        self.config["effort"] = effort

        self.agent = Agent(
            name=self.config["name"],
            instructions=self.config["instructions"],
            model=self.config["model"],
            tools=self.tools,
            model_settings=_effort_settings(effort),
        )

        self.run_config = RunConfig(
            model_provider=MultiProvider(
                openai_base_url=self.config["base_url"],
                openai_api_key=self.config["api_key"],
                unknown_prefix_mode="model_id",
            )
        )

    def _start_background_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def set_effort(self, effort: str) -> str:
        """Updates reasoning effort for the next answer. Returns the normalized level."""
        level = str(effort or "").strip().lower()
        if level not in EFFORT_LEVELS:
            raise ValueError(f"Unknown effort level: {effort}")
        self.config["effort"] = level
        self.agent.model_settings = _effort_settings(level)
        return level

    def clear_history(self) -> None:
        self.history.clear()

    def ask_streamed(
        self,
        user_message: str,
        on_chunk: Callable[[str], None],
        on_status: Callable[[str], None],
        on_complete: Callable[[str], None],
        on_error: Callable[[str], None],
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> None:
        """Streams Bobert's response token-by-token, falling back cleanly if needed."""

        async def _execute() -> None:
            try:
                await _execute_core()
            except asyncio.CancelledError:
                stream = self._stream
                if stream is not None:
                    try:
                        stream.cancel()                  # stop the model run itself
                    except Exception:
                        pass
                if on_cancel:
                    on_cancel()
                raise
            finally:
                self._stream = None

        async def _execute_core() -> None:
            if self.config.get("keep_history", True) and self.history:
                payload: Any = self.history + [
                    {"type": "message", "role": "user", "content": user_message}
                ]
            else:
                payload = user_message

            emitted_any = False
            collected_parts: List[str] = []

            try:
                stream_result = Runner.run_streamed(
                    self.agent,
                    payload,
                    run_config=self.run_config,
                )
                self._stream = stream_result

                async for event in stream_result.stream_events():
                    etype = getattr(event, "type", "")

                    if etype == "raw_response_event":
                        data = getattr(event, "data", None)
                        dtype = getattr(data, "type", "")
                        if dtype == "response.output_text.delta":
                            delta = getattr(data, "delta", "")
                            if delta:
                                emitted_any = True
                                collected_parts.append(delta)
                                on_chunk(delta)

                    elif etype == "run_item_stream_event":
                        ename = getattr(event, "name", "")
                        item = getattr(event, "item", None)
                        if ename == "tool_called":
                            raw_item = getattr(item, "raw_item", None)
                            tool_name = getattr(raw_item, "name", "tool")
                            on_status(f"{self.config['name']} is using tool: {tool_name}...")
                        elif ename == "tool_output":
                            on_status(f"{self.config['name']} is charting the response...")

                final_text = str(stream_result.final_output or "".join(collected_parts))
                if not emitted_any and final_text:
                    on_chunk(final_text)

                if self.config.get("keep_history", True):
                    self.history.append(
                        {"type": "message", "role": "user", "content": user_message}
                    )
                    self.history.append(
                        {"type": "message", "role": "assistant", "content": final_text}
                    )

                on_complete(final_text)

            except Exception as stream_exc:
                # If the local server rejected streaming before emitting tokens,
                # fall back to standard Runner.run() seamlessly.
                if not emitted_any:
                    try:
                        result = await Runner.run(
                            self.agent,
                            payload,
                            run_config=self.run_config,
                        )
                        final_text = str(result.final_output)
                        if final_text:
                            on_chunk(final_text)
                        if self.config.get("keep_history", True):
                            self.history.append(
                                {"type": "message", "role": "user", "content": user_message}
                            )
                            self.history.append(
                                {"type": "message", "role": "assistant", "content": final_text}
                            )
                        on_complete(final_text)
                        return
                    except Exception as fallback_exc:
                        on_error(str(fallback_exc))
                        return

                on_error(str(stream_exc))

        self._future = asyncio.run_coroutine_threadsafe(_execute(), self._loop)

    def cancel(self) -> bool:
        """Stops the answer that is currently being generated. Returns True if there was one to stop."""
        fut = self._future
        if fut is None or fut.done():
            return False
        fut.cancel()
        return True


# ==============================================================================
# 4. ACTUAL PHOTO TREASURE MAP ENGINE (Loads or Renders High-Res Map Photo)
# ==============================================================================

class TreasureMapPhotoEngine:
    """Produces an actual high-resolution treasure map photograph for the GUI."""

    def __init__(self, theme: Dict[str, str]) -> None:
        self.theme = theme
        self.custom_photo_path: Optional[Path] = None
        self._base_photo: Optional[Any] = None  # PIL.Image.Image when HAS_PIL is True

        configured = self.theme.get("background_photo", "").strip()
        if configured and Path(configured).is_file():
            self.custom_photo_path = Path(configured)
        else:
            for candidate in ("treasure_map.png", "treasure_map.jpg", "map_bg.png", "map_bg.jpg"):
                if Path(candidate).is_file():
                    self.custom_photo_path = Path(candidate)
                    break

        if HAS_PIL:
            self._prepare_base_photo()

    def set_custom_photo(self, file_path: str) -> bool:
        if not HAS_PIL:
            return False
        path = Path(file_path)
        if not path.is_file():
            return False
        try:
            img = Image.open(path).convert("RGB")
            self.custom_photo_path = path
            self._base_photo = img
            return True
        except Exception:
            return False

    def _prepare_base_photo(self) -> None:
        if self.custom_photo_path and self.custom_photo_path.is_file():
            try:
                self._base_photo = Image.open(self.custom_photo_path).convert("RGB")
                return
            except Exception:
                self.custom_photo_path = None

        # Generate a high-resolution (1400x1050) photorealistic treasure map & save it
        self._base_photo = self._synthesize_treasure_map_photo(1400, 1050)
        out_name = self.theme.get("generated_photo", "treasure_map_photo.png")
        if out_name:
            try:
                self._base_photo.save(out_name, format="PNG")
            except Exception:
                pass

    def _synthesize_treasure_map_photo(self, w: int, h: int) -> Any:
        """Creates a textured parchment & nautical chart photograph using Pillow."""
        # 1. Base warm parchment gradient
        base = Image.new("RGB", (w, h), (235, 220, 188))
        draw = ImageDraw.Draw(base, "RGBA")

        # 2. Multi-octave paper grain texture (fast C-level urandom noise)
        coarse_noise = Image.frombytes("L", (w // 6, h // 6), os.urandom((w // 6) * (h // 6)))
        coarse_noise = coarse_noise.resize((w, h), Image.Resampling.BILINEAR).convert("RGB")
        fine_noise = Image.frombytes("L", (w // 2, h // 2), os.urandom((w // 2) * (h // 2)))
        fine_noise = fine_noise.resize((w, h), Image.Resampling.BILINEAR).convert("RGB")

        base = Image.blend(base, coarse_noise, alpha=0.07)
        base = Image.blend(base, fine_noise, alpha=0.04)
        draw = ImageDraw.Draw(base, "RGBA")

        # 3. Aged water stains & subtle fold creases
        stains = [
            (int(w * 0.14), int(h * 0.18), 160, (176, 142, 92, 26)),
            (int(w * 0.84), int(h * 0.78), 190, (165, 130, 82, 28)),
            (int(w * 0.76), int(h * 0.16), 130, (182, 148, 98, 22)),
            (int(w * 0.22), int(h * 0.82), 145, (170, 136, 88, 24)),
        ]
        for sx, sy, sr, scol in stains:
            draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=scol)
            draw.ellipse(
                (sx - sr + 8, sy - sr + 8, sx + sr - 8, sy + sr - 8),
                outline=(140, 106, 62, 42),
                width=3,
            )

        # Vertical & horizontal map fold lines
        for fx in (w // 3, (2 * w) // 3):
            draw.line([(fx, 0), (fx, h)], fill=(135, 104, 65, 45), width=2)
            draw.line([(fx + 2, 0), (fx + 2, h)], fill=(255, 248, 232, 55), width=2)
        draw.line([(0, h // 2), (w, h // 2)], fill=(135, 104, 65, 45), width=2)
        draw.line([(0, h // 2 + 2), (w, h // 2 + 2)], fill=(255, 248, 232, 55), width=2)

        # 4. Illustrated Islands & Coastal Contour Ripples (visible around map margins)
        islands = [
            # Top-left archipelago
            [(36, 42), (145, 28), (225, 62), (195, 125), (110, 145), (42, 112)],
            [(245, 38), (295, 34), (308, 68), (262, 76)],
            # Bottom-left skull/crescent cape
            [(34, h - 165), (125, h - 185), (195, h - 130), (165, h - 52), (55, h - 38)],
            # Bottom-right treasure island
            [(w - 260, h - 150), (w - 140, h - 180), (w - 42, h - 135), (w - 50, h - 45), (w - 210, h - 40)],
        ]
        for poly in islands:
            # Outer sea contour ripples
            for expand, alpha in [(22, 28), (12, 42)]:
                cx = sum(p[0] for p in poly) / len(poly)
                cy = sum(p[1] for p in poly) / len(poly)
                ripple = [
                    (
                        int(cx + (px - cx) * (1.0 + expand / 110.0)),
                        int(cy + (py - cy) * (1.0 + expand / 110.0)),
                    )
                    for px, py in poly
                ]
                draw.polygon(ripple, outline=(52, 104, 110, alpha))

            # Island landmass fill & sepia shoreline
            draw.polygon(
                poly,
                fill=(212, 190, 145, 175),
                outline=(88, 62, 36, 180),
            )
            # Tiny mountain ridges on the island
            mx = int(sum(p[0] for p in poly) / len(poly))
            my = int(sum(p[1] for p in poly) / len(poly))
            for ox, oy in [(-14, 4), (4, -6), (20, 6)]:
                draw.line(
                    [(mx + ox - 10, my + oy + 8), (mx + ox, my + oy - 8), (mx + ox + 10, my + oy + 8)],
                    fill=(95, 68, 42, 165),
                    width=2,
                )

        # 5. Nautical Rhumb Lines & Latitude/Longitude Degree Border
        compass_x, compass_y = w - 115, 92
        for deg in range(0, 360, 15):
            rad = math.radians(deg)
            ex = compass_x + int(math.cos(rad) * w)
            ey = compass_y + int(math.sin(rad) * w)
            draw.line([(compass_x, compass_y), (ex, ey)], fill=(115, 86, 54, 34), width=1)

        # Dotted crimson treasure trail across the top chart toward X
        trail_pts = [
            (78, 86), (140, 74), (210, 96), (285, 62), (370, 52),
            (465, 48), (560, 54), (660, 46), (760, 52), (860, 48),
            (965, 55), (1070, 50), (1165, 62),
        ]
        for idx in range(len(trail_pts) - 1):
            x1, y1 = trail_pts[idx]
            x2, y2 = trail_pts[idx + 1]
            steps = max(1, int(math.hypot(x2 - x1, y2 - y1) // 16))
            for s in range(0, steps, 2):
                t1 = s / steps
                t2 = min(1.0, (s + 0.6) / steps)
                draw.line(
                    [
                        (int(x1 + (x2 - x1) * t1), int(y1 + (y2 - y1) * t1)),
                        (int(x1 + (x2 - x1) * t2), int(y1 + (y2 - y1) * t2)),
                    ],
                    fill=(158, 42, 43, 210),
                    width=4,
                )

        # Bold crimson "X" marking the spot
        xx, xy = trail_pts[-1][0] + 18, trail_pts[-1][1]
        draw.line([(xx - 12, xy - 12), (xx + 12, xy + 12)], fill=(158, 42, 43, 235), width=5)
        draw.line([(xx - 12, xy + 12), (xx + 12, xy - 12)], fill=(158, 42, 43, 235), width=5)

        # 6. Ornate Nautical Border Frame & Degree Ticks
        m = 16
        draw.rectangle([m, m, w - m, h - m], outline=(58, 38, 22, 220), width=5)
        draw.rectangle([m + 10, m + 10, w - m - 10, h - m - 10], outline=(98, 68, 40, 180), width=2)
        for tx in range(m + 20, w - m - 20, 40):
            draw.line([(tx, m), (tx, m + 10)], fill=(58, 38, 22, 190), width=2)
            draw.line([(tx, h - m - 10), (tx, h - m)], fill=(58, 38, 22, 190), width=2)
        for ty in range(m + 20, h - m - 20, 40):
            draw.line([(m, ty), (m + 10, ty)], fill=(58, 38, 22, 190), width=2)
            draw.line([(w - m - 10, ty), (w - m, ty)], fill=(58, 38, 22, 190), width=2)

        # 7. Darkened burnt-edge vignette for authentic photo depth
        vignette = Image.new("L", (w, h), 255)
        vdraw = ImageDraw.Draw(vignette)
        for i in range(42):
            shade = int(155 + (100 * (i / 42.0)))
            vdraw.rectangle([i, i, w - i, h - i], outline=shade)
        vignette = vignette.filter(ImageFilter.GaussianBlur(radius=14))
        base = ImageChops.multiply(base, vignette.convert("RGB"))

        return base

    def render_for_size(self, width: int, height: int) -> Optional[Any]:
        """Returns a Tk PhotoImage scaled to (width, height), or None if Pillow is missing."""
        if not HAS_PIL or self._base_photo is None:
            return None

        w = max(200, width)
        h = max(200, height)
        resized = self._base_photo.resize((w, h), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(resized)


# ==============================================================================
# 5. RICH MARKDOWN & LATEX RENDERER FOR TKINTER
# ==============================================================================

class RichMarkdownRenderer:
    """Renders Markdown (headers, bold, italic, code blocks, lists, links, tables,
    images) and LaTeX math ($...$ and $$...$$) inside a Tkinter Text widget."""

    UNICODE_LATEX_MAP = {
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
        r"\epsilon": "ε", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
        r"\theta": "θ", r"\iota": "ι", r"\kappa": "κ", r"\lambda": "λ",
        r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ", r"\pi": "π",
        r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\upsilon": "υ",
        r"\phi": "φ", r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ",
        r"\omega": "ω", r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ",
        r"\Lambda": "Λ", r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ",
        r"\Phi": "Φ", r"\Psi": "Ψ", r"\Omega": "Ω",
        r"\sum": "∑", r"\prod": "∏", r"\int": "∫", r"\oint": "∮",
        r"\sqrt": "√", r"\infty": "∞", r"\partial": "∂", r"\nabla": "∇",
        r"\pm": "±", r"\mp": "∓", r"\times": "×", r"\div": "÷",
        r"\cdot": "·", r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
        r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\equiv": "≡",
        r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\subseteq": "⊆",
        r"\cup": "∪", r"\cap": "∩", r"\forall": "∀", r"\exists": "∃",
        r"\rightarrow": "→", r"\to": "→", r"\leftarrow": "←",
        r"\Rightarrow": "⇒", r"\Leftrightarrow": "⇔", r"\degree": "°",
    }

    SUPERSCRIPTS = str.maketrans("0123456789+-=()nijk", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱʲᵏ")
    SUBSCRIPTS = str.maketrans("0123456789+-=()aeoxijkmn", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓᵢⱼₖₘₙ")

    INLINE_TOKEN_RE = re.compile(
        r"(`[^`\n]+`)"                                         # 1: inline code
        r"|(\$\$(?:.+?)\$\$)"                                   # 2: inline $$...$$
        r"|(\$(?!\s)(?:[^$\n]+?)(?<!\s)\$)"                     # 3: inline $...$
        r"|(\\\((?:.+?)\\\))"                                   # 4: inline \(...\)
        r"|(\*\*\*(.+?)\*\*\*)"                                 # 5,6: ***bold italic***
        r"|(\*\*(.+?)\*\*)"                                     # 7,8: **bold**
        r"|(\*(?!\s)(.+?)(?<!\s)\*)"                            # 9,10: *italic*
        r"|(!\[([^\]]*)\]\(([^)]+)\))"                          # 11,12,13: ![alt](path)
        r"|(\[([^\]]+)\]\(([^)]+)\))"                           # 14,15,16: [text](url)
    )

    def __init__(self, text_widget: tk.Text, theme: Dict[str, str]) -> None:
        self.text = text_widget
        self.theme = theme
        self.image_refs: List[Any] = []
        self._latex_cache: Dict[Tuple[str, bool], Optional[Any]] = {}
        self._link_counter = 0
        self._configure_tags()

    def _configure_tags(self) -> None:
        self.text.tag_configure(
            "md_body",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 11),
        )
        self.text.tag_configure(
            "md_h1",
            foreground=self.theme["crimson"],
            font=("Georgia", 16, "bold"),
            spacing1=8,
            spacing3=4,
        )
        self.text.tag_configure(
            "md_h2",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 14, "bold"),
            spacing1=6,
            spacing3=3,
        )
        self.text.tag_configure(
            "md_h3",
            foreground=self.theme["teal_sea"],
            font=("Georgia", 12, "bold"),
            spacing1=5,
            spacing3=2,
        )
        self.text.tag_configure(
            "md_bold",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 11, "bold"),
        )
        self.text.tag_configure(
            "md_italic",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 11, "italic"),
        )
        self.text.tag_configure(
            "md_bold_italic",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 11, "bold", "italic"),
        )
        self.text.tag_configure(
            "md_inline_code",
            foreground="#7D1E1E",
            background=self.theme["inline_code_bg"],
            font=("Courier New", 10, "bold"),
        )
        self.text.tag_configure(
            "md_code_header",
            foreground=self.theme["gold"],
            background=self.theme["code_header"],
            font=("Courier New", 9, "bold"),
            lmargin1=16,
            lmargin2=16,
            rmargin=16,
            spacing1=4,
        )
        self.text.tag_configure(
            "md_code_block",
            foreground=self.theme["code_fg"],
            background=self.theme["code_bg"],
            font=("Courier New", 10),
            lmargin1=16,
            lmargin2=16,
            rmargin=16,
            spacing1=1,
            spacing3=1,
        )
        self.text.tag_configure(
            "md_quote",
            foreground=self.theme["ink_muted"],
            background=self.theme["quote_bg"],
            font=("Georgia", 11, "italic"),
            lmargin1=20,
            lmargin2=20,
            rmargin=16,
            spacing1=2,
            spacing3=2,
        )
        self.text.tag_configure(
            "md_list",
            foreground=self.theme["ink_dark"],
            font=("Georgia", 11),
            lmargin1=14,
            lmargin2=30,
        )
        self.text.tag_configure(
            "md_table",
            foreground=self.theme["ink_dark"],
            background=self.theme["quote_bg"],
            font=("Courier New", 10),
            lmargin1=14,
            lmargin2=14,
        )
        self.text.tag_configure(
            "md_hr",
            foreground=self.theme["ink_muted"],
            font=("Courier New", 9),
            justify="center",
        )
        self.text.tag_configure(
            "md_math_unicode",
            foreground="#1D4E54",
            font=("Georgia", 11, "italic"),
        )
        self.text.tag_configure(
            "md_math_block",
            justify="center",
            spacing1=6,
            spacing3=6,
        )

    def clear_images(self) -> None:
        self.image_refs.clear()

    def append_image(self, img_path: str, alt: str = "graph") -> None:
        """Appends a chart or photo at the end of the log."""
        self._insert_inline_image(alt=alt, img_path=img_path)

    def render(self, markdown_text: str, start_index: str = "end", streaming: bool = False) -> None:
        """Parses markdown_text and inserts formatted blocks at start_index."""
        lines = markdown_text.splitlines()
        idx = 0
        total = len(lines)

        while idx < total:
            line = lines[idx]
            stripped = line.strip()

            # 1. Fenced Code Block (```lang ... ```)
            if stripped.startswith("```"):
                lang = stripped[3:].strip() or "code"
                code_lines: List[str] = []
                idx += 1
                while idx < total and not lines[idx].strip().startswith("```"):
                    code_lines.append(lines[idx])
                    idx += 1
                if idx < total and lines[idx].strip().startswith("```"):
                    idx += 1
                self._insert_code_block(lang, "\n".join(code_lines), streaming=streaming)
                continue

            # 2. Display Math Block ($$ ... $$ or \[ ... \])
            if stripped.startswith("$$") or stripped.startswith(r"\["):
                close_tok = "$$" if stripped.startswith("$$") else r"\]"
                open_len = 2
                if stripped.endswith(close_tok) and len(stripped) > 4:
                    expr = stripped[open_len:-2].strip()
                    idx += 1
                else:
                    math_lines = [stripped[open_len:]]
                    idx += 1
                    while idx < total:
                        cur = lines[idx].strip()
                        if cur.endswith(close_tok):
                            math_lines.append(cur[:-2])
                            idx += 1
                            break
                        math_lines.append(lines[idx])
                        idx += 1
                    expr = "\n".join(math_lines).strip()
                self._insert_math(expr, is_block=True, streaming=streaming)
                continue

            # 3. Markdown Table (| col1 | col2 |)
            if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 2:
                table_lines: List[str] = []
                while idx < total and lines[idx].strip().startswith("|"):
                    table_lines.append(lines[idx].strip())
                    idx += 1
                self._insert_table(table_lines)
                continue

            # 4. Horizontal Rule (--- or ***)
            if re.match(r"^([-*_])\1{2,}$", stripped):
                self.text.insert("end", "─" * 48 + "\n", "md_hr")
                idx += 1
                continue

            # 5. ATX Headers (#, ##, ###)
            header_match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
            if header_match:
                level = len(header_match.group(1))
                tag = "md_h1" if level == 1 else ("md_h2" if level == 2 else "md_h3")
                self._insert_inline(header_match.group(2), base_tag=tag)
                self.text.insert("end", "\n", tag)
                idx += 1
                continue

            # 6. Blockquote (> quote)
            if stripped.startswith(">"):
                quote_content = re.sub(r"^>\s?", "", line)
                self.text.insert("end", "▌ ", "md_quote")
                self._insert_inline(quote_content, base_tag="md_quote")
                self.text.insert("end", "\n", "md_quote")
                idx += 1
                continue

            # 7. Bullet or Numbered List
            bullet_match = re.match(r"^(\s*)([-*+])\s+(.*)$", line)
            num_match = re.match(r"^(\s*)(\d+[.)])\s+(.*)$", line)
            if bullet_match:
                indent = "  " * (len(bullet_match.group(1)) // 2)
                self.text.insert("end", f"{indent}•  ", "md_list")
                self._insert_inline(bullet_match.group(3), base_tag="md_list")
                self.text.insert("end", "\n", "md_list")
                idx += 1
                continue
            if num_match:
                indent = "  " * (len(num_match.group(1)) // 2)
                self.text.insert("end", f"{indent}{num_match.group(2)} ", "md_list")
                self._insert_inline(num_match.group(3), base_tag="md_list")
                self.text.insert("end", "\n", "md_list")
                idx += 1
                continue

            # 8. Regular Paragraph Line
            if stripped == "":
                self.text.insert("end", "\n", "md_body")
            else:
                self._insert_inline(line, base_tag="md_body")
                self.text.insert("end", "\n", "md_body")
            idx += 1

    def _insert_code_block(self, lang: str, code: str, streaming: bool) -> None:
        self.text.insert("end", f"  {lang.upper()}  ", "md_code_header")
        if not streaming:
            copy_btn = tk.Button(
                self.text,
                text="Copy",
                font=("Courier New", 8, "bold"),
                bg=self.theme["parchment_dark"],
                fg=self.theme["ink_dark"],
                activebackground=self.theme["gold"],
                relief="flat",
                padx=6,
                pady=0,
                cursor="hand2",
                command=lambda c=code: self._copy_to_clipboard(c),
            )
            self.text.window_create("end", window=copy_btn, padx=6)
        self.text.insert("end", "\n", "md_code_header")

        for code_line in (code.splitlines() or [""]):
            self.text.insert("end", f"  {code_line}\n", "md_code_block")
        self.text.insert("end", "\n", "md_body")

    def _copy_to_clipboard(self, content: str) -> None:
        self.text.clipboard_clear()
        self.text.clipboard_append(content)

    def _insert_table(self, raw_rows: List[str]) -> None:
        parsed_rows: List[List[str]] = []
        for row in raw_rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            if all(re.match(r"^:?-{2,}:?$", c) for c in cells if c):
                continue
            parsed_rows.append(cells)

        if not parsed_rows:
            return

        col_count = max(len(r) for r in parsed_rows)
        widths = [0] * col_count
        for r in parsed_rows:
            for i, cell in enumerate(r):
                widths[i] = max(widths[i], len(cell))

        for r_idx, r in enumerate(parsed_rows):
            padded = [
                (r[i] if i < len(r) else "").ljust(widths[i])
                for i in range(col_count)
            ]
            line_str = " | ".join(padded)
            self.text.insert("end", f" {line_str} \n", "md_table")
            if r_idx == 0:
                sep = "-+-".join("-" * w for w in widths)
                self.text.insert("end", f" {sep} \n", "md_table")
        self.text.insert("end", "\n", "md_body")

    def _insert_inline(self, text: str, base_tag: str = "md_body") -> None:
        pos = 0
        for match in self.INLINE_TOKEN_RE.finditer(text):
            if match.start() > pos:
                self.text.insert("end", text[pos:match.start()], base_tag)

            if match.group(1):  # `inline code`
                self.text.insert("end", f" {match.group(1)[1:-1]} ", "md_inline_code")
            elif match.group(2):  # $$math$$
                self._insert_math(match.group(2)[2:-2].strip(), is_block=False, streaming=False)
            elif match.group(3):  # $math$
                self._insert_math(match.group(3)[1:-1].strip(), is_block=False, streaming=False)
            elif match.group(4):  # \(math\)
                self._insert_math(match.group(4)[2:-2].strip(), is_block=False, streaming=False)
            elif match.group(5):  # ***bold italic***
                self.text.insert("end", match.group(6), "md_bold_italic")
            elif match.group(7):  # **bold**
                self.text.insert("end", match.group(8), "md_bold")
            elif match.group(9):  # *italic*
                self.text.insert("end", match.group(10), "md_italic")
            elif match.group(11):  # ![alt](path)
                self._insert_inline_image(alt=match.group(12), img_path=match.group(13))
            elif match.group(14):  # [label](url)
                self._insert_link(label=match.group(15), url=match.group(16))

            pos = match.end()

        if pos < len(text):
            self.text.insert("end", text[pos:], base_tag)

    def _insert_link(self, label: str, url: str) -> None:
        self._link_counter += 1
        tag_name = f"md_link_{self._link_counter}"
        self.text.tag_configure(
            tag_name,
            foreground=self.theme["teal_sea"],
            font=("Georgia", 11, "underline"),
        )
        self.text.tag_bind(tag_name, "<Button-1>", lambda _e, u=url: webbrowser.open(u))
        self.text.tag_bind(tag_name, "<Enter>", lambda _e: self.text.configure(cursor="hand2"))
        self.text.tag_bind(tag_name, "<Leave>", lambda _e: self.text.configure(cursor="xterm"))
        self.text.insert("end", label, tag_name)

    def _insert_inline_image(self, alt: str, img_path: str) -> None:
        """Embeds an actual local photo/plot file referenced via ![alt](path)."""
        candidate = Path(img_path.strip())
        if not candidate.is_file():
            candidate = get_current_cwd() / img_path.strip()

        if HAS_PIL and candidate.is_file():
            try:
                pil_img = Image.open(candidate).convert("RGB")
                max_w = 560
                if pil_img.width > max_w:
                    ratio = max_w / pil_img.width
                    pil_img = pil_img.resize(
                        (max_w, max(1, int(pil_img.height * ratio))),
                        Image.Resampling.LANCZOS,
                    )
                tk_img = ImageTk.PhotoImage(pil_img)
                self.image_refs.append(tk_img)
                self.text.insert("end", "\n", "md_body")
                self.text.image_create("end", image=tk_img)
                self.text.insert("end", "\n", "md_body")
                return
            except Exception:
                pass

        self.text.insert("end", f"[Image: {alt or img_path}]", "md_italic")

    def _insert_math(self, expr: str, is_block: bool, streaming: bool) -> None:
        if not expr:
            return

        if not streaming:
            photo = self._render_latex_image(expr, is_block=is_block)
            if photo is not None:
                self.image_refs.append(photo)
                if is_block:
                    self.text.insert("end", "\n", "md_math_block")
                    self.text.image_create("end", image=photo)
                    self.text.insert("end", "\n", "md_math_block")
                else:
                    self.text.image_create("end", image=photo)
                return

    
        pretty = self._latex_to_unicode(expr)
        if is_block:
            self.text.insert("end", f"\n    {pretty}\n\n", ("md_math_unicode", "md_math_block"))
        else:
            self.text.insert("end", pretty, "md_math_unicode")

    def _render_latex_image(self, expr: str, is_block: bool) -> Optional[Any]:
        """Renders a LaTeX expression into a crisp parchment-blended PhotoImage."""
        if not (HAS_MATPLOTLIB and HAS_PIL):
            return None

        key = (expr, is_block)
        if key in self._latex_cache:
            return self._latex_cache[key]

        try:
            fig = Figure(figsize=(8, 1.6) if is_block else (5, 0.7), dpi=150)
            fig.patch.set_alpha(0.0)
            canvas = FigureCanvasAgg(fig)
            fontsize = 14 if is_block else 11.5
            fig.text(
                0.5,
                0.5,
                f"${expr}$",
                fontsize=fontsize,
                color=self.theme["ink_dark"],
                ha="center",
                va="center",
            )
            canvas.draw()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", transparent=True, dpi=150)
            buf.seek(0)

            rgba = Image.open(buf).convert("RGBA")
            bbox = rgba.getbbox()
            if not bbox:
                self._latex_cache[key] = None
                return None

            pad = 6
            cropped = rgba.crop(
                (
                    max(0, bbox[0] - pad),
                    max(0, bbox[1] - pad),
                    min(rgba.width, bbox[2] + pad),
                    min(rgba.height, bbox[3] + pad),
                )
            )
            bg_hex = self.theme["parchment_light"].lstrip("#")
            bg_rgb = tuple(int(bg_hex[i:i + 2], 16) for i in (0, 2, 4))
            backing = Image.new("RGBA", cropped.size, (*bg_rgb, 255))
            composited = Image.alpha_composite(backing, cropped).convert("RGB")
            photo = ImageTk.PhotoImage(composited)
            self._latex_cache[key] = photo
            return photo
        except Exception:
            self._latex_cache[key] = None
            return None

    def _latex_to_unicode(self, expr: str) -> str:
        s = expr.strip()
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", s)
        for cmd, sym in self.UNICODE_LATEX_MAP.items():
            s = s.replace(cmd, sym)
        s = re.sub(r"\^\{([^{}]+)\}", lambda m: m.group(1).translate(self.SUPERSCRIPTS), s)
        s = re.sub(r"\^([0-9a-zA-Z+-])", lambda m: m.group(1).translate(self.SUPERSCRIPTS), s)
        s = re.sub(r"_\{([^{}]+)\}", lambda m: m.group(1).translate(self.SUBSCRIPTS), s)
        s = re.sub(r"_([0-9a-zA-Z+-])", lambda m: m.group(1).translate(self.SUBSCRIPTS), s)
        s = s.replace("{", "").replace("}", "")
        return s


class TreasureMapApp:
    """Procedural Treasure Map interface with Photo Background, Streaming & Terminal."""

    def __init__(self, root: tk.Tk, backend: BobertBackend, theme: Dict[str, str]) -> None:
        self.root = root
        self.backend = backend
        self.theme = theme

        self.is_thinking = False
        self.terminal_visible = True
        self.compass_angle = 0.0
        self._compass_center = (0, 0)
        self._last_size = (1020, 780)
        self._resize_job: Optional[str] = None

        # Streaming state
        self._stream_buffer: str = ""
        self._stream_render_scheduled: bool = False

        self.photo_engine = TreasureMapPhotoEngine(theme)
        self._map_photo_tk: Optional[Any] = None

        self._setup_window()
        self._setup_fonts()
        self._build_widgets()
        self.md_renderer = RichMarkdownRenderer(self.log_text, self.theme)
        self._connect_terminal_hook()
        self._print_welcome_scroll()

    def _setup_window(self) -> None:
        self.root.title(f"Treasure Chart of {self.backend.config['name']}")
        self.root.geometry("1020x780")
        self.root.minsize(740, 580)
        self.root.configure(bg=self.theme["sea_border"])

    def _setup_fonts(self) -> None:
        self.font_title = tkfont.Font(family="Georgia", size=17, weight="bold")
        self.font_subtitle = tkfont.Font(family="Georgia", size=9, slant="italic")
        self.font_speaker = tkfont.Font(family="Georgia", size=11, weight="bold")
        self.font_body = tkfont.Font(family="Georgia", size=11)
        self.font_input = tkfont.Font(family="Georgia", size=11)
        self.font_button = tkfont.Font(family="Georgia", size=10, weight="bold")
        self.font_status = tkfont.Font(family="Courier New", size=9, weight="bold")
        self.font_term = tkfont.Font(family="Courier New", size=10)

    def _build_widgets(self) -> None:
        self.canvas = tk.Canvas(
            self.root,
            bg=self.theme["sea_border"],
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True)

     
        self.header_frame = tk.Frame(self.canvas, bg=self.theme["parchment"])
        title_label = tk.Label(
            self.header_frame,
            text=f"~ CHART OF {self.backend.config['name'].upper()} ~",
            font=self.font_title,
            bg=self.theme["parchment"],
            fg=self.theme["ink_dark"],
            anchor="w",
        )
        title_label.pack(fill="x")

        sub_row = tk.Frame(self.header_frame, bg=self.theme["parchment"])
        sub_row.pack(fill="x", pady=(2, 0))

        self.status_var = tk.StringVar(
            value=f"Vessel Ready  |  Model: {self.backend.config['model']}"
        )
        self.status_label = tk.Label(
            sub_row,
            textvariable=self.status_var,
            font=self.font_subtitle,
            bg=self.theme["parchment"],
            fg=self.theme["ink_muted"],
            anchor="w",
        )
        self.status_label.pack(side="left")

        self.clear_btn = tk.Button(
            sub_row,
            text="New Voyage",
            font=self.font_status,
            bg=self.theme["parchment_dark"],
            fg=self.theme["ink_dark"],
            activebackground=self.theme["gold"],
            activeforeground=self.theme["ink_dark"],
            relief="ridge",
            bd=2,
            padx=8,
            pady=1,
            cursor="hand2",
            command=self._on_new_voyage,
        )
        self.clear_btn.pack(side="right", padx=(6, 0))

        self.toggle_term_btn = tk.Button(
            sub_row,
            text="Hide Terminal",
            font=self.font_status,
            bg=self.theme["term_bar"],
            fg=self.theme["term_cmd"],
            activebackground=self.theme["gold"],
            activeforeground=self.theme["ink_dark"],
            relief="ridge",
            bd=2,
            padx=8,
            pady=1,
            cursor="hand2",
            command=self._toggle_terminal,
        )
        self.toggle_term_btn.pack(side="right", padx=(6, 0))

        if HAS_PIL:
            self.photo_btn = tk.Button(
                sub_row,
                text="Map Photo",
                font=self.font_status,
                bg=self.theme["parchment_dark"],
                fg=self.theme["ink_dark"],
                activebackground=self.theme["gold"],
                activeforeground=self.theme["ink_dark"],
                relief="ridge",
                bd=2,
                padx=8,
                pady=1,
                cursor="hand2",
                command=self._on_pick_map_photo,
            )
            self.photo_btn.pack(side="right", padx=(6, 0))

      
        self.log_frame = tk.Frame(
            self.canvas,
            bg=self.theme["parchment_dark"],
            bd=2,
            relief="groove",
        )

        self.scrollbar = tk.Scrollbar(
            self.log_frame,
            orient="vertical",
            bg=self.theme["parchment_dark"],
            troughcolor=self.theme["parchment"],
        )
        self.scrollbar.pack(side="right", fill="y")

        self.log_text = tk.Text(
            self.log_frame,
            wrap="word",
            font=self.font_body,
            bg=self.theme["parchment_light"],
            fg=self.theme["ink_dark"],
            insertbackground=self.theme["ink_dark"],
            selectbackground=self.theme["parchment_dark"],
            relief="flat",
            padx=16,
            pady=12,
            spacing1=2,
            spacing3=4,
            state="disabled",
            yscrollcommand=self.scrollbar.set,
        )
        self.log_text.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.log_text.yview)

        self.log_text.tag_configure(
            "captain_tag", foreground=self.theme["crimson"], font=self.font_speaker
        )
        self.log_text.tag_configure(
            "bobert_tag", foreground=self.theme["teal_sea"], font=self.font_speaker
        )
        self.log_text.tag_configure(
            "system_tag", foreground=self.theme["ink_muted"], font=self.font_subtitle
        )
        self.log_text.tag_configure(
            "error_tag", foreground=self.theme["crimson"], font=self.font_status
        )

        
        self.term_frame = tk.Frame(
            self.canvas,
            bg=self.theme["term_bar"],
            bd=2,
            relief="ridge",
        )

        term_header = tk.Frame(self.term_frame, bg=self.theme["term_bar"], padx=8, pady=3)
        term_header.pack(fill="x")

        self.cwd_var = tk.StringVar(value=f"SHIP'S TERMINAL  |  {get_current_cwd()}")
        tk.Label(
            term_header,
            textvariable=self.cwd_var,
            font=self.font_status,
            bg=self.theme["term_bar"],
            fg=self.theme["term_cmd"],
            anchor="w",
        ).pack(side="left")

        tk.Button(
            term_header,
            text="Clear",
            font=self.font_status,
            bg=self.theme["term_bg"],
            fg=self.theme["term_muted"],
            relief="flat",
            padx=6,
            pady=0,
            cursor="hand2",
            command=self._clear_terminal,
        ).pack(side="right")

        term_body = tk.Frame(self.term_frame, bg=self.theme["term_bg"])
        term_body.pack(fill="both", expand=True)

        self.term_scroll = tk.Scrollbar(term_body, orient="vertical")
        self.term_scroll.pack(side="right", fill="y")

        self.term_text = tk.Text(
            term_body,
            wrap="word",
            font=self.font_term,
            bg=self.theme["term_bg"],
            fg=self.theme["term_fg"],
            insertbackground=self.theme["term_cmd"],
            relief="flat",
            padx=10,
            pady=6,
            state="disabled",
            yscrollcommand=self.term_scroll.set,
        )
        self.term_text.pack(side="left", fill="both", expand=True)
        self.term_scroll.config(command=self.term_text.yview)

        self.term_text.tag_configure("term_cmd", foreground=self.theme["term_cmd"])
        self.term_text.tag_configure("term_out", foreground=self.theme["term_fg"])
        self.term_text.tag_configure("term_err", foreground=self.theme["term_err"])
        self.term_text.tag_configure("term_muted", foreground=self.theme["term_muted"])

        term_cmd_bar = tk.Frame(self.term_frame, bg=self.theme["term_bar"], padx=8, pady=4)
        term_cmd_bar.pack(fill="x")

        tk.Label(
            term_cmd_bar,
            text="$",
            font=self.font_status,
            bg=self.theme["term_bar"],
            fg=self.theme["term_cmd"],
        ).pack(side="left", padx=(0, 6))

        self.term_entry = tk.Entry(
            term_cmd_bar,
            font=self.font_term,
            bg=self.theme["term_bg"],
            fg=self.theme["term_fg"],
            insertbackground=self.theme["term_cmd"],
            relief="flat",
        )
        self.term_entry.pack(side="left", fill="x", expand=True, ipady=2)
        self.term_entry.bind("<Return>", self._on_run_user_terminal_cmd)


        self.input_frame = tk.Frame(
            self.canvas,
            bg=self.theme["parchment_dark"],
            bd=2,
            relief="ridge",
        )

        self.prompt_input = tk.Text(
            self.input_frame,
            height=3,
            wrap="word",
            font=self.font_input,
            bg=self.theme["parchment_light"],
            fg=self.theme["ink_dark"],
            insertbackground=self.theme["crimson"],
            selectbackground=self.theme["parchment_dark"],
            relief="flat",
            padx=12,
            pady=6,
        )
        self.prompt_input.pack(side="left", fill="both", expand=True, padx=(4, 6), pady=4)
        self.prompt_input.bind("<Return>", self._on_enter_key)
        self.prompt_input.bind("<Shift-Return>", lambda _e: None)

        self.send_btn = tk.Button(
            self.input_frame,
            text="X\nCHART COURSE",
            font=self.font_button,
            bg=self.theme["crimson"],
            fg="#FFF8EB",
            activebackground=self.theme["crimson_hover"],
            activeforeground="#FFF8EB",
            disabledforeground="#D8C096",
            relief="raised",
            bd=3,
            width=14,
            cursor="hand2",
            command=self._on_send,
        )
        self.send_btn.pack(side="right", fill="y", padx=(0, 4), pady=4)

        # Embed frames into the treasure map canvas
        self.header_win = self.canvas.create_window(0, 0, window=self.header_frame, anchor="nw")
        self.log_win = self.canvas.create_window(0, 0, window=self.log_frame, anchor="nw")
        self.term_win = self.canvas.create_window(0, 0, window=self.term_frame, anchor="nw")
        self.input_win = self.canvas.create_window(0, 0, window=self.input_frame, anchor="nw")

        self.canvas.bind("<Configure>", self._on_resize)
        self.prompt_input.focus_set()


    def _connect_terminal_hook(self) -> None:
        def on_terminal_output(text: str, tag: str) -> None:
            self.root.after(0, lambda t=text, tg=tag: self._append_terminal(t, tg))

        set_terminal_hook(on_terminal_output)
        self._append_terminal(
            "Terminal ready. Bobert's commands appear here automatically, or type below.\n",
            "term_muted",
        )

    def _append_terminal(self, text: str, tag: str = "term_out") -> None:
        self.term_text.configure(state="normal")
        self.term_text.insert("end", text, tag)
        self.term_text.configure(state="disabled")
        self.term_text.see("end")
        self.cwd_var.set(f"SHIP'S TERMINAL  |  {get_current_cwd()}")

    def _clear_terminal(self) -> None:
        self.term_text.configure(state="normal")
        self.term_text.delete("1.0", "end")
        self.term_text.configure(state="disabled")

    def _toggle_terminal(self) -> None:
        self.terminal_visible = not self.terminal_visible
        self.toggle_term_btn.configure(
            text="Hide Terminal" if self.terminal_visible else "Show Terminal"
        )
        self._layout_panels(*self._last_size)

    def _on_run_user_terminal_cmd(self, _event: tk.Event) -> str:
        cmd = self.term_entry.get().strip()
        if not cmd:
            return "break"
        self.term_entry.delete(0, "end")

        if cmd.lower() in {"clear", "cls"}:
            self._clear_terminal()
            return "break"

        threading.Thread(
            target=execute_shell,
            kwargs={"cmd": cmd, "source": "CAPTAIN"},
            daemon=True,
        ).start()
        return "break"


    def _on_pick_map_photo(self) -> None:
        chosen = filedialog.askopenfilename(
            title="Select Treasure Map Photo",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp")],
        )
        if chosen and self.photo_engine.set_custom_photo(chosen):
            self._render_map_photo(*self._last_size)

    def _on_resize(self, event: tk.Event) -> None:
        w, h = event.width, event.height
        if w < 200 or h < 200:
            return
        self._last_size = (w, h)
        self._layout_panels(w, h)

        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(45, lambda: self._render_map_photo(w, h))

    def _render_map_photo(self, w: int, h: int) -> None:
        self._resize_job = None
        self.canvas.delete("map_art")

        photo = self.photo_engine.render_for_size(w, h)
        if photo is not None:
            self._map_photo_tk = photo
            self.canvas.create_image(0, 0, image=photo, anchor="nw", tags="map_art")
        else:

            m = 12
            self.canvas.create_rectangle(
                m, m, w - m, h - m,
                fill=self.theme["parchment"],
                outline=self.theme["ink_dark"],
                width=3,
                tags="map_art",
            )

        self.canvas.tag_lower("map_art")
        self._draw_compass_rose()

    def _layout_panels(self, w: int, h: int) -> None:
        pad = 28
        header_h = 64
        input_h = 76
        gap = 10
        compass_reserve = 96

        content_w = max(300, w - 2 * pad)
        available_h = max(160, h - (2 * pad + header_h + input_h + 2 * gap))

        self.canvas.coords(self.header_win, pad, pad)
        self.canvas.itemconfigure(
            self.header_win,
            width=max(200, content_w - compass_reserve),
            height=header_h,
        )

        log_y = pad + header_h + gap

        if self.terminal_visible:
            term_h = max(130, int((available_h - gap) * 0.34))
            log_h = max(120, available_h - gap - term_h)

            self.canvas.coords(self.log_win, pad, log_y)
            self.canvas.itemconfigure(self.log_win, width=content_w, height=log_h)

            term_y = log_y + log_h + gap
            self.canvas.coords(self.term_win, pad, term_y)
            self.canvas.itemconfigure(
                self.term_win, width=content_w, height=term_h, state="normal"
            )
            input_y = term_y + term_h + gap
        else:
            self.canvas.coords(self.log_win, pad, log_y)
            self.canvas.itemconfigure(self.log_win, width=content_w, height=available_h)
            self.canvas.itemconfigure(self.term_win, state="hidden")
            input_y = log_y + available_h + gap

        self.canvas.coords(self.input_win, pad, input_y)
        self.canvas.itemconfigure(self.input_win, width=content_w, height=input_h)

        self._compass_center = (w - pad - 42, pad + 32)
        self._draw_compass_rose()

    def _draw_compass_rose(self) -> None:
        self.canvas.delete("compass")
        cx, cy = self._compass_center
        if cx <= 0 or cy <= 0:
            return

        r_outer = 28
        r_inner = 7

        self.canvas.create_oval(
            cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
            outline=self.theme["ink_dark"],
            fill=self.theme["parchment_light"],
            width=2,
            tags="compass",
        )
        self.canvas.create_oval(
            cx - (r_outer - 4), cy - (r_outer - 4),
            cx + (r_outer - 4), cy + (r_outer - 4),
            outline=self.theme["gold"],
            width=1,
            tags="compass",
        )

        rad = math.radians(self.compass_angle)
        for i in range(4):
            a = rad + i * (math.pi / 2)
            tip_x = cx + math.sin(a) * (r_outer - 3)
            tip_y = cy - math.cos(a) * (r_outer - 3)
            left_x = cx + math.sin(a - math.pi / 2) * r_inner
            left_y = cy - math.cos(a - math.pi / 2) * r_inner
            right_x = cx + math.sin(a + math.pi / 2) * r_inner
            right_y = cy - math.cos(a + math.pi / 2) * r_inner

            needle_color = self.theme["crimson"] if i == 0 else self.theme["ink_dark"]
            self.canvas.create_polygon(
                tip_x, tip_y, left_x, left_y, cx, cy,
                fill=needle_color,
                outline=self.theme["ink_dark"],
                tags="compass",
            )
            self.canvas.create_polygon(
                tip_x, tip_y, right_x, right_y, cx, cy,
                fill=self.theme["gold"] if i == 0 else self.theme["ink_muted"],
                outline=self.theme["ink_dark"],
                tags="compass",
            )

        self.canvas.create_oval(
            cx - 3, cy - 3, cx + 3, cy + 3,
            fill=self.theme["gold"],
            outline=self.theme["ink_dark"],
            tags="compass",
        )

    def _animate_compass(self) -> None:
        if not self.is_thinking:
            self.compass_angle = 0.0
            self._draw_compass_rose()
            return

        self.compass_angle = (self.compass_angle + 15.0) % 360.0
        self._draw_compass_rose()
        self.root.after(50, self._animate_compass)

    def _append_plain_log(self, speaker: str, speaker_tag: str, message: str, body_tag: str) -> None:
        self.log_text.configure(state="normal")
        if self.log_text.index("end-1c") != "1.0":
            self.log_text.insert("end", "\n")
        if speaker:
            self.log_text.insert("end", f"{speaker}\n", speaker_tag)
        self.log_text.insert("end", f"{message.strip()}\n", body_tag)
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    def _print_welcome_scroll(self) -> None:
        self._append_plain_log(
            "",
            "system_tag",
            f"Ahoy, Captain! {self.backend.config['name']} stands ready with streamed Markdown, "
            "LaTeX typesetting, photo charts, and full terminal tools.",
            body_tag="system_tag",
        )

    def _set_busy(self, busy: bool) -> None:
        self.is_thinking = busy
        if busy:
            self.send_btn.configure(state="disabled", text="...\nSAILING")
            self.clear_btn.configure(state="disabled")
            self.status_var.set(f"{self.backend.config['name']} is charting the waters...")
            self._animate_compass()
        else:
            self.send_btn.configure(state="normal", text="X\nCHART COURSE")
            self.clear_btn.configure(state="normal")
            self.status_var.set(
                f"Vessel Ready  |  Model: {self.backend.config['model']}"
            )
            self.prompt_input.focus_set()

    def _on_enter_key(self, event: tk.Event) -> str:
        if event.state & 0x0001:
            return ""
        self._on_send()
        return "break"

    def _on_new_voyage(self) -> None:
        if self.is_thinking:
            return
        self.backend.clear_history()
        self.md_renderer.clear_images()
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._print_welcome_scroll()

    def _begin_stream_block(self) -> None:
        self._stream_buffer = ""
        self._stream_render_scheduled = False
        self.log_text.configure(state="normal")
        if self.log_text.index("end-1c") != "1.0":
            self.log_text.insert("end", "\n")
        self.log_text.insert("end", f"{self.backend.config['name'].upper()}:\n", "bobert_tag")
        self.log_text.mark_set("stream_start", "end-1c")
        self.log_text.mark_gravity("stream_start", "left")
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    def _on_stream_chunk(self, delta: str) -> None:
        self._stream_buffer += delta
        if not self._stream_render_scheduled:
            self._stream_render_scheduled = True
            self.root.after(65, self._flush_stream_render)

    def _flush_stream_render(self) -> None:
        self._stream_render_scheduled = False
        if not self.is_thinking:
            return
        self.log_text.configure(state="normal")
        self.log_text.delete("stream_start", "end-1c")
        self.md_renderer.render(self._stream_buffer, streaming=True)
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    def _on_send(self) -> None:
        if self.is_thinking:
            return

        user_prompt = self.prompt_input.get("1.0", "end-1c").strip()
        if not user_prompt:
            return

        self.prompt_input.delete("1.0", "end")
        self._append_plain_log("CAPTAIN (You):", "captain_tag", user_prompt, "md_body")
        consume_pending_graphs()
        self._set_busy(True)
        self._begin_stream_block()

        def handle_chunk(delta: str) -> None:
            self.root.after(0, lambda d=delta: self._on_stream_chunk(d))

        def handle_status(msg: str) -> None:
            self.root.after(0, lambda m=msg: self.status_var.set(m))

        def handle_complete(final_text: str) -> None:
            self.root.after(0, lambda ft=final_text: self._finish_stream(ft))

        def handle_error(err_msg: str) -> None:
            self.root.after(0, lambda e=err_msg: self._finish_error(e))

        self.backend.ask_streamed(
            user_prompt,
            on_chunk=handle_chunk,
            on_status=handle_status,
            on_complete=handle_complete,
            on_error=handle_error,
        )

    def _finish_stream(self, final_text: str) -> None:
        self._set_busy(False)
        text_to_render = final_text.strip() or self._stream_buffer.strip()
        self.log_text.configure(state="normal")
        self.log_text.delete("stream_start", "end-1c")
        self.md_renderer.render(text_to_render, streaming=False)
        for graph_path in consume_pending_graphs():
            if graph_path not in text_to_render:
                self.md_renderer.append_image(graph_path)
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    def _finish_error(self, err_msg: str) -> None:
        self._set_busy(False)
        self._append_plain_log(
            "STORM WARNING (Error):",
            "error_tag",
            f"Endpoint: {self.backend.config['base_url']}\nDetails: {err_msg}",
            body_tag="error_tag",
        )

def run_cli(backend: BobertBackend) -> None:
    """Runs Bobert with live streaming directly in the terminal (--cli)."""
    set_terminal_hook(lambda text, _tag: print(text, end="", flush=True))
    print(f"=== {backend.config['name']} CLI ({backend.config['model']}) ===")
    print("Type 'exit' to quit or '/clear' to reset conversation history.\n")

    while True:
        try:
            prompt = input(f"[{get_current_cwd().name}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFarewell, Captain!")
            break

        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt.lower() == "/clear":
            backend.clear_history()
            print("History cleared.\n")
            continue

        done = threading.Event()
        outcome: Dict[str, str] = {}
        print(f"\n{backend.config['name']}: ", end="", flush=True)

        def on_chunk(delta: str) -> None:
            print(delta, end="", flush=True)

        def on_status(status: str) -> None:
            print(f"\n[{status}] ", end="", flush=True)

        def on_ok(reply: str) -> None:
            outcome["reply"] = reply
            done.set()

        def on_err(err: str) -> None:
            outcome["error"] = err
            done.set()

        backend.ask_streamed(
            prompt,
            on_chunk=on_chunk,
            on_status=on_status,
            on_complete=on_ok,
            on_error=on_err,
        )
        done.wait()

        if "error" in outcome:
            print(f"\n[Error] {outcome['error']}\n")
        else:
            print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bobert Treasure Map Agent")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run Bobert directly inside your terminal instead of opening the GUI.",
    )
    args = parser.parse_args()

    backend = BobertBackend(config=AGENT_CONFIG, tools=AGENT_TOOLS)
    if args.cli:
        run_cli(backend)
    else:
        root = tk.Tk()
        TreasureMapApp(root=root, backend=backend, theme=MAP_THEME)
        root.mainloop()


if __name__ == "__main__":
    main()