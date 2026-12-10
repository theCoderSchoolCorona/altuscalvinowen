"""
BobertWeb.py — Browser UI for Bobert
------------------------------------
Run:   python BobertWeb.py            (opens http://127.0.0.1:8765)
       python BobertWeb.py --port 9000 --no-browser

Reuses BobertBackend and every tool from BobertUI.py / extratools.py.
One persistent Server-Sent-Events stream (/api/events) carries streamed text,
status, terminal output, and charts to the page.
"""

import argparse
import asyncio
import json
import re
import secrets
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Set

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from BobertUI import AGENT_CONFIG, AGENT_TOOLS, EFFORT_LEVELS, BobertBackend
from extratools import (
    IMAGE_EXTS,
    consume_pending_graphs,
    execute_python,
    execute_shell,
    get_current_cwd,
    set_graph_hook,
    set_terminal_hook,
)

app = FastAPI(title="Bobert Web")
backend = BobertBackend(config=AGENT_CONFIG, tools=AGENT_TOOLS)

# ----- subjects: what the student picked on the start screen steers everything Bobert says -----
SUBJECT_GUIDE: Dict[str, Dict[str, str]] = {
    "math": {
        "label": "Math",
        "guide": (
            "The student wants help with MATH. Explain step by step and show every step of the work, then check "
            "the final answer. Write equations in LaTeX ($...$). Use run_python to verify calculations and "
            "show_graph (or matplotlib through run_python) to draw graphs of functions and data. When it fits, "
            "finish with one similar practice problem."
        ),
    },
    "language_arts": {
        "label": "Language Arts",
        "guide": (
            "The student wants help with LANGUAGE ARTS: reading, writing, grammar, spelling, vocabulary, essays and "
            "literature. Explain rules plainly with short examples. When reviewing writing, quote the exact part you "
            "mean, say what is good, and show a better version of just that part instead of rewriting everything. "
            "For books and poems, talk about theme, characters, setting and word choice."
        ),
    },
    "science": {
        "label": "Science",
        "guide": (
            "The student wants help with SCIENCE: biology, chemistry, physics, earth and space science. Give the "
            "simple big idea first, then the details. Use real-world examples, correct units, and name the key terms. "
            "Use show_graph or run_python to chart data or draw a model when a picture would help. Say how scientists "
            "know it when that is useful."
        ),
    },
    "history": {
        "label": "History",
        "guide": (
            "The student wants help with HISTORY. Give dates, people, places, causes and effects, and why it "
            "mattered. Keep it balanced and say clearly when historians disagree. Offer a short timeline when "
            "several events are involved. Use web_search when you are unsure of a fact."
        ),
    },
    "foreign_language": {
        "label": "Foreign Language",
        "guide": (
            "The student is learning a FOREIGN LANGUAGE. Teach mostly in simple English but always include the target "
            "language: the phrase, a pronunciation guide, the literal meaning, and one example sentence. Gently "
            "correct mistakes in anything the student writes in the language and explain why. Keep vocabulary lists "
            "short and offer a tiny quiz when it fits."
        ),
    },
    "coding": {
        "label": "Coding",
        "guide": (
            "The student wants help with CODING. Explain concepts simply, then show small working examples. Use "
            "run_python and run_command to actually run code and confirm it works. Explain error messages in "
            "plain words."
        ),
    },
    "geography": {
        "label": "Geography",
        "guide": (
            "The student wants help with GEOGRAPHY: countries, capitals, maps, landforms, climate, cultures and "
            "populations. Give concrete facts, comparisons and where things are. Use show_graph for data such as "
            "populations or climates. Use web_search when a number may have changed."
        ),
    },
    "art_music": {
        "label": "Art & Music",
        "guide": (
            "The student wants help with ART and MUSIC: drawing, color, design, art history, instruments, reading "
            "music, rhythm and music theory. Give clear beginner-friendly steps and examples, and name artists, "
            "styles, notes or terms where useful."
        ),
    },
    "other": {
        "label": "Other",
        "guide": "The student wants help with a topic of their own choosing, given below. Teach it clearly and accurately.",
    },
}
TUTOR_BASE = (
    "You are Bobert, a friendly, encouraging tutor who sails a pirate boat to bring answers. "
    "You have tools: show_graph, run_python, run_command and web_search. You do not have file reading or writing "
    "tools. To show a graph, call show_graph (simple data) or run_python with "
    "matplotlib (leave the figure open, never call plt.show()); the chart then appears in the chat. Never claim "
    "you showed a graph unless you called one of those tools. Use Markdown, and LaTeX ($...$) for math. "
)


def build_instructions(key: str, detail: str, level: str) -> str:
    info = SUBJECT_GUIDE[key]
    parts = [TUTOR_BASE, info["guide"]]
    if detail:
        parts.append(f"Specific focus from the student: {detail}.")
    if level:
        parts.append(
            f"The student's grade or level is: {level}. This is strict. Every explanation, example, practice problem, "
            f"suggested question and word you use must be appropriate for exactly that level: never use concepts, "
            f"methods or vocabulary the level has not learned yet (for example no algebra for early grades), and do "
            f"not make it easier than the level either. If asked something far above that level, explain it in a "
            f"simplified way that fits the level. Never suggest practice problems above the level."
        )
    parts.append(
        "Stay on this subject: every answer must be relevant to it. If a question is clearly about something else, "
        "say so in one friendly sentence, answer briefly only if it is easy, and remind the student they can press "
        "the Change Subject button. Do not invent facts; say when you are unsure. Keep answers clear and not too long."
    )
    return " ".join(parts)


# ----- per-device sessions: every browser gets its own chat, subject, uploads and event stream -----
_main_loop: asyncio.AbstractEventLoop | None = None
SESSION_COOKIE = "bobert_sid"
_SID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
MAX_SESSIONS = 25
SESSION_IDLE_SECONDS = 6 * 3600


class Session:
    def __init__(self, sid: str) -> None:
        self.sid = sid
        self.backend = BobertBackend(config=dict(AGENT_CONFIG), tools=AGENT_TOOLS)
        self.subject: Dict[str, str] = {"key": "", "label": "", "detail": "", "level": ""}
        self.effort = str(self.backend.config.get("effort", "medium"))
        self.subscribers: Set[asyncio.Queue] = set()
        self.last_seen = time.time()

    @property
    def busy(self) -> bool:
        return _owner is self

    def publish(self, event: Dict[str, Any]) -> None:
        """Thread-safe push to this device's open pages only."""
        loop = _main_loop
        if loop is None:
            return

        def _push() -> None:
            for q in list(self.subscribers):
                q.put_nowait(event)

        loop.call_soon_threadsafe(_push)

    def close(self) -> None:
        try:
            self.backend._loop.call_soon_threadsafe(self.backend._loop.stop)
        except Exception:
            pass


_sessions: Dict[str, Session] = {}
_sessions_lock = threading.Lock()
# The tools share one working folder and one Python interpreter on this computer, so only one
# device runs Bobert's tools at a time. Tool output (terminal text, charts) goes to the owner only.
_owner: Session | None = None
_owner_lock = threading.Lock()


def _get_session(sid: str) -> Session:
    with _sessions_lock:
        s = _sessions.get(sid)
        if s is None:
            now = time.time()
            for old_id, old in list(_sessions.items()):          # drop long-idle devices
                if old is not _owner and not old.subscribers and now - old.last_seen > SESSION_IDLE_SECONDS:
                    _sessions.pop(old_id).close()
            while len(_sessions) >= MAX_SESSIONS:
                victims = [x for x in _sessions.values() if x is not _owner and not x.subscribers]
                if not victims:
                    raise HTTPException(503, "Too many devices are connected right now.")
                v = min(victims, key=lambda x: x.last_seen)
                _sessions.pop(v.sid).close()
            s = _sessions[sid] = Session(sid)
        s.last_seen = time.time()
        return s


def session_of(request: Request) -> Session:
    sid = request.cookies.get(SESSION_COOKIE, "")
    if not _SID_RE.match(sid):
        raise HTTPException(401, "No session for this device. Please reload the page.")
    return _get_session(sid)


def claim(s: Session) -> None:
    global _owner
    with _owner_lock:
        if _owner is s:
            raise HTTPException(409, f"{s.backend.config['name']} is still working.")
        if _owner is not None:
            raise HTTPException(409, f"{s.backend.config['name']} is busy helping another device. Try again in a moment.")
        _owner = s


def release(s: Session) -> None:
    global _owner
    with _owner_lock:
        if _owner is s:
            _owner = None


def _emit_to_owner(event: Dict[str, Any]) -> None:
    s = _owner
    if s is not None:
        s.publish(event)


def _graph_url(path: str) -> str:
    from urllib.parse import quote

    return "/api/image?path=" + quote(path, safe="")


set_terminal_hook(lambda text, tag: _emit_to_owner({"type": "terminal", "text": text, "tag": tag}))
set_graph_hook(lambda path: _emit_to_owner({"type": "graph", "path": path, "url": _graph_url(path)}))


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    yield


app.router.lifespan_context = _lifespan


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    html = PAGE.replace("__NAME__", backend.config["name"]).replace("__MODEL__", backend.config["model"])
    resp = HTMLResponse(html, headers={"Cache-Control": "no-store"})
    sid = request.cookies.get(SESSION_COOKIE, "")
    if not _SID_RE.match(sid):                      # first visit from this device
        sid = secrets.token_urlsafe(24)
        resp.set_cookie(SESSION_COOKIE, sid, max_age=365 * 24 * 3600, httponly=True, samesite="lax")
    _get_session(sid)
    return resp


@app.get("/api/events")
async def events(request: Request) -> StreamingResponse:
    s = session_of(request)
    queue: asyncio.Queue = asyncio.Queue()
    s.subscribers.add(queue)
    queue.put_nowait(
        {"type": "hello", "cwd": str(get_current_cwd()), "busy": s.busy,
         "subject": dict(s.subject), "effort": s.effort}
    )

    async def gen():
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    if await request.is_disconnected():
                        break
                    continue
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            s.subscribers.discard(queue)
            s.last_seen = time.time()

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


UPLOAD_DIR = Path(__file__).resolve().parent / "bobert_uploads"
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_INLINE_CHARS = 20000
TEXT_EXTS = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".csv", ".tsv", ".html", ".css",
    ".xml", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".log", ".sql", ".sh", ".bat", ".ps1",
    ".c", ".h", ".cpp", ".hpp", ".java", ".cs", ".go", ".rs", ".rb", ".php", ".lua", ".r", ".ipynb",
}


def _upload_dir(s: Session) -> Path:
    return UPLOAD_DIR / s.sid[:16]                    # each device's files live in their own folder


def _safe_upload_path(name: str, folder: Path) -> Path:
    base = re.sub(r"[^\w.\- ]", "_", Path(name).name).strip(" .") or "upload"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / base
    stem, suffix, n = target.stem, target.suffix, 1
    while target.exists():
        target = folder / f"{stem}_{n}{suffix}"
        n += 1
    return target


@app.post("/api/upload")
async def upload(request: Request, name: str) -> Dict[str, Any]:
    """Saves one raw-body upload (no multipart dependency). Called once per file."""
    s = session_of(request)
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 50 MB.")
    data = bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is larger than 50 MB.")
    if not data:
        raise HTTPException(400, "Empty file.")
    target = _safe_upload_path(name, _upload_dir(s))
    target.write_bytes(bytes(data))
    suffix = target.suffix.lower()
    is_image = suffix in IMAGE_EXTS
    return {
        "name": target.name,
        "path": str(target),
        "size": len(data),
        "is_image": is_image,
        "url": _graph_url(str(target)) if is_image else "",
    }


def _describe_attachments(files: Any, folder: Path) -> str:
    """Turns uploaded-file records into prompt text Bobert can act on."""
    blocks = []
    for item in files if isinstance(files, list) else []:
        path = Path(str(item.get("path", ""))).resolve()
        try:
            path.relative_to(folder.resolve())
        except ValueError:
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        head = f"[Attached file: {path.name} | {size:,} bytes | saved at {path}]"
        suffix = path.suffix.lower()
        if suffix in TEXT_EXTS:
            text = path.read_text(encoding="utf-8", errors="replace")
            clipped = text[:MAX_INLINE_CHARS]
            note = "" if len(text) <= MAX_INLINE_CHARS else (
                f"\n[Truncated at {MAX_INLINE_CHARS:,} of {len(text):,} characters. "
                "Use run_python to read the rest.]"
            )
            blocks.append(f"{head}\n```{suffix.lstrip('.')}\n{clipped}\n```{note}")
        elif suffix in IMAGE_EXTS:
            blocks.append(f"{head}\n[Image file. You cannot see it directly; use run_python (PIL) to inspect it.]")
        else:
            blocks.append(f"{head}\n[Binary file. Use run_python or run_command to inspect it.]")
    return "\n\n".join(blocks)


@app.post("/api/chat")
async def chat(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    s = session_of(request)
    message = str(payload.get("message", "")).strip()
    attachments = _describe_attachments(payload.get("files"), _upload_dir(s))
    if not message and not attachments:
        raise HTTPException(400, "Empty message.")
    if attachments:
        message = (message or "I attached file(s). Please look at them.") + "\n\n" + attachments
    claim(s)
    try:
        consume_pending_graphs()
        s.publish({"type": "start"})
        cfg = s.backend.config

        def done(final_text: str) -> None:
            release(s)
            s.publish({"type": "done", "text": final_text, "cwd": str(get_current_cwd())})

        def fail(err: str) -> None:
            release(s)
            s.publish({"type": "error", "text": err, "endpoint": cfg["base_url"]})

        def cancelled() -> None:
            release(s)
            s.publish({"type": "cancelled"})

        s.backend.ask_streamed(
            message,
            on_chunk=lambda d: s.publish({"type": "chunk", "text": d}),
            on_status=lambda t: s.publish({"type": "status", "text": t}),
            on_complete=done,
            on_error=fail,
            on_cancel=cancelled,
        )
    except Exception:
        release(s)
        raise
    return {"ok": True}


@app.post("/api/cancel")
async def cancel(request: Request) -> Dict[str, Any]:
    """Stops this device's answer while it is being generated."""
    s = session_of(request)
    if not s.busy:
        return {"ok": True, "cancelled": False}
    stopped = s.backend.cancel()
    if not stopped:                      # nothing generating (for example a code run): just free the slot
        release(s)
        s.publish({"type": "cancelled"})
    return {"ok": True, "cancelled": True}


@app.get("/api/subject")
async def get_subject(request: Request) -> Dict[str, Any]:
    return dict(session_of(request).subject)


@app.post("/api/subject")
async def set_subject(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Start screen choice: swaps Bobert's instructions and starts a fresh conversation (this device only)."""
    s = session_of(request)
    key = str(payload.get("key", "")).strip()
    if key not in SUBJECT_GUIDE:
        raise HTTPException(400, "Unknown subject.")
    if s.busy:
        raise HTTPException(409, f"{s.backend.config['name']} is still working.")
    detail = str(payload.get("detail", "")).strip()[:200]
    level = str(payload.get("level", "")).strip()[:80]
    if key in ("foreign_language", "other") and not detail:
        raise HTTPException(400, "Please say which language or topic.")
    s.subject.update(key=key, label=SUBJECT_GUIDE[key]["label"], detail=detail, level=level)
    s.backend.agent.instructions = build_instructions(key, detail, level)
    s.backend.clear_history()
    s.publish({"type": "subject", **s.subject})
    return dict(s.subject)


@app.get("/api/effort")
async def get_effort(request: Request) -> Dict[str, Any]:
    s = session_of(request)
    return {"effort": s.effort, "levels": list(EFFORT_LEVELS)}


@app.post("/api/effort")
async def set_effort(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    """How hard Bobert thinks on this device. Does not clear the chat."""
    s = session_of(request)
    if s.busy:
        raise HTTPException(409, f"{s.backend.config['name']} is still working.")
    try:
        level = s.backend.set_effort(str(payload.get("effort", "")))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    s.effort = level
    s.publish({"type": "effort", "effort": level})
    return {"effort": level, "levels": list(EFFORT_LEVELS)}


@app.post("/api/clear")
async def clear(request: Request) -> Dict[str, Any]:
    s = session_of(request)
    if s.busy:
        raise HTTPException(409, "Busy.")
    s.backend.clear_history()
    return {"ok": True}


@app.post("/api/run_python")
async def run_python_endpoint(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Runs a code block from the chat and returns its output plus any charts it drew."""
    s = session_of(request)
    code = str(payload.get("code", ""))
    if not code.strip():
        raise HTTPException(400, "Empty code.")
    claim(s)
    try:
        consume_pending_graphs()
        result = await asyncio.to_thread(execute_python, code, 45)
        graphs = [{"path": p, "url": _graph_url(p)} for p in consume_pending_graphs()]
    finally:
        release(s)
    s.publish({"type": "cwd", "cwd": str(get_current_cwd())})
    return {"ok": True, "result": result, "graphs": graphs}


@app.post("/api/terminal")
async def terminal(request: Request, payload: Dict[str, Any]) -> Dict[str, Any]:
    s = session_of(request)
    cmd = str(payload.get("cmd", "")).strip()
    if not cmd:
        raise HTTPException(400, "Empty command.")
    claim(s)
    try:
        result = await asyncio.to_thread(execute_shell, cmd, "", 60, "YOU")
    finally:
        release(s)
    s.publish({"type": "cwd", "cwd": str(get_current_cwd())})
    return {"ok": True, "result": result}


@app.get("/api/image")
async def image(path: str) -> FileResponse:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = get_current_cwd() / candidate
    candidate = candidate.resolve()
    if candidate.suffix.lower() not in IMAGE_EXTS or not candidate.is_file():
        raise HTTPException(404, "Image not found.")
    return FileResponse(candidate)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__NAME__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Patrick+Hand&family=Gochi+Hand&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<style>
  :root {
    --bg:#1c1511; --panel:#241b15; --parch:#f1e6cc; --parch2:#e7d8b6; --ink:#26180d;
    --muted:#6b523b; --crimson:#9e2a2b; --gold:#c59b27; --teal:#235e63;
    --term:#1b1612; --termfg:#e6d7b9; --code:#211a14;
  }
  * { box-sizing:border-box; }
  html,body { height:100%; margin:0; }
  body { background:var(--bg); color:var(--ink); font:15px/1.55 Georgia,"Times New Roman",serif;
         display:flex; flex-direction:column; }
  header { background:var(--parch2); border-bottom:3px solid var(--gold); padding:10px 18px;
           display:flex; align-items:center; gap:14px; }
  header h1 { margin:0; font-size:19px; letter-spacing:.06em; color:var(--ink); }
  #status { font:12px "Courier New",monospace; color:var(--muted); flex:1; white-space:nowrap;
            overflow:hidden; text-overflow:ellipsis; }
  button { font:bold 13px Georgia,serif; border:1px solid var(--ink); background:var(--parch);
           color:var(--ink); padding:6px 12px; border-radius:6px; cursor:pointer; }
  button:hover { background:var(--gold); }
  button:disabled { opacity:.5; cursor:default; }
  button.primary { background:var(--crimson); color:#fff; border-color:#5f1a1b; }
  button.primary:hover { background:#7d1f20; }
  main { flex:1; display:flex; min-height:0; }
  #chatcol { flex:1; display:flex; flex-direction:column; min-width:0; }
  #log { flex:1; overflow-y:auto; background:var(--parch); padding:18px 22px; }
  .msg { max-width:860px; margin:0 auto 18px; }
  .who { font-weight:bold; font-size:13px; letter-spacing:.08em; margin-bottom:2px; }
  .who.you { color:var(--crimson); } .who.bot { color:var(--teal); } .who.err { color:var(--crimson); }
  .body p { margin:.35em 0; }
  .body h1,.body h2,.body h3,.body h4 { margin:.7em 0 .3em; color:var(--crimson); }
  .body h2 { color:var(--ink); } .body h3,.body h4 { color:var(--teal); }
  .body code { background:#e5d5b5; color:#7d1e1e; padding:1px 5px; border-radius:4px;
               font:13px "Courier New",monospace; font-weight:bold; }
  .codewrap { background:var(--code); border-radius:8px; margin:.6em 0; overflow:hidden; }
  .codehead { background:#31261d; color:var(--gold); font:bold 11px "Courier New",monospace;
              padding:4px 12px; display:flex; justify-content:space-between; align-items:center; }
  .codehead button { font-size:11px; padding:1px 8px; }
  .codewrap pre { margin:0; padding:10px 14px; overflow-x:auto; color:#f2e6ce;
                  font:13px/1.45 "Courier New",monospace; }
  .body pre code { background:none; color:inherit; padding:0; font-weight:normal; }
  blockquote { margin:.5em 0; padding:4px 14px; background:#efe3c8; color:var(--muted);
               border-left:4px solid var(--gold); font-style:italic; }
  table { border-collapse:collapse; margin:.6em 0; background:#efe3c8; }
  th,td { border:1px solid #c9b78f; padding:4px 10px; text-align:left; }
  th { background:var(--parch2); }
  hr { border:none; border-top:1px dashed var(--muted); margin:1em 0; }
  .body a { color:var(--teal); }
  .body img, .graph img { max-width:100%; border:1px solid #c9b78f; border-radius:8px;
                          background:#fff; margin:.5em 0; display:block; }
  #chatcol { position:relative; }
  #drop { display:none; position:absolute; inset:0; z-index:20; background:rgba(35,94,99,.82); color:#fff;
          align-items:center; justify-content:center; font:bold 22px Georgia,serif;
          border:4px dashed var(--gold); margin:8px; border-radius:14px; pointer-events:none; }
  #chatcol.dragging #drop { display:flex; }
  #attach { padding:0 12px; height:44px; font-size:18px; }
  #chips { display:none; flex-wrap:wrap; gap:8px; background:var(--parch2); padding:8px 22px 0; }
  #chips.has { display:flex; }
  .chip { display:flex; align-items:center; gap:6px; background:var(--parch); border:1px solid var(--muted);
          border-radius:8px; padding:3px 6px 3px 6px; font:12px "Courier New",monospace; max-width:260px; }
  .chip img { width:34px; height:34px; object-fit:cover; border-radius:4px; }
  .chip span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .chip.up { opacity:.6; }
  .chip button { padding:0 6px; font-size:13px; }
  .files { display:flex; flex-wrap:wrap; gap:8px; margin:4px 0; }
  .files .chip img { width:auto; height:auto; max-width:220px; max-height:160px; }
  .streaming [data-run] { display:none; }
  .runout { background:#17120e; border-top:1px solid #3a2f25; padding:8px 14px; color:#e6d7b9;
            font:12.5px/1.4 "Courier New",monospace; white-space:pre-wrap; word-break:break-word; }
  .runout.bad { color:#e06c65; }
  .runout img { background:#fff; max-width:100%; border-radius:6px; display:block; margin:6px 0; }
  .warn { color:var(--crimson); font:bold 12px "Courier New",monospace; margin:4px 0; }
  .tools { font:12px "Courier New",monospace; color:var(--muted); margin:2px 0; }
  .err .body { color:var(--crimson); white-space:pre-wrap; }
  .retrybar { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
  .retrybar button { font:bold 15px "Comic Sans MS","Chalkboard SE",cursive; padding:7px 12px; border:3px solid var(--ink);
                     border-radius:14px 6px 16px 8px / 8px 16px 6px 14px; background:#fff27a; color:var(--ink); cursor:pointer;
                     box-shadow:3px 3px 0 var(--ink); }
  .retrybar button:hover { transform:rotate(-2deg) scale(1.04); }
  .retrybar button.alt { background:#b9e8ff; }
  .retrybar button.long { background:#a8f0a8; }
  #composer { background:var(--parch2); border-top:2px solid var(--gold); padding:10px 22px;
              display:flex; gap:10px; align-items:flex-end; }
  #input { flex:1; resize:none; max-height:180px; min-height:44px; padding:9px 12px; font:15px Georgia,serif;
           border:1px solid var(--muted); border-radius:8px; background:var(--parch); color:var(--ink); }
  #term { width:420px; background:var(--term); display:flex; flex-direction:column;
          border-left:3px solid var(--gold); min-width:0; }
  #term.hidden { display:none; }
  #termbar { background:#282019; color:var(--gold); font:bold 12px "Courier New",monospace;
             padding:7px 12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  #termout { flex:1; overflow:auto; margin:0; padding:10px 12px; color:var(--termfg);
             font:12.5px/1.4 "Courier New",monospace; white-space:pre-wrap; word-break:break-word; }
  #termout .term_cmd { color:#e5b54f; } #termout .term_err { color:#e06c65; }
  #termout .term_muted { color:#8f7e68; }
  #termin { border:none; border-top:1px solid #3a2f25; background:#282019; color:var(--termfg);
            padding:9px 12px; font:13px "Courier New",monospace; outline:none; }
  @media (max-width:900px) { #term { position:fixed; inset:60px 0 0 30%; width:auto; z-index:5; } }

  /* ===== Crayon theme (drawn by a very small captain) ===== */
  :root { --ink:#2b2b2b; --paper:#fffdf2; --red:#ff4d4d; --orange:#ff9f1c; --yellow:#ffe14d;
          --green:#46c75a; --blue:#3aa0ff; --purple:#b583ff; --pink:#ff8ac8; }
  * { font-family:"Comic Sans MS","Chalkboard SE","Comic Neue",cursive,sans-serif; }
  body { background:var(--paper); color:var(--ink); font-size:17px; }
  header { background:var(--yellow); border-bottom:5px solid var(--ink); box-shadow:none; padding:10px 20px; position:relative; z-index:3; }
  header h1 { color:var(--ink); text-shadow:none; font-size:28px; letter-spacing:.03em; transform:rotate(-1.5deg); margin:0; }
  header h1 span:nth-child(5n+1) { color:var(--red); }    header h1 span:nth-child(5n+2) { color:var(--blue); }
  header h1 span:nth-child(5n+3) { color:var(--green); }  header h1 span:nth-child(5n+4) { color:var(--purple); }
  header h1 span:nth-child(5n+5) { color:var(--orange); }
  #status { color:#555; font-size:14px; }

  button { --bb:var(--green); font:bold 16px "Comic Sans MS","Chalkboard SE",cursive; color:var(--ink); background:var(--bb);
           border:4px solid var(--ink); border-radius:255px 18px 225px 18px / 18px 225px 18px 255px; padding:7px 16px;
           box-shadow:4px 4px 0 var(--ink); text-shadow:none; cursor:pointer; transition:transform .08s; }
  button:hover { background:var(--bb); transform:rotate(-2.5deg) scale(1.07); filter:none; }
  button:active { transform:translate(3px,3px); box-shadow:1px 1px 0 var(--ink); }
  button:disabled { opacity:.5; transform:none; }
  #termtoggle { --bb:var(--purple); } #clear { --bb:var(--pink); }
  #attach { --bb:var(--orange); padding:0 14px; height:50px; font-size:22px; }
  button.primary { --bb:var(--red); color:#fff; text-shadow:2px 2px 0 var(--ink); border:4px solid var(--ink); font-size:19px; }
  .codehead button { box-shadow:2px 2px 0 var(--ink); border-width:3px; padding:1px 9px; font-size:12px; --bb:var(--yellow); }

  #seawrap { height:clamp(190px,31vh,320px); border-bottom:5px solid var(--ink); box-shadow:none; background:#9fdcff; }

  #log { background:
           linear-gradient(90deg, transparent 54px, #ff8a8a 54px 57px, transparent 57px),
           repeating-linear-gradient(transparent 0 33px, #bfe3ff 33px 36px), #fffef6;
         box-shadow:none; padding:22px 22px 22px 70px; }
  .msg { font-size:18px; line-height:1.5; border:4px solid var(--ink); border-radius:26px 12px 28px 10px / 12px 26px 10px 24px;
         padding:10px 20px 14px; box-shadow:6px 6px 0 var(--ink); margin-bottom:26px; }
  .msg.bot { background:#d6f7c4; border-left:4px solid var(--ink); }
  .msg.you { background:#ffd3ea; border-left:4px solid var(--ink); margin-left:60px; }
  .msg.err { background:#ffb0b0; }
  .msg:nth-child(odd) { transform:rotate(-.35deg); } .msg:nth-child(even) { transform:rotate(.35deg); }
  .msg.flash { animation:flash 1.4s ease-out; }
  @keyframes flash { 0%,30% { background:#fff27a; transform:scale(1.03) rotate(-1deg); } 100% { } }
  .who { color:var(--ink); text-shadow:none; letter-spacing:.04em; font-size:15px; }
  .who.you { color:#d6247a; } .who.bot { color:#1f7fd6; } .who.err { color:var(--red); }
  .body h1,.body h2,.body h3,.body h4 { color:var(--red); }
  .body code { background:#fff2a8; color:#c0392b; border:2px solid var(--ink); border-radius:8px; font-family:"Courier New",monospace; }
  .codewrap { border:4px solid var(--ink); border-radius:16px; box-shadow:4px 4px 0 var(--ink); background:#2b2b2b; }
  .codehead { background:var(--yellow); color:var(--ink); font-family:"Comic Sans MS",cursive; border-bottom:3px solid var(--ink); }
  blockquote { background:#fff2a8; border-left:7px solid var(--orange); color:#555; border-radius:6px; }
  table { border:3px solid var(--ink); background:#fff; } th,td { border:2px solid var(--ink); } th { background:var(--yellow); }
  hr { border-top:4px dashed var(--ink); }
  .body img, .graph img, .runout img { border:4px solid var(--ink); border-radius:12px; box-shadow:4px 4px 0 var(--ink); }
  .runout { background:#2b2b2b; border-top:3px solid var(--ink); }
  .tools { color:#777; }
  .warn { color:var(--red); }

  #chips, #composer { background:var(--yellow); border-top:5px solid var(--ink); box-shadow:none; }
  #chips { border-top:none; padding-bottom:6px; }
  #input { background:#fff; border:4px solid var(--ink); border-radius:22px 8px 24px 8px / 8px 24px 8px 22px; font-size:18px;
           box-shadow:inset 3px 3px 0 #0001; color:var(--ink); }
  .chip { background:#fff; border:3px solid var(--ink); border-radius:14px; color:var(--ink); font-family:"Comic Sans MS",cursive; }
  .chip img { border-radius:8px; }
  #drop { background:rgba(70,199,90,.88); border:6px dashed var(--ink); color:var(--ink); font-size:30px; }

  #term { background:#27483a; border-left:6px solid #b5651d; }
  #termbar { background:#b5651d; color:#fff; border-bottom:4px solid var(--ink); font-family:"Comic Sans MS",cursive; font-size:14px; }
  #termout { color:#f6f6ee; } #termout .term_cmd { color:var(--yellow); } #termout .term_err { color:#ff9c9c; } #termout .term_muted { color:#a6c9b4; }
  #termin { background:#1e382c; color:#f6f6ee; border-top:3px solid #b5651d; }

  #changesub { --bb:var(--orange); } #effortbtn { --bb:var(--blue); }
  #subj, #effchip { display:none; background:#fff; border:3px solid var(--ink); border-radius:22px; padding:3px 14px; font-weight:bold;
          font-size:15px; max-width:300px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  #subj { transform:rotate(1.2deg); } #effchip { transform:rotate(-1deg); }
  #effort { position:fixed; inset:0; z-index:100; display:flex; flex-direction:column; align-items:center; justify-content:center;
            background:rgba(255,253,242,.94); gap:10px; padding:24px; }
  #effort.hidden { display:none; }
  #effort h2 { font-size:clamp(26px,4.5vw,44px); margin:0; text-align:center; transform:rotate(-1.2deg); color:var(--ink); }
  #effort .sub { font-size:clamp(15px,2vw,20px); margin:0 0 12px; text-align:center; }
  #efforttabs { display:flex; flex-wrap:wrap; gap:0; border:5px solid var(--ink); border-radius:22px; overflow:hidden;
                box-shadow:6px 6px 0 var(--ink); background:#fff; max-width:min(720px,96vw); }
  #efforttabs button { --bb:#fff; border:none; border-right:4px solid var(--ink); border-radius:0; box-shadow:none;
                       margin:0; padding:14px 18px; font-size:17px; min-width:88px; flex:1 1 auto; }
  #efforttabs button:last-child { border-right:none; }
  #efforttabs button:hover { transform:none; filter:brightness(.97); }
  #efforttabs button.on { --bb:var(--yellow); font-weight:bold; text-decoration:underline wavy #ff4d4d 2px; }
  #effortnote { min-height:28px; font-size:16px; text-align:center; font-weight:bold; color:#555; }
  #effortclose { --bb:#fff; margin-top:8px; font-size:15px; }
  .examples { display:flex; flex-wrap:wrap; gap:10px; margin-top:8px; }
  .examples button { --bb:#fff2a8; font-size:14px; padding:5px 13px; box-shadow:3px 3px 0 var(--ink); border-width:3px; text-align:left; }

  #start { position:fixed; inset:0; z-index:100; display:flex; flex-direction:column; align-items:center; justify-content:center;
           gap:6px; padding:20px 20px 64px; overflow:auto; background:#9fdcff;
           background-image:repeating-linear-gradient(135deg, rgba(255,255,255,.4) 0 14px, transparent 14px 36px); }
  #start.hidden { display:none; }
  #start > :not(.doodles) { position:relative; z-index:1; }
  .doodles { position:absolute; inset:0; pointer-events:none; overflow:hidden; z-index:0; }
  .doodles span { position:absolute; line-height:1; }
  .doodles .sun, .doodles .cloud, .doodles .anchor, .doodles .boat { filter:drop-shadow(3px 3px 0 #fff); }
  .doodles .sun { top:18px; left:28px; font-size:64px; animation:floaty 4.6s ease-in-out infinite; }
  .doodles .cloud { top:28px; right:42px; font-size:56px; animation:floaty 5.4s ease-in-out infinite reverse; }
  .doodles .star { color:#ffe14d; font-size:26px;
                   text-shadow:2px 0 0 var(--ink), -2px 0 0 var(--ink), 0 2px 0 var(--ink), 0 -2px 0 var(--ink), 3px 3px 0 #fff; }
  .doodles .star.a { top:19%; left:6%; animation:twinkle 2.8s ease-in-out infinite; }
  .doodles .star.b { top:15%; right:8%; font-size:20px; animation:twinkle 3.3s ease-in-out infinite .5s; }
  .doodles .anchor { bottom:52px; left:36px; font-size:44px; transform:rotate(-14deg); }
  .doodles .boat { bottom:46px; right:46px; font-size:50px; animation:floaty 3.8s ease-in-out infinite; }
  .doodles .waves { position:absolute; left:0; right:0; bottom:0; width:100%; height:52px; }
  @keyframes floaty { 0%,100% { transform:translateY(0) rotate(-6deg); } 50% { transform:translateY(-8px) rotate(5deg); } }
  @keyframes twinkle { 0%,100% { transform:scale(1) rotate(-10deg); } 50% { transform:scale(1.18) rotate(12deg); } }
  #start h2 { font-size:clamp(28px,5vw,50px); margin:0; text-align:center; transform:rotate(-1.5deg); color:var(--ink);
              text-shadow:3px 3px 0 #fff; }
  #start h2 span:nth-child(5n+1) { color:var(--red); }   #start h2 span:nth-child(5n+2) { color:var(--blue); }
  #start h2 span:nth-child(5n+3) { color:var(--green); } #start h2 span:nth-child(5n+4) { color:var(--purple); }
  #start h2 span:nth-child(5n+5) { color:var(--orange); }
  #start h2::before, #start h2::after { position:absolute; color:var(--orange); font-size:.42em; text-shadow:2px 2px 0 #fff; }
  #start h2::before { content:"✦"; left:-.85em; top:.15em; }
  #start h2::after { content:"✦"; right:-.85em; top:.45em; }
  #start .sub { font-size:clamp(16px,2.2vw,22px); margin:8px 0 18px; text-align:center; background:#fffef6;
                border:3px solid var(--ink); border-radius:18px 40px 14px 36px / 28px 14px 32px 18px;
                padding:4px 16px 6px; box-shadow:3px 3px 0 var(--ink); transform:rotate(.7deg); }
  #subjgrid { display:grid; grid-template-columns:repeat(3,minmax(140px,210px)); gap:18px; }
  .tile { position:relative; display:flex; flex-direction:column; align-items:center; gap:2px; padding:14px 8px 12px; font-size:20px; line-height:1.15; }
  .tile::before { content:""; position:absolute; top:-9px; left:50%; width:36px; height:12px; margin-left:-18px;
                  background:rgba(255,253,242,.88); border:2.5px solid var(--ink); border-radius:2px; transform:rotate(-8deg); }
  .tile:nth-child(3n)::before { transform:rotate(8deg); background:rgba(255,225,77,.9); }
  .tile:nth-child(3n+1)::before { background:rgba(255,138,200,.7); }
  .tile .ic { font-size:46px; line-height:1.1; }
  .tile:nth-child(odd) { transform:rotate(-1.2deg); } .tile:nth-child(even) { transform:rotate(1.2deg); }
  .tile:hover { transform:rotate(-3deg) scale(1.09); }
  #sform { display:none; flex-direction:column; align-items:stretch; gap:8px; background:var(--paper); border:5px solid var(--ink);
           border-radius:28px 12px 30px 12px / 12px 30px 12px 28px; padding:22px 28px; box-shadow:8px 8px 0 var(--ink); width:min(540px,92vw); }
  #sform.show { display:flex; }
  #shead { font-size:30px; font-weight:bold; text-align:center; margin-bottom:4px; }
  #sform label { font-size:18px; font-weight:bold; margin-top:6px; }
  #sform input { font-size:19px; padding:10px 14px; border:4px solid var(--ink); border-radius:18px 8px 20px 8px / 8px 20px 8px 18px; background:#fff; color:var(--ink); }
  #serr { color:var(--red); font-weight:bold; min-height:22px; }
  .srow { display:flex; gap:14px; justify-content:space-between; margin-top:6px; }
  #startclose { --bb:#fff; margin-top:22px; font-size:15px; display:none; }
  @media (max-width:640px) { #subjgrid { grid-template-columns:repeat(2,minmax(130px,1fr)); } }

  /* ===== Handwritten answers: crayon on the lined notebook paper ===== */
  :root { --ln:36px; --ml:57px; --hand:"Patrick Hand","Gochi Hand","Segoe Print","Bradley Hand","Chalkboard SE","Comic Sans MS",cursive; }
  #log { --ink-bot:#1c4fb5; --ink-you:#c2185b;
         background:
           linear-gradient(90deg, transparent calc(var(--ml) - 3px), #ff8a8a calc(var(--ml) - 3px) var(--ml), transparent var(--ml)),
           repeating-linear-gradient(transparent 0 calc(var(--ln) - 3px), #9fd2ff calc(var(--ln) - 3px) var(--ln)),
           #fffef6;
         background-attachment:local; background-position:0 0, 0 0, 0 0;          /* paper scrolls with the writing; each rule sits under a row of text */
         padding:var(--ln) 26px var(--ln) calc(var(--ml) + 20px); }
  .msg, .msg.bot, .msg.you, .msg.err { background:none; border:none; box-shadow:none; border-radius:0; padding:0;
         margin:0 auto var(--ln); transform:none; }
  .msg:nth-child(odd), .msg:nth-child(even) { transform:none; }
  .msg.you { margin-left:auto; margin-right:auto; padding-left:28px; }
  .msg .who { font:21px/var(--ln) var(--hand); letter-spacing:.05em; text-shadow:none; margin:0; position:relative; top:-3px; }
  .msg .body { font-size:24px; line-height:var(--ln); }
  .msg .body :is(p,li,h1,h2,h3,h4,blockquote) { position:relative; top:-3px; }          /* lift the writing off the rule */
  .msg .body :is(p,li,h1,h2,h3,h4,blockquote,strong,em,b,i,a,del,td,th,summary) { font-family:var(--hand); }
  .msg.bot .body { color:var(--ink-bot); } .msg.you .body { color:var(--ink-you); } .msg.err .body { color:#d32f2f; }
  .msg .body :is(p,li,h1,h2,h3,h4,blockquote) { filter:url(#crayon); color:inherit; line-height:var(--ln); }
  .msg .body p { margin:0 0 var(--ln); } .msg .body p:last-child { margin-bottom:0; }
  .msg .body :is(ul,ol) { margin:0 0 var(--ln); padding-left:34px; } .msg .body li { margin:0; }
  .msg .body :is(h1,h2,h3,h4) { margin:0; font-size:27px; line-height:var(--ln); color:#d62828; text-decoration:underline wavy #ffb703 2px; text-underline-offset:5px; }
  .msg .body strong, .msg .body b { color:#d9480f; } .msg .body em, .msg .body i { color:#2b8a3e; }
  .msg .body a { color:#7b2cbf; }
  .msg .body blockquote { background:none; border-left:6px solid #ffb703; margin:0 0 var(--ln); padding:0 0 0 16px; color:#555; }
  .msg .body :is(.codewrap, pre, table, .graph, img, .runout, .examples) { margin-top:var(--ln); margin-bottom:var(--ln); }
  .msg .body .katex { font-size:1.05em; line-height:1.1; }
  .msg .body .katex-display { margin:0; }
  /* grid snapping: JS pads every block so the next row always starts on a ruled line (no margin merging in flex) */
  .msg .body, .msg .graphs { display:flex; flex-direction:column; }
  .msg .body > *, .msg .graphs > * { flex:none; margin-top:0; }
  .msg .tools { margin:0; } .msg .tools:empty { display:none; }
  /* the doodly pencil that writes the answer */
  #send.stop { --bb:var(--orange); color:var(--ink); text-shadow:none; }
  #pencil { position:absolute; left:0; top:0; width:40px; height:90px; pointer-events:none; z-index:6; opacity:0;
            transform-origin:20px 80px; transform:rotate(32deg); transition:opacity .25s; }   /* no left/top tween: that fought the rAF and made the tip jitter */
  #pencil svg { display:block; width:40px; height:90px; overflow:visible; transform-origin:20px 80px; }
  #pencil.writing svg { animation:scribble .32s steps(1,end) infinite; }
  @keyframes scribble { 0% { transform:rotate(-6deg) translate(0,0); } 50% { transform:rotate(5deg) translate(2px,-2px); } 100% { transform:rotate(-6deg) translate(0,0); } }
  .msg.flash { animation:highlight 1.4s ease-out; }
  @keyframes highlight { 0%,30% { background:rgba(255,242,90,.65); } 100% { background:none; } }
  .examples button { font-family:"Comic Sans MS","Chalkboard SE",cursive; }

  /* ===== Responsive: tablets and phones ===== */
  #seawrap { position:relative; overflow:hidden; flex:none; }
  #sea { display:block; width:100%; height:100%; }               /* CSS size must not follow the hi-dpi backing store */
  html, body { height:100vh; height:100dvh; overflow:hidden; overscroll-behavior:none; }
  body { -webkit-text-size-adjust:100%; }
  header, #composer, #start, #effort { padding-left:max(14px, env(safe-area-inset-left)); padding-right:max(14px, env(safe-area-inset-right)); }
  #composer { padding-bottom:max(10px, env(safe-area-inset-bottom)); }
  #log { -webkit-overflow-scrolling:touch; overscroll-behavior:contain; }
  button, .tile { touch-action:manipulation; -webkit-tap-highlight-color:transparent; }
  .msg img, .msg canvas, .msg video, .msg svg { max-width:100%; height:auto; }
  .msg pre, .msg table { max-width:100%; overflow-x:auto; display:block; }
  .msg .katex-display { overflow-x:auto; overflow-y:hidden; }
  #input, #termin, #sform input { font-size:16px; }               /* stops iOS from zooming into inputs */
  #start { padding-top:max(20px, env(safe-area-inset-top)); }

  @media (hover:none) { .tile:hover { transform:none; } button:hover { filter:none; } }

  @media (max-width:900px) {                                     /* tablets */
    header { flex-wrap:wrap; gap:8px 10px; padding-top:8px; padding-bottom:8px; }
    header h1 { font-size:24px; }
    #status { order:10; flex-basis:100%; font-size:11px; }
    header button { padding:4px 12px; font-size:14px; }
    :root { --ln:34px; --ml:50px; }
    #log { padding:var(--ln) 14px var(--ln) calc(var(--ml) + 14px); }
    #term { position:fixed; left:0; right:0; top:auto; bottom:0; width:auto; height:55dvh; z-index:20;
            border-left:none; border-top:6px solid #b5651d; }
    #seawrap { height:clamp(170px,27dvh,300px); }
  }
  @media (max-width:640px) {                                     /* phones */
    body { font-size:16px; }
    header h1 { font-size:20px; flex:1 1 auto; }
    #subj, #effchip { max-width:46vw; font-size:13px; order:5; }
    #efforttabs button { padding:12px 10px; font-size:15px; min-width:64px; }
    header button { padding:3px 10px; font-size:13px; border-width:3px; box-shadow:2px 2px 0 var(--ink); }
    :root { --ln:30px; --ml:34px; }
    #log { padding:var(--ln) 10px var(--ln) calc(var(--ml) + 10px); }
    .msg .body { font-size:20px; } .msg .who { font-size:17px; }
    .msg .body :is(h1,h2,h3,h4) { font-size:23px; }
    .msg.you { padding-left:10px; }
    #composer { gap:8px; padding-top:8px; }
    #attach { height:46px; padding:0 10px; }
    button.primary { font-size:16px; padding:0 12px; min-height:46px; }
    #seawrap { height:clamp(190px,28dvh,250px); }
    #composer .primary { padding:0 10px; }
    #start h2 { font-size:26px; }
    #start h2::before, #start h2::after { display:none; }
    .doodles .anchor, .doodles .boat, .doodles .star { display:none; }
    .doodles .sun { font-size:36px; top:8px; left:8px; }
    .doodles .cloud { font-size:32px; top:10px; right:8px; }
    .doodles .waves { height:32px; }
    .tile::before { width:26px; height:9px; top:-6px; margin-left:-13px; }
    #sform { padding:16px 16px; }
    #shead { font-size:24px; }
    .tile { padding:10px 4px 8px; font-size:16px; } .tile .ic { font-size:36px; }
    #subjgrid { gap:12px; width:100%; max-width:420px; }
    .srow { flex-direction:column-reverse; } .srow button { width:100%; min-height:44px; }
  }
  @media (max-width:640px) and (max-height:860px) {              /* phone: corners are full of the title */
    .doodles .sun, .doodles .cloud { display:none; }
  }
  @media (max-height:480px) and (orientation:landscape) {        /* phones sideways */
    #seawrap { height:34dvh; }
    #start { justify-content:flex-start; }
    .doodles .sun, .doodles .cloud, .doodles .star, .doodles .anchor, .doodles .boat { display:none; }
    #term { height:70dvh; }
  }
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <filter id="crayon" x="-2%" y="-6%" width="104%" height="112%" color-interpolation-filters="sRGB">
    <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="2" seed="4" result="wob"/>
    <feDisplacementMap in="SourceGraphic" in2="wob" scale="2.4" xChannelSelector="R" yChannelSelector="G" result="bent"/>
    <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="2" seed="9" result="grain"/>
    <feColorMatrix in="grain" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 -3.2 2.55" result="waxy"/>
    <feComposite in="bent" in2="waxy" operator="in"/>
  </filter>
</svg>
<header>
  <h1 id="title">__NAME__'S BOAT!!</h1>
  <span id="subj"></span>
  <span id="effchip"></span>
  <div id="status">Connecting...</div>
  <button id="changesub">Change Subject</button>
  <button id="effortbtn" type="button">Effort</button>
  <button id="termtoggle">Hide Terminal</button>
  <button id="clear">New Trip</button>
</header>
<div id="seawrap"><canvas id="sea"></canvas></div>
<main>
  <div id="chatcol">
    <div id="log"></div>
    <div id="pencil" aria-hidden="true">
      <svg viewBox="-20 -80 40 90" xmlns="http://www.w3.org/2000/svg" stroke="#2b2b2b" stroke-width="3.4" stroke-linejoin="round" stroke-linecap="round">
        <path d="M0 0 L-8 -17 Q0 -20 8 -17 Z" fill="#f6d9a0"/>
        <path d="M0 0 L-2.8 -6.5 Q0 -7.5 2.9 -6.4 Z" fill="#555" stroke-width="2"/>
        <path d="M-8.5 -17 L-10 -62 Q0 -65 9.5 -61.5 L8.2 -17.5 Q0 -15.5 -8.5 -17 Z" fill="#ffd23f"/>
        <path d="M-4 -24 L-5 -57 M4 -23 L5 -56" stroke="#ff9f1c" stroke-width="2.4" fill="none"/>
        <circle cx="-3.4" cy="-45" r="1.7" fill="#2b2b2b" stroke="none"/><circle cx="3.8" cy="-45.5" r="1.7" fill="#2b2b2b" stroke="none"/>
        <path d="M-4 -38.5 Q0 -34 4.5 -39" fill="none" stroke-width="2"/>
        <path d="M-10 -62 L-9.5 -70 Q0 -72.5 10 -69.5 L9.5 -61.5" fill="#cfd3d8"/>
        <path d="M-9.5 -70 Q-11 -78 -3 -78.5 Q8 -80 9.5 -73 L10 -69.5" fill="#ff8ac8"/>
      </svg>
    </div>
    <div id="drop">Drop files to attach them</div>
    <div id="chips"></div>
    <form id="composer">
      <input type="file" id="filepick" multiple hidden>
      <button type="button" id="attach" title="Attach files (or drag and drop, or paste)">&#128206;</button>
      <textarea id="input" rows="1" placeholder="type a question here..."></textarea>
      <button class="primary" id="send" type="submit">SEND!!</button>
    </form>
  </div>
  <aside id="term">
    <div id="termbar">CHALKBOARD</div>
    <pre id="termout"></pre>
    <input id="termin" placeholder="$ run a command" autocomplete="off">
  </aside>
</main>

<div id="start">
  <div class="doodles" aria-hidden="true">
    <span class="sun">☀</span>
    <span class="cloud">☁</span>
    <span class="star a">★</span>
    <span class="star b">★</span>
    <span class="anchor">⚓</span>
    <span class="boat">⛵</span>
    <svg class="waves" viewBox="0 0 1200 70" preserveAspectRatio="none">
      <path vector-effect="non-scaling-stroke" d="M0 38 Q50 12 100 38 T200 38 T300 38 T400 38 T500 38 T600 38 T700 38 T800 38 T900 38 T1000 38 T1100 38 T1200 38 V70 H0 Z" fill="#4eb4ff" stroke="#2b2b2b" stroke-width="3"/>
      <path vector-effect="non-scaling-stroke" d="M0 46 Q40 30 80 46 T160 46 T240 46 T320 46 T400 46 T480 46 T560 46 T640 46 T720 46 T800 46 T880 46 T960 46 T1040 46 T1120 46 T1200 46" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
    </svg>
  </div>
  <h2>WHAT DO YOU NEED HELP WITH??</h2>
  <p class="sub">Pick one and Bobert will sail his boat to the answers!!</p>
  <div id="subjgrid"></div>
  <form id="sform" autocomplete="off">
    <div id="shead"></div>
    <label id="slab" for="sdetail"></label>
    <input id="sdetail" type="text" maxlength="200">
    <label for="slevel">Your grade or level (optional)</label>
    <input id="slevel" type="text" maxlength="80" placeholder="like 5th grade, beginner, college...">
    <div id="serr"></div>
    <div class="srow"><button type="button" id="sback">Back</button><button type="submit" class="primary" id="sgo">Let's sail!!</button></div>
  </form>
  <button id="startclose" type="button">Never mind, go back to my boat</button>
</div>

<div id="effort" class="hidden">
  <h2>EFFORT LEVEL!!</h2>
  <p class="sub">How hard should Bobert think before he answers?</p>
  <div id="efforttabs" role="tablist" aria-label="Effort level"></div>
  <div id="effortnote"></div>
  <button id="effortclose" type="button">Close</button>
</div>

<script>
const MODEL = "__MODEL__", NAME = "__NAME__";
const $ = id => document.getElementById(id);
const log = $("log"), input = $("input"), sendBtn = $("send");
let busy = false, cur = null, stickToBottom = true;
const writers = new Set();            // messages the pencil is still writing (declared early so snap can skip them)
let lastAsk = null;                   // { text, files } so an error can offer Retry / shorter / longer

log.addEventListener("scroll", () => {
  stickToBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
});
const scrollDown = () => { if (stickToBottom) log.scrollTop = log.scrollHeight; };

/* ---------- the sea: ship, islands, voyages ---------- */
const Sea = (() => {
  const wrap = $("seawrap"), cv = $("sea"), ctx = cv.getContext("2d");
  let W = 0, H = 0, dpr = 1, shown = true;
  const SPACING = 1700, DOCK = 300, INK = "#2b2b2b";
  const FONT = '"Comic Sans MS","Chalkboard SE","Comic Neue",cursive';
  const NAMES = ["Doggy Island","Banana Beach","Mr. Crab's Rock","Big Fish Bay","Cookie Island","Choo Choo Cove",
                 "Teddy Rock","Moo Moo Isle","Bubble Beach","Stinky Sand","Duck Pond Island","Spaghetti Land"];
  const PAL = [
    { top:[255,194,212], bot:[255,232,176], s1:[93,184,255], s2:[42,127,214] },    // dawn
    { top:[127,208,255], bot:[214,241,255], s1:[58,160,255], s2:[29,116,216] },    // day
    { top:[255,154,98],  bot:[255,211,110], s1:[122,107,214], s2:[59,58,168] },    // dusk
    { top:[27,31,107],   bot:[59,63,156],   s1:[42,58,160],  s2:[21,26,110] },     // night
  ];
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
  const rgb = c => `rgb(${c[0]},${c[1]},${c[2]})`;
  const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
  const rnd = seed => () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
                              t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const stars = Array.from({ length: 40 }, (_, i) => { const r = rnd(i + 7); return { x: r(), y: r() * 0.8, p: r() * 6 }; });

  let islands = [], shipX = 0, startX = 0, endX = 0, prog = 0, tgt = 0, mode = "docked";
  let t0 = 0, chars = 0, boost = 0, camX = 0, time = 0, last = 0, storm = 0, voyage = 0, speed = 0;
  let wake = [], coins = [], rain = [], hits = [], hover = null, dest = null, from = null, nameIx = 0;

  /* ----- crayon drawing kit: every line wobbles, and the wobble "boils" ~6 times a second ----- */
  let ji = 0, fseed = 0;
  const hash = n => { const x = Math.sin(n * 12.9898 + fseed * 78.233) * 43758.5453; return x - Math.floor(x); };
  const J = a => (hash(ji++) - 0.5) * 2 * a;
  function pth(pts, close, amt) {
    ctx.beginPath();
    for (let i = 0; i < pts.length; i++) { const x = pts[i][0] + J(amt), y = pts[i][1] + J(amt); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    if (close) ctx.closePath();
  }
  function poly(pts, fill, stroke, lw = 4, amt = 1.8, close = true) {      // fill is drawn "outside the lines" on purpose
    if (fill) { pth(pts, close, amt * 1.7); ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { pth(pts, close, amt); ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.lineJoin = "round"; ctx.lineCap = "round"; ctx.stroke(); }
  }
  function blob(cx, cy, rx, ry, fill, stroke, lw = 4, n = 14) {
    const pts = []; for (let i = 0; i < n; i++) pts.push([cx + Math.cos(i / n * 6.2832) * rx, cy + Math.sin(i / n * 6.2832) * ry]);
    poly(pts, fill, stroke, lw, 1.5);
  }
  function blobR(cx, cy, rx, ry, rot, fill, stroke, lw) { ctx.save(); ctx.translate(cx, cy); ctx.rotate(rot); blob(0, 0, rx, ry, fill, stroke, lw, 10); ctx.restore(); }
  function rect(x, y, w, h, fill, stroke, lw = 4) { poly([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], fill, stroke, lw, 1.6); }
  function ln(x1, y1, x2, y2, col, lw = 4) {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineCap = "round"; ctx.beginPath();
    ctx.moveTo(x1 + J(1), y1 + J(1)); ctx.quadraticCurveTo((x1 + x2) / 2 + J(2.4), (y1 + y2) / 2 + J(2.4), x2 + J(1), y2 + J(1)); ctx.stroke();
  }
  function scrib(x, y, w, h, col, gap = 15, lw = 3) {                       // diagonal crayon hatching
    ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip();
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineCap = "round"; ctx.beginPath();
    for (let xx = x - h; xx < x + w; xx += gap) { ctx.moveTo(xx + J(2), y + h + J(2)); ctx.lineTo(xx + h + J(2), y + J(2)); }
    ctx.stroke(); ctx.restore();
  }
  function smile(x, y, r, col = INK) {
    ctx.strokeStyle = col; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath();
    ctx.arc(x + J(1), y + J(1), r, 0.15 * Math.PI, 0.85 * Math.PI); ctx.stroke();
  }
  function star(x, y, r, col) { ln(x - r, y, x + r, y, col, 3); ln(x, y - r, x, y + r, col, 3); ln(x - r * .7, y - r * .7, x + r * .7, y + r * .7, col, 2); ln(x + r * .7, y - r * .7, x - r * .7, y + r * .7, col, 2); }

  function reset() {
    islands = [{ x: 0, name: "Home Island", label: "ask me stuff!!", seed: 3, kind: 0, arrived: true, at: -99, msgEl: null }];
    shipX = startX = endX = -DOCK; prog = tgt = 0; mode = "docked"; voyage = 0; nameIx = 0;
    wake = []; coins = []; dest = null; from = null; speed = 0; storm = 0;
    camX = shipX - W * 0.32;
  }
  function resize() {
    dpr = Math.min(2, window.devicePixelRatio || 1);
    W = wrap.clientWidth; H = wrap.clientHeight;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  }
  new ResizeObserver(resize).observe(wrap);

  /* ----- voyage control ----- */
  function active() { return mode === "sailing" || mode === "arriving"; }
  function depart(question, m) {
    if (mode === "returning") finishReturn();
    if (mode === "arriving") arrived();
    from = islands[islands.length - 1];
    voyage++;
    const name = NAMES[nameIx++ % NAMES.length] + (nameIx > NAMES.length ? " " + Math.ceil(nameIx / NAMES.length) : "");
    const snip = question.replace(/\s+/g, " ").trim();
    dest = { x: from.x + SPACING, name, label: snip.length > 28 ? snip.slice(0, 27) + "…" : snip,
             seed: 11 + voyage * 17, kind: voyage % 3, arrived: false, at: 0, msgEl: m ? m.el : null, who: m ? m.el.querySelector(".who") : null };
    islands.push(dest);
    if (dest.who) dest.who.textContent = "BOBERT  ·  sailing to " + name;
    startX = from.x - DOCK; endX = dest.x - DOCK; shipX = startX; prog = tgt = 0;
    t0 = time; chars = 0; boost = 0; mode = "sailing";
  }
  function chunk(n) { chars += n; }
  function bump() { boost = Math.min(0.22, boost + 0.05); }
  function arrive() { if (mode === "sailing") mode = "arriving"; }
  function cancel() { if (dest && !dest.arrived) { islands.pop(); } dest = null; mode = "docked"; shipX = startX; prog = 0; }
  function storming() { if (!active()) return; storm = time + 5; mode = "returning"; }
  function finishReturn() { if (dest && !dest.arrived) islands.pop(); dest = null; shipX = startX; prog = 0; mode = "docked"; }
  function arrived() {
    dest.arrived = true; dest.at = time; mode = "docked"; prog = 1; shipX = endX;
    if (dest.who) dest.who.textContent = "BOBERT  ·  ⚓ " + dest.name;
    for (let i = 0; i < 46; i++) coins.push({ x: dest.x + (Math.random() - .5) * 60, y: 0, vx: (Math.random() - .5) * 220,
                                               vy: -120 - Math.random() * 220, life: 1.6 + Math.random() });
  }

  /* ----- the things in the picture ----- */
  function drawShip(x, y, s, spd) {
    const bob = Math.sin(time * 1.7) * 3 * s, tilt = Math.sin(time * 1.15) * 0.04 - Math.min(spd, 160) / 160 * 0.03;
    const bil = Math.min(1, spd / 110), f = Math.sin(time * 5) * 4;
    ctx.save(); ctx.translate(x, y + bob); ctx.rotate(tilt); ctx.scale(s, s);
    rect(-5, -150, 11, 128, "#b5651d", INK, 4);                                        // mast
    rect(72, -112, 8, 90, "#b5651d", INK, 3);                                           // little mast
    poly([[-74, -142], [64, -142], [70 + bil * 8, -76], [-74, -64]], "#fffbe8", INK, 4);   // big sail
    ln(-34, -118, 24, -86, INK, 7); ln(24, -118, -34, -86, INK, 7);                         // crossbones
    blob(-5, -108, 20, 18, "#ffffff", INK, 4); blob(-12, -111, 4.5, 5, INK, null); blob(3, -111, 4.5, 5, INK, null);
    ln(-9, -98, 0, -98, INK, 3);
    poly([[82, -106], [124, -76], [82, -62]], "#ffe14d", INK, 4);                         // little yellow sail
    poly([[0, -150], [0, -184], [46, -172 + f], [0, -160]], "#ff4d4d", INK, 4);            // red flag
    poly([[-96, -34], [112, -44], [88, 14], [-66, 18]], "#d9822b", INK, 5);                // hull
    ln(-70, -14, 90, -22, "#8a4b12", 4);
    for (const px of [-48, -6, 36]) blob(px, -4, 8, 8, "#ffe14d", INK, 3);                  // portholes
    // the tiny pirate (a stick person)
    ln(30, -40, 28, -52, INK, 5); ln(40, -40, 42, -52, INK, 5);                            // legs
    ln(35, -54, 35, -76, "#ff4d4d", 10);                                                  // body
    ln(35, -72, 24, -60, INK, 4);                                                         // left arm
    const wv = Math.sin(time * (spd > 5 ? 6 : 2.5));
    ln(35, -72, 50 + wv * 4, -92 - wv * 6, INK, 4);                                       // waving arm
    blob(35, -88, 10, 10, "#ffcc99", INK, 3);                                              // head
    poly([[22, -92], [35, -112], [48, -92]], "#333", INK, 3);                              // hat
    blob(39, -89, 2.6, 2.6, INK, null); blob(31, -89, 2, 2, INK, null);
    ln(30, -83, 39, -83, INK, 2);
    ctx.restore();
  }
  function palm(x, y, h, lean) {
    poly([[x - 6, y], [x + 6, y], [x + lean + 4, y - h], [x + lean - 4, y - h]], "#b5651d", INK, 3);
    const tx = x + lean, ty = y - h;
    for (let k = 0; k < 5; k++) {
      const a = -Math.PI * (0.08 + k * 0.21) + Math.sin(time * 1.6 + k) * 0.08;
      blobR(tx + Math.cos(a) * 22, ty + Math.sin(a) * 15 + 5, 27, 8, a, "#3ccf4e", "#1a7a2a", 3);
    }
    blob(tx - 4, ty + 7, 4.5, 4.5, "#8b4513", INK, 2, 8); blob(tx + 5, ty + 8, 4.5, 4.5, "#8b4513", INK, 2, 8);
  }
  function island(isl, sx, by, s, small) {
    ctx.save(); ctx.translate(sx, by); ctx.scale(s, s);
    for (let k = 0; k < 2; k++) {
      const ph = (time * 0.35 + k / 2) % 1;
      ctx.strokeStyle = `rgba(255,255,255,${(1 - ph) * 0.9})`; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.ellipse(0, 6, 132 + ph * 28, 26 + ph * 6, 0, 0, 7); ctx.stroke();
    }
    blob(0, 4, 132, 26, "#ffe14d", "#b8860b", 4, 18);
    if (isl.kind === 1) {                                                         // volcano
      poly([[-90, -2], [-24, -114], [24, -114], [90, -2]], "#a0522d", INK, 5);
      blob(0, -114, 27, 9, "#ff5a1f", INK, 4);
      ln(-10, -108, -16, -80, "#ff5a1f", 6); ln(12, -108, 16, -70, "#ff5a1f", 6);
      for (let k = 0; k < 3; k++) { const ph = (time * 0.3 + k / 3) % 1;
        ctx.globalAlpha = 1 - ph; blob(Math.sin(ph * 5 + k) * 10 + ph * 26, -126 - ph * 64, 12 + ph * 12, 10 + ph * 10, "#e4e4ea", "#888", 3, 10); ctx.globalAlpha = 1; }
      palm(-86, -2, 46, -10);
    } else if (isl.kind === 2) {                                                  // happy rock
      blob(0, -58, 64, 56, "#c9c9d4", INK, 5, 16);
      blob(-22, -66, 8, 11, INK, null, 0, 8); blob(22, -66, 8, 11, INK, null, 0, 8);
      blob(-20, -69, 2.5, 3, "#fff", null, 0, 6); blob(24, -69, 2.5, 3, "#fff", null, 0, 6);
      blob(-38, -46, 9, 6, "#ffa8c0", null, 0, 8); blob(38, -46, 9, 6, "#ffa8c0", null, 0, 8);
      smile(0, -50, 20);
      palm(98, -2, 44, -8);
    } else {                                                                      // palm island
      blob(0, -26, 92, 44, "#4cc24c", "#1f7a1f", 5, 16);
      palm(-48, -34, 80, 16); palm(26, -40, 96, -18); palm(66, -22, 62, 12);
    }
    if (!small) {
      const open = isl.arrived ? Math.min(1, (time - isl.at) * 1.5) : 0;
      ln(-78, 4, -52, 22, "#e61e1e", 7); ln(-52, 4, -78, 22, "#e61e1e", 7);       // X marks the spot
      rect(-26, 2, 32, 18, "#b5651d", INK, 4); rect(-26, 8, 32, 4, "#ffe14d", null, 0);
      ctx.save(); ctx.translate(-26, 2); ctx.rotate(-open * 1.0); rect(0, -10, 32, 10, "#cc7a2e", INK, 3); ctx.restore();
      if (open > .5) star(-10, -14, 8 + Math.sin(time * 8) * 2, "#ffb400");
      if (isl.arrived) {
        const up = Math.min(1, (time - isl.at) * 0.8), fy = -150 + (1 - up) * 90, w = Math.sin(time * 4) * 3;
        ln(108, 8, 108, -150, "#b5651d", 6);
        poly([[110, fy], [148, fy + w], [148, fy + 28 + w], [110, fy + 28]], "#222", INK, 3);
        blob(129, fy + 12, 6, 6, "#fff", null, 0, 8);
      }
    }
    ctx.restore();
  }
  function card(x, y, w, h, fill) { poly([[x, y], [x + w, y + 1], [x + w - 1, y + h], [x + 1, y + h - 1]], fill, INK, 4, 1.4); }
  function label(isl, sx, topY, ghost) {
    const nameF = "bold 15px " + FONT, subF = "12px " + FONT;
    ctx.font = nameF; const w1 = ctx.measureText(isl.name).width;
    ctx.font = subF; const w2 = isl.label ? ctx.measureText(isl.label).width : 0;
    const w = Math.max(w1, w2) + 28, h = isl.label ? 46 : 28, y = Math.max(8, topY - h - 10), x = sx - w / 2;
    ctx.globalAlpha = ghost ? 0.4 : 1;
    ln(sx - 8, y + h, sx - 6, topY - 2, INK, 3); ln(sx + 8, y + h, sx + 6, topY - 2, INK, 3);
    card(x, y, w, h, "#fffbe0");
    ctx.fillStyle = INK; ctx.textAlign = "center"; ctx.font = nameF; ctx.fillText(isl.name, sx, y + 19);
    if (isl.label) { ctx.fillStyle = "#666"; ctx.font = subF; ctx.fillText(isl.label, sx, y + 37); }
    ctx.globalAlpha = 1; ctx.textAlign = "left";
    if (isl.msgEl) hits.push({ x, y, w, h: h + 80, isl });
  }
  function squig(y, amp, wl, ph, col, lw) {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.lineCap = "round"; ctx.lineJoin = "round"; ctx.beginPath();
    for (let x = -10; x <= W + 10; x += 9) { const yy = y + Math.sin((x + ph) / wl * 6.2832) * amp + J(1.1); x === -10 ? ctx.moveTo(x, yy) : ctx.lineTo(x, yy); }
    ctx.stroke();
  }

  let palette = PAL[1], night = 0, phase = 0.2, dayT = 0.2;      // dayT: 0=sunrise .25=noon .5=sunset .75=midnight
  const DAY_SECONDS = 150;
  function draw() {
    hits = []; ji = 0; fseed = Math.floor(time * 6);
    const hz = H * 0.44, s = Math.max(0.45, H / 320);
    phase = ((dayT % 1) + 1) % 1;
    const f = phase * 4, i0 = Math.floor(f) % 4, u = f - Math.floor(f), A = PAL[i0], B = PAL[(i0 + 1) % 4];
    palette = { top: mix(A.top, B.top, u), bot: mix(A.bot, B.bot, u), s1: mix(A.s1, B.s1, u), s2: mix(A.s2, B.s2, u) };
    if (i0 === 3) night = 1 - u; else if (i0 === 2) night = u; else night = 0;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    // sky: flat crayon blocks + scribble
    ctx.fillStyle = rgb(palette.top); ctx.fillRect(0, 0, W, hz + 2);
    ctx.fillStyle = rgb(palette.bot); ctx.beginPath(); ctx.moveTo(0, hz * 0.58);
    for (let x = 0; x <= W; x += 60) ctx.lineTo(x, hz * 0.58 + Math.sin(x * 0.02 + time) * 5 + J(2)); ctx.lineTo(W, hz + 2); ctx.lineTo(0, hz + 2); ctx.fill();
    scrib(0, 0, W, hz, "rgba(255,255,255,.28)", 17, 4);
    for (const st of stars) { if (night < .05) break; ctx.globalAlpha = night * (0.6 + Math.sin(time * 3 + st.p) * 0.4); star(st.x * W, st.y * hz, 6, "#ffe14d"); }
    ctx.globalAlpha = 1;
    const sunS = phase / 0.5, moonS = (phase - 0.5) / 0.5;
    if (sunS >= 0 && sunS <= 1) {
      const sx = W * (0.1 + 0.8 * sunS), sy = hz - hz * 0.68 * Math.sin(Math.PI * sunS);
      for (let k = 0; k < 12; k++) { const a = k / 12 * 6.2832 + time * 0.2; ln(sx + Math.cos(a) * 34, sy + Math.sin(a) * 34, sx + Math.cos(a) * 52, sy + Math.sin(a) * 52, "#ff9f1c", 5); }
      blob(sx, sy, 28, 28, "#ffe14d", "#ff9f1c", 5, 14);
      blob(sx - 9, sy - 5, 3.5, 4, INK, null, 0, 8); blob(sx + 9, sy - 5, 3.5, 4, INK, null, 0, 8); smile(sx, sy + 2, 11);
    }
    if (moonS >= 0 && moonS <= 1) {
      const mx = W * (0.1 + 0.8 * moonS), my = hz - hz * 0.65 * Math.sin(Math.PI * moonS);
      blob(mx, my, 24, 24, "#fff7c2", "#d9c86a", 4, 14);
      blob(mx - 8, my - 4, 3, 3.5, INK, null, 0, 8); blob(mx + 8, my - 4, 3, 3.5, INK, null, 0, 8); smile(mx, my + 3, 9);
    }
    for (let i = 0; i < 6; i++) {                                                 // clouds
      const r = rnd(i * 31 + 5), span = W + 500;
      const cx = (((r() * 3000 - camX * 0.12 + time * (5 + i)) % span) + span) % span - 250, cy = 22 + r() * hz * 0.45, sc = 0.8 + r() * 0.8;
      const cc = night > 0.5 ? "#9aa3d6" : "#ffffff";
      blob(cx, cy, 36 * sc, 17 * sc, cc, "#8aa", 3, 10); blob(cx - 24 * sc, cy + 5 * sc, 24 * sc, 13 * sc, cc, "#8aa", 3, 10); blob(cx + 26 * sc, cy + 6 * sc, 26 * sc, 13 * sc, cc, "#8aa", 3, 10);
    }
    if (night < 0.6) for (let i = 0; i < 3; i++) {                                // birds
      const span = W + 300, bx = (((i * 520 + time * (26 + i * 9) - camX * 0.3) % span) + span) % span - 150, by = 40 + i * 24 + Math.sin(time * 1.3 + i) * 6, fl = Math.sin(time * 7 + i) * 6;
      ctx.strokeStyle = INK; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath();
      ctx.moveTo(bx - 12, by - fl); ctx.quadraticCurveTo(bx - 6, by - 7, bx, by); ctx.quadraticCurveTo(bx + 6, by - 7, bx + 12, by - fl); ctx.stroke();
    }
    // green hills far away
    const hillC = rgb(mix([110, 210, 120], palette.s2, night * 0.7)); ctx.fillStyle = hillC; ctx.strokeStyle = INK; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(-10, hz + 2);
    for (let x = -10; x <= W + 10; x += 24) { const wx = x + camX * 0.22; ctx.lineTo(x, hz - 8 - Math.max(0, 22 + Math.sin(wx * 0.007) * 16 + Math.sin(wx * 0.019 + 2) * 8) + J(1.5)); }
    ctx.lineTo(W + 10, hz + 2); ctx.closePath(); ctx.fill(); ctx.stroke();
    // sea
    ctx.fillStyle = rgb(palette.s1); ctx.fillRect(0, hz, W, H - hz);
    ctx.fillStyle = rgb(palette.s2); ctx.fillRect(0, hz + (H - hz) * 0.5, W, H);
    scrib(0, hz, W, H - hz, "rgba(255,255,255,.18)", 19, 4);
    ln(0, hz, W, hz, INK, 4);
    const rows = [0.1, 0.24, 0.38, 0.52];
    rows.forEach((fr, k) => squig(hz + (H - hz) * fr, 3 + fr * 6, 46 - fr * 10, time * (20 + k * 8) + camX * (0.5 + fr * 0.5), k % 2 ? "rgba(255,255,255,.85)" : rgba(palette.s2, 0.9), 4));
    // little islands far away
    for (let i = -2; i < 60; i++) { const wx = i * 540 + 300, sx = wx - camX * 0.55; if (sx < -160 || sx > W + 160) continue;
      if (Math.abs(wx) < 300 && i < 1) continue;
      island({ seed: i * 5 + 90, kind: Math.abs(i) % 2 ? 0 : 2, arrived: false, at: 0 }, sx, hz + 10, s * 0.34, true); }
    // the real islands
    for (const isl of islands) { const sx = isl.x - camX; if (sx < -260 || sx > W + 260) continue;
      const ghost = mode === "returning" && isl === dest;
      ctx.globalAlpha = ghost ? 0.5 : 1; island(isl, sx, H * 0.70, s * 1.15, false); ctx.globalAlpha = 1;
      const top = H * 0.70 - (isl.kind === 0 ? 118 : 128) * s * 1.15 - (isl.arrived ? 18 * s : 0);
      label(isl, sx, top, ghost); }
    // wake + ship
    const shipY = H * 0.80, sxp = shipX - camX;
    for (const p of wake) { ctx.strokeStyle = `rgba(255,255,255,${p.life})`; ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(p.x - camX, p.y, p.r * (1 + (1 - p.life) * 3), 0, 7); ctx.stroke(); }
    drawShip(sxp, shipY, s, speed);
    if (speed > 6) for (let k = 0; k < 3; k++) { ctx.strokeStyle = "#fff"; ctx.lineWidth = 3.5; ctx.beginPath();
      ctx.arc(sxp + 106 * s + k * 7, shipY + 10 * s, (10 + k * 6) * s, -0.4, 0.9); ctx.stroke(); }
    // front waves cover the bottom of the boat
    ctx.fillStyle = rgb(palette.s2); ctx.beginPath(); ctx.moveTo(0, H);
    for (let x = 0; x <= W; x += 14) ctx.lineTo(x, shipY + 14 * s + Math.sin((x + time * 40 + camX * 0.9) / 36 * 6.2832) * 5 + J(1.3));
    ctx.lineTo(W, H); ctx.closePath(); ctx.fill();
    squig(shipY + 14 * s, 5, 36, time * 40 + camX * 0.9, "rgba(255,255,255,.9)", 5);
    squig(H * 0.93, 5, 40, -time * 30 + camX, "rgba(255,255,255,.55)", 4);
    for (const c of coins) { ctx.globalAlpha = Math.min(1, c.life); blob(c.x - camX, H * 0.70 + c.y, 5, 5, "#ffe14d", "#b8860b", 2, 8); ctx.globalAlpha = 1; }
    if (night > 0.05) {                                                           // night: dark crayon wash + glowing lantern
      ctx.fillStyle = `rgba(8,10,55,${night * 0.3})`; ctx.fillRect(0, 0, W, H);
      const gx = sxp + 14 * s, gy = shipY - 46 * s, gr = (120 + Math.sin(time * 5) * 6) * s;
      const g = ctx.createRadialGradient(gx, gy, 2, gx, gy, gr);
      g.addColorStop(0, `rgba(255,214,90,${0.8 * night})`); g.addColorStop(1, "rgba(255,214,90,0)");
      ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.fillStyle = g; ctx.fillRect(gx - gr, gy - gr, gr * 2, gr * 2); ctx.restore();
      ctx.globalAlpha = night; blob(gx, gy, 6 * s, 6 * s, "#fff27a", INK, 3, 8); ctx.globalAlpha = 1;
    }
    if (storm > time) {
      ctx.fillStyle = `rgba(40,45,80,${Math.min(0.5, (storm - time) * 0.4)})`; ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "#bfe3ff"; ctx.lineWidth = 3; ctx.lineCap = "round";
      for (const d of rain) { ctx.beginPath(); ctx.moveTo(d.x, d.y); ctx.lineTo(d.x - 6, d.y + 14); ctx.stroke(); }
      if (Math.sin(time * 9) > 0.9) { const bx = W * 0.6;
        ctx.strokeStyle = "#ffe14d"; ctx.lineWidth = 7; ctx.beginPath(); ctx.moveTo(bx, 0); ctx.lineTo(bx - 26, H * .3); ctx.lineTo(bx + 6, H * .3); ctx.lineTo(bx - 30, H * .62); ctx.stroke(); }
    }
    hud();
  }
  function hud() {
    ctx.save(); const hk = Math.max(0.6, Math.min(1, (W - 16) / 390)); ctx.scale(hk, hk);      // shrink HUD on narrow screens
    const sailing = active(), name = (sailing && dest ? dest : islands[islands.length - 1]).name;
    const txt = mode === "returning" ? "STORM!! going back!!" : sailing ? "sailing to " + name + "!!" : "parked at " + islands[islands.length - 1].name;
    card(10, 10, 380, W < 500 ? 78 : 60, "#fff3b0");
    ctx.fillStyle = INK; ctx.font = "bold 15px " + FONT; ctx.textAlign = "left";
    ctx.fillText((voyage ? "Trip " + voyage + ": " : "") + txt, 22, 32);
    rect(22, 42, 300, 16, "#ffffff", INK, 3);
    const pc = sailing || mode === "returning" ? prog : (voyage ? 1 : 0);
    if (pc > 0.01) rect(22, 42, Math.max(8, 300 * pc), 16, "#ff9f1c", INK, 3);
    ctx.font = "bold 15px " + FONT; ctx.textAlign = "right"; ctx.fillText(Math.round(pc * 100) + "%", 378, 57); ctx.textAlign = "left";
    const p = phase, tod = p < 0.06 ? "sunrise" : p < 0.2 ? "morning" : p < 0.32 ? "noon" : p < 0.43 ? "afternoon" : p < 0.56 ? "sunset" : p < 0.9 ? "night" : "almost sunrise";
    const isNight = p >= 0.5;
    const dtxt = (isNight ? "🌙 " : "☀ ") + tod + " - Day " + (Math.floor(dayT) + 1);
    ctx.fillStyle = INK; ctx.font = "bold 14px " + FONT;
    if (W < 500) ctx.fillText(dtxt, 22, 80);                                      // narrow: fold into the main card
    else { card(10, 76, 190, 34, isNight ? "#c9cffb" : "#ffe9a8"); ctx.fillStyle = INK; ctx.fillText(dtxt, 22, 98); }
    ctx.restore();
  }

  function update(dt) {
    time += dt;
    const prevX = shipX;
    dayT += dt / DAY_SECONDS;
    if (mode === "sailing") {
      const el = time - t0, a = 0.93 * (1 - Math.exp(-el / 14)), b = 0.93 * (1 - Math.exp(-chars / 1800));
      tgt = Math.min(0.93, Math.max(a, b) + boost);
    } else if (mode === "arriving") tgt = 1;
    else if (mode === "returning") tgt = 0;
    if (mode === "sailing" || mode === "arriving" || mode === "returning") {
      const k = mode === "arriving" ? 1.8 : mode === "returning" ? 1.1 : 0.8;
      const np = prog + (tgt - prog) * (1 - Math.exp(-dt * k));
      speed = Math.abs(np - prog) * Math.abs(endX - startX) / Math.max(dt, 1e-3);
      prog = np; shipX = startX + (endX - startX) * prog;
      if (mode === "arriving" && prog > 0.996) arrived();
      if (mode === "returning" && prog < 0.01) finishReturn();
    } else speed *= 0.9;
    dayT += Math.max(0, shipX - prevX) / (SPACING * 8);                           // sailing makes time fly
    if (speed > 6 && Math.random() < 0.5) wake.push({ x: shipX - 92, y: H * 0.80 + 8 + Math.random() * 10, r: 3 + Math.random() * 4, life: 1 });
    for (const p of wake) p.life -= dt * 0.7; wake = wake.filter(p => p.life > 0);
    for (const c of coins) { c.x += c.vx * dt; c.vy += 520 * dt; c.y += c.vy * dt; c.life -= dt; } coins = coins.filter(c => c.life > 0);
    if (storm > time) { while (rain.length < 70) rain.push({ x: Math.random() * W, y: Math.random() * H });
      for (const d of rain) { d.y += 520 * dt; d.x -= 80 * dt; if (d.y > H) { d.y = -10; d.x = Math.random() * W; } } }
    const want = shipX - W * 0.32; camX += (want - camX) * (1 - Math.exp(-dt * 3));
  }
  function frame(ts) {
    const dt = Math.min(0.1, last ? (ts - last) / 1000 : 0.016); last = ts;
    update(dt); if (shown && W > 0) draw();
    requestAnimationFrame(frame);
  }
  cv.addEventListener("mousemove", e => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    hover = hits.find(h => x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h) || null; cv.style.cursor = hover ? "pointer" : "default"; });
  cv.addEventListener("click", () => { if (!hover || !hover.isl.msgEl) return;
    const el = hover.isl.msgEl; el.scrollIntoView({ behavior: "smooth", block: "start" });
    el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash"); });
  resize(); reset(); requestAnimationFrame(frame);
  return { depart, chunk, bump, arrive, cancel, storm: storming, reset, active };
})();

/* ---------- tiny markdown renderer ---------- */
const esc = s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
function imgUrl(src) {
  if (/^(https?:|data:|\/api\/)/i.test(src)) return src;
  return "/api/image?path=" + encodeURIComponent(src);
}
const mathCache = new Map();
function math(expr, display) {
  const key = (display ? "D" : "I") + expr;
  if (mathCache.has(key)) return mathCache.get(key);                 // same formula every repaint: render once
  if (window.katex) {
    try { const h = katex.renderToString(expr, {displayMode: display, throwOnError: false}); mathCache.set(key, h); return h; } catch (e) {}
  }
  return "<code>" + esc(expr) + "</code>";                           // KaTeX not loaded yet: not cached
}
/* While the pencil writes, never show a half-typed formula: hold back text from an unclosed $ / $$ / \( / \[ */
function safeCut(text, rev) {
  const s = text.slice(0, rev);
  let i = 0;
  while (i < s.length) {
    if (s.startsWith("```", i)) { const e = s.indexOf("```", i + 3); if (e < 0) return s; i = e + 3; continue; }
    if (s.startsWith("$$", i)) { const e = s.indexOf("$$", i + 2); if (e < 0) return s.slice(0, i); i = e + 2; continue; }
    if (s.startsWith("\\[", i)) { const e = s.indexOf("\\]", i + 2); if (e < 0) return s.slice(0, i); i = e + 2; continue; }
    if (s.startsWith("\\(", i)) { const e = s.indexOf("\\)", i + 2); if (e < 0) return s.slice(0, i); i = e + 2; continue; }
    if (s[i] === "$") {
      const nl = s.indexOf("\n", i + 1), e = s.indexOf("$", i + 1);
      if (e >= 0 && (nl < 0 || e < nl)) { i = e + 1; continue; }     // closed on this line
      if (nl < 0) return s.slice(0, i);                               // line still being written: wait for the closing $
      i = nl; continue;                                               // line ended with a lone $ (like a price): plain text
    }
    i++;
  }
  return s;
}
function inline(raw) {
  const keep = [];
  const hold = html => "\u0000" + (keep.push(html) - 1) + "\u0000";
  let s = raw;
  s = s.replace(/`([^`\n]+)`/g, (_, c) => hold("<code>" + esc(c) + "</code>"));
  s = s.replace(/\$\$(.+?)\$\$/g, (_, m) => hold(math(m.trim(), true)));
  s = s.replace(/\\\((.+?)\\\)/g, (_, m) => hold(math(m.trim(), false)));
  s = s.replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, m) => hold(math(m.trim(), false)));
  s = s.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, a, u) =>
    hold(`<img alt="${esc(a)}" src="${esc(imgUrl(u.trim()))}">`));
  s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, t, u) =>
    hold(`<a href="${esc(u.trim())}" target="_blank" rel="noopener">${esc(t)}</a>`));
  s = esc(s);
  s = s.replace(/\*\*\*(.+?)\*\*\*/g, "<b><i>$1</i></b>")
       .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
       .replace(/(^|[^*])\*(?!\s)(.+?)(?<!\s)\*/g, "$1<i>$2</i>");
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}
function markdown(text) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0, para = [];
  const flush = () => { if (para.length) { out.push("<p>" + inline(para.join("\n")).replace(/\n/g, "<br>") + "</p>"); para = []; } };
  while (i < lines.length) {
    const line = lines[i], t = line.trim();
    let m;
    if (t.startsWith("```")) {
      flush();
      const lang = t.slice(3).trim() || "code", code = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) code.push(lines[i++]);
      i++;
      const isPy = /^(python|py|python3)$/i.test(lang);
      out.push(`<div class="codewrap" data-lang="${esc(lang.toLowerCase())}"><div class="codehead"><span>${esc(lang.toUpperCase())}</span>` +
               `<span>${isPy ? '<button type="button" data-run>Run</button> ' : ""}<button type="button" data-copy>Copy</button></span></div>` +
               `<pre><code>${esc(code.join("\n"))}</code></pre></div>`);
      continue;
    }
    if (t.startsWith("$$") || t.startsWith("\\[")) {
      flush();
      const close = t.startsWith("$$") ? "$$" : "\\]";
      let body = t.slice(2);
      if (body.endsWith(close)) { body = body.slice(0, -2); i++; }
      else { const parts = [body]; i++;
        while (i < lines.length) { const c = lines[i++]; if (c.trim().endsWith(close)) { parts.push(c.trim().slice(0, -2)); break; } parts.push(c); }
        body = parts.join("\n"); }
      out.push(`<div style="text-align:center">${math(body.trim(), true)}</div>`);
      continue;
    }
    if (t.startsWith("|") && t.endsWith("|") && t.length > 2) {
      flush();
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++].trim());
      const cells = r => r.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
      const body = rows.filter(r => !cells(r).every(c => /^:?-{2,}:?$/.test(c) || c === "")).map(cells);
      if (body.length) {
        out.push("<table><thead><tr>" + body[0].map(c => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>" +
          body.slice(1).map(r => "<tr>" + r.map(c => `<td>${inline(c)}</td>`).join("") + "</tr>").join("") + "</tbody></table>");
      }
      continue;
    }
    if (/^([-*_])\1{2,}$/.test(t)) { flush(); out.push("<hr>"); i++; continue; }
    if ((m = t.match(/^(#{1,4})\s+(.*)$/))) { flush(); out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`); i++; continue; }
    if (t.startsWith(">")) {
      flush(); const q = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) q.push(lines[i++].trim().replace(/^>\s?/, ""));
      out.push("<blockquote>" + inline(q.join("\n")).replace(/\n/g, "<br>") + "</blockquote>");
      continue;
    }
    if (/^\s*([-*+]|\d+[.)])\s+/.test(line)) {
      flush();
      const ordered = /^\s*\d/.test(line), items = [];
      while (i < lines.length && /^\s*([-*+]|\d+[.)])\s+/.test(lines[i]))
        items.push(inline(lines[i++].replace(/^\s*([-*+]|\d+[.)])\s+/, "")));
      const tag = ordered ? "ol" : "ul";
      out.push(`<${tag}>` + items.map(x => `<li>${x}</li>`).join("") + `</${tag}>`);
      continue;
    }
    if (t === "") flush(); else para.push(line);
    i++;
  }
  flush();
  return out.join("\n");
}

/* ---------- keep the writing between the ruled lines ---------- */
function lineH() { return parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--ln")) || 36; }
function snapGroup(parent, ln, gap, extraAfter) {
  if (!parent) return;
  const kids = [...parent.children].filter(c => getComputedStyle(c).display !== "none" && c.getBoundingClientRect().height > 0);
  kids.forEach((c, i) => {
    c.style.marginTop = "0"; c.style.marginBottom = "0";
    const h = c.getBoundingClientRect().height;
    let mb = Math.ceil(h / ln - 0.02) * ln - h;           // pad up to the next ruled line
    if (i < kids.length - 1) mb += gap;                   // one blank row between blocks
    if (extraAfter && extraAfter(c)) mb += ln;
    c.style.marginBottom = mb.toFixed(2) + "px";
  });
}
function snapMsg(msg, ln) {
  ln = ln || lineH();
  snapGroup(msg.querySelector(".body"), ln, ln);
  snapGroup(msg.querySelector(".graphs"), ln, ln);
  const g = msg.querySelector(".graphs");
  snapGroup(msg, ln, 0, c => c.classList.contains("body") && g && g.children.length > 0);
}
function snapGrid() {
  const ln = lineH();
  for (const msg of log.querySelectorAll(".msg")) snapMsg(msg, ln);
}
let snapQueued = false;
function snapSoon() {
  if (snapQueued || writers.size) return;                   // pencil is mid-stroke: don't reflow the whole page
  snapQueued = true; requestAnimationFrame(() => { snapQueued = false; if (!writers.size) snapGrid(); });
}
new MutationObserver(snapSoon).observe(log, { childList: true, subtree: true, characterData: true });
new ResizeObserver(snapSoon).observe(log);
log.addEventListener("load", snapSoon, true);
window.addEventListener("resize", snapSoon);
if (document.fonts && document.fonts.ready) document.fonts.ready.then(snapSoon);

/* ---------- chat rendering ---------- */
function addMsg(kind, label) {
  const el = document.createElement("div");
  el.className = "msg " + kind + (kind === "bot" ? " streaming" : "");
  el.innerHTML = `<div class="who ${kind}">${esc(label)}</div><div class="tools"></div><div class="body"></div><div class="graphs"></div>`;
  log.appendChild(el); stickToBottom = true; scrollDown();
  return { el, body: el.querySelector(".body"), tools: el.querySelector(".tools"),
           graphs: el.querySelector(".graphs"), text: "", shown: new Set(), pending: [] };
}
/* ---------- the pencil writes the answer out, a little at a time ---------- */
const pencil = $("pencil");
let writeFrame = 0, writeLast = 0;
function startWriting(m) {
  if (m.writing) return;
  m.writing = true; m.rev = 0; m.carry = 0; m.complete = false; m.shownCut = null; m.snapKids = -1;
  writers.add(m); refreshSendBtn();
  if (!writeFrame) { writeLast = performance.now(); writeFrame = requestAnimationFrame(writeTick); }
}
function caretRect(body) {                                 // where the last written letter ends
  const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  let last = null, n; while ((n = walker.nextNode())) if (n.nodeValue.trim()) last = n;
  if (!last) { const b = body.getBoundingClientRect(); return { right: b.left + 2, bottom: b.top + lineH() }; }
  const rg = document.createRange(); const len = last.nodeValue.length;
  rg.setStart(last, Math.max(0, len - 1)); rg.setEnd(last, len);
  const rs = rg.getClientRects();
  if (!rs.length) { const b = last.parentElement.getBoundingClientRect(); return { right: b.right, bottom: b.bottom }; }
  const r = rs[rs.length - 1]; return { right: r.right, bottom: r.bottom };
}
function placePencil(m) {
  const r = caretRect(m.body), lr = log.getBoundingClientRect(), cr = $("chatcol").getBoundingClientRect();
  const tipX = r.right - cr.left + 1, tipY = r.bottom - cr.top - 9;
  pencil.style.left = (tipX - 20) + "px"; pencil.style.top = (tipY - 80) + "px";
  pencil.style.opacity = (r.bottom > lr.top + 6 && r.bottom < lr.bottom + 4) ? "1" : "0";
}
function finishWriting(m) {
  writers.delete(m); m.writing = false; m.shownCut = null;
  m.el.classList.remove("streaming"); paint(m);
  if (!m.stopped) autoRunPlots(m);
  refreshSendBtn();
  if (!writers.size) snapSoon();                               // one clean grid pass after the pencil lifts
}
function writeTick(ts) {
  writeFrame = 0;
  const dt = Math.min(0.05, (ts - writeLast) / 1000); writeLast = ts;  // clamp spikes so a hitch doesn't dump a huge step
  let tracked = null;
  for (const m of [...writers]) {
    if (!m.el.isConnected) { writers.delete(m); continue; }
    const backlog = m.text.length - m.rev;
    if (backlog > 0) {
      m.carry += Math.min(180, 28 + backlog * 0.28) * dt;           // steady handwriting; less bursty than before
      const step = Math.floor(m.carry);
      if (step > 0) { m.carry -= step; m.rev = Math.min(m.text.length, m.rev + step); paint(m); }
    } else if (m.complete) { finishWriting(m); continue; }
    tracked = m;
  }
  if (tracked) { pencil.classList.add("writing"); placePencil(tracked); }
  else { pencil.classList.remove("writing"); pencil.style.opacity = "0"; }
  if (writers.size) writeFrame = requestAnimationFrame(writeTick);
}

function paint(m) {
  const cut = m.writing ? safeCut(m.text, m.rev) : m.text;
  if (m.writing && cut === m.shownCut) { scrollDown(); return; }   // held for math/fence: don't thrash the DOM
  m.shownCut = cut;
  m.body.innerHTML = markdown(cut);
  m.graphs.innerHTML = "";
  for (const g of (m.writing ? [] : m.pending)) {
    if (m.text.includes(g.path)) continue;
    const d = document.createElement("div"); d.className = "graph";
    d.innerHTML = `<img src="${esc(g.url)}" alt="graph">`;
    m.graphs.appendChild(d);
  }
  if (!m.writing) snapMsg(m.el);
  else {
    const n = m.body.children.length;
    if (n !== m.snapKids) { m.snapKids = n; snapMsg(m.el); }       // snap only when a new block appears, not every letter
  }
  scrollDown();
}
let paintQueued = false;
function schedulePaint() {
  if (paintQueued || !cur) return;
  paintQueued = true;
  setTimeout(() => { paintQueued = false; if (cur) paint(cur); }, 60);
}
async function runBlock(wrap, btn) {
  const code = wrap.querySelector("code").textContent;
  let out = wrap.nextElementSibling;
  if (!out || !out.classList.contains("runout")) {
    out = document.createElement("div"); out.className = "runout"; wrap.after(out);
  }
  if (btn) { btn.disabled = true; btn.textContent = "Running..."; }
  out.className = "runout"; out.textContent = "Running...";
  try {
    const r = await fetch("/api/run_python", { method: "POST", headers: {"Content-Type":"application/json"},
                                               body: JSON.stringify({ code }) });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    const text = d.result.split("\nCharts:")[0].replace(/^Working Dir:.*\n/, "");
    out.textContent = text.replace(/--- STDOUT ---\n?/, "").replace(/\n?--- STDERR ---\n?/, "\n").replace(/\(empty\)\n?/g, "").trim() || "(ran with no output)";
    if (/Traceback|Error/.test(d.result.split("--- STDERR ---")[1] || "")) out.classList.add("bad");
    for (const g of d.graphs) {
      const img = document.createElement("img"); img.src = g.url; img.alt = "graph"; out.appendChild(img);
    }
    scrollDown();
    return d.graphs.length;
  } catch (e) {
    out.classList.add("bad"); out.textContent = "Run failed: " + e.message; return 0;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Run"; }
  }
}
log.addEventListener("click", e => {
  const run = e.target.closest("[data-run]");
  if (run) { runBlock(run.closest(".codewrap"), run); return; }
  const b = e.target.closest("[data-copy]");
  if (!b) return;
  navigator.clipboard.writeText(b.closest(".codewrap").querySelector("code").textContent);
  b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1200);
});
/* If Bobert wrote plotting code but never produced a chart, run it for him. */
async function autoRunPlots(m) {
  if (m.pending.length) return;
  for (const wrap of m.body.querySelectorAll(".codewrap")) {
    if (!/^(python|py|python3)$/.test(wrap.dataset.lang)) continue;
    if (!/matplotlib|pyplot|plt\./.test(wrap.querySelector("code").textContent)) continue;
    await runBlock(wrap, null);
    break;
  }
}

/* Warn when the model server goes quiet. */
let lastEvent = Date.now();
setInterval(() => {
  if (!busy || !cur) return;
  const idle = (Date.now() - lastEvent) / 1000;
  if (idle > 40 && !cur.warned) {
    cur.warned = true;
    const w = document.createElement("div"); w.className = "warn";
    w.textContent = `No response from the model for ${Math.round(idle)}s. The model server at its endpoint may be stuck or still loading. Restart it if this persists.`;
    cur.tools.after(w); cur.warnEl = w;
  }
}, 5000);

/* Send turns into STOP while Bobert is generating or the pencil is still writing (and nothing new is typed) */
function refreshSendBtn() {
  const stopping = busy || (writers.size > 0 && !input.value.trim() && !(typeof attachments !== "undefined" && attachments.length));
  sendBtn.textContent = stopping ? "STOP!!" : "SEND!!"; sendBtn.classList.toggle("stop", stopping);
  sendBtn.dataset.mode = stopping ? "stop" : "send";
}
function stopWriting() {                                   // the pencil stops where it is
  for (const m of writers) {
    if (m.stopped) continue;
    m.stopped = true;
    const kept = safeCut(m.text, m.rev).replace(/\s+$/, "");
    m.text = kept + (kept ? "\n\n" : "") + "(stopped!!)"; m.rev = Math.min(m.rev, kept.length); m.complete = true;
  }
}
async function stopAnswer() {
  stopWriting();
  if (cur) cur.stopped = true;                             // ignore any text still on its way
  if (busy) { try { await fetch("/api/cancel", { method: "POST" }); } catch (e) {} }
  refreshSendBtn();
}
input.addEventListener("input", refreshSendBtn);
function setBusy(v) {
  busy = v; $("clear").disabled = v; lastEvent = Date.now(); $("attach").disabled = v;
  $("changesub").disabled = v; $("effortbtn").disabled = v; refreshSendBtn();
  if (!v) { $("status").textContent = `Boat is ready!!  |  Brain: ${MODEL}  |  Effort: ${effortLabel(effort)}`; input.focus(); }
}

/* ---------- terminal ---------- */
const termout = $("termout");
function term(text, tag) {
  const s = document.createElement("span");
  s.className = tag || "term_out"; s.textContent = text;
  termout.appendChild(s); termout.scrollTop = termout.scrollHeight;
}
function setCwd(c) { if (c) $("termbar").textContent = "CHALKBOARD  |  " + c; }
$("termin").addEventListener("keydown", async e => {
  if (e.key !== "Enter") return;
  const cmd = e.target.value.trim(); if (!cmd) return;
  e.target.value = "";
  await fetch("/api/terminal", { method: "POST", headers: {"Content-Type":"application/json"},
                                 body: JSON.stringify({ cmd }) });
});
$("termtoggle").onclick = () => {
  const t = $("term"); t.classList.toggle("hidden");
  $("termtoggle").textContent = t.classList.contains("hidden") ? "Show Terminal" : "Hide Terminal";
};
if (window.innerWidth <= 900) $("termtoggle").onclick();      // terminal starts hidden on phones and tablets

/* ---------- events ---------- */
function connect() {
  const es = new EventSource("/api/events");
  es.onmessage = ev => {
    const d = JSON.parse(ev.data);
    if (d.type !== "terminal" && d.type !== "cwd") {
      lastEvent = Date.now();
      if (cur && cur.warnEl) { cur.warnEl.remove(); cur.warnEl = null; cur.warned = false; }
    }
    switch (d.type) {
      case "hello": setCwd(d.cwd); setBusy(d.busy);
                    if (d.effort) applyEffort(d.effort, false);
                    if (d.subject && d.subject.key) { if (!sameSubject(subject, d.subject)) applySubject(d.subject); }
                    else if (!subject) openStart();
                    break;
      case "subject": if (!sameSubject(subject, d)) applySubject(d); break;
      case "effort": applyEffort(d.effort, false); break;
      case "start": if (!cur) cur = addMsg("bot", NAME.toUpperCase());
                    if (!Sea.active()) Sea.depart("a question from another deck", cur);
                    setBusy(true);
                    $("status").textContent = `${NAME} is sailing the boat!!`; break;
      case "chunk": if (!cur) cur = addMsg("bot", NAME.toUpperCase());
                    if (cur.stopped) break;
                    cur.text += d.text; Sea.chunk(d.text.length); startWriting(cur); break;
      case "status": $("status").textContent = d.text; Sea.bump();
                     if (cur) cur.tools.textContent = d.text; break;
      case "graph": if (!cur) cur = addMsg("bot", NAME.toUpperCase());
                    Sea.bump(); cur.pending.push({ path: d.path, url: d.url }); schedulePaint(); break;
      case "terminal": term(d.text, d.tag); break;
      case "cwd": setCwd(d.cwd); break;
      case "cancelled":
        Sea.cancel();
        if (cur && !cur.text) cur.el.remove();
        cur = null; setBusy(false); $("status").textContent = "Stopped. Ask me something else!"; break;
      case "done":
        if (cur && cur.stopped) { cur = null; setBusy(false); setCwd(d.cwd); break; }      // finished after you pressed stop
        if (!cur) cur = addMsg("bot", NAME.toUpperCase());
        if (d.text && d.text.trim()) cur.text = d.text;
        Sea.arrive();
        cur.tools.textContent = "";
        if (cur.text.trim()) { startWriting(cur); cur.complete = true; }          // the pencil finishes writing first
        else { cur.el.classList.remove("streaming"); paint(cur); autoRunPlots(cur); }
        { cur = null; setBusy(false); setCwd(d.cwd); }
        break;
      case "error":
        Sea.storm();
        if (cur && !cur.text) cur.el.remove();
        else if (cur && cur.writing) cur.complete = true;                          // let the pencil finish what it has
        cur = null;
        showError(d.endpoint, d.text);
        setBusy(false); break;
    }
  };
  es.onerror = () => { $("status").textContent = "uh oh, trying again..."; };
}

/* ---------- file attachments ---------- */
const chips = $("chips"), chatcol = $("chatcol");
let attachments = [];   // {id, name, size, file, state: "up"|"ok"|"bad", info, local}
let attachSeq = 0;
const fmtSize = n => n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(1) + " KB" : (n / 1048576).toFixed(1) + " MB";

function renderChips() {
  chips.innerHTML = "";
  chips.classList.toggle("has", attachments.length > 0);
  for (const a of attachments) {
    const c = document.createElement("div");
    c.className = "chip" + (a.state === "up" ? " up" : "");
    const thumb = a.local ? `<img src="${a.local}" alt="">` : "&#128196;";
    const tag = a.state === "up" ? " (uploading...)" : a.state === "bad" ? " (failed)" : "";
    c.innerHTML = `${thumb}<span title="${esc(a.name)}">${esc(a.name)} &middot; ${fmtSize(a.size)}${tag}</span>` +
                  `<button type="button" data-rm="${a.id}" title="Remove">&times;</button>`;
    chips.appendChild(c);
  }
}
chips.addEventListener("click", e => {
  const b = e.target.closest("[data-rm]"); if (!b) return;
  attachments = attachments.filter(a => a.id !== +b.dataset.rm); renderChips();
});
async function addFiles(fileList) {
  for (const file of fileList) {
    const a = { id: ++attachSeq, name: file.name || "pasted-file", size: file.size, state: "up", info: null,
                local: file.type.startsWith("image/") ? URL.createObjectURL(file) : "" };
    attachments.push(a); renderChips();
    try {
      const r = await fetch("/api/upload?name=" + encodeURIComponent(a.name),
                            { method: "POST", body: file });
      if (!r.ok) throw new Error(await r.text());
      a.info = await r.json(); a.state = "ok";
    } catch (e) { a.state = "bad"; a.error = e.message; }
    renderChips();
  }
}
$("attach").onclick = () => $("filepick").click();
$("filepick").onchange = e => { addFiles([...e.target.files]); e.target.value = ""; };
let dragDepth = 0;
const hasFiles = e => e.dataTransfer && [...e.dataTransfer.types].includes("Files");
window.addEventListener("dragenter", e => { if (hasFiles(e)) { dragDepth++; chatcol.classList.add("dragging"); } });
window.addEventListener("dragleave", e => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; chatcol.classList.remove("dragging"); } });
window.addEventListener("dragover", e => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener("drop", e => {
  if (!hasFiles(e)) return;
  e.preventDefault(); dragDepth = 0; chatcol.classList.remove("dragging");
  addFiles([...e.dataTransfer.files]);
});
input.addEventListener("paste", e => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.length) { e.preventDefault(); addFiles(files); }
});

/* ---------- errors / retry ---------- */
function showError(endpoint, details) {
  const m = addMsg("err", "OH NO!! (Error)");
  const detail = `Endpoint: ${endpoint || "?"}\nDetails: ${details || "unknown"}`;
  const detailEl = document.createElement("div");
  detailEl.style.whiteSpace = "pre-wrap";
  detailEl.textContent = detail;
  m.body.appendChild(detailEl);
  if (lastAsk) {
    const bar = document.createElement("div");
    bar.className = "retrybar";
    bar.innerHTML =
      `<button type="button" data-retry="same">Retry</button>` +
      `<button type="button" class="alt" data-retry="shorter">Retry shorter</button>` +
      `<button type="button" class="long" data-retry="longer">Retry longer</button>`;
    m.body.appendChild(bar);
  }
  scrollDown();
}
async function retryAsk(mode, errEl) {
  if (busy || !lastAsk) return;
  if (errEl) errEl.remove();
  const hint = mode === "shorter"
    ? "\n\n[Please give a shorter, more concise answer this time.]"
    : mode === "longer"
      ? "\n\n[Please give a longer, more detailed answer this time.]"
      : "";
  await postAsk(lastAsk.text + hint, lastAsk.files, lastAsk.label || lastAsk.text);
}
log.addEventListener("click", e => {
  const b = e.target.closest("[data-retry]"); if (!b) return;
  retryAsk(b.dataset.retry, b.closest(".msg.err"));
});

/* ---------- send ---------- */
async function postAsk(text, files, sailLabel) {
  cur = addMsg("bot", NAME.toUpperCase());
  Sea.depart(sailLabel || text || (files && files.length ? "attachments" : "a question"), cur);
  setBusy(true);
  const r = await fetch("/api/chat", { method: "POST", headers: {"Content-Type":"application/json"},
                                       body: JSON.stringify({ message: text, files: files || [] }) });
  if (!r.ok) {
    Sea.cancel(); cur.el.remove(); cur = null; setBusy(false);
    showError("chat", await r.text());
  }
}
async function send() {
  const text = input.value.trim();
  if (busy) return;
  if (attachments.some(a => a.state === "up")) { $("status").textContent = "Waiting for uploads to finish..."; return; }
  const ready = attachments.filter(a => a.state === "ok");
  if (!text && !ready.length) return;
  input.value = ""; input.style.height = "auto";
  attachments = []; renderChips();
  const fileInfos = ready.map(a => a.info);
  lastAsk = { text, files: fileInfos, label: text || ready.map(a => a.name).join(", ") };
  const u = addMsg("you", "YOU");
  u.body.innerHTML = (text ? "<p>" + esc(text).replace(/\n/g, "<br>") + "</p>" : "") +
    (ready.length ? '<div class="files">' + ready.map(a =>
      `<div class="chip">${a.local ? `<img src="${a.local}" alt="">` : "&#128196;"}<span>${esc(a.name)} &middot; ${fmtSize(a.size)}</span></div>`
    ).join("") + "</div>" : "");
  await postAsk(text, fileInfos, lastAsk.label);
}
$("composer").addEventListener("submit", e => {
  e.preventDefault();
  if (sendBtn.dataset.mode === "stop") stopAnswer(); else send();
});
input.addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 180) + "px"; });
/* ---------- effort level tab ---------- */
const EFFORTS = [
  { key: "none",   label: "Quick",  note: "Answers fast. Light thinking." },
  { key: "low",    label: "Low",    note: "A little thinking. Good for easy questions." },
  { key: "medium", label: "Medium", note: "Solid thinking. The usual setting." },
  { key: "high",   label: "High",   note: "Thinks harder. Better for tough problems." },
  { key: "max",    label: "Max",    note: "Thinks as hard as it can. Slowest." },
];
let effort = "medium";
const effortEl = $("effort"), effortTabs = $("efforttabs");
const effortLabel = key => (EFFORTS.find(e => e.key === key) || EFFORTS[2]).label;
effortTabs.innerHTML = EFFORTS.map(e =>
  `<button type="button" role="tab" data-effort="${e.key}" style="--bb:${e.key === "medium" ? "var(--yellow)" : "#fff"}">${esc(e.label)}</button>`
).join("");
function paintEffortTabs() {
  for (const b of effortTabs.querySelectorAll("[data-effort]")) {
    const on = b.dataset.effort === effort;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  }
  const info = EFFORTS.find(e => e.key === effort) || EFFORTS[2];
  $("effortnote").textContent = info.note;
  const chip = $("effchip");
  chip.textContent = "Effort: " + info.label;
  chip.style.display = "inline-block";
}
function applyEffort(level, refreshStatus) {
  effort = EFFORTS.some(e => e.key === level) ? level : "medium";
  paintEffortTabs();
  if (refreshStatus !== false && !busy)
    $("status").textContent = `Boat is ready!!  |  Brain: ${MODEL}  |  Effort: ${effortLabel(effort)}`;
}
function openEffort() {
  if (busy) return;
  paintEffortTabs();
  effortEl.classList.remove("hidden");
}
$("effortbtn").onclick = openEffort;
$("effortclose").onclick = () => effortEl.classList.add("hidden");
effortTabs.addEventListener("click", async e => {
  const b = e.target.closest("[data-effort]"); if (!b || busy) return;
  const next = b.dataset.effort;
  if (next === effort) { effortEl.classList.add("hidden"); return; }
  for (const x of effortTabs.querySelectorAll("button")) x.disabled = true;
  try {
    const r = await fetch("/api/effort", { method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ effort: next }) });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    applyEffort(d.effort);
    effortEl.classList.add("hidden");
  } catch (err) {
    $("effortnote").textContent = "Oh no: " + err.message;
  } finally {
    for (const x of effortTabs.querySelectorAll("button")) x.disabled = false;
  }
});
paintEffortTabs();

/* ---------- subjects / start screen ---------- */
const SUBJECTS = [
  { key: "math", label: "Math", icon: "➕", color: "#ff8a8a", ask: "What kind of math? (optional)", ph: "fractions, algebra, geometry...", req: false,
    exY: ["How do I add 14 + 9?", "What is half of 20?", "Can you help me learn my times tables?"],
    ex: ["How do I add and subtract fractions?", "What is a prime number?", "Solve 3x + 4 = 19 step by step"],
    exH: ["Solve 2x^2 - 5x - 3 = 0 step by step", "Graph y = x^2 for x from -3 to 3", "What is the derivative of x^3?"] },
  { key: "language_arts", label: "Language Arts", icon: "📚", color: "#b9e8ff", ask: "What are you working on? (optional)", ph: "an essay, grammar, a book...", req: false,
    exY: ["What is a noun?", "How do I sound out a long word?", "Help me write a sentence about my pet"],
    ex: ["What is the difference between there, their and they're?", "How do I write a strong first sentence?", "What is a metaphor? Give examples"],
    exH: ["How do I write a strong thesis statement?", "What is an unreliable narrator?", "Help me analyze the tone of a poem"] },
  { key: "science", label: "Science", icon: "🔬", color: "#a8f0a8", ask: "Which science? (optional)", ph: "biology, chemistry, space...", req: false,
    exY: ["Why is the sky blue?", "What do plants need to grow?", "What are the planets in our solar system?"],
    ex: ["How does photosynthesis work?", "Why do we have seasons?", "Graph the planets by distance from the sun"],
    exH: ["How does natural selection work?", "Explain Newton's three laws with examples", "How do I balance a chemical equation?"] },
  { key: "history", label: "History", icon: "🏛️", color: "#ffd88a", ask: "Which time or place? (optional)", ph: "ancient Egypt, the Civil War...", req: false,
    exY: ["Who was George Washington?", "What did people in ancient Egypt do?", "Why do we celebrate Thanksgiving?"],
    ex: ["What caused World War 1?", "Who were the ancient Greeks?", "Give me a timeline of the American Revolution"],
    exH: ["What were the main causes of the French Revolution?", "How did the Cold War shape the modern world?", "Compare the causes of World War 1 and World War 2"] },
  { key: "foreign_language", label: "Foreign Language", icon: "🌎", color: "#d9c2ff", ask: "Which language?", ph: "Spanish, French, Japanese...", req: true,
    exY: ["How do I say hello in {d}?", "Teach me to count to 10 in {d}", "What are the colors in {d}?"],
    ex: ["How do I say \"good morning\" in {d}?", "Teach me 10 easy {d} words", "Quiz me on {d} greetings"],
    exH: ["How do I conjugate common verbs in {d}?", "Help me write a short paragraph in {d}", "What are common mistakes English speakers make in {d}?"] },
  { key: "coding", label: "Coding", icon: "💻", color: "#c4d3ff", ask: "Which language? (optional)", ph: "Python, JavaScript...", req: false,
    exY: ["What is a computer program?", "How do I make a character move in a game?", "What does a loop do? Show me a tiny one"],
    ex: ["What is a loop? Show me one", "Write a tiny game and run it", "Why do I get a NameError?"],
    exH: ["Explain recursion with an example", "What is the difference between a list and a dictionary?", "How do I read and process a CSV file?"] },
  { key: "geography", label: "Geography", icon: "🗺️", color: "#a8f0e0", ask: "Which place? (optional)", ph: "Africa, rivers, capitals...", req: false,
    exY: ["What are the 7 continents?", "Where do penguins live?", "What is the biggest ocean?"],
    ex: ["What are the 7 continents?", "Graph the 5 biggest countries by population", "Why is the Sahara a desert?"],
    exH: ["How does climate differ across the major biomes?", "Why are some countries richer than others?", "How do plate tectonics shape continents?"] },
  { key: "art_music", label: "Art & Music", icon: "🎨", color: "#ffb5e0", ask: "Art or music? (optional)", ph: "drawing, guitar, colors...", req: false,
    exY: ["What colors make green?", "How do I clap a steady beat?", "Teach me to draw a simple cat"],
    ex: ["How do primary and secondary colors work?", "What is a musical scale?", "Teach me to draw a simple face"],
    exH: ["What is the rule of thirds in composition?", "How do chords work in a major key?", "What defines Impressionism?"] },
  { key: "other", label: "Other", icon: "✏️", color: "#fff27a", ask: "What do you need help with?", ph: "cooking, space, chess, anything...", req: true,
    exY: ["Tell me something fun about {d}", "Explain {d} in a simple way", "Ask me an easy question about {d}"],
    ex: ["Teach me the basics of {d}", "Explain {d} like I'm new", "Give me a quick quiz on {d}"],
    exH: ["Give me a deeper explanation of {d}", "What are common misconceptions about {d}?", "Quiz me on {d} with harder questions"] },
];
let subject = null;
const startEl = $("start"), grid = $("subjgrid"), sform = $("sform");
let picking = null;
grid.innerHTML = SUBJECTS.map(s =>
  `<button type="button" class="tile" data-key="${s.key}" style="--bb:${s.color}"><span class="ic">${s.icon}</span>${esc(s.label)}</button>`).join("");
const sameSubject = (a, b) => a && b && a.key === b.key && (a.detail || "") === (b.detail || "") && (a.level || "") === (b.level || "");
function openStart() {
  picking = null; sform.classList.remove("show"); grid.style.display = "";
  $("startclose").style.display = subject ? "inline-block" : "none";
  startEl.classList.remove("hidden");
}
grid.addEventListener("click", e => {
  const t = e.target.closest(".tile"); if (!t) return;
  picking = SUBJECTS.find(s => s.key === t.dataset.key);
  $("shead").textContent = picking.icon + " " + picking.label;
  $("slab").textContent = picking.ask; $("sdetail").placeholder = picking.ph; $("sdetail").value = "";
  $("slevel").value = ""; $("serr").textContent = "";
  grid.style.display = "none"; $("startclose").style.display = "none"; sform.classList.add("show"); $("sdetail").focus();
});
$("sback").onclick = openStart;
$("startclose").onclick = () => startEl.classList.add("hidden");
$("changesub").onclick = () => { if (!busy) openStart(); };
sform.addEventListener("submit", async e => {
  e.preventDefault(); if (!picking) return;
  const detail = $("sdetail").value.trim();
  if (picking.req && !detail) { $("serr").textContent = "Please tell me! " + picking.ask; return; }
  $("sgo").disabled = true;
  try {
    const r = await fetch("/api/subject", { method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ key: picking.key, detail, level: $("slevel").value.trim() }) });
    if (!r.ok) throw new Error(await r.text());
    const s = await r.json(); if (!sameSubject(subject, s)) applySubject(s);
  } catch (err) { $("serr").textContent = "Oh no: " + err.message; }
  finally { $("sgo").disabled = false; }
});
/* Turns "2nd grade", "grade 7", "high school", "college", "beginner"... into a band: young / mid / high / "" (unknown) */
function levelBand(level) {
  const t = (level || "").toLowerCase().trim(); if (!t) return "";
  if (/pre-?k|kinder|elementary|primary|beginner|\bkids?\b/.test(t)) return "young";
  if (/middle|junior high|intermediate/.test(t)) return "mid";
  if (/high ?school|freshman|sophomore|junior\b|senior\b|college|universit|undergrad|\bgrad(uate)?\b|adult|advanced|\bap\b|honors/.test(t)) return "high";
  if (/\bk\b/.test(t)) return "young";
  const n = parseInt((t.match(/\d{1,2}/) || [])[0], 10);
  if (n >= 1 && n <= 5) return "young";
  if (n >= 6 && n <= 8) return "mid";
  if (n >= 9 && n <= 12) return "high";
  return "";
}
function welcome() {
  const info = SUBJECTS.find(x => x.key === (subject && subject.key)) || SUBJECTS[SUBJECTS.length - 1];
  const band = levelBand(subject && subject.level);
  const list = band === "young" ? info.exY : band === "high" ? info.exH : info.ex;
  const d = (subject && subject.detail) || (info.key === "foreign_language" ? "another language" : "a new topic");
  const m = addMsg("bot", NAME.toUpperCase());
  m.body.innerHTML = `<p>AHOY!! Today we sail the <b>${esc(info.label)}</b> seas!!</p>` +
    (subject && subject.detail ? `<p>Focus: <b>${esc(subject.detail)}</b></p>` : "") +
    (subject && subject.level ? `<p>Level: <b>${esc(subject.level)}</b></p>` : "") +
    `<p>Ask me anything about ${esc(info.label.toLowerCase())}. Try one:</p><div class="examples">` +
    list.map(t => { const x = t.replace(/\{d\}/g, d); return `<button type="button" data-ex="${esc(x)}">${esc(x)}</button>`; }).join("") + "</div>";
  m.el.classList.remove("streaming");
}
function applySubject(s) {
  subject = s;
  const info = SUBJECTS.find(x => x.key === s.key) || SUBJECTS[SUBJECTS.length - 1];
  startEl.classList.add("hidden");
  const chip = $("subj"); chip.textContent = info.icon + " " + info.label + (s.detail ? ": " + s.detail : ""); chip.style.display = "inline-block";
  input.placeholder = window.innerWidth < 640 ? "Ask a " + info.label + " question" : "type a " + info.label + " question here...";
  Sea.reset(); log.innerHTML = ""; cur = null; lastAsk = null; welcome(); input.focus();
}
log.addEventListener("click", e => { const b = e.target.closest("[data-ex]"); if (b) { input.value = b.dataset.ex; input.focus(); } });

$("clear").onclick = async () => {
  if (busy) return;
  await fetch("/api/clear", { method: "POST" });
  Sea.reset(); log.innerHTML = ""; cur = null; lastAsk = null;
  if (subject) welcome(); else { const m = addMsg("bot", NAME.toUpperCase()); m.body.innerHTML = "<p>New trip!! Ask me more stuff!!</p>"; }
};

{ const t = $("title"); t.innerHTML = [...t.textContent.toUpperCase()].map(c => `<span>${esc(c)}</span>`).join(""); }
{ const h = document.querySelector("#start h2"); h.innerHTML = [...h.textContent].map(c => `<span>${esc(c)}</span>`).join(""); }
term("Chalkboard ready. I write my commands here, or you can type below.\n", "term_muted");
connect();
input.focus();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Bobert web UI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Bobert web UI running at {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
