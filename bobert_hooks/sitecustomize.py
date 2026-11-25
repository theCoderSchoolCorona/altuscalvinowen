"""Loaded into shell commands Bobert starts, so matplotlib figures become PNG files.

Python imports this automatically when its folder is on PYTHONPATH. It stays
idle unless BOBERT_CAPTURE_PLOTS=1, which only Bobert's shell tool sets.
"""

import os


def _install() -> None:
    if os.environ.get("BOBERT_CAPTURE_PLOTS") != "1":
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
    except Exception:
        return

    plot_dir = os.environ.get("BOBERT_PLOT_DIR", "")
    state = {"n": 0, "explicit_saves": 0}
    original_savefig = Figure.savefig

    def savefig(self, fname=None, *args, **kwargs):
        state["explicit_saves"] += 1
        if isinstance(fname, (str, os.PathLike)):
            _note_path(plot_dir, os.fspath(fname))
        return original_savefig(self, fname, *args, **kwargs)

    Figure.savefig = savefig

    def show(*_args, **_kwargs):
        _dump_open(plt, plot_dir, state)
        return None

    plt.show = show

    import atexit

    def _at_exit() -> None:
        # The script already wrote its own files; the shell tool will pick those up.
        if state["explicit_saves"]:
            return
        _dump_open(plt, plot_dir, state)

    atexit.register(_at_exit)


def _note_path(plot_dir: str, raw_path: str) -> None:
    if not plot_dir or not raw_path:
        return
    try:
        os.makedirs(plot_dir, exist_ok=True)
        sidecar = os.path.join(plot_dir, ".saved_paths.txt")
        with open(sidecar, "a", encoding="utf-8") as handle:
            handle.write(os.path.abspath(raw_path) + "\n")
    except Exception:
        pass


def _dump_open(plt, plot_dir: str, state: dict) -> None:
    if not plot_dir:
        return
    try:
        numbers = list(plt.get_fignums())
    except Exception:
        return
    if not numbers:
        return
    try:
        os.makedirs(plot_dir, exist_ok=True)
    except Exception:
        return
    import time

    stamp = time.strftime("%Y%m%d_%H%M%S")
    for num in numbers:
        state["n"] += 1
        path = os.path.join(plot_dir, f"graph_shell_{stamp}_{state['n']}.png")
        try:
            plt.figure(num).savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
            _note_path(plot_dir, path)
        except Exception:
            pass


_install()
