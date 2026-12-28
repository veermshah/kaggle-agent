"""Child process that fits one model on one fold: `python -m autoresearch.child WORK`, started by runner.py.

WORK holds the training rows with their labels and, as one table in shuffled order, all rows to predict: this fold's
validation rows, the holdout and the test set. Their labels are not in WORK and nothing says which row is which, so the
code cannot score itself on the rows it is judged on, by mistake or otherwise.

As with evolution/policy_child.py, the limits are defence in depth and not a sandbox.
"""
from __future__ import annotations

import builtins
import faulthandler
import json
import linecache
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FILENAME = "<pipeline.py>"
BLOCKED = ("subprocess.", "socket.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.startfile",
           "os.kill", "os.putenv", "os.link", "os.symlink", "os.chmod", "shutil.", "urllib.", "http.", "ftplib.", "smtplib.",
           "imaplib.", "poplib.", "telnetlib.", "webbrowser.", "pty.", "sqlite3.", "winreg.SetValue", "winreg.CreateKey",
           "winreg.DeleteKey", "_winapi.CreateProcess", "_winapi.CreateJunction", "pickle.find_class")
CHANGES = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate")
CODE = (".py", ".pyc", ".pyd", ".so", ".dll")
WRITING = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
HARDWARE = ("/sys/fs/cgroup/", "/sys/devices/system/cpu/", "/proc/cpuinfo", "/proc/meminfo", "/proc/stat")     # Linux


class Data:
    """What `fit_predict(data)` gets."""

    def __init__(self, info: dict[str, Any], X: pd.DataFrame, y: np.ndarray, X_new: pd.DataFrame,
                 X_original: pd.DataFrame | None, y_original: np.ndarray | None):
        self.X, self.y, self.X_new, self.X_original, self.y_original = X, y, X_new, X_original, y_original
        for name in ("task", "metric", "direction", "n_classes", "categorical", "numeric", "threads", "device", "seed",
                     "seconds"):
            setattr(self, name, info[name])
        self._end = time.monotonic() + info["seconds"]

    def time_left(self) -> float:
        return self._end - time.monotonic()


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    from autoresearch.screen import ML_FROM, ML_MODULES
    if type(fromlist) is list:      # C code; an import statement passes a tuple or None (see policy_child.safe_import)
        return builtins.__import__(name, globals, locals, fromlist, level)
    allowed = ML_FROM.get(name, frozenset()) | ML_MODULES.get(name, frozenset())
    inner = {n for n in fromlist or () if f"{name}.{n}" in ML_MODULES}
    if level or not allowed or (not fromlist and name not in ML_MODULES) or set(fromlist or ()) - allowed - inner:
        raise ImportError(f"import of {name!r} is not allowed in a pipeline")
    return builtins.__import__(name, globals, locals, fromlist, level)


def harden(work: Path, repo: Path) -> None:
    """Refuse processes, sockets, and files outside the work folder and the installed libraries."""
    normcase, realpath, sep = os.path.normcase, os.path.realpath, os.sep
    packages = [p for p in sys.path if os.path.basename(p) in ("site-packages", "dist-packages")]   # also the per-user one
    libraries = tuple({normcase(realpath(p)).rstrip(sep) + sep for p in (sys.prefix, sys.base_prefix, *packages)})
    own, code = normcase(realpath(work)).rstrip(sep) + sep, normcase(realpath(repo)).rstrip(sep) + sep
    null = {"nul", normcase(os.devnull), normcase("\\\\.\\nul")}

    def place(path: Any) -> str:
        return normcase(realpath(os.fsdecode(path)))

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int):
                return
            text = os.fsdecode(path)
            if normcase(text) in null:
                return
            where = place(text)
            reading = not flags & WRITING if mode is None else not set(mode) & set("wax+")
            if where.startswith(own) or (reading and (where.startswith((*libraries, *HARDWARE))
                                                      or (where.startswith(code) and where.endswith(CODE)))):
                return
            raise PermissionError(f"a pipeline may not open {os.path.basename(text)!r}")
        if event in ("os.listdir", "os.scandir"):
            if not isinstance(args[0], int) and not place(args[0] or ".").startswith((own, *libraries)):
                raise PermissionError("a pipeline may not list folders")
        elif event in CHANGES:
            if not all(isinstance(p, (str, bytes, os.PathLike)) and place(os.fsdecode(p)).startswith(own)
                       for p in args[:2 if event == "os.rename" else 1]):
                raise PermissionError(f"a pipeline may not use {event}")
        elif event.startswith(BLOCKED):
            raise PermissionError(f"a pipeline may not use {event}")

    def refuse(*args: Any) -> None:
        raise PermissionError("a pipeline may not start processes")

    try:            # Linux: joblib and multiprocessing start workers with this, and no event is raised
        import _posixsubprocess
        _posixsubprocess.fork_exec = refuse
    except ImportError:
        pass
    sys.addaudithook(hook)


def preload(source: str) -> None:
    """Import the libraries a pipeline names before files are refused: some read their settings from odd places."""
    import importlib
    os.environ["TORCH_DISABLE_NATIVE_JIT"] = "1"        # on Linux torch compiles some operations by starting a program
    for name in ("sklearn.ensemble", "lightgbm", "xgboost", "catboost", "torch"):
        if name.partition(".")[0] in source:
            importlib.import_module(name)
    if "torch" in source:
        importlib.import_module("torch._dynamo")        # the first optimizer imports it, and it sets an environment variable


def run(work: Path) -> dict[str, Any]:
    from autoresearch import guards
    from autoresearch.screen import ENTRY, screen_model
    from evolution.policy_screen import SAFE_BUILTINS
    info = json.loads((work / "info.json").read_text(encoding="utf-8"))
    faulthandler.dump_traceback_later(info.pop("limit"), exit=True)     # also when the parent is gone
    source = (work / "pipeline.py").read_bytes()
    tree, problems = screen_model(source)
    if problems:
        raise ValueError(f"the screen refused the pipeline: {problems}")
    text = source.decode("utf-8-sig")
    X, X_new = pd.read_parquet(work / "X.parquet"), pd.read_parquet(work / "X_new.parquet")
    y = np.load(work / "y.npy", allow_pickle=False)
    extra = (work / "X_original.parquet").exists()
    original = (pd.read_parquet(work / "X_original.parquet"), np.load(work / "y_original.npy")) if extra else (None, None)
    n_new, repo = len(X_new), Path(__file__).resolve().parent.parent
    preload(text)
    sys.path[:] = [str(repo) if p == "" else p for p in sys.path]
    sys.dont_write_bytecode = True
    os.chdir(work)              # libraries that write scratch files do it here
    linecache.cache[FILENAME] = (len(source), None, text.splitlines(keepends=True), FILENAME)
    space = {"__name__": "pipeline", "__builtins__": {
        **{n: getattr(builtins, n) for n in SAFE_BUILTINS}, "__import__": safe_import,
        "__build_class__": builtins.__build_class__}}
    np.random.seed(info["seed"])
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(info["seed"])
        sys.modules["torch"].set_num_threads(info["threads"])
    guards.install()
    if "AUTORESEARCH_GPU_GB" in os.environ and {"torch", "catboost"} & set(sys.modules):       # from host.py
        guards.limit_gpu(float(os.environ["AUTORESEARCH_GPU_GB"]))
    harden(work, repo)
    started = time.monotonic()
    exec(compile(tree, FILENAME, "exec", dont_inherit=True), space)
    pred = np.asarray(space[ENTRY](Data(info, X, y, X_new, *original)), dtype=float)
    seconds = time.monotonic() - started
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred[:, 0]
    want = (n_new, info["n_classes"]) if info["task"] == "multiclass" else (n_new,)
    if pred.shape != want:
        raise ValueError(f"fit_predict returned shape {pred.shape}, expected {want}")
    if not np.isfinite(pred).all():
        raise ValueError("fit_predict returned missing or infinite values")
    if info["task"] != "regression" and (pred.min() < 0 or pred.max() > 1):
        raise ValueError("fit_predict must return probabilities between 0 and 1")
    if pred.ndim == 2:
        if (pred.sum(axis=1) <= 0).any():
            raise ValueError("fit_predict returned rows without any probability")
        pred = pred / pred.sum(axis=1, keepdims=True)       # one-vs-rest models do not add up to 1
    np.save("pred.npy", pred)
    return {"ok": True, "seconds": round(seconds, 1)}


def explain(exc: BaseException) -> str:
    """The end of the traceback and the pipeline's own lines, however deep in a library it failed."""
    report = traceback.TracebackException.from_exception(exc)
    last = len(report.stack) - 5
    report.stack = traceback.StackSummary.from_list(
        [f for i, f in enumerate(report.stack) if i >= last or f.filename == FILENAME])
    return "".join(report.format())[-3000:]


def main() -> None:
    work = Path(sys.argv[1]).resolve()
    try:
        out = run(work)
    except BaseException as exc:
        out = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:800]}", "trace": explain(exc)}
    (work / "reply.json").write_text(json.dumps(out), encoding="utf-8")
    sys.stderr.flush()
    os._exit(0 if out["ok"] else 1)     # no exit handlers of the libraries, which would run into the hook


if __name__ == "__main__":
    main()
