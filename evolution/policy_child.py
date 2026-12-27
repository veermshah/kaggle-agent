"""Child process that runs one policy: `python -m evolution.policy_child`, started by PolicyProcess.

One JSON object per line. The parent sends the policy's source and then research contexts; the child answers each line
with {"ok": true, ...} or {"ok": false, "error": "..."}. The policy arrives as bytes and is screened again here, so the
file on disk plays no part after the parent read it.

What stands between a policy and the machine: the static screen, an environment without secrets, a namespace with
few builtins, an audit hook that refuses files, processes and sockets, and limits on time, memory and output. That is
defence in depth, not a sandbox: this is still CPython running as the user, and a bug in a C extension could get past
all of it. Do not run a policy from somebody you do not trust.
"""
from __future__ import annotations

import base64
import builtins
import faulthandler
import itertools
import json
import linecache
import math
import os
import sys
import threading
import traceback
from typing import Any

import numpy as np

FILENAME = "<policy.py>"
MAX_REPLY = 1_000_000           # bytes in one answer
MAX_RETURNED = 200              # proposals looked at per call, however many a policy returns
ERROR_CHARS = 2000
TAG = "~"                       # marks a value JSON has no form for
# Audit events refused once the policy may run. Listing a folder and reading code stay possible for late imports.
BLOCKED_EVENTS = ("subprocess.", "os.", "shutil.", "socket.", "ctypes.", "winreg.", "_winapi.", "msvcrt.", "sqlite3.",
                  "tempfile.", "urllib.", "http.", "ftplib.", "smtplib.", "imaplib.", "poplib.", "telnetlib.",
                  "webbrowser.", "pty.", "mmap.", "pickle.find_class", "signal.", "syslog.", "fcntl.", "resource.")
CODE_SUFFIXES = (".py", ".pyc", ".pyd", ".so", ".dll")


# Wire format

def encode(value: Any) -> Any:
    """JSON form of a context value that `decode` turns back into the same value and type. Plain JSON would turn
    integer keys into strings, tuples into lists and numpy numbers into errors, and a policy would see a difference."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, np.generic):
        return {TAG: "np", "t": value.dtype.str, "v": value.item()}
    if isinstance(value, np.ndarray):
        return {TAG: "array", "t": value.dtype.str, "v": value.tolist()}
    if isinstance(value, dict):
        if TAG not in value and all(type(k) is str for k in value):
            return {k: encode(v) for k, v in value.items()}
        return {TAG: "dict", "v": [[encode(k), encode(v)] for k, v in value.items()]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, tuple):
        return {TAG: "tuple", "v": [encode(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        return {TAG: "set", "v": [encode(v) for v in sorted(value, key=repr)]}
    raise TypeError(f"cannot send a {type(value).__name__} to a policy")


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value.get(TAG)
    if kind is None:
        return {k: decode(v) for k, v in value.items()}
    if kind == "np":
        return np.dtype(value["t"]).type(value["v"])
    if kind == "array":
        return np.array(value["v"], dtype=value["t"])
    if kind == "dict":
        return {decode(k): decode(v) for k, v in value["v"]}
    return {"tuple": tuple, "set": set}[kind](decode(v) for v in value["v"])


def plain(value: Any) -> Any:
    """Plain JSON values for the way back. Specs are stored as JSON anyway, and the parent should only ever have to
    parse simple types from a policy."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, dict):
        if not all(type(k) is str for k in value):
            raise TypeError("spec keys must be strings")
        return {k: plain(v) for k, v in value.items()}
    raise TypeError(f"{type(value).__name__} values are not allowed in a proposal")


# Limits inside the process

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """`__import__` for the policy: the screen's own lists again, in case something got past it."""
    from evolution.policy_screen import IMPORTABLE, MODULES
    if type(fromlist) is list and name.partition(".")[0] in ("numpy", "pandas"):
        # C code imports with the builtins of whoever called it (ndarray.mean needs numpy._core._methods) and says so
        # by passing a list; an import statement passes a tuple. The module goes to the C code, not to the policy.
        return builtins.__import__(name, globals, locals, fromlist, level)
    allowed = IMPORTABLE.get(name, ())
    if level or name not in IMPORTABLE or (not fromlist and name not in MODULES) or set(fromlist or ()) - set(allowed):
        raise ImportError(f"import of {name!r} is not allowed in a policy")
    return builtins.__import__(name, globals, locals, fromlist, level)


def namespace() -> dict[str, Any]:
    from evolution.policy_screen import SAFE_BUILTINS
    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS}
    return {"__name__": "evolved_policy",
            "__builtins__": {**safe, "__import__": safe_import, "__build_class__": builtins.__build_class__}}


def harden() -> None:
    """Refuse files, processes and sockets from now on. An audit hook cannot be removed again, but it only sees what
    CPython reports, so it complements the screen and does not replace it."""
    folders = (sys.prefix, sys.base_prefix, *sys.path)      # "" on sys.path is the repo
    roots = tuple({os.path.normcase(resolve(p)).rstrip(os.sep) + os.sep for p in folders
                   for resolve in (os.path.abspath, os.path.realpath)})
    normcase, abspath, fspath = os.path.normcase, os.path.abspath, os.fspath

    def is_code(path: Any) -> bool:
        return isinstance(path, (str, os.PathLike)) and normcase(abspath(fspath(path))).startswith(roots)

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = args
            reading = mode in ("r", "rb") or (mode is None and not flags & (os.O_WRONLY | os.O_RDWR))
            if reading and is_code(path) and str(path).endswith(CODE_SUFFIXES):
                return
            raise PermissionError("a policy may not open files")
        if event in ("os.listdir", "os.scandir") and is_code(args[0]):
            return
        if event.startswith(BLOCKED_EVENTS):
            raise PermissionError(f"a policy may not use {event}")

    sys.dont_write_bytecode = True
    os.environ.clear()
    sys.addaudithook(hook)


# Requests

class Runner:
    def __init__(self) -> None:
        import agents.heuristic as heuristic
        import models.neural as neural
        self.policy: Any = None
        self.neural = False
        # The parent answers this one: probing the GPU needs files and drivers, and must not start from here.
        heuristic.neural_available = neural.neural_available = lambda: self.neural

    def load(self, source: str, numeric_columns: list[str], has_categorical: bool) -> dict[str, Any]:
        from agents.heuristic import HeuristicAgent
        from evolution.policy_screen import screen_source
        data = base64.b64decode(source)
        tree, problems = screen_source(data)
        if problems:
            raise ValueError(f"the screen refused the policy: {problems}")
        lines = data.decode("utf-8-sig").splitlines(keepends=True)
        linecache.cache[FILENAME] = (len(data), None, lines, FILENAME)      # so that tracebacks quote the policy
        space = namespace()
        exec(compile(tree, FILENAME, "exec", dont_inherit=True), space)
        policy = space.get("Policy")
        if not (isinstance(policy, type) and issubclass(policy, HeuristicAgent)):
            raise TypeError("Policy must be a subclass of HeuristicAgent")
        self.policy = policy(numeric_columns=numeric_columns, has_categorical=has_categorical)
        return {}

    def propose(self, ctx: dict[str, Any], n: int, neural: bool) -> dict[str, Any]:
        from agents.base import Proposal, ResearchContext
        self.neural = neural
        returned = self.policy.propose(ResearchContext(**decode(ctx)), n)
        if not isinstance(returned, (list, tuple)):
            raise TypeError(f"propose() must return a list, not {type(returned).__name__}")
        items = []
        for p in itertools.islice(returned, MAX_RETURNED):
            try:
                if not isinstance(p, Proposal):
                    raise TypeError(f"{type(p).__name__} is not a Proposal")
                items.append({k: plain(getattr(p, k)) for k in ("spec", "hypothesis", "arm", "priority", "parent_id")})
            except (TypeError, ValueError, AttributeError, RecursionError) as exc:
                items.append({"invalid": str(exc)[:200]})
        return {"proposals": items}


def answer(runner: Runner, line: bytes) -> bytes:
    """Run one request. The watchdog is a C thread, so it also ends a call that never gives the interpreter back; it
    matters when the parent died and nobody else would."""
    try:
        request = json.loads(line)
        limit = request.pop("limit")
        if math.isfinite(limit):
            faulthandler.dump_traceback_later(limit, exit=True)
        out = {"ok": True, **getattr(runner, request.pop("op"))(**request)}
        reply = json.dumps(out).encode()
        if len(reply) >= MAX_REPLY:
            raise ValueError(f"the answer has {len(reply)} bytes, more than {MAX_REPLY}")
    except BaseException as exc:
        trace = "".join(traceback.format_exception(exc, limit=-4))
        reply = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                            "trace": trace[-ERROR_CHARS:]}).encode()
    finally:
        faulthandler.cancel_dump_traceback_later()
    return reply


def main() -> None:
    # Answers go through a private copy of stdout. The policy's own prints land in stderr, where the parent keeps
    # only the last lines, so they cannot be mistaken for an answer.
    channel = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    requests = sys.stdin.buffer
    sys.stdin = None
    if sys.platform != "win32":
        os.nice(10)
    import evolution.policy_screen  # noqa: F401  (imported before files are refused)
    runner = Runner()
    hello = json.dumps({"ok": True, "pid": os.getpid()}).encode()
    harden()
    assert threading.active_count() == 1, "the audit hook must be in place before anything else runs"
    channel.write(hello + b"\n")
    channel.flush()
    for line in requests:
        channel.write(answer(runner, line) + b"\n")
        channel.flush()


if __name__ == "__main__":
    main()
