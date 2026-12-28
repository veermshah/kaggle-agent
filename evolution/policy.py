"""Run a self-written policy safely, and keep the one that was adopted.

`PolicyProcess` runs a variant's policy.py in a child process and checks every proposal it returns. `EvolvedAgent` is
the adopted variant as a research agent; it is always used with the built-in heuristic as fallback. `install` and
`rollback` change which variant is live, and only the adopt command calls them, which is reserved for people.

The limits are listed in evolution/policy_child.py. They are defence in depth, not a sandbox.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from agents import heuristic
from agents.base import Proposal, ResearchContext
from core.proc import kill_tree
from core.settings import PROJECT_ROOT, workspaces_root
from evolution.policy_child import MAX_REPLY, MAX_RETURNED, encode
from evolution.policy_screen import read_source, screen_policy, screen_source
from experiments.sandbox import sanitized_env
from experiments.spec import normalize_spec

__all__ = ["FILES", "START_POLICY", "EvolvedAgent", "PolicyError", "PolicyProcess", "digest", "install", "live_dir",
           "rollback", "screen_policy"]

log = logging.getLogger("kaggle_agent.evolution")

FILES = ("policy.py", "improve.md", "memory.md")
PIN = "live.json"
MAX_FILE_BYTES = 1_000_000
START_TIMEOUT = 180.0           # imports only; the machine may be busy training
MEMORY_LIMIT = 2 * 2**30        # the child needs about 200 MB
MAX_HYPOTHESIS = 4000
MAX_SPEC = 20_000
ARM = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_:\-]{0,99}")
# Library parameters reach LightGBM, XGBoost and CatBoost as they are, and some of those name files to read or write.
FILE_PARAM = re.compile(r"(dir|file|filename|path|uri|url)$", re.I)
PARAM_TEXT = re.compile(r"[\w .:,;=+\-]{0,100}")

START_POLICY = '''"""The research strategy: which experiments to run next. Starts as the built-in heuristic."""
from __future__ import annotations

from agents.heuristic import HeuristicAgent


class Policy(HeuristicAgent):
    pass
'''


class PolicyError(RuntimeError):
    pass


# Files of a variant

def _read(variant_dir: Path) -> dict[str, bytes]:
    out = {}
    for name in FILES:
        try:
            with open(Path(variant_dir) / name, "rb") as f:
                out[name] = f.read(MAX_FILE_BYTES + 1)
        except OSError as exc:
            raise PolicyError(f"cannot read {name} in {variant_dir}: {exc.strerror or exc}") from None
        if len(out[name]) > MAX_FILE_BYTES:
            raise PolicyError(f"{name} is larger than {MAX_FILE_BYTES} bytes")
    return out


def _digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for name in FILES:
        h.update(f"{name}:{len(files[name])}:".encode() + files[name])
    return h.hexdigest()


def digest(variant_dir: Path) -> str:
    """One sha256 over the three files of a variant, names and lengths included."""
    return _digest(_read(variant_dir))


# What a policy may propose

def check_proposal(item: Any, ctx: ResearchContext) -> Proposal:
    """Turn one returned item into a Proposal, or raise ValueError. Everything here comes from untrusted code."""
    if not isinstance(item, dict) or "invalid" in item:
        raise ValueError(str(item.get("invalid") if isinstance(item, dict) else "not an object"))
    spec, hypothesis, arm = item.get("spec"), item.get("hypothesis"), item.get("arm")
    priority, parent = item.get("priority"), item.get("parent_id")
    if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > MAX_HYPOTHESIS:
        raise ValueError(f"hypothesis must be 1 to {MAX_HYPOTHESIS} characters of text")
    if any(ord(c) < 32 and c not in "\n\t" for c in hypothesis):
        raise ValueError("hypothesis has control characters")
    if not isinstance(arm, str) or not ARM.fullmatch(arm):
        raise ValueError(f"invalid arm {str(arm)[:60]!r}")
    if type(priority) not in (int, float) or not math.isfinite(priority):
        raise ValueError("priority must be a finite number")
    if parent is not None and (type(parent) is not int or parent not in {e["id"] for e in ctx.experiments}):
        raise ValueError("parent_id is not an experiment of this competition")
    if not isinstance(spec, dict):
        raise ValueError("spec must be an object")
    # NaN is refused as well: it is not JSON, which is how a spec is stored and shown.
    text = json.dumps([spec, hypothesis], allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(text) > MAX_SPEC:
        raise ValueError(f"spec is larger than {MAX_SPEC} bytes")
    _check_spec(spec, ctx)
    return Proposal(spec, hypothesis, arm, float(priority), parent)


def _check_spec(spec: dict[str, Any], ctx: ResearchContext) -> None:
    """The spec rules every agent has, then the ones for code nobody reviewed: nothing that needs a rule decision
    beyond those already made, no other people's files, and no way around the budgets a person set."""
    normal = normalize_spec(spec, ctx.task_type)
    custom = [f for f in normal["features"] if f.startswith("custom:")]
    if custom:
        raise ValueError(f"custom features are not available to a policy: {custom}")
    if spec.get("outside"):
        raise ValueError("outside predictions are not available to a policy")
    needs = set(normal["requires"]) - ({"external_data"} if ctx.has_original else set())
    if needs:
        raise ValueError(f"needs a rule decision: {sorted(needs)}")
    if normal["device"] == "gpu":
        raise ValueError("device gpu would override the resource settings; use auto")
    if "max_seconds" in spec:
        raise ValueError("max_seconds is set by the scheduler")
    if normal["kind"] == "tune":
        longest = 4 * max(ctx.loop.get("tune_seconds", 1800), ctx.loop.get("neural_tune_seconds", 7200))
        if normal["timeout"] > longest or normal["n_trials"] < 1 or normal["timeout"] < 1:
            raise ValueError(f"a search may take 1 to {longest} seconds and needs at least one trial")
    for name, value in (normal.get("params") or {}).items():
        if isinstance(value, str) and (FILE_PARAM.search(name) or not PARAM_TEXT.fullmatch(value)):
            raise ValueError(f"parameter {name} may not hold {value[:60]!r}")


# The child process

def _drain(pipe, tail: bytearray) -> None:
    """Read stderr all the time (a full pipe would block the child) and keep the end of it for error messages."""
    try:
        while chunk := pipe.read1(8192):
            tail += chunk
            del tail[:-4000]
    except (OSError, ValueError):
        pass


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            kill_tree(proc.pid)
        except psutil.Error:        # it ended while we were looking
            proc.kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("policy process %s did not end", proc.pid)


class PolicyProcess:
    """A policy in its own process. It lives for a whole replay, so imports are paid once and a policy may remember
    things between rounds. Any failure raises PolicyError; after a crash or a timeout the process is gone.

    `expected` pins the variant: the digest is taken from the same bytes that are screened, sent and executed."""

    def __init__(self, variant_dir: Path, timeout: float = 60, *, numeric_columns: list[str] | None = None,
                 has_categorical: bool = True, expected: str | None = None):
        self.timeout = float(timeout)
        self.dropped: list[str] = []        # why proposals of the last call were refused
        self._proc: subprocess.Popen | None = None
        self._tail = bytearray()
        if expected is None:
            try:
                source = read_source(Path(variant_dir) / "policy.py")
            except OSError as exc:
                raise PolicyError(f"cannot read policy.py in {variant_dir}: {exc.strerror or exc}") from None
        else:
            files = _read(variant_dir)
            if _digest(files) != expected:
                raise PolicyError(f"the files in {variant_dir} changed since they were adopted")
            source = files["policy.py"]
        problems = screen_source(source)[1]
        if problems:
            raise PolicyError(f"the screen refused the policy: {problems}")
        self._start()
        try:
            self._memory = psutil.Process(self._call(None, START_TIMEOUT)["pid"])
            self._call({"op": "load", "source": base64.b64encode(source).decode(), "has_categorical": has_categorical,
                        "numeric_columns": list(numeric_columns or [])}, self.timeout)
        except (PolicyError, psutil.Error, KeyError) as exc:
            self.close()
            raise exc if isinstance(exc, PolicyError) else PolicyError(f"the policy process ended: {exc}") from None

    def _start(self) -> None:
        env = {**sanitized_env(), "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1",
               **{f"{lib}_NUM_THREADS": "1" for lib in ("OMP", "OPENBLAS", "MKL", "NUMEXPR")}}
        flags = 0
        if sys.platform == "win32":
            flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NEW_PROCESS_GROUP
                     | subprocess.CREATE_NO_WINDOW)
        self._memory: psutil.Process | None = None
        try:
            self._proc = subprocess.Popen([sys.executable, "-m", "evolution.policy_child"], cwd=PROJECT_ROOT, env=env,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          creationflags=flags, start_new_session=sys.platform != "win32")
        except OSError as exc:
            raise PolicyError(f"cannot start the policy process: {exc}") from None
        self._finalizer = weakref.finalize(self, _kill, self._proc)
        threading.Thread(target=_drain, args=(self._proc.stderr, self._tail), daemon=True).start()

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _fail(self, message: str) -> PolicyError:
        self.close()
        tail = bytes(self._tail).decode("utf-8", "replace").strip()
        return PolicyError(message + (f"\n{tail[-1500:]}" if tail else ""))

    def _call(self, request: dict[str, Any] | None, limit: float) -> dict[str, Any]:
        """Send a request (None: only wait for the greeting) and wait for one line, at most `limit` seconds."""
        if not self.alive:
            raise self._fail("the policy process is not running")
        proc = self._proc
        line = b"" if request is None else json.dumps({**request, "limit": limit + 10}).encode() + b"\n"
        box: queue.Queue = queue.Queue(1)

        def talk() -> None:         # in a thread, because both writing and reading block on a stuck child
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
                box.put(proc.stdout.readline(MAX_REPLY + 1))
            except (OSError, ValueError):
                box.put(b"")

        threading.Thread(target=talk, daemon=True).start()
        deadline = time.monotonic() + limit
        while True:
            try:
                reply = box.get(timeout=max(0.0, min(0.25, deadline - time.monotonic())))
                break
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise self._fail(f"the policy took more than {limit:g} s") from None
                if self._used() > MEMORY_LIMIT:
                    raise self._fail(f"the policy used more than {MEMORY_LIMIT / 2**30:g} GB of memory") from None
            except BaseException:       # Ctrl+C: a late answer must not be taken for the next one
                self.close()
                raise
        if not reply:
            raise self._fail("the policy process ended")
        if len(reply) > MAX_REPLY:
            raise self._fail(f"the policy returned more than {MAX_REPLY} bytes")
        try:
            out = json.loads(reply)
            ok = out["ok"]
        except (ValueError, KeyError, TypeError, RecursionError):
            raise self._fail("the policy process sent something that is not an answer") from None
        if ok is not True:
            raise PolicyError(f"{out.get('error')}\n{out.get('trace', '')}".strip()[:4000])
        return out

    def _used(self) -> int:
        try:
            info = self._memory.memory_info() if self._memory else None
            return max(info.rss, getattr(info, "private", 0)) if info else 0
        except psutil.Error:
            return 0

    def propose(self, ctx: ResearchContext, n: int) -> list[Proposal]:
        self.dropped = []
        # A policy may not use other people's predictions, so it is not told about them: it would waste its slots.
        fields = {k: getattr(ctx, k) for k in ctx.__dataclass_fields__} | {"outside": None}
        try:
            request = {"op": "propose", "ctx": encode(fields), "n": int(n), "neural": heuristic.neural_available()}
            json.dumps(request["ctx"])
        except (TypeError, ValueError, RecursionError) as exc:
            raise PolicyError(f"the research context cannot be sent: {exc}") from None
        items = self._call(request, self.timeout).get("proposals")
        if not isinstance(items, list) or len(items) > MAX_RETURNED:
            raise self._fail("the policy process sent something that is not a list of proposals")
        out = []
        for item in items:
            try:
                out.append(check_proposal(item, ctx))
            except (TypeError, ValueError, KeyError, AttributeError, ArithmeticError, RecursionError) as exc:
                self.dropped.append(str(exc)[:300])
        if len(out) > n:
            self.dropped.append(f"{len(out) - n} proposals more than the {n} asked for")
        for reason in self.dropped:
            log.warning("dropped a proposal of the policy: %s", reason)
        return out[:n]

    def close(self) -> None:
        if self._proc is None:
            return
        self._finalizer()           # runs once, whoever calls it first
        for pipe in (self._proc.stdin, self._proc.stdout):
            try:
                pipe.close()
            except OSError:         # an unsent request in the buffer
                pass

    def __enter__(self) -> "PolicyProcess":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# The adopted variant

def live_dir() -> Path:
    return workspaces_root() / "evolution" / "live"


def _previous(live: Path) -> Path:
    return live.with_name("live.previous")


def _pinned(live: Path) -> str:
    try:
        pinned = json.loads((live / PIN).read_text(encoding="utf-8"))["sha256"]
    except FileNotFoundError:
        raise PolicyError(f"no policy has been adopted ({live / PIN} is missing)") from None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PolicyError(f"cannot read {live / PIN}: {exc}") from None
    if not isinstance(pinned, str) or not re.fullmatch(r"[0-9a-f]{64}", pinned):
        raise PolicyError(f"{live / PIN} holds no sha256")
    return pinned


class EvolvedAgent:
    """The adopted variant. The files are compared with the pinned digest before every round, so an edited file stops
    the policy (the fallback goes on) and a new adoption is picked up without restarting the daemon."""

    name = "evolved"

    def __init__(self, live: Path | None = None, timeout: float = 60, numeric_columns: list[str] | None = None,
                 has_categorical: bool = True):
        self.live, self.timeout = live, timeout
        self.numeric_columns, self.has_categorical = numeric_columns, has_categorical
        self._process: PolicyProcess | None = None
        self._sha: str | None = None

    def propose(self, ctx: ResearchContext, n: int) -> list[Proposal]:
        live = self.live or live_dir()
        try:
            pinned = _pinned(live)
            if digest(live) != pinned:
                raise PolicyError(f"the files in {live} changed since they were adopted")
        except PolicyError:
            self.close()
            raise
        if self._process is None or not self._process.alive or self._sha != pinned:
            self.close()
            self._process = PolicyProcess(live, self.timeout, numeric_columns=self.numeric_columns,
                                          has_categorical=self.has_categorical, expected=pinned)
            self._sha = pinned
        return self._process.propose(ctx, n)

    def close(self) -> None:
        if self._process is not None:
            self._process.close()
        self._process = self._sha = None


def _move(src: Path, dst: Path) -> None:
    """Rename a folder. On Windows this fails for as long as somebody reads a file in it, which takes milliseconds."""
    for attempt in range(40):
        try:
            os.rename(src, dst)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.05)


def _swap_in(new: Path, live: Path, previous: Path) -> None:
    """`new` becomes live and live becomes previous. Folders cannot be exchanged in one step everywhere, so live is
    missing for an instant, but it never holds a mix of two variants. A reader caught in the middle gets files that do
    not fit the pin, so the agent uses its fallback for that round."""
    retired = previous.with_name(f"{previous.name}.{uuid.uuid4().hex[:8]}")
    had_live = live.exists()
    if had_live and previous.exists():
        _move(previous, retired)
    try:
        if had_live:
            _move(live, previous)
        try:
            _move(new, live)
        except OSError:
            if had_live:
                _move(previous, live)
            raise
    except OSError:
        if retired.exists() and not previous.exists():
            _move(retired, previous)
        raise
    shutil.rmtree(retired, ignore_errors=True)


def install(variant_dir: Path, info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Make a variant live: copy its three files, pin their digest and keep what was live for `rollback`. `info` (such
    as the variant's id) is stored with the pin. Only for a command that a person runs."""
    files = _read(variant_dir)
    problems = screen_source(files["policy.py"])[1]
    if problems:
        raise PolicyError(f"the screen refused the policy: {problems}")
    live = live_dir()
    live.parent.mkdir(parents=True, exist_ok=True)
    pin = {**(info or {}), "sha256": _digest(files), "source": str(variant_dir),
           "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    staged = live.with_name(f"live.new.{uuid.uuid4().hex[:8]}")
    staged.mkdir()
    try:
        for name, data in files.items():
            (staged / name).write_bytes(data)
        (staged / PIN).write_text(json.dumps(pin, indent=2), encoding="utf-8")
        _swap_in(staged, live, _previous(live))
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    return pin


def rollback() -> dict[str, Any]:
    """Put the previously live variant back. The two change places, so a second rollback undoes the first."""
    live = live_dir()
    previous = _previous(live)
    if not previous.exists():
        raise PolicyError("there is no earlier policy; remove `agent: {type: evolved}` to use the built-in one")
    if digest(previous) != _pinned(previous):
        raise PolicyError(f"the files in {previous} changed since they were adopted")
    staged = live.with_name(f"live.new.{uuid.uuid4().hex[:8]}")
    _move(previous, staged)
    try:
        _swap_in(staged, live, previous)
    except OSError:
        if staged.exists() and not previous.exists():
            _move(staged, previous)
        raise
    return json.loads((live / PIN).read_text(encoding="utf-8"))
