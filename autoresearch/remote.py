"""Train a fold on another machine over SSH (`autoresearch run --on NAME`); host.py is the other end.

One connection per fold carries everything: the code the child needs, the work folder that runner.py wrote, and the two
result files back. No labels to judge by, no row order, no credentials and nothing of this machine's environment go over.
If the connection breaks, the other end notices, stops the child and deletes the folder; here the fold is tried again.
Errors name the machine as the settings do, never its address or account.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Callable

from autoresearch.host import MARK, RESULTS, parse_cores
from core.settings import PROJECT_ROOT, load_settings
from publishing.remote import TARGET

log = logging.getLogger("kaggle_agent.autoresearch")

SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10",
       "-o", "ServerAliveCountMax=3"]
FIRST_ANSWER = 90.0             # a sign-in that waits for a person would otherwise hang here
HEARTBEAT = 10.0
EXTRA = 300.0                   # seconds on top of the fold's limit, for the way back and for ending a child
MIN_FREE_GB = 10.0              # below this the other end gives way; spark_guard.py uses the same
BUSY_WAIT, GAVE_WAY_WAIT = 60.0, 300.0
RETRY_WAITS = (30.0, 120.0, 600.0, 1800.0)
MAX_RESULT = 4 * 2**30

# What starts over there: unpack the code that arrives on stdin into a new folder, then autoresearch.host takes over.
BOOT = """import io,os,sys,zipfile
size,folder=int(sys.argv[1]),os.path.abspath(sys.argv[2])
code=sys.stdin.buffer.read(size)
os.umask(0o77)
os.makedirs(folder)
zipfile.ZipFile(io.BytesIO(code)).extractall(os.path.join(folder,"code"))
sys.path.insert(0,os.path.join(folder,"code"))
os.chdir(folder)
from autoresearch.host import main
main(folder)"""


class RemoteError(RuntimeError):
    """The other machine or the way there failed, which says nothing about the pipeline."""


class Busy(RuntimeError):
    def __init__(self, reason: str, wait: float):
        super().__init__(reason)
        self.wait = wait


@dataclass(frozen=True)
class Machine:
    name: str
    ssh: str                    # user@host
    folder: str
    python: str
    cores: str | None = None

    def hide(self, text: str) -> str:
        """Without the account, the address and links, such as a sign-in link."""
        text = re.sub(r"https?://\S+", "[link]", text)
        for part in sorted(filter(None, self.ssh.split("@")), key=len, reverse=True):
            text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(part)}(?![A-Za-z0-9])", "[hidden]", text)
        return text


def machine(name: str) -> Machine:
    """The machine of `publish.machines` whose name contains `name`; the rest comes from `autoresearch.remote`."""
    settings = load_settings()
    known = [m for m in (settings.get("publish") or {}).get("machines") or [] if isinstance(m, dict)]
    found = [m for m in known if name.lower() in str(m.get("name") or "").lower() and TARGET.fullmatch(str(m.get("ssh") or ""))]
    if len(found) != 1:
        raise ValueError(f"--on {name} fits {len(found)} machines; name one from publish.machines in config/local.yaml: "
                         f"{[m.get('name') for m in known]}")
    here = settings["autoresearch"]["remote"]
    parse_cores(here["cores"])
    return Machine(str(found[0]["name"]), found[0]["ssh"], here["folder"].rstrip("/"), here["python"], here["cores"])


@lru_cache(maxsize=1)
def code() -> bytes:
    """The repo files that the two programs over there import, as a zip."""
    script = ("import json, sys, autoresearch.child, autoresearch.guards, autoresearch.host, autoresearch.screen\n"
              "print(json.dumps([m.__file__ for m in list(sys.modules.values()) if getattr(m, '__file__', None)]))")
    out = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout
    root, packed = PROJECT_ROOT.resolve(), io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted({Path(f).resolve() for f in json.loads(out)}):
            inside = path.relative_to(root) if path.is_relative_to(root) else None
            if inside and path.suffix == ".py" and "site-packages" not in inside.parts:
                z.write(path, inside.as_posix())
    return packed.getvalue()


def _read(source: BinaryIO, answers: queue.Queue) -> None:
    """Pass on (answer, its files) until the connection ends, then None."""
    try:
        for line in source:
            if not line.startswith(MARK):
                continue
            message, files = json.loads(line[len(MARK):]), {}
            for name, size, digest in message.get("files", ()):
                if name not in RESULTS or not 0 <= size <= MAX_RESULT:
                    raise ValueError("unexpected file")
                files[name] = source.read(size)
                if hashlib.sha256(files[name]).hexdigest() != digest:
                    raise ValueError("a file did not arrive whole")
            answers.put((message, files))
    except (OSError, ValueError, TypeError):
        pass
    answers.put(None)


def _once(m: Machine, work: Path, job: dict[str, Any]) -> tuple[int | None, str | None, str]:
    """One try. Returns (exit code, "time" or "memory" when it was stopped, end of the output)."""
    program, files = code(), [(p.name, p.read_bytes()) for p in sorted(work.iterdir()) if p.is_file()]
    listed = [[n, len(d), hashlib.sha256(d).hexdigest()] for n, d in files]
    command = shlex.join([m.python, "-P", "-B", "-c", BOOT, str(len(program)), f"{m.folder}/folds/{uuid.uuid4().hex}"])
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen([*SSH, m.ssh, command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        answers: queue.Queue = queue.Queue()
        threading.Thread(target=_read, args=(proc.stdout, answers), daemon=True).start()

        def send(*data: bytes) -> None:
            for d in data:
                proc.stdin.write(d)
            proc.stdin.flush()

        def wait(seconds: float) -> tuple[dict[str, Any], dict[str, bytes]]:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                try:
                    got = answers.get(timeout=HEARTBEAT)
                except queue.Empty:
                    try:
                        send(b"\n")
                    except OSError:         # it has ended; what it said last may still be on the way
                        pass
                    continue
                if got is None:
                    raise ConnectionError("the connection ended")
                return got
            raise ConnectionError("no answer")

        try:
            send(program, json.dumps({**job, "min_free_gb": MIN_FREE_GB, "cores": m.cores, "files": listed}).encode() + b"\n")
            first = wait(FIRST_ANSWER)[0]
            if "busy" in first:
                raise Busy(first["busy"], BUSY_WAIT)
            send(*(d for _, d in files))
            done, results = wait(job["limit"] + EXTRA)
        except (OSError, KeyError) as exc:      # ConnectionError and a closed pipe are OSErrors
            proc.kill()
            proc.wait()
            errors.seek(0)
            said = " ".join(errors.read().decode("utf-8", "replace").split())
            hint = "; it asks for a sign-in" if "login.tailscale.com" in said else ""
            raise RemoteError(f"{m.name}: {exc}{hint}. {m.hide(said)[-400:]}".strip()) from None
        finally:
            if proc.poll() is None:
                try:
                    proc.stdin.close()          # the other end ends when this closes
                except OSError:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
    if done["why"] not in (None, "time", "memory"):
        raise Busy(done["why"], GAVE_WAY_WAIT)
    for name, data in results.items():
        (work / name).write_bytes(data)
    if "reply.json" in results:
        try:
            reply = {k: m.hide(v) if isinstance(v, str) else v for k, v in json.loads(results["reply.json"]).items()}
        except (ValueError, AttributeError):
            reply = {}
        (work / "reply.json").write_text(json.dumps(reply), encoding="utf-8")
    return done["code"], done["why"], m.hide(done["tail"])


def run_child(name: str, work: Path, job: dict[str, Any], stopped: Callable[[], bool]) -> tuple[int | None, str | None, str]:
    """Like supervise(), on the machine called `name`. Waits while others use it and tries again when the connection
    fails; raises RemoteError when that goes on, and KeyboardInterrupt when `stopped` says so meanwhile."""
    m, failures, said = machine(name), 0, None
    while True:
        try:
            return _once(m, work, job)
        except Busy as exc:
            failures, pause, reason = 0, exc.wait, f"{m.name}: {exc}; waiting"
        except RemoteError as exc:
            if failures == len(RETRY_WAITS):
                raise
            pause, reason = RETRY_WAITS[failures], f"{exc} Trying again"
            failures += 1
        if reason != said:
            log.warning("%s", reason)
            said = reason
        end = time.monotonic() + pause
        while time.monotonic() < end:
            if stopped():
                raise KeyboardInterrupt
            time.sleep(min(1.0, pause))
