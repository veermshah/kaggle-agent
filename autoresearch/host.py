"""The other machine's side of remote.py: runs one fold there, gives way to other users, and cleans up after itself.

Started over SSH by remote.BOOT inside a new folder that already holds this code. Requests come in on stdin and answers go
out on stdout. stdin stays open as a lifeline: when it closes or falls silent, the connection is gone and the fold ends.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import site
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO

import psutil

from autoresearch.supervise import memory, supervise, tail
from scripts.spark_guard import Policy, others_gpu

try:
    import fcntl
except ImportError:             # Windows, in the tests
    fcntl = None

MARK = b"@autoresearch "        # before each answer, since a login script may print things too
RESULTS = ("pred.npy", "reply.json")
SILENCE = 60.0                  # seconds without a sign of life from the other end
LOOK = 10.0                     # seconds between looks at the GPU and the memory
OLD = 3600.0                    # a fold folder this old, while nothing runs, was left by a crash
GPU_GB = 24.0                   # what a pipeline may take on the GPU: here it is the memory everybody shares


def answer(out: BinaryIO, message: dict[str, Any], *data: bytes) -> None:
    out.write(MARK + json.dumps(message).encode() + b"\n" + b"".join(data))
    out.flush()


def read_files(source: BinaryIO, files: list[list[Any]], folder: Path) -> None:
    for name, size, digest in files:
        data = source.read(size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            raise ConnectionError(f"{name} did not arrive whole")
        (folder / name).write_bytes(data)


def parse_cores(text: str | None) -> set[int]:
    """"0-3,8" -> {0, 1, 2, 3, 8}"""
    pairs = [part.partition("-") for part in str(text).split(",")] if text not in (None, "") else []
    return {c for first, _, last in pairs for c in range(int(first), int(last or first) + 1)}


def in_use(gpu: bool, memory_gb: float, policy: Policy) -> str | None:
    """Why not to start now."""
    need = memory_gb + (GPU_GB if gpu else 0) + policy.min_free_gb
    free = psutil.virtual_memory().available / 2**30
    if free < need:
        return f"{free:.0f} GB of memory are free and a fold may need {need:.0f}"
    return "its GPU is in use" if gpu and others_gpu(-1) >= policy.gpu_percent else None


def gpu_memory(pid: int) -> int:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    rows = [line.split(",") for line in out.splitlines()]
    return sum(int(r[1]) for r in rows if len(r) == 2 and r[0].strip() == str(pid) and r[1].strip().isdigit()) * 2**20


class Watch:
    """`check` for supervise: is the connection still there, and does somebody else need the machine?"""

    def __init__(self, source: BinaryIO, gpu: bool, memory_gb: float, policy: Policy):
        self.gpu, self.memory_gb, self.policy = gpu, memory_gb, policy
        self.heard, self.gone, self.looked = time.monotonic(), False, time.monotonic()
        threading.Thread(target=self._listen, args=(source,), daemon=True).start()

    def _listen(self, source: BinaryIO) -> None:
        try:
            while source.read(1):
                self.heard = time.monotonic()
        except (OSError, ValueError):
            pass
        self.gone = True

    def __call__(self, pid: int) -> str | None:
        now = time.monotonic()
        if self.gone or now - self.heard > SILENCE:
            return "lost"
        if now - self.looked < LOOK:
            return None
        action = self.policy.decide(now, others_gpu(pid) if self.gpu else 0, psutil.virtual_memory().available / 2**30)
        self.looked = time.monotonic()
        if action == "stop":        # is it our own doing?
            return "memory" if memory(pid) + gpu_memory(pid) > (self.memory_gb + GPU_GB) * 2**30 else "low memory"
        return "its GPU is in use" if action == "pause" else None


def child_env(work: Path, threads: dict[str, str], gpu: bool) -> dict[str, str]:
    """Nothing of this machine's environment except where programs are, and the work folder as home."""
    keep = ("PATH", "LANG", "SYSTEMROOT", "TEMP", "TMP")
    return {**{k: v for k, v in os.environ.items() if k.upper() in keep}, "HOME": str(work), "USERPROFILE": str(work),
            "PYTHONUSERBASE": site.getuserbase(), **threads, "KAGGLE_AGENT_ROLE": "sandbox", "KAGGLE_AGENT_NO_DOTENV": "1", "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1", **({"AUTORESEARCH_GPU_GB": str(GPU_GB)} if gpu else {"CUDA_VISIBLE_DEVICES": "-1"})}


def serve(folder: Path, source: BinaryIO, out: BinaryIO, lock: Any) -> None:
    job, work = json.loads(source.readline()), folder / "work"
    policy = Policy(min_free_gb=job["min_free_gb"])
    shared = {}
    if fcntl:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return answer(out, {"busy": "another fold is running there"})
        # The child holds the lock too, so if only this process dies nothing starts beside the child.
        shared = {"pass_fds": (lock.fileno(),), "start_new_session": True}
        os.nice(19)
        if parse_cores(job["cores"]):
            os.sched_setaffinity(0, parse_cores(job["cores"]))
    for old in folder.parent.iterdir():
        if old != folder and time.time() - old.stat().st_mtime > OLD:
            shutil.rmtree(old, ignore_errors=True)
    reason = in_use(job["gpu"], job["memory_gb"], policy)
    if reason:
        return answer(out, {"busy": reason})
    answer(out, {"ready": True})
    work.mkdir()
    read_files(source, job["files"], work)
    code, why = supervise(work, folder / "code", child_env(work, job["threads"], job["gpu"]), job["limit"], job["memory_gb"],
                          Watch(source, job["gpu"], job["memory_gb"], policy), **shared)
    wanted = RESULTS if code == 0 else RESULTS[1:] if why is None else ()
    results = [(n, (work / n).read_bytes()) for n in wanted if (work / n).is_file()]
    answer(out, {"code": code, "why": why, "tail": tail(work),
                 "files": [[n, len(d), hashlib.sha256(d).hexdigest()] for n, d in results]}, *(d for _, d in results))


def main(folder: str) -> None:
    def end(*_: object) -> None:
        sys.exit(1)                 # through the finally blocks, which stop the child
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), end)
    path, code = Path(folder), 1
    try:
        with open(path.parent.parent / "lock", "ab") as lock:
            serve(path, sys.stdin.buffer, sys.stdout.buffer, lock)
        code = 0
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    finally:
        os.chdir(path.parent)
        shutil.rmtree(path, ignore_errors=True)
        os._exit(code)              # the listening thread may still sit in a read
