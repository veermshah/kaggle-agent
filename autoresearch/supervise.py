"""Run one child and stop it at its limits, on this machine (runner.py) or on another one (host.py).

Only light imports: the whole of it is sent to the other machine."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import psutil

from core.proc import kill_tree


def memory(pid: int) -> int:
    """Of the process and its children: a venv's python.exe on Windows only starts the real one."""
    total = 0
    try:
        proc = psutil.Process(pid)
        for p in [proc, *proc.children(recursive=True)]:
            total += p.memory_info().rss
    except psutil.Error:
        pass
    return total


def supervise(work: Path, repo: Path, env: dict[str, str], limit: float, memory_gb: float,
              check: Callable[[int], str | None] = lambda pid: None, **popen) -> tuple[int | None, str | None]:
    """(exit code, None) or (None, why it was stopped): "time", "memory" or what `check` said."""
    started = time.monotonic()
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    with open(work / "output.txt", "wb") as output:
        proc = subprocess.Popen([sys.executable, "-m", "autoresearch.child", str(work)], cwd=repo, env=env,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=output, creationflags=flags, **popen)
        try:
            while True:
                try:
                    return proc.wait(timeout=1.0), None
                except subprocess.TimeoutExpired:
                    pass
                why = "time" if time.monotonic() - started > limit else \
                    "memory" if memory(proc.pid) > memory_gb * 2**30 else check(proc.pid)
                if why:
                    return None, why
        finally:
            if proc.poll() is None:
                kill_tree(proc.pid)
                proc.wait(timeout=30)


def tail(work: Path) -> str:
    return (work / "output.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
