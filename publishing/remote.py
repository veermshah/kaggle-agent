"""Load readings from the other computers the agent uses, over SSH.

Settings (config/local.yaml, which git ignores): publish.machines: [{name: DGX Spark, ssh: user@host}]. Only the name
and the readings are ever published. The address, the account and any error text stay here.
"""
from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from publishing.machine import History

log = logging.getLogger("kaggle_agent.publish")

EVERY, AFTER_FAILURE, TIMEOUT = 60.0, 300.0, 20.0
FRESH = 300.0            # an older reading no longer says what the machine is doing
TARGET = re.compile(r"(?:[A-Za-z0-9_][\w.\-]*@)?[A-Za-z0-9][\w.\-]*")   # never starts with "-", so never an ssh option

# Our long jobs there run under scripts/spark_guard.py, and autoresearch folds under autoresearch/host.py. The brackets keep pgrep from finding this very command.
PROBE = """nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
--format=csv,noheader,nounits 2>/dev/null | head -n 1 | sed 's/^/gpu /'
head -n 1 /proc/stat; sleep 1; head -n 1 /proc/stat
awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{print "mem", t, a}' /proc/meminfo
if pgrep -f '[s]park_guard[.]py|[a]utoresearch[.](host|child)' >/dev/null; then echo agent 1; else echo agent 0; fi"""


def ask_over_ssh(target: str) -> str:
    done = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", target, PROBE], stdin=subprocess.DEVNULL,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return done.stdout


def _number(text: str) -> int | None:
    try:
        return round(float(text))
    except (ValueError, OverflowError):    # "[N/A]": the Spark's chip shares the system's memory, for one
        return None


def parse_reading(text: str) -> dict[str, Any]:
    """The probe's output as readings. Raises ValueError on anything else, such as a sign-in message."""
    lines: dict[str, list[str]] = {}
    for line in text.splitlines():
        key, _, rest = line.strip().partition(" ")
        lines.setdefault(key, []).append(rest)
    if not {"cpu", "mem", "agent"} <= set(lines) or len(lines["cpu"]) != 2:
        raise ValueError("not a reading")
    gpu = None
    fields = [f.strip() for f in lines.get("gpu", [""])[0].split(",")]
    if len(fields) == 6:
        name = re.sub(r"[^\w .\-]", "", fields[0])[:80]
        util, used, total, temp, power = map(_number, fields[1:])
        gpu = {"name": name, "util_pct": util, "mem_used_mb": used, "mem_total_mb": total, "temp_c": temp, "power_w": power}
    before, after = ([int(n) for n in row.split()] for row in lines["cpu"])
    spent = [b - a for a, b in zip(before, after)][:8]        # guest time is already inside user time
    idle = spent[3] + (spent[4] if len(spent) > 4 else 0)
    total_kb, free_kb = (int(n) for n in lines["mem"][0].split())
    return {"gpu": gpu, "cpu_pct": round(100 * (1 - idle / sum(spent))) if sum(spent) > 0 else None,
            "ram_pct": round(100 * (1 - free_kb / total_kb)) if total_kb > 0 else None,
            "agent_busy": lines["agent"][0] == "1"}


class _Machine:
    def __init__(self, name: str, target: str, history: History):
        self.name, self.target, self.history = name, target, history
        self.reading: dict[str, Any] | None = None
        self.read_at = self.tried_at = 0.0
        self.failed = False


class RemoteMachines:
    """`snapshot` never touches the network; a background thread does the asking, so a dead link costs nothing."""

    def __init__(self, settings: Any, root: Path, ask: Callable[[str], str] = ask_over_ssh,
                 clock: Callable[[], float] = time.time):
        self.ask, self.clock = ask, clock
        self.machines: list[_Machine] = []
        self._thread: threading.Thread | None = None
        for entry in settings if isinstance(settings, list) else []:
            name, target = (str(entry.get(k) or "").strip() for k in ("name", "ssh")) if isinstance(entry, dict) else ("", "")
            if not name or not TARGET.fullmatch(target):
                log.warning("skipping a publish.machines entry: it needs a name and an ssh target like user@host")
                continue
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            self.machines.append(_Machine(name[:60], target, History(root / f".publish_history_{slug}.json")))

    def refresh(self) -> None:
        for m in self.machines:
            if 0 <= self.clock() - m.tried_at < (AFTER_FAILURE if m.failed else EVERY):
                continue
            m.tried_at = self.clock()
            try:
                reading = parse_reading(self.ask(m.target))
            except Exception as exc:       # out of reach, asleep, or waiting for a person to approve the sign-in
                if not m.failed:
                    log.warning("no reading from %s (%s)", m.name, type(exc).__name__)
                m.failed = True
                continue
            if m.failed:
                log.info("reading %s again", m.name)
            m.reading, m.read_at, m.failed = reading, self.clock(), False
            m.history.add(m.read_at, (reading["gpu"] or {}).get("util_pct"), reading["cpu_pct"])

    def refresh_in_background(self, wait: float = 0.0) -> None:
        if self.machines and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self.refresh, daemon=True, name="remote-machines")
            self._thread.start()
        if wait and self._thread:
            self._thread.join(wait)

    def snapshot(self) -> list[dict[str, Any]]:
        now, out = self.clock(), []
        for m in self.machines:
            online = m.reading is not None and not m.failed and 0 <= now - m.read_at < FRESH
            reading = m.reading or {"gpu": None, "cpu_pct": None, "ram_pct": None, "agent_busy": False}
            out.append({
                "name": m.name, "online": online,
                "read_at": datetime.fromtimestamp(m.read_at, timezone.utc).isoformat(timespec="seconds") if m.reading else None,
                **reading, "agent_busy": online and reading["agent_busy"],
                "history": m.history.recent(now) if m.history.points else [],
            })
        return out
