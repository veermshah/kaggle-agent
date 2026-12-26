"""GPU/CPU readings and the short history behind the site's activity chart."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from core.resources import _nvml, gpu_info


def _gpu_power(index: int) -> int | None:
    nv = _nvml()
    try:
        return round(nv.nvmlDeviceGetPowerUsage(nv.nvmlDeviceGetHandleByIndex(index)) / 1000) if nv else None
    except Exception:  # not every card or driver reports power
        return None


def sample_machine(interval: float | None = None) -> dict[str, Any]:
    """Current load. With interval=None the CPU figure is the average since the previous call."""
    try:
        gpus = gpu_info()
    except Exception:  # NVML errors out while a driver is being reset or updated
        gpus = []
    gpu = None
    if gpus:
        g = gpus[0]
        gpu = {"name": g["name"], "util_pct": g["utilization_pct"], "mem_used_mb": g["memory_used_mb"],
               "mem_total_mb": g["memory_total_mb"], "temp_c": g["temperature_c"], "power_w": _gpu_power(g["index"])}
    return {"gpu": gpu, "cpu_pct": round(psutil.cpu_percent(interval)), "ram_pct": round(psutil.virtual_memory().percent)}


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


class History:
    """Up to 90 {t, gpu, cpu} points at least 20 s apart, each the average of the samples since the last one."""

    LIMIT, SPACING, MAX_AGE = 90, 20.0, 3600.0

    def __init__(self, path: Path):
        self.path = path
        self.points: list[dict[str, Any]] = []
        self._pending: list[tuple[int | None, int | None]] = []
        saved = read_json(path)
        for p in saved if isinstance(saved, list) else []:
            try:
                self.points.append({"t": datetime.fromisoformat(p["t"]).isoformat(timespec="seconds"),
                                    "gpu": p["gpu"], "cpu": p["cpu"]})
            except (KeyError, TypeError, ValueError):
                continue

    def add(self, now: float, gpu: int | None, cpu: int | None) -> None:
        self._pending.append((gpu, cpu))
        if self.points and 0 <= now - self._time(self.points[-1]) < self.SPACING:
            return
        averages = []
        for values in zip(*self._pending):
            known = [v for v in values if v is not None]
            averages.append(round(sum(known) / len(known)) if known else None)
        self._pending = []
        stamp = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")
        self.points.append({"t": stamp, "gpu": averages[0], "cpu": averages[1]})
        self.points = self.recent(now)
        try:
            write_json(self.path, self.points)
        except OSError:
            pass   # a chart that forgets on restart is better than a publisher that stops

    def recent(self, now: float) -> list[dict[str, Any]]:
        return [p for p in self.points if 0 <= now - self._time(p) <= self.MAX_AGE or p is self.points[-1]][-self.LIMIT:]

    @staticmethod
    def _time(point: dict[str, Any]) -> float:
        return datetime.fromisoformat(point["t"]).timestamp()
