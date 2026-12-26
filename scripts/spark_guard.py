"""Run a long job on a machine that somebody else also uses, and give way to them.

    python3 spark_guard.py --log run.log -- COMMAND ARGS...

The job runs at the lowest CPU priority, so other programs get the CPU first without any help from here. The GPU and
memory have no such priorities, so every few seconds this looks at them:

* another program is computing on the GPU: the job is paused (SIGSTOP), and resumed once the GPU has been quiet for a while;
* the machine is running out of memory: the job is asked to end (SIGTERM), because a paused job keeps its memory.
  The exit code is then 75 ("try again later"); jobs run this way must be able to continue from a checkpoint.

Linux only, standard library only, so it can be copied to the machine as a single file.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

TRY_LATER = 75


def parse_pmon(text: str) -> dict[int, int]:
    """`nvidia-smi pmon -c 1 -s u` -> {pid: percent of the GPU's compute time}. '-' means no use was measured."""
    use: dict[int, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if line.startswith("#") or len(parts) < 4 or not parts[1].isdigit():
            continue
        use[int(parts[1])] = max(use.get(int(parts[1]), 0), int(parts[3]) if parts[3].isdigit() else 0)
    return use


def parse_available_gb(meminfo: str) -> float:
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    raise ValueError("no MemAvailable in /proc/meminfo")


@dataclass
class Policy:
    """Decides what to do from what was seen. Pausing takes two busy looks in a row, so a desktop redraw does not
    count; resuming takes a longer quiet spell, so the job does not squeeze between the steps of somebody's run."""
    gpu_percent: int = 15
    min_free_gb: float = 10.0
    quiet_seconds: float = 300.0
    paused: bool = False
    busy_looks: int = 0
    quiet_since: float | None = None

    def decide(self, now: float, others_gpu: int, free_gb: float) -> str | None:
        if free_gb < self.min_free_gb:
            return "stop"
        if others_gpu >= self.gpu_percent:
            self.busy_looks, self.quiet_since = self.busy_looks + 1, None
            if not self.paused and self.busy_looks >= 2:
                self.paused = True
                return "pause"
            return None
        self.busy_looks = 0
        if self.paused:
            self.quiet_since = now if self.quiet_since is None else self.quiet_since
            if now - self.quiet_since >= self.quiet_seconds:
                self.paused, self.quiet_since = False, None
                return "resume"
        return None


def _others_gpu(session: int) -> int:
    """GPU use of the busiest program outside our job. Unknown counts as busy: better to wait than to get in the way."""
    try:
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "u"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return 100
    if out.returncode != 0:
        return 100
    worst = 0
    for pid, percent in parse_pmon(out.stdout).items():
        try:
            if os.getsid(pid) == session:
                continue
        except OSError:                     # it ended meanwhile
            continue
        worst = max(worst, percent)
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", required=True)
    ap.add_argument("--every", type=float, default=10.0)
    ap.add_argument("--quiet-seconds", type=float, default=300.0)
    ap.add_argument("--min-free-gb", type=float, default=10.0)
    ap.add_argument("--cpu-only", action="store_true", help="the job does not use the GPU, so never pause it")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("no command given")
    policy = Policy(min_free_gb=args.min_free_gb, quiet_seconds=args.quiet_seconds)

    with open(args.log, "ab", buffering=0) as log:
        def say(text: str) -> None:
            log.write(f"[guard {time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n".encode())

        if not args.cpu_only:
            while _others_gpu(-1) >= policy.gpu_percent:
                say("the GPU is in use; waiting to start")
                time.sleep(max(args.every, 60.0))
        job = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True, preexec_fn=lambda: os.nice(19))
        say(f"started pid {job.pid}: {' '.join(command)}")

        def send(sig: int) -> None:
            try:
                os.killpg(job.pid, sig)
            except ProcessLookupError:
                pass

        def end(*_: object) -> None:        # ending the guard ends the job; a stopped one must wake up to notice
            send(signal.SIGTERM)
            send(signal.SIGCONT)

        signal.signal(signal.SIGTERM, end)
        signal.signal(signal.SIGINT, end)
        stopped = False
        while job.poll() is None:
            time.sleep(args.every)
            others = 0 if args.cpu_only else _others_gpu(job.pid)
            with open("/proc/meminfo", encoding="ascii") as f:
                free = parse_available_gb(f.read())
            action = None if stopped else policy.decide(time.time(), others, free)
            if action:
                say(f"{action}: others use {others}% of the GPU, {free:.0f} GB of memory available")
            if action == "pause":
                send(signal.SIGSTOP)
            elif action == "resume":
                send(signal.SIGCONT)
            elif action == "stop":
                stopped = True
                end()
        say(f"ended with exit code {job.returncode}")
        return TRY_LATER if stopped else job.returncode if job.returncode >= 0 else 128 - job.returncode


if __name__ == "__main__":
    sys.exit(main())
