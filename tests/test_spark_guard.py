"""The rules by which a long job gives way to other users of a machine (scripts/spark_guard.py)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("spark_guard",
                                              Path(__file__).resolve().parents[1] / "scripts" / "spark_guard.py")
guard = importlib.util.module_from_spec(spec)
import sys  # noqa: E402
sys.modules["spark_guard"] = guard
spec.loader.exec_module(guard)

PMON = """# gpu         pid   type     sm    mem    enc    dec    jpg    ofa    command
# Idx           #    C/G      %      %      %      %      %      %    name
    0       2707     G      -      -      -      -      -      -    Xorg
    0       4541     C     37      2      -      -      -      -    python3
    0          -     -      -      -      -      -      -      -    -
"""


def test_reads_gpu_use_per_process():
    assert guard.parse_pmon(PMON) == {2707: 0, 4541: 37}


def test_reads_available_memory():
    assert guard.parse_available_gb("MemTotal: 1 kB\nMemAvailable:   10485760 kB\n") == 10.0
    with pytest.raises(ValueError):
        guard.parse_available_gb("MemTotal: 1 kB\n")


def test_one_busy_look_is_ignored_and_two_pause():
    p = guard.Policy()
    assert [p.decide(t, g, 90) for t, g in ((0, 50), (10, 0), (20, 50), (30, 50), (40, 50))] == \
        [None, None, None, "pause", None]


def test_resumes_only_after_a_quiet_spell():
    p = guard.Policy(quiet_seconds=100, paused=True)
    assert [p.decide(t, g, 90) for t, g in ((0, 0), (90, 0), (95, 60), (100, 0), (190, 0), (200, 0))] == \
        [None, None, None, None, None, "resume"]


def test_low_memory_ends_the_job_even_when_paused():
    assert guard.Policy(paused=True).decide(0, 0, 9.9) == "stop"
    assert guard.Policy().decide(0, 0, 10.0) is None
