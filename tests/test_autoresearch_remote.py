"""Autoresearch folds on another machine. A small program stands in for ssh and runs the real other end on this one."""
import json
import re
import sys
import time

import numpy as np
import psutil
import pytest
import yaml

import main
from autoresearch import host, loop, remote
from autoresearch.loop import Lab
from autoresearch.remote import Busy, Machine, RemoteError
from autoresearch.runner import Options, PipelineError, _threads_env, _write_fold, run_fold
from core.settings import CONFIG_DIR
from experiments.trainer import load_context
from publishing.remote import PROBE
from scripts.spark_guard import Policy
from tests.test_autoresearch import LINEAR, MEAN, N, Script, body

THERE = Options(seconds=60, threads=2, memory_gb=1.0, on="spark")
FAKE_SSH = '''"""ssh OPTIONS... TARGET COMMAND: runs COMMAND in the folder `there`. plan.txt has one word per call, "run" by default."""
import os, shlex, subprocess, sys, threading, time
from pathlib import Path
here = Path(__file__).parent
plan = (here / "plan.txt").read_text().split() if (here / "plan.txt").exists() else []
(here / "plan.txt").write_text(" ".join(plan[1:]))
mode = plan[0] if plan else "run"
with open(here / "calls.txt", "a") as f:
    f.write(mode + "\\n")
if mode == "refuse":
    sys.exit("ssh: connect to host 10.9.8.7 port 22: someone, visit https://login.tailscale.com/a/secret")
(here / "there").mkdir(exist_ok=True)
proc = subprocess.Popen(shlex.split(sys.argv[-1]), cwd=here / "there", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        env={**os.environ, "SOME_SETTING": "of the other machine"})
print("Welcome to the other machine", flush=True)

def relay():
    while data := sys.stdin.buffer.read1(65536):
        proc.stdin.write(data)
        proc.stdin.flush()
    proc.stdin.close()
threading.Thread(target=relay, daemon=True).start()
while data := proc.stdout.read1(65536):
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()
    if mode == "drop":
        time.sleep(6)
        os._exit(255)
os._exit(proc.wait())
'''


@pytest.fixture
def ssh(tmp_path, monkeypatch):
    here = tmp_path / "ssh"
    here.mkdir()
    (here / "fake_ssh.py").write_text(FAKE_SSH)
    monkeypatch.setattr(remote, "SSH", [sys.executable, str(here / "fake_ssh.py")])
    monkeypatch.setattr(remote, "machine", lambda name: Machine("The Box", "someone@10.9.8.7", "auto", sys.executable))
    monkeypatch.setattr(remote, "RETRY_WAITS", (0.01, 0.01))
    monkeypatch.setattr(remote, "MIN_FREE_GB", 0.5)          # this may be a small machine
    return here


def calls(ssh):
    return (ssh / "calls.txt").read_text().split()


def leftovers(ssh):
    return list((ssh / "there" / "auto" / "folds").iterdir())


def running(ssh):
    return [p.pid for p in psutil.process_iter(["cmdline"]) if "autoresearch.child" in (p.info["cmdline"] or ())
            and any(str(ssh) in part for part in p.info["cmdline"])]


def test_a_fold_there_gives_the_same_answer_as_here(make_comp, ssh, tmp_path):
    ctx = load_context(make_comp("binary"))
    there = run_fold(ctx, LINEAR.encode(), tmp_path / "w", 0, THERE)
    here = run_fold(ctx, LINEAR.encode(), tmp_path / "w", 0, Options(seconds=60, threads=2))
    for a, b in zip(there[:4], here[:4]):
        assert np.allclose(a, b)
    assert leftovers(ssh) == [] and calls(ssh) == ["run"]


def test_only_the_work_folder_and_code_go_over(make_comp, ssh, tmp_path, monkeypatch):
    """What is sent is recorded at the pipe: the code zip, one line with the job, and the files of the work folder."""
    import io
    import zipfile
    monkeypatch.setenv("KAGGLE_API_TOKEN", "very-secret")
    names = zipfile.ZipFile(io.BytesIO(remote.code())).namelist()
    assert "autoresearch/child.py" in names and "autoresearch/host.py" in names and "scripts/spark_guard.py" in names
    assert all(re.fullmatch(r"[\w/]+\.py", n) for n in names) and len(names) < 60
    ctx, sent = load_context(make_comp("binary", N)), []
    real = remote.subprocess.Popen

    class Recorder:
        def __init__(self, pipe):
            self.pipe = pipe

        def write(self, data):
            sent.append(data)
            return self.pipe.write(data)

        def __getattr__(self, name):
            return getattr(self.pipe, name)

    def popen(*args, **kwargs):
        proc = real(*args, **kwargs)
        proc.stdin = Recorder(proc.stdin)
        return proc
    _write_fold(ctx, MEAN.encode(), tmp_path / "w", 0, THERE)
    job = {"limit": 60, "memory_gb": 1.0, "gpu": False, "threads": _threads_env(THERE)}
    monkeypatch.setattr(remote.subprocess, "Popen", popen)
    assert remote.run_child("spark", tmp_path / "w", job, lambda: False)[:2] == (0, None)
    files = [d for d in sent if d != b"\n"]
    line = json.loads(files[1])
    assert files[0] == remote.code() and set(line) == {*job, "min_free_gb", "cores", "files"}
    assert sorted(f[0] for f in line["files"]) == ["X.parquet", "X_new.parquet", "info.json", "pipeline.py", "y.npy"]
    assert files[2:] == [(tmp_path / "w" / f[0]).read_bytes() for f in line["files"]]
    assert b"very-secret" not in b"".join(sent)


def test_the_child_there_gets_none_of_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SOME_TOKEN", "x")
    monkeypatch.setenv("SSH_AUTH_SOCK", "x")
    env = host.child_env(tmp_path, {"OMP_NUM_THREADS": "2"}, gpu=False)
    assert not {"SOME_TOKEN", "SSH_AUTH_SOCK"} & set(env) and env["HOME"] == str(tmp_path) and env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert "CUDA_VISIBLE_DEVICES" not in host.child_env(tmp_path, {}, gpu=True)


def test_errors_and_limits_of_the_pipeline_are_the_same_there(make_comp, ssh, tmp_path, monkeypatch):
    ctx = load_context(make_comp("binary"))
    with pytest.raises(PipelineError, match="ZeroDivisionError"):
        run_fold(ctx, body("return 1 / 0"), tmp_path / "w", 0, THERE)
    big = body("x = np.ones(250_000_000)\nwhile data.time_left() > 0:\n    x[0] += 1\nreturn np.zeros(len(data.X_new))")
    with pytest.raises(PipelineError, match="memory"):
        run_fold(ctx, big, tmp_path / "w", 0, THERE)
    monkeypatch.setattr("autoresearch.runner.GRACE", 8.0)
    with pytest.raises(PipelineError, match="time_left"):
        run_fold(ctx, body("while True:\n    pass"), tmp_path / "w", 0, Options(seconds=1, threads=2, memory_gb=1.0, on="spark"))
    assert calls(ssh) == ["run"] * 3 and leftovers(ssh) == [] and running(ssh) == []      # no retry: it is the pipeline's fault


def test_a_lost_connection_ends_the_child_and_the_fold_is_tried_again(make_comp, ssh, tmp_path):
    ctx = load_context(make_comp("binary"))
    slow = body("while data.time_left() > 50:\n    pass\nreturn np.full(len(data.X_new), 0.5)")
    (ssh / "plan.txt").write_text("refuse drop")
    assert (run_fold(ctx, slow, tmp_path / "w", 0, THERE)[1] == 0.5).all()
    assert calls(ssh) == ["refuse", "drop", "run"]
    end = time.time() + 20
    while (leftovers(ssh) or running(ssh)) and time.time() < end:
        time.sleep(0.5)
    assert leftovers(ssh) == [] and running(ssh) == []


def test_a_machine_out_of_reach_is_a_clear_error_without_its_address(make_comp, ssh, tmp_path):
    (ssh / "plan.txt").write_text("refuse " * 9)
    with pytest.raises(RemoteError, match="The Box.*sign-in") as err:
        run_fold(load_context(make_comp("binary")), MEAN.encode(), tmp_path / "w", 0, THERE)
    assert len(calls(ssh)) == 3 and not re.search("someone|10.9.8.7|https|secret", str(err.value))


def test_waiting_for_a_busy_machine_ends_with_the_stop_file(ssh, tmp_path, monkeypatch):
    tries = []

    def once(*args):
        tries.append(1)
        raise Busy("its GPU is in use", 0.01)
    monkeypatch.setattr(remote, "_once", once)
    with pytest.raises(KeyboardInterrupt):
        remote.run_child("spark", tmp_path, {}, lambda: len(tries) > 3)
    assert len(tries) == 4


def test_a_fold_starts_only_on_an_idle_machine_and_gives_way(monkeypatch):
    use = {"gpu": 0, "free": 100}
    monkeypatch.setattr(host, "others_gpu", lambda session: use["gpu"])
    monkeypatch.setattr(host.psutil, "virtual_memory", lambda: type("M", (), {"available": use["free"] * 2**30}))
    monkeypatch.setattr(host, "gpu_memory", lambda pid: use.get("mine", 0))
    monkeypatch.setattr(host, "LOOK", 0.0)
    assert host.in_use(True, 16, Policy()) is None
    use["gpu"] = 50
    assert "GPU" in host.in_use(True, 16, Policy()) and host.in_use(False, 16, Policy()) is None
    use["free"] = 30
    assert "memory" in host.in_use(True, 16, Policy()) and host.in_use(False, 16, Policy()) is None

    class Open:
        def read(self, n):
            time.sleep(60)
    watch = host.Watch(Open(), True, 16, Policy())
    assert watch(0) is None and watch(0) == "its GPU is in use"       # a single busy look does not count
    use.update(gpu=0, free=5)
    assert watch(0) == "low memory"
    use["mine"] = 60 * 2**30
    assert watch(0) == "memory"
    watch.heard -= host.SILENCE + 1
    assert watch(0) == "lost"


def test_catboost_takes_a_share_of_the_gpu_memory(monkeypatch):
    import catboost
    import torch
    from autoresearch import guards
    seen = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: type("P", (), {"total_memory": 96 * 2**30}))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", seen.append)
    monkeypatch.setattr(catboost.CatBoost, "_fit", catboost.CatBoost._fit)      # undone after the test
    guards.limit_gpu(24)
    X, y = np.arange(20.0).reshape(-1, 1), np.arange(20) % 2
    for given, used in ((None, 0.25), (0.9, 0.25), (0.1, 0.1)):
        model = catboost.CatBoostClassifier(iterations=1, verbose=0, allow_writing_files=False, gpu_ram_part=given).fit(X, y)
        assert model._get_canonized_params()["gpu_ram_part"] == used       # what training reads
    assert seen == [0.25]


def test_cores_and_machines_come_from_the_settings(monkeypatch):
    assert host.parse_cores("0-3,8") == {0, 1, 2, 3, 8} and host.parse_cores(None) == set()
    settings = {"publish": {"machines": [{"name": "Big DGX Spark", "ssh": "a@b"}, {"name": "Laptop", "ssh": "c@d"}]},
                "autoresearch": {"remote": {"folder": "x/y/", "python": "p", "cores": "0-3"}}}
    monkeypatch.setattr(remote, "load_settings", lambda: settings)
    assert remote.machine("spark") == Machine("Big DGX Spark", "a@b", "x/y", "p", "0-3")
    for name in ("moon", "p"):          # none, and two
        with pytest.raises(ValueError, match="config/local.yaml"):
            remote.machine(name)
    defaults = yaml.safe_load((CONFIG_DIR / "defaults.yaml").read_text())["autoresearch"]["remote"]
    assert set(defaults) == {"folder", "python", "cores"} and defaults["cores"] is None


def test_an_unknown_machine_is_refused_before_anything_is_paid_for(make_comp):
    code, out = main.run(["autoresearch", "run", "-c", make_comp("binary").slug, "--on", "spark"])
    assert code == 1 and "publish.machines" in out["error"]


def test_the_site_shows_the_machine_as_busy():
    pattern = re.search(r"pgrep -f '(.*?)'", PROBE).group(1)
    assert re.search(pattern, "python -m autoresearch.child /x") and re.search(pattern, remote.BOOT.replace("\n", " "))
    assert re.search(pattern, "python3 spark_guard.py --log x") and not re.search(pattern, PROBE)


# Loop

@pytest.fixture
def lab(make_comp):
    lab = Lab(make_comp("binary"))
    lab.root.mkdir()
    (lab.root / "pipeline.py").write_text(MEAN, encoding="utf-8")
    return lab


def test_an_attempt_survives_a_machine_that_is_gone(lab, ssh):
    loop.run(lab.ws, Options(seconds=60, threads=2, memory_gb=1.0), 0, editor=Script())
    (ssh / "plan.txt").write_text("run " * 6 + "refuse refuse refuse")     # the best again on 5 folds, then the new one
    out = loop.run(lab.ws, THERE, 3, editor=Script(LINEAR))                 # where it runs may change
    assert "The Box" in out["stopped"] and "kept" in out["stopped"] and len(lab.attempts()) == 2 and out["cost"] == 0.5
    assert lab.settings["options"]["on"] == "spark" and lab.waiting.exists()
    script = Script()
    out = loop.run(lab.ws, Options(seconds=60, threads=2, memory_gb=1.0), 1, editor=script)
    kept = lab.attempts()[3]
    assert out["kept"] == [3] and script.errors == [] and out["cost"] == 0      # no new session was needed
    assert kept["summary"] == "idea 1" and kept["cost"] == 0.5 and not lab.waiting.exists()
    assert (lab.attempt(3) / "pipeline.py").read_text() == LINEAR


def test_a_stopped_attempt_is_scored_first_next_time_and_can_still_be_repaired(lab, monkeypatch):
    here = Options(seconds=60, threads=2)
    loop.run(lab.ws, here, 0, editor=Script())
    real = loop.evaluate

    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(loop, "evaluate", interrupt)
    assert loop.run(lab.ws, here, 1, editor=Script(body("return 1 / 0").decode()))["stopped"] == "interrupted"
    monkeypatch.setattr(loop, "evaluate", real)
    script = Script(LINEAR)
    assert loop.run(lab.ws, here, 1, editor=script)["kept"] == [1]
    assert len(script.errors) == 1 and "ZeroDivisionError" in script.errors[0] and lab.attempts()[1]["cost"] == 1.0


def test_on_another_machine_the_best_is_scored_again_before_anything_is_compared(lab, monkeypatch):
    here, there = Options(seconds=60, threads=2), Options(seconds=60, threads=2, on="spark")
    loop.run(lab.ws, here, 0, editor=Script())
    lab.waiting.write_text(json.dumps({"parent": 0, "source": LINEAR, "summary": "saved", "cost": 1.0}), encoding="utf-8")
    real, asked = loop.evaluate, []

    def evaluate(ctx, source, work, options, *rest):
        asked.append(options.on)
        return real(ctx, source, work, here, *rest)
    monkeypatch.setattr(loop, "evaluate", evaluate)
    out = loop.run(lab.ws, there, 1, editor=Script())
    again, saved = lab.attempts()[1:]
    assert asked == ["spark"] * 2 and out["kept"] == [2] and (again["parent"], again["status"], again["on"]) == (0, "kept", "spark")
    assert (saved["parent"], saved["summary"], saved["cost"]) == (1, "saved", 1.0) and not lab.waiting.exists()
    loop.run(lab.ws, there, 0, editor=Script())
    assert len(lab.attempts()) == 3


@pytest.mark.parametrize("error, message", [(PipelineError("no cuda"), "does not run on spark"), (remote.RemoteError("gone"), "gone")])
def test_a_machine_that_cannot_score_the_best_costs_no_session(error, message, lab, monkeypatch):
    loop.run(lab.ws, Options(seconds=60, threads=2), 0, editor=Script())

    def fail(*args):
        raise error
    monkeypatch.setattr(loop, "evaluate", fail)
    script = Script(LINEAR)
    assert message in loop.run(lab.ws, Options(seconds=60, threads=2, on="spark"), 1, editor=script)["stopped"]
    assert not script.errors and len(lab.attempts()) == 1


def test_the_local_gpu_lock_is_not_taken_for_work_elsewhere(lab, monkeypatch):
    from core.settings import workspaces_root
    with loop._gpu(lab, Options(gpu=True, on="spark")):
        assert not (workspaces_root() / ".gpu.lock").exists()
    with loop._gpu(lab, Options(gpu=True)):
        assert (workspaces_root() / ".gpu.lock").exists()
