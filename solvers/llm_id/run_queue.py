"""Keep the DGX Spark's GPU busy unattended: learning-rate check, then the readers, then what each adds to the blend.

    cd ~/kaggle-agent-work && . ./env.sh
    nohup setsid python llm/code/solvers/llm_id/run_queue.py > /dev/null 2>&1 < /dev/null &

Safe to start again at any time: finished jobs are skipped, stopped ones continue from their checkpoint, and only one queue
can run. `touch llm/STOP` ends the queue after the current job. Every GPU job runs behind src/spark_guard.py, which pauses it for other
work and may end it when memory is short (exit 75); a job that saved its state and stopped exits with 3. Both are tried again
after ten minutes. A crash is not: the queue notes it and goes on.

Results: one line per job in runs/llm-result-NAME.txt, and runs/llm-queue.log. Standard library only.
"""
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HOME = Path(os.environ.get("LLM_WORK", Path.home() / "kaggle-agent-work"))
TRAIN, POOL = "data/name-that-llm/train.csv", "llm/data/pool.parquet"
RETRY = (3, 75)
MEMORY_GB = 70
LR_TESTS = {"lr_1e-4_1e-4": ("1e-4", "1e-4"), "lr_2e-4_1e-4": ("2e-4", "1e-4"), "lr_1e-4_3e-4": ("1e-4", "3e-4")}
# (name, preset, base). The 8B goes first: it is quick, and its result decides whether the rest is worth the time.
READERS = [("qwen8b", "spark-qwen8b", "Qwen/Qwen3-8B-Base"), ("qwen14b", "spark-qwen14b", "Qwen/Qwen3-14B-Base"),
           ("phi4", "spark-phi4", "microsoft/phi-4"), ("mistral24b", "spark-mistral24b", "mistralai/Mistral-Small-24B-Base-2501")]


def base_path(repo, models_file):
    """Local folder of the pinned download, as recorded by the download script."""
    rows = [json.loads(line) for line in Path(models_file).read_text().splitlines() if line.strip()]
    return [r["path"] for r in rows if r["repo"] == repo][-1]


def best_rates(scores, tests=None):
    """The learning rates whose short run scored best on the unseen train.csv; the tested default when nothing finished."""
    tests = LR_TESTS if tests is None else tests
    done = {n: s for n, s in scores.items() if n in tests and s is not None}
    return tests[max(done, key=done.get)] if done else ("1e-4", "1e-4")


def read_result(name):
    path = HOME / "llm/out" / name / "result.json"
    return json.loads(path.read_text()) if path.exists() else {}


def note(name, **values):
    line = json.dumps({"job": name, "time": datetime.datetime.now().isoformat(timespec="minutes"), **values})
    (HOME / f"runs/llm-result-{name}.txt").write_text(line + "\n")
    with open(HOME / "runs/llm-queue.log", "a") as f:
        f.write(line + "\n")


def guarded(name, args, gpu=True, tries=60, wait=600, cores="0-2"):
    """Run one job behind the guard until it ends for good. Returns its exit code."""
    env = {**os.environ, "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "3", "PYTHONPATH": str(HOME / "llm/code"), "HF_HUB_OFFLINE": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    cmd = [sys.executable, "src/spark_guard.py", "--log", f"runs/llm-{name}.log"] + ([] if gpu else ["--cpu-only"]) + ["--"]
    code = 0
    for _ in range(tries):
        if (HOME / "llm/STOP").exists():
            raise SystemExit("llm/STOP exists")
        code = subprocess.run(cmd + ["taskset", "-c", cores, sys.executable, "-m"] + args, cwd=HOME, env=env).returncode
        if code not in RETRY:
            break
        time.sleep(wait)
    return code


def reader_args(preset, base, out, lr, head_lr, *more):
    return ["solvers.llm_id.reader", "run", "--preset", preset, "--base", base, "--train", TRAIN, "--pool", POOL, "--out", f"llm/out/{out}",
            "--memory-gb", str(MEMORY_GB), *more, "--set", f"lr={lr}", f"head_lr={head_lr}"]


def stylometry():
    """Stylometry and the pool n-grams, for the blends. About an hour, once."""
    report = Path("llm/out/base/report.json")
    if not report.exists():
        code = guarded("base", ["solvers.llm_id.baseline", "cv", "--train", TRAIN, "--out", "llm/out/base", "--pool", POOL, "--pool-per-model", "4000",
                                "--threads", "1"], gpu=False, cores="3")
        note("base", exit=code, blend=json.loads(report.read_text())["blend"] if report.exists() else None)


def main():
    import fcntl

    os.chdir(HOME)
    lock = open("llm/queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("a queue is already running")
    models, small = "llm/models.jsonl", "Qwen/Qwen3-8B-Base"

    cpu = threading.Thread(target=stylometry, daemon=True)       # on the fourth core, so the GPU does not wait for it
    cpu.start()

    chosen = Path("llm/rates.json")              # fixed once, so a restarted queue continues the same runs
    if not chosen.exists():
        for name, (lr, head) in LR_TESTS.items():
            if read_result(name).get("stage1") is None:
                code = guarded(name, reader_args("spark-qwen8b", base_path(small, models), name, lr, head, "--only-folds", "--no-final") + ["max_packs=480"])
                note(name, exit=code, **read_result(name))
        chosen.write_text(json.dumps(best_rates({n: read_result(n).get("stage1") for n in LR_TESTS})))
        note("rates", chosen=json.loads(chosen.read_text()))
    lr, head = json.loads(chosen.read_text())

    finished = []
    for name, preset, repo in READERS:
        out, t0 = Path("llm/out") / name, time.time()
        if not (read_result(name).get("oof") and (out / "final/meta.json").exists()):
            code = guarded(name, reader_args(preset, base_path(repo, models), name, lr, head))
            note(name, exit=code, hours=round((time.time() - t0) / 3600, 2), **read_result(name))
        if not read_result(name).get("oof"):
            continue
        finished += [str(f) for f in sorted(out.glob("*_*.npz"))]
        cpu.join()
        if Path("llm/out/base/oof.npz").exists():
            blend = f"blend_{len(finished)}"
            Path(f"llm/out/{blend}").mkdir(exist_ok=True)
            Path(f"llm/out/{blend}/oof.npz").write_bytes(Path("llm/out/base/oof.npz").read_bytes())
            code = guarded(blend, ["solvers.llm_id.baseline", "cv", "--train", TRAIN, "--out", f"llm/out/{blend}", "--reuse", "--extra", *finished], gpu=False)
            report = Path(f"llm/out/{blend}/report.json")
            rep = json.loads(report.read_text()) if report.exists() else {}
            note(blend, exit=code, readers=[Path(f).stem for f in finished], **{k: rep.get(k) for k in ("blend", "blend_ci95", "members", "weights")})
        if "verify" not in read_result(name):
            code = guarded(f"verify_{name}", ["solvers.llm_id.reader", "verify", "--train", TRAIN, "--out", str(out), "--base", base_path(repo, models),
                                              "--memory-gb", str(MEMORY_GB)], tries=3)
            note(f"verify_{name}", exit=code, **read_result(name).get("verify", {}))
    note("queue", state="done")


if __name__ == "__main__":
    main()
