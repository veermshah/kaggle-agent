"""Autoresearch: the screen, the isolated child, the keep rule, the loop and the approval gate."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main
from agents.base import build_context
from autoresearch import loop
from autoresearch.child import preload
from autoresearch.editor import PipelineEditor
from autoresearch.loop import START, Lab, ResearchError
from autoresearch.runner import Options, PipelineError, _scored, _write_fold, blend, decide, evaluate, run_fold, verdict
from autoresearch.screen import screen_model
from evaluation.validation import fold_ids, fold_split
from evolution.editor import EditorError
from experiments.service import auto_members
from experiments.trainer import load_context

N = 2200        # enough rows for a holdout set
FAST = Options(seconds=60, threads=2)
HEAD = "import numpy as np\nimport pandas as pd\nfrom sklearn.linear_model import LogisticRegression\n"
MEAN = HEAD + "def fit_predict(data):\n    return np.full(len(data.X_new), data.y.mean())\n"
LINEAR = HEAD + ("def fit_predict(data):\n    c = data.numeric\n    m = data.X[c].median()\n"
                 "    model = LogisticRegression(max_iter=500).fit(data.X[c].fillna(m), data.y)\n"
                 "    return model.predict_proba(data.X_new[c].fillna(m))[:, 1]\n")

NET = """from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW


class Net(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.body(x).squeeze(-1)


def fit_predict(data):
    X = torch.tensor(data.X[data.numeric].fillna(0).to_numpy(np.float32), device=data.device)
    net = Net(X.shape[1]).to(data.device)
    opt = AdamW(net.parameters(), lr=1e-2)
    y = torch.tensor(data.y, dtype=torch.float32, device=data.device)
    for _ in range(3):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(net(X), y).backward()
        opt.step()
    net.train(False)
    with torch.no_grad():
        new = torch.tensor(data.X_new[data.numeric].fillna(0).to_numpy(np.float32), device=data.device)
        return torch.sigmoid(net(new)).cpu().numpy()
"""


def body(text):
    return (HEAD + "def fit_predict(data):\n    " + text.replace("\n", "\n    ") + "\n").encode()


# Screen

def test_the_first_pipeline_and_everyday_model_code_pass():
    assert screen_model((START / "pipeline.py").read_bytes())[1] == []
    assert screen_model(NET.encode())[1] == []


@pytest.mark.parametrize("code", [
    b"import os\ndef fit_predict(data):\n    return 0",
    b"import sklearn\ndef fit_predict(data):\n    return 0",
    b"from sklearn.datasets import fetch_openml\ndef fit_predict(data):\n    return 0",
    b"from lightgbm import Dataset\ndef fit_predict(data):\n    return 0",
    b"import torch\ndef fit_predict(data):\n    return torch.load('x')",
    b"import torch\ndef fit_predict(data):\n    return torch.hub",
    b"import torch.nn as nn\ndef fit_predict(data):\n    return nn.modules",
    b"from torch import serialization\ndef fit_predict(data):\n    return 0",
    b"def fit_predict(data):\n    from torch import nn\n    return 0",
    body("return pd.read_csv('train.csv')"), body("return np.load('y.npy')"), body("return open('y.npy')"),
    body("data.X.to_csv('x')\nreturn 0"), body("return data.X.eval('a')"), body("return data._end"),
    body("return data.X.untyped_storage()"), body("return data.model.save_borders('x')"), body("return data.__dict__"), body("return getattr(data, 'y')"), b"x = 1", b"def fit_predict(",
])
def test_the_screen_refuses(code):
    assert screen_model(code)[1]


# Child

def test_the_child_sees_no_labels_of_the_rows_it_predicts(make_comp, tmp_path):
    ctx = load_context(make_comp("binary", N))
    va, order = _write_fold(ctx, MEAN.encode(), tmp_path / "w", 0, FAST)
    tr, _ = fold_split(ctx.folds, 0, ctx.scheme["strategy"])
    names = {p.name for p in (tmp_path / "w").iterdir()}
    assert names == {"pipeline.py", "X.parquet", "y.npy", "X_new.parquet", "info.json"}
    assert len(np.load(tmp_path / "w" / "y.npy")) == len(tr) and not set(va) & set(tr)
    assert not set(ctx.holdout_idx) & set(tr) and len(ctx.holdout_idx)
    new = pd.read_parquet(tmp_path / "w" / "X_new.parquet")
    assert len(new) == len(va) + len(ctx.holdout_idx) + len(ctx.data.test) and list(order) != sorted(order)
    assert ctx.config["target"] not in new.columns


def test_a_real_pipeline_is_scored_like_any_experiment(make_comp, tmp_path):
    ctx = load_context(make_comp("binary", N))
    out = evaluate(ctx, LINEAR.encode(), tmp_path / "w", FAST)
    result = out["result"]
    seen = ctx.folds >= 0
    assert np.isnan(result.oof[~seen]).all() and not np.isnan(result.oof[seen]).any()
    assert result.cv_score == pytest.approx(ctx.score(ctx.data.y[seen], result.oof[seen])) and result.cv_score > 0.6
    assert len(result.test_pred) == len(ctx.data.test) and result.holdout_score > 0.55     # so the order is undone
    assert not (tmp_path / "w").exists()


@pytest.mark.parametrize("kind", ["multiclass", "regression"])
def test_the_first_pipeline_runs_on_other_targets(kind, make_comp, tmp_path):
    ctx = load_context(make_comp(kind))
    result = evaluate(ctx, (START / "pipeline.py").read_bytes(), tmp_path / "w", FAST)["result"]
    assert np.isfinite(result.cv_score) and len(result.fold_scores) == len(fold_ids(ctx.folds))


@pytest.mark.parametrize("code, message", [
    ("return np.zeros(3)", "shape"),
    ("return np.full(len(data.X_new), np.nan)", "missing"),
    ("return np.full(len(data.X_new), 7.0)", "between 0 and 1"),
    ("return 1 / 0", "ZeroDivisionError"),
])
def test_bad_answers_become_errors_the_editor_can_use(code, message, make_comp, tmp_path):
    with pytest.raises(PipelineError, match=message):
        evaluate(load_context(make_comp("binary")), body(code), tmp_path / "w", FAST)


def test_an_error_deep_in_a_library_names_the_line_of_the_pipeline(make_comp, tmp_path):
    code = MEAN.replace("return ", "LogisticRegression().fit(np.full((len(data.X), 1), np.nan), data.y)\n    return ", 1)
    with pytest.raises(PipelineError, match=r'(?s)NaN.*<pipeline.py>", line \d+, in fit_predict'):
        run_fold(load_context(make_comp("binary")), code.encode(), tmp_path / "w", 0, FAST)


def test_torch_compiles_nothing_on_the_fly(monkeypatch):
    """On Linux that starts a process, which the hook refuses: backward() failed on a DGX Spark."""
    monkeypatch.setenv("TORCH_DISABLE_NATIVE_JIT", "0")
    preload("import torch")
    assert os.environ["TORCH_DISABLE_NATIVE_JIT"] == "1"


def test_a_neural_net_trains(make_comp, tmp_path):
    ctx = load_context(make_comp("binary"))
    pred = run_fold(ctx, NET.encode(), tmp_path / "w", 0, FAST)[1]
    assert len(pred) and pred.std() > 0


GUARDED = HEAD + """from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier


def refused(f):
    try:
        f()
    except Exception as e:
        return "a pipeline may not" in f"{e}"
    return False


def fit_predict(data):
    X, y = data.X[data.numeric].fillna(0), data.y
    g = X.groupby(y)
    c = data.numeric[0]
    checks = [
        lambda: X.agg("to_csv"), lambda: X.agg("_mgr"), lambda: X.agg("ev" + "al", expr="1"), lambda: X[c].agg(["load"]),
        lambda: X.transform({c: "to_numpy"}), lambda: g.agg({c: "to_pickle"}), lambda: g.agg(a=(c, "__class__")),
        lambda: g[c].transform("pipe"), lambda: X.rolling(3).agg("_selected_obj"),
        lambda: CatBoostClassifier(train_dir="x"), lambda: CatBoostClassifier(iterations=1).fit("../a.csv"),
        lambda: XGBClassifier(n_estimators=1).fit(X, y, xgb_model="m.json"),
        lambda: LGBMClassifier(forcedbins_filename="a.json"), lambda: LGBMClassifier(n_estimators=1).fit(X, y, init_model="a.txt"),
        lambda: LGBMClassifier(n_estimators=1).set_params(data="C:/a.csv"),
    ]
    missed = [i for i, f in enumerate(checks) if not refused(f)]
    if missed:
        raise ValueError(f"not refused: {missed}")
    X.agg(["mean", "std"]), g.agg(a=(c, "mean"), b=(c, "max")), g[c].transform("mean"), X.rolling(3).agg("sum")
    p = CatBoostClassifier(iterations=5, verbose=0, allow_writing_files=False, eval_metric="Logloss:hints=skip_train~false",
                           thread_count=2).fit(X, y).predict_proba(data.X_new[X.columns].fillna(0))
    p = p + XGBClassifier(n_estimators=5, n_jobs=2, eval_metric="auc").fit(X, y).predict_proba(data.X_new[X.columns].fillna(0))
    p = p + LGBMClassifier(n_estimators=5, n_jobs=2, verbose=-1).fit(X, y).predict_proba(data.X_new[X.columns].fillna(0))
    return p[:, 1] / 3
"""


def test_strings_do_not_reach_attributes_or_files(make_comp, tmp_path):
    """What passes the screen because it is a string is refused when it runs, and ordinary use still works."""
    assert screen_model(GUARDED.encode())[1] == []
    pred = run_fold(load_context(make_comp("binary")), GUARDED.encode(), tmp_path / "w", 0, FAST)[1]
    assert pred.std() > 0


def test_unnormalised_classes_and_metric_errors_do_not_end_a_run(make_comp, tmp_path):
    ctx = load_context(make_comp("multiclass"))
    code = body("p = np.ones((len(data.X_new), data.n_classes)) * 0.2\np[:, 0] = 0.9\nreturn p")
    pred = run_fold(ctx, code, tmp_path / "w", 0, FAST)[1]
    assert pred.sum(axis=1) == pytest.approx(1)

    def fail():
        raise ValueError(str(list(range(50))))
    with pytest.raises(PipelineError, match="metric refused.*numbers left out"):
        _scored(fail)


def test_memory_of_the_real_process_is_limited(make_comp, tmp_path):
    code = body("x = np.ones(150_000_000)\nwhile data.time_left() > 0:\n    x[0] += 1\nreturn np.zeros(len(data.X_new))")
    with pytest.raises(PipelineError, match="memory"):
        evaluate(load_context(make_comp("binary")), code, tmp_path / "w", Options(seconds=30, threads=2, memory_gb=0.8))


def test_a_child_without_its_parent_ends_itself(make_comp, tmp_path):
    import subprocess
    import sys
    ctx = load_context(make_comp("binary"))
    _write_fold(ctx, body("while True:\n    pass"), tmp_path / "w", 0, FAST)
    info = json.loads((tmp_path / "w" / "info.json").read_text())
    assert info["limit"] > FAST.seconds * 1.5
    (tmp_path / "w" / "info.json").write_text(json.dumps({**info, "limit": 6}))
    done = subprocess.run([sys.executable, "-m", "autoresearch.child", str(tmp_path / "w")], timeout=60, capture_output=True,
                          cwd=Path(main.__file__).parent)
    assert done.returncode != 0 and b"Timeout" in done.stderr


def test_columns_have_one_type_in_all_tables(make_comp, tmp_path):
    ctx = load_context(make_comp("binary"))
    n, m = len(ctx.data.train), len(ctx.data.test)
    ctx.data.train["code"], ctx.data.test["code"] = np.arange(n) % 3, np.where(np.arange(m) == 0, np.nan, 1.0)
    ctx.data.train["mixed"] = pd.Series([1, "X"] * (n // 2), dtype=object, index=ctx.data.train.index)
    ctx.data.test["mixed"] = 1
    _write_fold(ctx, MEAN.encode(), tmp_path / "w", 0, FAST)
    X, X_new = (pd.read_parquet(tmp_path / "w" / f"{f}.parquet") for f in ("X", "X_new"))
    assert (X.dtypes == X_new.dtypes).all() and set(X["code"].astype(str)) >= set(X_new["code"].dropna().astype(str)) >= {"1.0"}
    assert set(X_new["mixed"]) == {"1", "X"}


def test_a_pipeline_that_does_not_end_is_stopped(make_comp, tmp_path, monkeypatch):
    monkeypatch.setattr("autoresearch.runner.GRACE", 8.0)
    with pytest.raises(PipelineError, match="time_left"):
        evaluate(load_context(make_comp("binary")), body("while True:\n    pass"), tmp_path / "w", Options(seconds=1))


def test_the_child_holds_when_the_screen_is_bypassed(make_comp, tmp_path):
    """The hook on its own: labels on disk, other files, processes and sockets stay out of reach."""
    import subprocess
    import sys
    ctx = load_context(make_comp("binary"))
    secret = ctx.ws.data_dir / ctx.config["data"]["train_file"]
    tries = {
        "read": f"open({str(secret)!r}).read()", "list": f"os.listdir({str(ctx.ws.root)!r})",
        "write": f"open({str(tmp_path / 'out.txt')!r}, 'w')", "run": "subprocess.Popen(['whoami'])",
        "shell": "os.system('whoami')", "net": "socket.create_connection(('127.0.0.1', 9))",
        "delete": f"os.remove({str(secret)!r})"}
    if sys.platform != "win32":
        tries["worker"] = "from joblib import Parallel, delayed; Parallel(2, backend='loky')([delayed(abs)(1)] * 2)"
    work = tmp_path / "work"
    work.mkdir()
    script = ("import os, sys, socket, subprocess\nfrom pathlib import Path\nfrom autoresearch.child import harden\n"
              f"harden(Path({str(work)!r}), Path({str(Path(main.__file__).parent)!r}))\nout = []\n")
    for name, code in tries.items():
        script += f"try:\n    {code}\n    out.append({name!r})\nexcept PermissionError as e:\n    assert 'pipeline' in str(e)\n"
    script += f"open({str(work / 'fine.txt')!r}, 'w').close()\nimport colorsys\nprint('ESCAPED', out)\n"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=Path(main.__file__).parent)
    assert "ESCAPED []" in done.stdout, done.stdout + done.stderr
    assert secret.exists() and (work / "fine.txt").exists() and not (tmp_path / "out.txt").exists()


# Keeping

def test_only_a_gain_beyond_the_noise_is_kept():
    old = [0.80, 0.82, 0.78, 0.81, 0.79]
    assert verdict([s + 0.002 for s in old], old, True)["keep"]
    assert not verdict([s - 0.002 for s in old], old, True)["keep"] and verdict([s - 0.002 for s in old], old, False)["keep"]
    assert not verdict(old, old, True)["keep"]
    lucky = [0.83, 0.819, 0.779, 0.809, 0.789]       # one fold makes the mean better
    assert np.mean(lucky) > np.mean(old) and not verdict(lucky, old, True)["keep"]
    assert not verdict([0.81, 0.79, 0.79], [0.80, 0.80, 0.77], True)["keep"]    # three folds: all have to be won


def test_with_a_blend_a_better_model_alone_is_a_step_on_the_way():
    old = {"fold_scores": [0.80, 0.82, 0.78, 0.81, 0.79], "judged": [0.90, 0.91, 0.92, 0.93, 0.94]}

    def new(alone, blend):
        return {"fold_scores": [s + alone for s in old["fold_scores"]], "judged": [s + blend for s in old["judged"]]}
    assert decide(new(-0.1, 0.001), old, True)["kept_for"] == "judged"
    assert decide(new(0.01, 0.0), old, True)["kept_for"] == "alone"
    assert not decide(new(0.01, -0.001), old, True)["keep"] and not decide(new(0.0, 0.0), old, True)["keep"]
    solo = {"fold_scores": old["fold_scores"]}
    solo["judged"] = solo["fold_scores"]
    assert not decide(solo, solo, True)["keep"]


def test_a_hopeless_attempt_stops_early(make_comp, tmp_path):
    ctx = load_context(make_comp("binary"))
    out = evaluate(ctx, MEAN.encode(), tmp_path / "w", FAST, rival=[0.9] * 5)
    assert out["result"] is None and len(out["fold_scores"]) == 2


# Loop

class Script:
    """An editor that writes the given versions, one per call."""

    def __init__(self, *steps):
        self.steps, self.error, self.errors, self.feedback = list(steps), None, [], []

    def edit(self, child, feedback, left):
        self.errors.append(self.error)
        self.feedback.append((feedback / "README.md").read_text(encoding="utf-8"))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if step is not None:
            (child / "pipeline.py").write_text(step, encoding="utf-8")
        with open(child / "notes.md", "a", encoding="utf-8") as f:
            f.write(f"- lesson {len(self.errors)}\n")
        return {"cost": 0.5, "summary": f"idea {len(self.errors)}"}


@pytest.fixture
def lab(make_comp):
    lab = Lab(make_comp("binary", N))
    lab.root.mkdir()
    (lab.root / "pipeline.py").write_text(MEAN, encoding="utf-8")       # a weak start, quick to beat
    return lab


def test_the_loop_keeps_gains_and_goes_back_otherwise(lab, tracker):
    script = Script(LINEAR, MEAN + "# again\n", "import os\n" + MEAN, LINEAR + "# repaired\n")
    out = loop.run(lab.ws, FAST, 3, editor=script)
    attempts = lab.attempts()
    assert [m["status"] for m in attempts] == ["start", "kept", "discarded", "discarded"] and out["kept"] == [1]
    assert attempts[1]["gain"] > 0.1 and attempts[1]["folds_won"] == 5 and "cv_score" not in attempts[2]
    assert script.errors[:3] == [None] * 3 and "'os'" in script.errors[3]       # one chance to fix the third
    assert attempts[3]["cost"] == 1.0 and out["cost"] == 2.0 and lab.best()["id"] == 1
    assert lab.notes.read_text().count("lesson") == 4                           # failures are remembered
    assert (lab.attempt(2) / "pipeline.py").read_text() == MEAN + "# again\n" and not (lab.root / "work").exists()
    assert "| 1 | kept |" in script.feedback[1] and "columns" in script.feedback[0]
    secret = json.loads((lab.attempt(1) / "predictions" / "result.json").read_text())["holdout_score"]
    shown = "".join(script.feedback) + json.dumps(out) + json.dumps(loop.status(lab.ws))
    assert secret is not None and f"{secret:.6f}"[:8] not in shown and "holdout" not in shown
    assert not [e for e in tracker.list_experiments(lab.ws.slug)]               # nothing joins without approval
    with pytest.raises(ResearchError, match="same options"):
        loop.run(lab.ws, Options(seconds=61, threads=2), 1, editor=Script(None))


def test_editor_failures_and_limits_end_a_run(lab):
    out = loop.run(lab.ws, FAST, 9, editor=Script(*[EditorError("not logged in", {"cost": 0.0})] * 3))
    assert "3 times in a row: not logged in" in out["stopped"] and len(lab.attempts()) == 1
    broken = body("return 1 / 0").decode()
    out = loop.run(lab.ws, FAST, 9, editor=Script(broken, broken + "#\n"), max_cost=0.9)
    assert out["stopped"] == "cost limit" and "ZeroDivisionError" in lab.attempts()[1]["error"]
    assert loop.stop(lab.ws)["running"] is False


def test_the_gpu_is_shared_with_the_daemons(lab, monkeypatch):
    from core.proc import PidLock
    from core.settings import workspaces_root
    path, seen = workspaces_root() / ".gpu.lock", []
    real = loop.evaluate
    monkeypatch.setattr("autoresearch.loop.evaluate", lambda *a: seen.append(path.exists()) or real(*a))
    loop.run(lab.ws, FAST, 0, editor=Script())
    loop.run(lab.ws, Options(seconds=60, threads=2, gpu=True), 1, editor=Script(LINEAR))    # may change later
    assert seen == [False, True] and not path.exists() and lab.settings["options"]["gpu"]
    monkeypatch.setattr("autoresearch.loop.GPU_POLL", 0.01)
    monkeypatch.setattr(PidLock, "acquire", lambda self: False if self.path == path else True)
    monkeypatch.setattr("autoresearch.loop.time.sleep", lambda s: (lab.root / "STOP").write_text("x"))
    with pytest.raises(KeyboardInterrupt), loop._gpu(lab, Options(gpu=True)):
        pass


def test_a_lock_that_someone_reads_is_released_a_moment_later(tmp_path, monkeypatch):
    from core.proc import PidLock
    lock, real, tries = PidLock(tmp_path / "x.lock"), Path.unlink, []

    def unlink(self, missing_ok=False):
        tries.append(1)
        if len(tries) < 3:
            raise PermissionError(32, "in use")
        real(self, missing_ok=missing_ok)
    assert lock.acquire()
    monkeypatch.setattr(Path, "unlink", unlink)
    lock.release()
    assert len(tries) == 3 and not lock.path.exists() and not lock.held


def test_an_interrupted_attempt_is_paid_for_and_remembered(lab, monkeypatch):
    loop.run(lab.ws, FAST, 0, editor=Script())

    def interrupt(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr("autoresearch.loop.evaluate", interrupt)
    assert loop.run(lab.ws, FAST, 1, editor=Script(LINEAR))["stopped"] == "interrupted"
    assert loop.status(lab.ws)["cost_24h"] == 0.5 and "lesson" in lab.notes.read_text() and len(lab.attempts()) == 1


def test_a_blend_is_judged_by_what_it_adds(lab, tracker):
    loop.run(lab.ws, FAST, 1, editor=Script(LINEAR))
    base = loop.approve(lab.ws, tracker)["experiment_id"]
    other = Lab(lab.ws)
    other.root = lab.ws.root / "second"     # same competition, its own files
    for name in ("program", "notes", "log"):
        setattr(other, name, other.root / getattr(lab, name).name)
    ctx = load_context(lab.ws)
    oof = evaluate(ctx, MEAN.encode(), other.root / "w", FAST)["result"].oof
    alone = tracker.get_experiment(base)["cv_score"]
    assert blend(ctx, oof, base).cv_score == pytest.approx(alone, abs=0.01)     # a constant adds nothing
    with pytest.raises(ResearchError, match="base-exp"):
        loop._start(other, ctx, Options(objective="blend"))


def test_approval_registers_the_predictions_once(lab, tracker, monkeypatch):
    loop.run(lab.ws, FAST, 1, editor=Script(LINEAR))
    argv = ["autoresearch", "approve", "-c", lab.ws.slug]
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert "interactive terminal" in main.run(argv)[1]["error"] and tracker.list_experiments(lab.ws.slug) == []
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    assert "refused" in main.run(argv)[1]["error"]
    monkeypatch.delenv("KAGGLE_AGENT_ROLE")
    monkeypatch.setattr("builtins.input", lambda prompt: "0")
    assert "did not match" in main.run(argv)[1]["error"]
    monkeypatch.setattr("builtins.input", lambda prompt: "1")
    code, out = main.run(argv)
    assert code == 0 and "holdout" not in json.dumps(out)
    exp = tracker.get_experiment(out["result"]["experiment_id"])
    assert exp["kind"] == "pipeline" and exp["status"] == "succeeded" and exp["holdout_score"] is not None
    assert exp["id"] in auto_members(tracker, lab.ws, 5)
    assert build_context(lab.ws, tracker).experiments == []         # strategies cannot build on code
    assert main.run(argv)[1]["result"]["duplicate"]
    loop.check_base(lab.ws, tracker, exp["id"])
    with pytest.raises(ResearchError, match="not a finished experiment"):
        loop.check_base(lab.ws, tracker, exp["id"] + 1)
    path = lab.attempt(1) / "pipeline.py"
    path.write_text(path.read_text() + "# edited\n")
    assert "changed" in main.run(argv)[1]["error"]


def test_the_session_may_write_two_files_and_run_nothing(lab, tmp_path, monkeypatch):
    monkeypatch.setattr("evolution.editor.shutil.which", lambda name: "claude")
    lab.program.write_text("Try {braces} freely.")
    fields = dict(slug="s", metric="roc_auc", direction="maximize", seconds=60.0, device="cpu", objective="")
    editor = PipelineEditor(fields, lab.program)
    argv = editor.argv(tmp_path)
    assert [a for a in argv if a.startswith("Edit(")] == ["Edit(./pipeline.py)", "Edit(./notes.md)"]
    assert "--restricted" in argv and "Bash" in argv[argv.index("--disallowedTools"):]
    text = editor.prompt(tmp_path, tmp_path, 1)
    assert "Try {braces} freely." in text and "LGBMClassifier" in text and "did not run" not in text
    editor.error = "NameError: {x}"
    assert "NameError: {x}" in editor.prompt(tmp_path, tmp_path, 1)
