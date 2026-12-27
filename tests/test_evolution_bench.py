"""The benchmark behind `evolve`: tasks, simulated clock, shared cache, evaluation in processes, comparison."""
import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from agents.base import Proposal
from core.workspace import Workspace
from evolution import bench, cost, tasks
from evolution.bench import Cache, Replay, compare, content_key, evaluate, replay
from evolution.tasks import Recipe, Task, prepare
from models.tabular import FAMILIES

TINY = Task("tiny", "search", 0, 1000.0)
LINEAR = {"kind": "train", "model": "linear", "features": []}


def _tiny(rng, n):
    x = rng.normal(size=(n, 3))
    df = pd.DataFrame(x.round(3), columns=["num_0", "num_1", "num_2"])
    df["cat_0"] = [f"v{c}" for c in rng.integers(0, 4, n)]
    return df, (x[:, 0] + rng.normal(size=n) > 0).astype(int)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setitem(tasks.RECIPES, "tiny", Recipe("search", "roc_auc", 240, _tiny, 500))
    known = {**bench._references(), "tiny:0": {"low": 0.5, "high": 1.0, "data": tasks.summary(TINY)}}
    monkeypatch.setattr(bench, "_references", lambda: known)
    return tmp_path / "bench"


@pytest.fixture
def timed(monkeypatch):
    """Every experiment takes exactly 10 simulated seconds; counts the real runs."""
    ran = []
    real = bench.execute

    def execute(exp_id, tracker):
        ran.append(tracker.get_experiment(exp_id)["spec"])
        return real(exp_id, tracker)

    monkeypatch.setattr(bench, "execute", execute)
    monkeypatch.setattr(cost, "RATES", {})
    monkeypatch.setattr(bench, "overhead", lambda spec: 10.0)
    return ran


def scripted(*rounds):
    """A policy that plays fixed rounds of specs, and records what it was shown."""
    left, seen = [list(r) for r in rounds], []

    def propose(ctx, n):
        seen.append(ctx)
        return [Proposal(s, "because", "test:arm", priority=-i) for i, s in enumerate(left.pop(0) if left else [])]
    propose.seen = seen
    return propose


def linear(c, **extra):
    return {**LINEAR, "params": {"C": c}, **extra}


# Tasks

def test_splits_share_no_problem():
    everything = tasks.tasks()
    assert {s: len(tasks.tasks(s)) for s in tasks.SPLITS} == {"search": 4, "select": 4, "test": 8}
    assert len({t.name for t in everything}) == 16
    makers = [tasks.RECIPES[t.name].make for t in everything]
    assert len({(m.__qualname__, str([c.cell_contents for c in m.__closure__ or ()])) for m in makers}) == 16
    assert [(t.name, t.seed) for t in tasks.tasks("test", (0, 1))[8:]] == [(t.name, 1) for t in tasks.tasks("test")]
    with pytest.raises(ValueError):
        tasks.tasks("train")


def test_generation_repeats_and_seeds_differ():
    first = [f.copy() for f in tasks.generate("ratios", 0)]
    tasks.generate.cache_clear()
    again = tasks.generate("ratios", 0)
    assert all(a.equals(b) for a, b in zip(first, again))
    assert not first[0].equals(tasks.generate("ratios", 1)[0])
    assert len(first[1]) == tasks.N_TEST


def test_prepare_is_idempotent_and_keeps_the_answers_out(home):
    before = dict(os.environ)
    ws = prepare(TINY, home)
    made = ws.config_path.stat().st_mtime_ns
    assert prepare(TINY, home).root == ws.root and ws.config_path.stat().st_mtime_ns == made
    assert dict(os.environ) == before
    assert not list(home.rglob("*solution*")) and not list(home.rglob("source"))
    assert "target" not in pd.read_csv(ws.data_dir / "test.csv").columns
    truth = tasks.hidden_target(TINY, ws.load_config())
    assert len(truth) == 500 and set(truth) == {0, 1}


# Replay

def test_clock_checkpoints_and_budget(home, timed):
    """Four experiments of 10 s in a budget of 35 s: the fourth does not finish and does not count."""
    policy = scripted([linear(1e-4), linear(1.0)], [linear(0.5), linear(0.1)], [linear(0.2)])
    out = replay(policy, replace(TINY, budget_seconds=35.0), home)
    assert out.error is None and out.seed == 0 and out.info["seconds"] == 35.0
    assert [(e["status"], e["at"]) for e in out.experiments] == [("succeeded", 10), ("succeeded", 20),
                                                                 ("succeeded", 30), ("timeout", 35)]
    assert out.experiments[3]["cv"] is None and "budget" in out.experiments[3]["error"]
    assert out.checkpoints["25"] == 0.0                 # nothing had finished after 8.75 s
    assert 0.3 < out.checkpoints["50"] <= 1
    assert out.score == pytest.approx(np.mean(list(out.checkpoints.values())), abs=1e-3)
    assert [e["cv_score"] for e in policy.seen[1].experiments] == [e["cv"] for e in out.experiments[:2]]
    assert policy.seen[0].competition == "benchmark" and policy.seen[0].loop["max_hours"] == pytest.approx(35 / 3600)


def test_the_best_cv_is_submitted_not_the_best_hidden_score(home, timed, monkeypatch):
    asked = []
    monkeypatch.setattr(bench._Run, "hidden_score", lambda self, i, truth, rows=None: asked.append(i) or 0.9)
    out = replay(scripted([linear(1e-4), linear(1.0), linear(1e-3)]), replace(TINY, budget_seconds=40.0), home)
    cv = {e["id"]: e["cv"] for e in out.experiments}
    assert asked[-1] == max(cv, key=cv.get)
    assert "0.9" not in json.dumps(out.experiments)     # hidden scores stay out of the editor's feedback
    assert set(out.experiments[0]) == {"id", "arm", "hypothesis", "spec", "status", "cv", "improved", "seconds", "at",
                                       "error"}


def test_duplicates_and_refused_specs_cost_nothing_and_end_the_replay(home, timed):
    bad = [{"kind": "train", "model": "nope"}, {"kind": "train", "model": "realmlp"},
           {**LINEAR, "features": ["original_target_stats"]}, {"kind": "train", "model": "lgbm", "params":
                                                               {"n_estimators": 10 ** 7}}]
    policy = scripted([LINEAR], [LINEAR, *bad[:2]], bad[2:], [linear(0.3)])
    out = replay(policy, TINY, home)
    assert len(timed) == 1 and len(policy.seen) == 3 and out.info["seconds"] == 10.0
    reasons = [e["error"] for e in out.experiments if e["status"] == "rejected"]
    assert [any(w in r for r in reasons) for w in ("duplicate", "nope", "switched off", "external_data", "n_estimators")
            ] == [True] * 5
    assert out.score > 0


def test_a_failed_experiment_is_reported_and_the_replay_goes_on(home, timed):
    broken = {**LINEAR, "params": {"no_such_option": 1}}
    out = replay(scripted([broken], [LINEAR]), TINY, home)
    assert [e["status"] for e in out.experiments] == ["failed", "succeeded"]
    assert "no_such_option" in out.experiments[0]["error"] and out.info["seconds"] == 20.0 and out.score > 0


def test_a_crashing_policy_scores_zero_with_the_reason(home, timed):
    def propose(ctx, n):
        if ctx.experiments:
            raise KeyError("oops")
        return [Proposal(LINEAR, "h", "a")]
    out = replay(propose, TINY, home)
    assert (out.score, len(out.experiments)) == (0.0, 1) and "KeyError" in out.error
    assert not list((home / "runs").iterdir())


def test_searches_are_limited_by_trials_only(home, timed, monkeypatch):
    monkeypatch.setattr(bench, "MAX_TRIALS", 3)
    spec = {"kind": "tune", "model": "linear", "features": [], "n_trials": 500, "timeout": 1}
    out = replay(scripted([LINEAR], [spec]), TINY, home)
    assert out.experiments[1]["status"] == "succeeded"
    assert (timed[1]["n_trials"], timed[1]["timeout"]) == (3, bench.NO_TIMEOUT)


def test_loop_settings_leave_room_for_searches(home, timed):
    """The policy runner drops a search whose timeout is over 4x the longer of these; none counts as 1800 s."""
    policy = scripted([LINEAR])
    replay(policy, TINY, home)
    loop = policy.seen[0].loop
    assert 4 * max(loop["tune_seconds"], loop["neural_tune_seconds"]) >= max(1800, 4 * loop["tune_seconds"])


def test_cost_follows_the_work_and_not_the_clock(home):
    """Twice the seeds cost about twice as much, and a second run on an empty cache costs exactly the same."""
    lgbm = {"kind": "train", "model": "lgbm", "features": []}
    rounds = [[lgbm, {**lgbm, "n_seeds": 2}, {"kind": "tune", "model": "lgbm", "features": [], "n_trials": 2}]]
    first, second = (replay(scripted(*rounds), TINY, h) for h in (home, home.with_name("other")))
    one, two, tune = [e["seconds"] for e in first.experiments]
    assert [e["seconds"] for e in second.experiments] == [one, two, tune] and second.info["cache_hits"] == 0
    assert one > cost.PER_EXPERIMENT and 1.5 < (two - cost.PER_EXPERIMENT) / (one - cost.PER_EXPERIMENT) < 2.5
    assert tune > one


def test_a_search_that_can_never_fit_is_cut_off(home):
    """It counts as not finished in time, now and from the cache, and only the first of its trials really ran."""
    search = {"kind": "tune", "model": "lgbm", "features": [], "n_trials": 20}
    small = replace(TINY, budget_seconds=1.0)
    first, again = (replay(scripted([search]), small, home) for _ in range(2))
    assert first.experiments == again.experiments and again.info["cache_hits"] == 1 and first.info["wall"] < 10
    assert first.experiments[0]["status"] == "timeout" and first.experiments[0]["cv"] is None and first.score == 0


def test_every_rate_belongs_to_a_unit_of_work():
    params = {"rf": {"n_estimators": 10}, "linear": {}, "catboost": {"depth": 6}, "xgb": {}}
    for name, rates in cost.RATES.items():
        units = cost.work(name, params.get(name, {"num_leaves": 31, "n_estimators": 10}), 1000, 10, 5, 2)
        assert set(rates) <= set(units) and all(np.isfinite(v) and v >= 0 for v in units.values())
    assert cost.fullness(np.arange(300).reshape(100, 3)) == 1 and cost.fullness(np.ones((100, 3))) == 0.01
    fits = {n: (f.fit, f.predict, f.defaults) for n, f in FAMILIES.items()}
    with pytest.raises(RuntimeError), cost.metered():
        assert FAMILIES["catboost"].defaults("binary")["one_hot_max_size"] == cost.ONE_HOT
        raise RuntimeError
    assert fits == {n: (f.fit, f.predict, f.defaults) for n, f in FAMILIES.items()}


# Cache

def test_a_warm_cache_repeats_the_replay_exactly(home, timed):
    def rounds():
        return scripted([linear(0.01), linear(1.0), {"kind": "train", "model": "lgbm", "features": []}],
                        [{"kind": "tune", "model": "linear", "features": [], "n_trials": 3}],
                        [{"kind": "ensemble", "method": "mean", "members": [1, 2, 3]}])
    cold, warm = replay(rounds(), TINY, home), replay(rounds(), TINY, home)
    assert len(timed) == 5 and cold.info["cache_hits"] == 0 and warm.info["cache_hits"] == 5
    assert cold.experiments == warm.experiments and cold.checkpoints == warm.checkpoints
    assert not cold.error and [e["status"] for e in cold.experiments] == ["succeeded"] * 5


def test_ensembles_are_recognised_by_what_is_in_them(home, timed):
    """Same members under other ids: one run, and each replay sees its own ids in the weights."""
    blend = {"kind": "ensemble", "method": "mean", "members": [1, 2]}
    replay(scripted([linear(0.01), linear(1.0)], [blend]), TINY, home)
    policy = scripted([linear(0.3), linear(1.0), linear(0.01)], [{**blend, "members": [2, 3]}], [])
    replay(policy, TINY, home)
    assert len(timed) == 4                              # three linear models and one blend
    assert set(policy.seen[2].experiments[-1]["params"]["weights"]) == {"2", "3"}
    replay(scripted([linear(0.3), linear(1.0)], [blend]), TINY, home)
    assert len(timed) == 5                              # other members under the same ids


def test_a_search_depends_on_where_it_starts():
    spec = {"kind": "tune", "model": "linear", "n_trials": 5, "seed": 1, "timeout": 5}
    key = content_key("d", spec, [], None)
    assert key == content_key("d", {**spec, "timeout": 9}, [], None)
    assert len({key, content_key("d", spec, [], {"C": 1}), content_key("e", spec, [], None),
                content_key("d", {**spec, "n_trials": 6}, [], None)}) == 4


def test_the_first_result_wins_and_damage_is_a_miss(tmp_path):
    cache = Cache(tmp_path)
    assert cache.get("ab12") is None
    cache.put("ab12", {"seconds": 1}, {"oof": np.arange(3)})
    meta, arrays = cache.put("ab12", {"seconds": 2}, {"oof": np.arange(4)})
    assert meta == {"seconds": 1} and len(arrays["oof"]) == 3 and len(list(tmp_path.rglob("*.npz"))) == 1
    cache.path("ab12").write_bytes(b"half a file")
    assert cache.get("ab12") is None
    assert cache.put("ab12", {"seconds": 3}, {})[0] == {"seconds": 3} == cache.get("ab12")[0]


# Evaluation and comparison

FAKES = '''
import os, time
from agents.base import Proposal
LINEAR = {"kind": "train", "model": "linear", "features": []}

class Fake:
    dropped = ["too long"]
    def __init__(self, variant_dir, *, numeric_columns, has_categorical):
        self.how, self.columns = variant_dir.name, numeric_columns
    def __enter__(self): return self
    def __exit__(self, *exc): pass
    def propose(self, ctx, n):
        if self.how == "die": os._exit(3)
        if self.how == "hang": time.sleep(600)
        if self.how == "raise": raise RuntimeError("no idea")
        return [Proposal({**LINEAR, "params": {"alpha": float(len(self.columns))}}, "h", "a")]
'''


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    (tmp_path / "fake_policies.py").write_text(FAKES)
    monkeypatch.syspath_prepend(str(tmp_path))
    return "fake_policies:Fake"


def test_evaluate_in_this_process(home, fakes, tmp_path):
    good, bad = (evaluate(tmp_path / how, [TINY], home, 0, policy=fakes)[0] for how in ("good", "raise"))
    assert "no idea" in bad.error and bad.score == 0 and bad.split == "search"
    assert good.experiments[0]["spec"]["params"] == {"alpha": 3.0} and good.info["dropped"][0] == "too long"


def test_evaluate_survives_dead_and_hung_processes(tmp_path, fakes, monkeypatch):
    todo = [t for t in tasks.tasks("search", (0, 1)) if t.name == "sparse-linear"]
    out = evaluate(tmp_path / "good", todo, tmp_path / "bench", 2, policy=fakes)
    assert [(r.task, r.seed, r.error) for r in out] == [("sparse-linear", 0, None), ("sparse-linear", 1, None)]
    assert all(r.experiments[0]["status"] == "succeeded" and len(r.checkpoints) == 3 for r in out)
    assert "exit code 3" in evaluate(tmp_path / "die", todo[:1], tmp_path / "bench", 1, policy=fakes)[0].error
    monkeypatch.setattr(bench, "WALL_LIMIT", (3.0, 0.0))
    assert "wall-clock" in evaluate(tmp_path / "hang", todo[:1], tmp_path / "bench", 1, policy=fakes)[0].error


def test_evaluate_refuses_a_task_without_a_valid_reference(home, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="no reference"):
        evaluate(tmp_path, [replace(TINY, seed=77)], home, 0)
    monkeypatch.setattr(bench, "_references", lambda: {"tiny:0": {"low": 0, "high": 1, "data": [1.0, 2.0]}})
    with pytest.raises(ValueError, match="out of date"):
        evaluate(tmp_path, [TINY], home, 0)


def test_references_cover_every_task_with_a_clear_gap():
    for task in tasks.tasks(seeds=(0, 1, 2)):
        scale = bench.reference(task)
        assert scale["gap_in_noise"] >= 3, task
        assert bench.normalise(scale["low"], scale) == 0 and bench.normalise(scale["high"], scale) == 1


def _side(**scores):
    return [Replay(k.split("_")[0], "test", v, {}, [], None, int(k.split("_")[1])) for k, v in scores.items()]


def test_compare_is_paired_and_resamples_tasks():
    a, b = _side(x_0=0.5, x_1=0.7, y_0=0.4, z_0=0.9), _side(y_0=0.3, x_1=0.5, x_0=0.4, w_0=0.0)
    out = compare(a, b)
    assert out == compare(list(reversed(a)), b) and out["n"] == 3
    assert out["mean"] == pytest.approx(0.125)
    assert (out["low"], out["high"]) == (pytest.approx(0.1), pytest.approx(0.15))
    same = compare(a, a)
    assert (same["mean"], same["low"], same["high"], same["n"]) == (0, 0, 0, 4)
    with pytest.raises(ValueError):
        compare(a, _side(q_0=1.0))


def test_the_real_workspaces_are_never_touched(home, timed):
    from core.settings import PROJECT_ROOT, load_settings
    before = set((PROJECT_ROOT / "workspaces").iterdir())
    replay(scripted([LINEAR]), TINY, home)
    assert set((PROJECT_ROOT / "workspaces").iterdir()) == before
    assert load_settings()["paths"]["database"].endswith("kaggle_agent.db") and not Workspace("tiny-0").exists()
