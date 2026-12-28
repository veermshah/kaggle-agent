"""Improvement threshold, convergence and the heuristic's supply of ideas."""
from types import SimpleNamespace

import pytest

from agents.base import ResearchContext, build_context, improvement_threshold
from agents.heuristic import HeuristicAgent
from core.settings import load_settings
from experiments.scheduler import Scheduler
from experiments.spec import fingerprint, normalize_spec


def _exp(i, model, cv, *, kind="train", arm=None, features=(), fparams=None, params=None, improved=False, **extra):
    return {"id": i, "kind": kind, "model": model, "status": "succeeded", "fingerprint": f"x{i}", "arm": arm,
            "hypothesis": "h", "features": list(features), "feature_params": fparams or {}, "target_transform": "none",
            "seed": 42, "spec_params": {}, "params": params or {"learning_rate": 0.05, "num_leaves": 31},
            "members": None, "method": None, "calibrate": None, "n_seeds": 1, "use_original": False, "cv_score": cv,
            "cv_std": 0.001, "train_seconds": 30.0, "improved": improved, "best_before": None, "proposed_by": "t",
            "error": None, "top_features": ["boarding", "distance"], "finished_at": f"2026-12-01T00:00:{i:02d}", **extra}


def _ctx(experiments, loop, **extra):
    singles = [e for e in experiments if e["kind"] != "ensemble"]
    by_family = {}
    for e in sorted(singles, key=lambda e: -e["cv_score"]):
        by_family.setdefault(e["model"], e)
    fields = dict(competition="c", task_type="binary", metric="roc_auc", direction="maximize", n_train_rows=500_000,
                  n_features=3, column_types={"numeric": 2, "categorical": 1}, has_datetime=False, has_text=False,
                  target_stats={}, validation={}, experiments=experiments,
                  best=max(experiments, key=lambda e: e["cv_score"]), best_by_family=by_family, queued=0, running=0,
                  loop=loop, cardinality={"distance": 3400, "boarding": 6, "class": 3})
    return ResearchContext(**{**fields, **extra})


@pytest.fixture
def loop(home):
    return dict(load_settings()["loop"])


@pytest.fixture
def baselines():
    return [_exp(i, m, cv, arm=f"baseline:{m}") for i, (m, cv) in enumerate(
        [("lgbm", 0.959), ("xgb", 0.958), ("catboost", 0.957), ("linear", 0.92), ("extratrees", 0.94), ("rf", 0.94)])]


def test_auto_threshold_uses_paired_fold_noise(loop):
    folds = [0.9590, 0.9600, 0.9580, 0.9610, 0.9595]                       # hard and easy folds: std 0.001
    best = {"cv_score": 0.9595, "fold_scores": folds}
    steady = {"fold_scores": [f + d for f, d in zip(folds, (3e-5, 4e-5, 3e-5, 5e-5, 4e-5))]}
    noisy = {"fold_scores": [f + d for f, d in zip(folds, (9e-4, -8e-4, 7e-4, -7e-4, 1e-4))]}
    assert improvement_threshold(loop, best, steady) < 3.8e-5              # a consistent +0.00004 is real
    assert improvement_threshold(loop, best, noisy) > 2e-4                 # the same mean from luck is not
    assert improvement_threshold(loop, None, steady) == 0
    # Scale-aware floor, and a fixed number still works per competition.
    assert improvement_threshold(loop, {"cv_score": 30_000.0}, {}) == pytest.approx(0.3)
    assert improvement_threshold({**loop, "min_improvement": 0.0002}, best, steady) == pytest.approx(0.0002)
    assert improvement_threshold({**loop, "min_improvement": 0.0002}, {"cv_score": 100.0}, {}) == pytest.approx(0.02)


def test_context_marks_improvements_per_competition(make_comp, tracker):
    ws = make_comp("binary")
    version = ws.load_validation()["version"]
    for i, cv in enumerate((0.95, 0.95004)):
        tracker.create_experiment(ws.slug, normalize_spec({"model": "lgbm", "seed": i}), fingerprint=str(i),
                                  hypothesis="h", validation_version=version, status="succeeded", cv_score=cv,
                                  fold_scores_json=str([cv - 0.001, cv, cv + 0.001]),
                                  finished_at=f"2026-12-01T0{i}:00:00")
    assert [e["improved"] for e in build_context(ws, tracker).experiments] == [True, True]
    cfg = ws.load_config()
    cfg["loop"] = {"min_improvement": 0.0002}
    ws.save_config(cfg)
    ctx = build_context(ws, tracker)
    assert [e["improved"] for e in ctx.experiments] == [True, False]
    assert ctx.cardinality["cat_a"] >= 2


def test_convergence_only_counts_this_run(make_comp, tracker):
    sched = Scheduler(make_comp("binary"), tracker, propose=False)
    sched.loop["stop_after_no_improvement"] = 3
    flat = [{"status": "succeeded", "improved": False, "finished_at": "2020-01-01T00:00:00+00:00"}] * 10
    assert not sched._converged(SimpleNamespace(experiments=flat))         # an older run's flat stretch
    fresh = [{**e, "finished_at": "2999-01-01T00:00:00+00:00"} for e in flat]
    assert sched._converged(SimpleNamespace(experiments=fresh))
    sched.loop["stop_after_no_improvement"] = 0
    assert not sched._converged(SimpleNamespace(experiments=fresh))


def test_heuristic_proposes_target_encodings_by_cardinality(loop, baselines):
    props = {p.arm: p for p, _ in HeuristicAgent().candidates(_ctx(baselines, loop))}
    assert props["te:lgbm:exact"].spec["feature_params"]["te_columns"] == ["distance"]
    assert {"distance+boarding", "distance+class"} <= set(props["te:lgbm:crossed"].spec["feature_params"]["te_columns"])
    assert "te_pairs" in props["te:lgbm:pairs"].spec["features"]
    assert "te:lgbm:smoothing" not in props                                # nothing encoded yet
    # Once the leader uses an encoding, it is not proposed again; variations of it and other families follow.
    baselines.append(_exp(9, "lgbm", 0.9604, arm="te:lgbm:exact", fparams={"te_columns": ["distance"]}, improved=True))
    props = {p.arm: p for p, _ in HeuristicAgent().candidates(_ctx(baselines, loop))}
    assert "te:lgbm:exact" not in props and props["te:lgbm:smoothing"].spec["feature_params"]["te_stats"] == ["count"]
    assert props["revisit:xgb"].spec["feature_params"]["te_columns"] == ["distance"]
    assert not any(a.startswith("te:") for a in
                   {p.arm for p, _ in HeuristicAgent().candidates(_ctx(baselines, loop, task_type="multiclass"))})


def test_ensembles_are_retried_per_variant_and_never_parked(loop, baselines):
    agent = HeuristicAgent()

    def ensemble_arms(exps):
        return {p.arm for p in agent.propose(_ctx(exps, loop), 50) if p.spec["kind"] == "ensemble"}
    every = {"ensemble:hill_climb_signed", "ensemble:hill_climb_rank", "stack:linear"}
    assert ensemble_arms(baselines) == every
    # One finished variant does not hold back the others, and comes back once enough new members exist.
    done = [*baselines, _exp(10, "ensemble", 0.96, kind="ensemble", arm="stack:linear")]
    assert ensemble_arms(done) == every - {"stack:linear"}
    more = done + [_exp(11 + i, "lgbm", 0.9591, arm="features:lgbm:x") for i in range(loop["ensemble_every"])]
    assert "stack:linear" in ensemble_arms(more)
    flat = more + [_exp(30 + i, "ensemble", 0.95, kind="ensemble", arm="stack:linear") for i in range(5)]
    assert not {"stack", "ensemble"} & {k.split(":")[0] for k in agent._parked(_ctx(flat, loop), 3)}


@pytest.mark.parametrize("task,metric", [("binary", "roc_auc"), ("binary", "logloss"), ("binary", "accuracy"),
                                         ("multiclass", "logloss"), ("regression", "rmse")])
def test_proposed_ensembles_are_valid_for_the_task(loop, baselines, task, metric):
    from experiments.ensemble import check_ensemble
    from evaluation.metrics import get_metric
    ctx = _ctx(baselines, loop, task_type=task, metric=metric)
    for prop in HeuristicAgent._ensemble_proposals(ctx, baselines[0], 0):
        check_ensemble(SimpleNamespace(metric=get_metric(metric), task=task), normalize_spec(prop.spec, task), [{}, {}])


def test_a_stack_takes_more_members_when_there_are_rows_to_weigh_them(loop, baselines):
    def limits(rows):
        ctx = _ctx(baselines, loop, n_train_rows=rows, outside="bank")
        return {p.arm: p.spec["top_k"] for p in HeuristicAgent._ensemble_proposals(ctx, baselines[0], 0)
                if p.arm.startswith("stack")}
    assert limits(500_000) == {"stack:linear": 120, "stack:outside": 120}
    assert limits(9_000) == {"stack:linear": 60, "stack:outside": 60}


def test_agent_never_runs_out_of_ideas(loop, baselines):
    """Run the agent for many rounds in which nothing helps: it must keep producing new, valid, distinct specs."""
    agent, exps, seen, kinds = HeuristicAgent(["distance"]), list(baselines), set(), set()
    for _ in range(40):
        props = agent.propose(_ctx(exps, loop), 3)
        assert len(props) == 3
        for p in props:
            spec = normalize_spec(p.spec, "binary")
            fp = fingerprint(spec)
            if spec["kind"] != "ensemble":
                assert fp not in seen
            seen.add(fp)
            kinds.add(p.arm if p.arm.startswith("refine") else p.arm.split(":")[0])
            exps.append({**_exp(len(exps) + 100, spec["model"], 0.9, kind=spec["kind"], arm=p.arm), "fingerprint": fp,
                         "features": spec["features"], "feature_params": spec.get("feature_params", {})})
    assert {"refine:neighbour", "refine:subset", "refine:retune", "refine:bag", "te", "tune", "ensemble"} <= kinds


def test_refinements_wait_for_baselines_and_stay_in_the_search_space(loop, baselines):
    agent = HeuristicAgent()
    assert agent.refinements(_ctx(baselines[:1], loop), 3, set()) == []
    params = {"learning_rate": 0.149, "num_leaves": 256, "subsample": 1.0, "n_estimators": 10000}
    top = {**baselines[0], "params": params}
    for i in range(20):
        p = agent._neighbour(_ctx(baselines, loop), top, i).spec["params"]
        assert 0.01 <= p["learning_rate"] <= 0.15 and 8 <= p["num_leaves"] <= 256 and 0.5 <= p["subsample"] <= 1
        assert p["n_estimators"] == 10000


@pytest.mark.parametrize("arm", ["refine:retune", "refine:bag"])
def test_a_long_search_or_seed_bag_runs_once_per_leader(loop, baselines, arm):
    agent, best = HeuristicAgent(), baselines[0]
    others = [_exp(20 + i, e["model"], 0.95, arm=a, parent_id=e["id"])          # the other leaders had theirs
              for i, (e, a) in enumerate((e, a) for e in baselines[1:3] for a in ("refine:retune", "refine:bag"))]

    def proposed(extra):
        exps = [*baselines, *others, *extra]
        return {(p.arm, p.parent_id) for p in agent.refinements(_ctx(exps, loop), 12, set())}
    assert (arm, best["id"]) in proposed([])
    tried = _exp(30, "lgbm", 0.9585, arm=arm, parent_id=best["id"])
    assert arm not in {a for a, _ in proposed([tried])}                          # it did not help: not again
    assert (arm, best["id"]) in proposed([{**tried, "status": "cancelled"}])     # never ran
    assert (arm, 31) in proposed([tried, _exp(31, "lgbm", 0.9601, arm="refine:subset", parent_id=0)])   # new leader
