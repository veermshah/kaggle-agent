"""Original-dataset augmentation, value-level features, seed bagging and stacking."""
import numpy as np
import pandas as pd
import pytest

from agents.base import build_context
from agents.heuristic import HeuristicAgent
from competitions.mock import create_mock_competition
from competitions.original import register_original, show_original
from experiments import service
from experiments.features import build_features
from experiments.spec import SpecError, fingerprint, normalize_spec
from experiments.trainer import cross_validate, load_context

FAST = {"n_estimators": 60, "learning_rate": 0.1}


@pytest.fixture
def comp_with_original(home, make_comp):
    ws = make_comp("binary")
    orig_src = create_mock_competition(home / "orig" / "o", "binary", n_train=400, n_test=200, seed=0,
                                       original_rows=500)
    orig = pd.read_csv(orig_src.parent / "o-original.csv")
    path = home / "orig.csv"
    orig.rename(columns={"num_0": "Num 0"}).to_csv(path, index=False)   # name differs only in case/space
    out = register_original(ws, file=str(path))
    assert out["registered"]["rows"] == 500
    assert out["registered"]["renamed"] == {"Num 0": "num_0"}
    assert "next_step" in out                                            # external data not yet allowed
    return ws


def _allow_external(ws):
    cfg = ws.load_config()
    cfg["rules"]["external_data"] = "allowed"
    ws.save_config(cfg)


def test_spec_new_fields_and_requirements():
    s = normalize_spec({"model": "lgbm", "use_original": True, "n_seeds": 3})
    assert s["requires"] == ["external_data"] and s["n_seeds"] == 3
    s2 = normalize_spec({"model": "lgbm", "features": ["original_target_stats"]})
    assert "external_data" in s2["requires"]
    # single-seed, no-original specs fingerprint exactly as before the new fields existed
    assert fingerprint(normalize_spec({"model": "lgbm", "n_seeds": 1, "use_original": False})) == \
        fingerprint(normalize_spec({"model": "lgbm"}))
    with pytest.raises(SpecError):
        normalize_spec({"model": "lgbm", "n_seeds": 50})
    with pytest.raises(SpecError):
        normalize_spec({"kind": "ensemble", "n_seeds": 2})
    assert normalize_spec({"kind": "ensemble", "method": "stack"})["method"] == "stack"


def test_register_original_rejects_missing_columns(home, make_comp):
    ws = make_comp("binary")
    bad = home / "bad.csv"
    pd.DataFrame({"num_0": [1.0], "target": [1]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="lacks competition columns"):
        register_original(ws, file=str(bad))
    assert show_original(ws) == {"registered": None}


def test_original_rows_only_join_training_folds(comp_with_original):
    ws = comp_with_original
    ctx = load_context(ws)
    assert ctx.data.original is not None and len(ctx.data.y_original) == 500
    ff = ctx.features([], {}, include_original=True)
    assert len(ff.original) == 500 and len(ff.train) == len(ctx.data.y)
    spec = normalize_spec({"model": "lgbm", "use_original": True}, "binary")
    res = cross_validate(ctx, spec, FAST)
    # OOF predictions exist for every non-holdout competition row and nothing else
    assert res.oof.shape == ctx.data.y.shape
    assert np.isfinite(res.cv_score)


def test_original_target_stats_are_out_of_fold_for_original_rows(comp_with_original):
    ctx = load_context(comp_with_original)
    ff = build_features(ctx.data, ["original_target_stats"], {}, include_original=True)
    col = "orig_mean_cat_a"
    assert col in ff.train and "orig_count_cat_a" in ff.train
    # a competition row's value equals the full-original mean for its category
    orig = ctx.data.original.assign(y=ctx.data.y_original)
    red = orig[orig["cat_a"] == "red"]["y"].mean()
    mask = ctx.data.train["cat_a"] == "red"
    assert np.allclose(ff.train.loc[mask, col], red, atol=1e-6)
    # original rows use out-of-fold means, so they are not all the same full-data mean
    o_mask = ctx.data.original["cat_a"] == "red"
    assert not np.allclose(ff.original.loc[o_mask, col], red, atol=1e-6)


def test_value_encodings_and_combos(make_comp):
    ws = make_comp("binary")
    ctx = load_context(ws)
    ff = build_features(ctx.data, ["numeric_target_encoding", "categorical_combos"], {})
    assert "cat_a__cat_b" in ff.train.columns and "cat_a__cat_b" in ff.categorical
    assert set(ff.target_encode) <= set(ff.train.columns)
    spec = normalize_spec({"model": "lgbm", "features": ["categorical_combos", "target_encoding"]}, "binary")
    res = cross_validate(ctx, spec, FAST)
    assert np.isfinite(res.cv_score)


def test_seed_bagging_averages_models(make_comp):
    ctx = load_context(make_comp("binary"))
    one = cross_validate(ctx, normalize_spec({"model": "lgbm"}, "binary"), {**FAST, "subsample": 0.7})
    three = cross_validate(ctx, normalize_spec({"model": "lgbm", "n_seeds": 3}, "binary"),
                           {**FAST, "subsample": 0.7})
    assert not np.allclose(one.oof, three.oof)
    assert np.isfinite(three.cv_score)


def test_stack_ensemble_runs_and_reports(make_comp, tracker):
    ws = make_comp("binary")
    ids = []
    for model, params in [("lgbm", FAST), ("linear", {}), ("xgb", {"n_estimators": 60})]:
        q = service.queue_experiment(ws, tracker, {"model": model, "params": params}, f"{model} member")
        service.execute(q["experiment_id"], tracker)
        ids.append(q["experiment_id"])
    q = service.queue_experiment(ws, tracker, {"kind": "ensemble", "method": "stack", "members": ids},
                                 "linear stack of three")
    out = service.execute(q["experiment_id"], tracker)
    assert out["status"] == "succeeded", out
    exp = tracker.get_experiment(q["experiment_id"])
    assert 0.5 < exp["cv_score"] <= 1.0


def test_heuristic_proposes_original_bagging_and_stack(comp_with_original, tracker):
    ws = comp_with_original
    _allow_external(ws)
    for model, params in [("lgbm", FAST), ("xgb", {"n_estimators": 60}), ("linear", {})]:
        q = service.queue_experiment(ws, tracker, {"model": model, "params": params}, "base",
                                     arm=f"baseline:{model}")
        service.execute(q["experiment_id"], tracker)
    ctx = build_context(ws, tracker)
    assert ctx.has_original
    arms = {p.arm for p, _ in HeuristicAgent().candidates(ctx)}
    assert any(a.startswith("original:") for a in arms)
    assert "stack:linear" in arms
    assert "features:" + ctx.best_by_family[ctx.best["model"]]["model"] + ":original_target_stats" in arms
