"""GLM-boosted shallow trees: leakage, nesting, boosters and routing."""
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from agents.base import build_context
from agents.heuristic import HeuristicAgent
from experiments import service
from experiments.encoding import inner_folds
from experiments.spec import SpecError, normalize_spec, resolve_resource
from experiments.trainer import cross_validate, load_context
from models import glmboost as gb
from models.tabular import baseline_families, get_family

FAST = {"n_estimators": 300, "min_child_samples": 20}


def make_data(n=6000, seed=0, noise=False):
    """Additive log-odds that jump at integers and depend on the decimal digit, as in synthetic score columns."""
    rng = np.random.default_rng(seed)
    a, b = np.round(rng.uniform(1, 10, n), 1), np.round(rng.uniform(1, 10, n), 1)
    c = rng.choice(["x", "y", "z"], n)
    digit = np.round(a * 10).astype(int) % 10
    logit = 0.5 * (np.floor(a) - 5) - 0.4 * (np.floor(b) - 5) + 0.8 * (digit % 2) + (c == "x") - 1.0
    X = pd.DataFrame({"a": a.astype("float32"), "b": b.astype("float32"), "c": pd.Series(c, dtype="category")})
    if noise:
        X["noise"] = rng.integers(0, n // 40, n).astype("float32")       # ~30 training rows per value, no signal
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


def fit_predict(X, y, cut, params=None, task="binary", y_va=None, device="cpu"):
    fam = get_family("glmboost")
    parts = X.iloc[:cut].reset_index(drop=True), X.iloc[cut:].reset_index(drop=True)
    fit = fam.fit(parts[0], y[:cut], parts[1], y[cut:] if y_va is None else y_va,
                  {**fam.defaults(task), **FAST, **(params or {})}, task, 2, ["c"], device, 0)
    return fit, fam.predict(fit.model, parts[1], task)


def test_noise_column_does_not_inflate_validation_auc():
    clean, y = make_data(12000)
    noisy, _ = make_data(12000, noise=True)
    fit, p = fit_predict(noisy, y, 9000)
    assert any(k.name == "noise" for k in fit.model.keys)               # its exact values really are encoded
    base = roc_auc_score(y[9000:], fit_predict(clean, y, 9000)[1])
    assert base - 0.02 < roc_auc_score(y[9000:], p) < base + 0.003


def test_noise_alone_scores_like_a_coin():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"n1": rng.integers(0, 400, 12000), "n2": np.round(rng.uniform(0, 30, 12000), 1)}, dtype="float32")
    X["c"] = pd.Series(rng.choice(list("pqrs"), 12000), dtype="category")
    y = rng.integers(0, 2, 12000)
    assert abs(roc_auc_score(y[8000:], fit_predict(X, y, 8000)[1]) - 0.5) < 0.03


def test_shuffled_targets_score_like_a_coin():
    X, y = make_data(12000, noise=True)
    y = np.random.default_rng(5).permutation(y)
    fit, p = fit_predict(X, y, 8000)
    assert abs(roc_auc_score(y[8000:], p) - 0.5) < 0.03
    # Training margins must be honest too: an in-sample margin would look predictive of the shuffled target.
    model = fit.model
    tr = X.iloc[:8000]
    codes = [k.codes(tr) for k in model.keys]
    margin = gb._cross_margins(tr, y[:8000].astype(float), model, codes, inner_folds(8000, 0), 20.0, 0.3)
    assert roc_auc_score(y[:8000], margin) < 0.53


def test_margins_ignore_the_targets_of_their_own_inner_fold():
    X, y = make_data(3000, noise=True)
    fit, _ = fit_predict(X, y, 3000 - 500, {"n_estimators": 2})
    codes, inner = [k.codes(X) for k in fit.model.keys], inner_folds(3000, 0)
    before = gb._cross_margins(X, y.astype(float), fit.model, codes, inner, 20.0, 0.3)
    flipped = np.where(inner == 2, 1 - y, y).astype(float)
    after = gb._cross_margins(X, flipped, fit.model, codes, inner, 20.0, 0.3)
    np.testing.assert_array_equal(before[inner == 2], after[inner == 2])
    assert not np.allclose(before[inner == 0], after[inner == 0])


def test_validation_targets_are_only_used_to_stop():
    X, y = make_data(4000)
    fixed = {"early_stopping": False, "n_estimators": 40}
    fit, p = fit_predict(X, y, 3000, fixed)
    _, q = fit_predict(X, y, 3000, fixed, y_va=1 - y[3000:])
    np.testing.assert_array_equal(p, q)
    assert fit.best_iteration is None
    assert fit_predict(X, y, 3000)[0].best_iteration >= 1


def test_beats_plain_lightgbm_on_staircase_data():
    X, y = make_data(20000)
    _, p = fit_predict(X, y, 15000, {"n_estimators": 2000})
    lgbm = get_family("lgbm")
    tr, va = X.iloc[:15000], X.iloc[15000:]
    fit = lgbm.fit(tr, y[:15000], va, y[15000:], lgbm.defaults("binary"), "binary", 2, ["c"], "cpu", 0)
    assert roc_auc_score(y[15000:], p) > roc_auc_score(y[15000:], lgbm.predict(fit.model, va, "binary")) + 0.002


@pytest.mark.parametrize("booster", ["lgbm", "xgb"])
def test_boosters_add_to_the_margin(booster):
    """An interaction the linear model cannot see (no pairs offered) has to come from the trees."""
    X, y = make_data(8000)
    y = np.where((X["a"] > 5) ^ (X["b"] > 5), 1 - y, y)
    fit, p = fit_predict(X, y, 6000, {"booster": booster, "n_pairs": 0})
    _, margin = fit.model.prepare(X.iloc[6000:].reset_index(drop=True))
    assert roc_auc_score(y[6000:], p) > roc_auc_score(y[6000:], margin) + 0.02
    assert abs(p.mean() - y[6000:].mean()) < 0.05                       # the margin is added once, not twice
    reloaded = pickle.loads(pickle.dumps(fit.model))
    np.testing.assert_allclose(gb.glmboost_predict(reloaded, X.iloc[6000:], "binary"), p, atol=1e-6)


def test_pairs_are_ranked_against_the_additive_model():
    X, y = make_data(12000)
    y = np.where((np.floor(X["a"]) % 2 == 0) & (X["c"] == "z"), 1 - y, y)
    fit, _ = fit_predict(X, y, 10000)
    pairs = [k.name for k in fit.model.keys[fit.model.n_single:]]
    assert pairs and set(pairs[0].split("+")) == {"floor(a)", "c"}


def test_missing_and_unseen_values():
    X, y = make_data(4000)
    X.loc[::7, "a"] = np.nan
    X["c"] = X["c"].cat.add_categories("new").where(np.arange(4000) % 11 != 0)
    X.loc[3500:, "c"] = "new"
    X.loc[3600:, "b"] = 99.5
    _, p = fit_predict(X, y, 3000)
    assert np.isfinite(p).all()


def test_regression_and_the_target_encodings_of_the_trainer(make_comp):
    ctx = load_context(make_comp("regression", n_train=2500))
    spec = normalize_spec({"model": "glmboost", "features": ["target_encoding"],
                           "feature_params": {"te_columns": ["floor(num_0)+cat_a", "digit(num_1)"]}}, "regression")
    res = cross_validate(ctx, spec, FAST)
    assert res.cv_score < 0.9 * ctx.data.y.std()
    assert "floor(num_0)+cat_a_te" in res.importance
    assert not any("_te|" in name for name in res.importance)           # encodings are not encoded again


def test_experiment_end_to_end(make_comp, tracker):
    ws = make_comp("binary")
    out = service.queue_experiment(ws, tracker, {"model": "glmboost", "params": FAST}, "smoke")
    assert service.execute(out["experiment_id"], tracker)["status"] == "succeeded"
    assert tracker.get_experiment(out["experiment_id"])["cv_score"] > 0.6


def test_routing_and_validation():
    caps, settings = {"xgboost": True}, {"resources": {"use_gpu": "auto", "gpu_min_rows": 50_000}}
    lgbm, xgb = (normalize_spec({"model": "glmboost", "params": {"booster": b}}) for b in ("lgbm", "xgb"))
    assert resolve_resource(normalize_spec({"model": "glmboost"}), 600_000, caps, settings) == "cpu"
    assert resolve_resource(lgbm, 600_000, caps, settings) == "cpu"
    assert resolve_resource(xgb, 600_000, caps, settings) == "gpu"
    with pytest.raises(SpecError, match="binary and regression"):
        normalize_spec({"model": "glmboost"}, "multiclass")


def test_baseline_needs_task_and_rows(make_comp, tracker):
    assert "glmboost" in baseline_families(5_000, 20, task="binary")
    assert "glmboost" in baseline_families(600_000, 20, task="regression")
    assert "glmboost" not in baseline_families(4_999, 20, task="binary")
    assert "glmboost" not in baseline_families(600_000, 20, task="multiclass")
    ctx = build_context(make_comp("binary"), tracker)
    assert "glmboost" not in {p.spec["model"] for p in HeuristicAgent().propose(ctx, 20)}
    ctx.n_train_rows = 5_000
    assert "glmboost" in {p.spec["model"] for p in HeuristicAgent().propose(ctx, 20)}
