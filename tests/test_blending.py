"""Ensemble core: member selection, blend spaces, fast scoring, stacking and nested-CV honesty."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from evaluation.metrics import get_metric
from experiments import service
from experiments.blending import FastAUC, Objective, fit_linear, from_space, hill_climb, to_space
from experiments.ensemble import run_ensemble, select_members
from experiments.spec import SpecError, fingerprint, normalize_spec
from experiments.trainer import CVResult, save_result


def _ctx(ws_root, y, metric="roc_auc", task="binary", n_hold=0, n_folds=5):
    """A minimal CVContext stand-in over synthetic predictions."""
    folds = np.arange(len(y)) % n_folds
    folds[len(y) - n_hold:] = -1
    m = get_metric(metric)
    return SimpleNamespace(
        ws=SimpleNamespace(experiment_dir=lambda i: ws_root / f"exp_{i}"), data=SimpleNamespace(y=y), folds=folds,
        metric=m, task=task, config={}, scheme={"strategy": "kfold"}, holdout_idx=np.flatnonzero(folds == -1),
        score=lambda a, b, t=0.5: m.fn(a, b))


def _member(ctx, exp_id, pred, family="lgbm", features="base"):
    y, hold = ctx.data.y, ctx.holdout_idx
    oof = pred.copy()
    oof[hold] = np.nan
    ok = ~np.isnan(oof).reshape(len(oof), -1).any(axis=1)
    cv = ctx.score(y[ok], oof[ok])
    save_result(ctx.ws.experiment_dir(exp_id), CVResult(oof, pred[:50], pred[hold] if len(hold) else None, [cv], cv,
                                                        0.0, None, 0.5, [], {}, 1, {}))
    return {"id": exp_id, "cv_score": cv, "model_family": family, "feature_set": features}


def _members(ctx, noises, seed=0, shared=0.3):
    """Models that see the same signal with partly shared, partly own errors, so all correlate highly."""
    rng = np.random.default_rng(seed)
    y = ctx.data.y
    common = rng.normal(size=len(y)) * shared
    return [_member(ctx, i, expit((2 * y - 1) + common + rng.normal(size=len(y)) * s)) for i, s in enumerate(noises)]


@pytest.fixture
def binary(tmp_path):
    y = np.random.default_rng(1).integers(0, 2, 4000)
    return _ctx(tmp_path, y, n_hold=400)


def test_explicit_members_are_never_deduplicated(make_comp, tracker):
    ws = make_comp("binary")
    ids = []
    for seed in (1, 2, 3):
        q = service.queue_experiment(ws, tracker, {"model": "lgbm", "seed": seed, "params": {"n_estimators": 60}}, "s")
        service.execute(q["experiment_id"], tracker)
        ids.append(q["experiment_id"])
    # An exact copy of member 1, and top_k smaller than the list: both used to remove members.
    for name in ("oof.npy", "test.npy"):
        (ws.experiment_dir(ids[1]) / name).write_bytes((ws.experiment_dir(ids[0]) / name).read_bytes())
    q = service.queue_experiment(ws, tracker, {"kind": "ensemble", "method": "mean", "members": ids, "top_k": 2}, "bag")
    assert service.execute(q["experiment_id"], tracker)["status"] == "succeeded"
    assert set(tracker.get_experiment(q["experiment_id"])["params"]["weights"]) == {str(i) for i in ids}


def test_automatic_selection_drops_only_near_copies(binary):
    members = _members(binary, [0.05, 0.06, 0.07], shared=1.0)
    copy = np.load(binary.ws.experiment_dir(0) / "oof.npy")
    members.append(_member(binary, 9, np.nan_to_num(copy, nan=0.5)))
    corr = np.corrcoef(np.load(binary.ws.experiment_dir(1) / "oof.npy")[:3600], copy[:3600])[0, 1]
    assert corr > 0.995                                                     # the old hard-coded limit
    chosen = {m["id"] for m in select_members(binary, members, 8)}
    assert {1, 2} <= chosen and len(chosen & {0, 9}) == 1
    assert len(select_members(binary, members, 8, max_corr=0.9)) == 1


def test_automatic_selection_reaches_other_families_and_feature_sets(binary):
    members = _members(binary, [0.5, 0.7, 0.8, 0.9, 1.1, 1.2])
    members[3]["feature_set"], members[4]["model_family"], members[5]["model_family"] = "te", "catboost", "linear"
    assert {0, 3, 4, 5} == {m["id"] for m in select_members(binary, members, 4)}


def test_selection_says_which_candidates_had_no_room(binary, caplog):
    members = _members(binary, [0.5, 0.7, 0.8, 0.9])
    with caplog.at_level("INFO"):
        select_members(binary, members, 4)
        assert "no room" not in caplog.text
        assert [m["id"] for m in select_members(binary, members, 2)] == [0, 1]
    assert "no room for 2 more" in caplog.text and "2 (" in caplog.text and "3 (" in caplog.text


def test_spec_options_and_fingerprints():
    plain = {"kind": "ensemble", "members": [3, 1, 2]}
    assert "space" not in normalize_spec({**plain, "space": "prob", "allow_negative": False, "max_corr": None})
    assert fingerprint(normalize_spec({**plain, "space": "prob"})) == fingerprint(normalize_spec(plain))
    assert fingerprint(normalize_spec({**plain, "space": "logit"})) != fingerprint(normalize_spec(plain))
    for bad in ({"space": "cube"}, {"max_corr": 2}, {"method": "stack", "space": "rank"},
                {"method": "mean", "allow_negative": True}):
        with pytest.raises(SpecError):
            normalize_spec({**plain, **bad})
    with pytest.raises(SpecError):
        normalize_spec({"model": "lgbm", "space": "logit"})


@pytest.mark.parametrize("n", [500, 60_000])
def test_fast_auc_matches_sklearn(n):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    p = expit(2 * y + rng.normal(size=n) * 2).round(4)       # rounding creates ties
    auc = FastAUC(y)
    assert auc(p[auc.order]) == pytest.approx(roc_auc_score(y, p), abs=1e-6)


@pytest.mark.parametrize("space", ["prob", "logit", "rank"])
def test_spaces_round_trip(space):
    p = np.array([0.001, 0.2, 0.5, 0.97])
    out = from_space("binary", space, to_space("binary", space, p))
    assert (np.diff(out) > 0).all() and 0 <= out.min() and out.max() <= 1
    if space != "rank":
        np.testing.assert_allclose(out, p, atol=1e-9)


def test_hill_climb_weights(binary):
    y = binary.data.y
    Z = [to_space("binary", "logit", np.nan_to_num(np.load(binary.ws.experiment_dir(m["id"]) / "oof.npy"), nan=0.5))
         for m in _members(binary, [0.8, 0.9, 1.0])]
    obj = Objective(binary.metric, "binary", "logit", y, binary.score)
    w = hill_climb(Z, obj)
    assert w.sum() == pytest.approx(1) and (w >= 0).all() and (w > 0).sum() >= 2
    # A member that is pure shared noise is only useful with a negative weight.
    rng = np.random.default_rng(0)
    noise = rng.normal(size=len(y))
    Z = [(2 * y - 1) + 2 * noise, noise + 0.05 * rng.normal(size=len(y))]
    assert hill_climb(Z, obj)[1] == 0
    w = hill_climb(Z, obj, allow_negative=True)
    assert -0.2 - 1e-9 <= w[1] < -0.1 and w.sum() == pytest.approx(1)


def test_stacker_matches_logistic_regression_and_shrinks_to_the_average():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    X = np.column_stack([(2 * y - 1) * a + rng.normal(size=3000) for a in (0.5, 1.0, 0.1)])
    free = fit_linear("binary", X, y, 1e-9)
    ref = LogisticRegression(C=1e6, tol=1e-8, max_iter=1000).fit(X, y)
    np.testing.assert_allclose(free, np.append(ref.coef_[0], ref.intercept_), atol=1e-3)
    np.testing.assert_allclose(fit_linear("binary", X, y, 1e3)[:3], 1 / 3, atol=1e-2)


@pytest.mark.parametrize("spec", [
    {"method": "hill_climb"}, {"method": "hill_climb", "space": "logit", "allow_negative": True},
    {"method": "hill_climb", "space": "rank"}, {"method": "mean", "space": "logit"}, {"method": "rank_mean"},
    {"method": "stack"}])
def test_blends_beat_the_best_member_on_unseen_rows(binary, spec):
    members = _members(binary, [1.0, 1.0, 1.1, 1.2])
    res, _ = run_ensemble(binary, normalize_spec({"kind": "ensemble", **spec}), members)
    best = max(m["cv_score"] for m in members)
    assert res.cv_score > best + 0.005 and res.holdout_score > best
    assert np.isnan(res.oof[binary.holdout_idx]).all() and 0 <= res.test_pred.min() <= res.test_pred.max() <= 1


@pytest.mark.parametrize("spec", [{"method": "stack"}, {"method": "hill_climb", "space": "logit"},
                                  {"method": "hill_climb", "space": "logit", "calibrate": True}])
def test_a_folds_predictions_never_depend_on_its_own_targets(binary, spec):
    """The honesty guarantee: scrambling fold 0's labels must leave fold 0's blended predictions unchanged."""
    spec = normalize_spec({"kind": "ensemble", **spec})
    members = _members(binary, [1.0, 1.1, 1.2])
    before = run_ensemble(binary, spec, members)[0].oof
    rows = binary.folds == 0
    binary.data.y = binary.data.y.copy()
    binary.data.y[rows] = 1 - binary.data.y[rows]
    after = run_ensemble(binary, spec, members)[0].oof
    np.testing.assert_allclose(after[rows], before[rows], atol=1e-12)
    assert not np.allclose(after[binary.folds == 1], before[binary.folds == 1])


def test_other_tasks_and_a_single_validation_fold(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(size=1500) + 5
    reg = _ctx(tmp_path / "reg", y, "rmse", "regression")
    members = [_member(reg, i, y + rng.normal(size=1500)) for i in range(3)]
    for method in ("stack", "hill_climb"):
        res = run_ensemble(reg, normalize_spec({"kind": "ensemble", "method": method}), members)[0]
        assert res.cv_score < min(m["cv_score"] for m in members) * 0.8

    y = rng.integers(0, 3, 1500)
    multi = _ctx(tmp_path / "multi", y, "logloss", "multiclass")

    def proba():
        z = np.exp(np.eye(3)[y] * 1.5 + rng.normal(size=(1500, 3)))
        return z / z.sum(axis=1, keepdims=True)

    members = [_member(multi, i, proba()) for i in range(3)]
    for spec in ({"method": "stack"}, {"method": "hill_climb"}, {"method": "hill_climb", "space": "logit"}):
        res = run_ensemble(multi, normalize_spec({"kind": "ensemble", **spec}), members)[0]
        assert res.cv_score < min(m["cv_score"] for m in members)
        np.testing.assert_allclose(res.test_pred.sum(axis=1), 1, atol=1e-6)

    one = _ctx(tmp_path / "one", rng.integers(0, 2, 1500), n_folds=1)
    members = _members(one, [1.0, 1.0])
    assert run_ensemble(one, normalize_spec({"kind": "ensemble"}), members)[0].cv_score > members[0]["cv_score"]


@pytest.mark.parametrize("method", ["hill_climb", "stack", "mean"])
def test_rmsle_blends_are_fit_on_logs(tmp_path, method):
    """Fit on raw values, a few very large targets decide the weights and the blend loses to its best member."""
    rng = np.random.default_rng(0)
    logs = rng.normal(12, 1.5, 1500)
    ctx = _ctx(tmp_path, np.expm1(logs), metric="rmsle", task="regression", n_hold=150)
    members = [_member(ctx, i, np.expm1(logs + rng.normal(size=1500) * s), family=f)
               for i, (s, f) in enumerate([(.20, "xgb"), (.21, "lgbm"), (.22, "linear")])]
    result, info = run_ensemble(ctx, {"kind": "ensemble", "method": method}, members)
    assert info["space"] == "log"
    assert result.cv_score < .14 < min(m["cv_score"] for m in members)       # independent errors: 0.21 / sqrt(3)
    assert (result.test_pred > 0).all()
