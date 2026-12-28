"""Robust options of the linear family: lasso, logs of long-tailed columns, refit without extreme rows."""
import joblib
import numpy as np
import pandas as pd
import pytest

from agents.base import build_context
from agents.heuristic import HeuristicAgent
from experiments import service
from models.tabular import get_family

ROBUST = {"alpha": 0.005, "l1": True, "trim": 3.5, "log_skewed": True}


def _rmse(params, tmp_path, noise=.1):
    rng = np.random.default_rng(0)
    area = np.exp(rng.normal(7, .6, 600))
    X = pd.DataFrame({"area": area, "kind": rng.choice(["a", "b"], 600), **{f"n{i}": rng.normal(size=600) for i in range(20)}})
    X.loc[::17, "n0"] = np.nan
    truth = np.log(area) + (X["kind"] == "b") * .5
    y = truth + rng.normal(size=600) * noise
    y[:12] -= 4                                      # a few absurdly cheap sales
    fam = get_family("linear")
    fit = fam.fit(X[:400], y[:400].to_numpy(), X[400:], y[400:].to_numpy(), params, "regression", 0, ["kind"], "cpu", 0)
    joblib.dump(fit.model, tmp_path / "m.joblib")
    model = joblib.load(tmp_path / "m.joblib")
    return float(np.sqrt(np.mean((fam.predict(model, X[400:], "regression") - truth[400:]) ** 2)))


def test_robust_lasso_ignores_outliers_and_long_tails(tmp_path):
    robust = _rmse(ROBUST, tmp_path)
    assert robust < .05 and robust < _rmse({"alpha": 1.0}, tmp_path) / 3


def test_robust_options_are_for_regression():
    fam = get_family("linear")
    X, y = pd.DataFrame({"a": [0., 1.] * 20}), np.array([0, 1] * 20)
    with pytest.raises(ValueError, match="regression"):
        fam.fit(X, y, X, y, {"trim": 3.0}, "binary", 2, [], "cpu", 0)


def test_heuristic_proposes_it_once_for_small_regression(make_comp, tracker):
    ws = make_comp("regression", n_train=500)
    for spec in ({"model": "linear"}, {"model": "extratrees", "params": {"n_estimators": 20}}):
        service.execute(service.queue_experiment(ws, tracker, spec, "b")["experiment_id"], tracker)

    def robust():
        props = HeuristicAgent().candidates(build_context(ws, tracker))
        return [p for p, _ in props if p.arm == "robust:linear"]
    (prop,) = robust()
    out = service.queue_experiment(ws, tracker, prop.spec, prop.hypothesis, arm=prop.arm)
    assert service.execute(out["experiment_id"], tracker)["status"] == "succeeded"
    assert not robust()


def test_small_data_gets_a_plain_average_of_the_close_families(make_comp, tracker):
    ws = make_comp("binary")
    ids = {}
    for model, cv in (("lgbm", .80), ("xgb", .79), ("catboost", .78), ("linear", .60)):
        q = service.queue_experiment(ws, tracker, {"model": model}, "b")
        tracker.update_experiment(q["experiment_id"], status="succeeded", cv_score=cv)
        ids[model] = q["experiment_id"]
    ctx = build_context(ws, tracker)
    (mean,) = [p for p, _ in HeuristicAgent().candidates(ctx) if p.arm == "ensemble:mean"]
    assert mean.spec["members"] == [ids["lgbm"], ids["xgb"], ids["catboost"]] and mean.spec["space"] == "logit"
    ctx.n_train_rows = 500_000
    assert not [p for p, _ in HeuristicAgent().candidates(ctx) if p.arm == "ensemble:mean"]
