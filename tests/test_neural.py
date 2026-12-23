"""Neural families (RealMLP, TabM). Fitting tests skip without torch; routing and proposal tests always run."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import models.neural as neural
from agents.base import build_context
from agents.heuristic import HeuristicAgent
from experiments import service
from experiments.spec import SpecError, normalize_spec, resolve_resource
from models.neural import NEURAL_FAMILIES, TabularPrep
from models.tabular import FAMILIES, baseline_families, get_family

TINY = {
    "realmlp": dict(epochs=12, n_ens=2, width=32, n_layers=2, batch_size=64),
    "tabm": dict(epochs=25, k=4, width=32, n_layers=2, batch_size=64, n_bins=8, d_embedding=4, lr=5e-3),
}
CPU_SETTINGS = {"resources": {"use_gpu": "auto", "gpu_min_rows": 50000}}


def make_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "a": rng.normal(size=n).astype("float32"),
        "rating": rng.integers(0, 6, n).astype("float32"),
        "heavy": np.exp(rng.normal(0, 6, n)),
        "holes": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n)),
        "const": np.ones(n),
        "flag": rng.random(n) < 0.5,
        "cat": pd.Categorical(rng.choice(["x", "y", "z"], n)),
        "extra_cat": pd.Categorical(rng.choice([f"v{i}" for i in range(20)], n)),   # not listed in cat_cols
    })
    X.loc[0, "heavy"] = 1e300
    X.loc[1, "heavy"] = np.inf
    X.loc[2, "cat"] = np.nan
    signal = X["a"].to_numpy() + 1.5 * (X["rating"] == 3) + 1.0 * (X["cat"] == "x").to_numpy()
    return X, signal.to_numpy() + 0.3 * rng.normal(size=n)


def target(task, s):
    if task == "regression":
        return s * 1000 + 5000
    return (s > np.median(s)).astype(int) if task == "binary" else np.digitize(s, np.quantile(s, [0.33, 0.66]))


def fit_tiny(name, task, X, y, device="cpu", seed=0, **over):
    fam, cut = get_family(name), len(X) * 2 // 3
    params = {**fam.defaults(task), **TINY[name], **over}
    return fam.fit(X[:cut].reset_index(drop=True), y[:cut], X[cut:].reset_index(drop=True), y[cut:], params, task,
                   3 if task == "multiclass" else 2, ["cat"], device, seed), cut


# Preprocessing

@pytest.mark.parametrize("scaler", ["robust", "quantile"])
def test_prep_handles_messy_columns(scaler):
    X, _ = make_frame()
    prep = TabularPrep(scaler, value_cat_max=100, min_count=2).fit(X, ["cat"])
    num, cat = prep.transform(X)
    assert num.dtype == np.float32 and np.isfinite(num).all() and np.abs(num).max() < 10
    assert "const" not in prep.numeric and "rating" in prep.value_cats and "extra_cat" in prep.cats
    assert cat[2, prep.cat_names.index("cat")] == 0                                 # missing
    new = X.head(3).copy()
    new["cat"] = ["never-seen", "x", "y"]                                           # plain strings, one unseen
    new["rating"] = [99.0, 3.0, np.nan]
    new["a"] = np.nan                                                               # no NaN in training
    new["const"] = 7.0
    n2, c2 = prep.transform(new)
    assert np.isfinite(n2).all()
    assert c2[0, prep.cat_names.index("cat")] == 0 and c2[1, prep.cat_names.index("cat")] > 0
    assert list(c2[:, prep.cat_names.index("rating")] > 0) == [False, True, False]


def test_prep_statistics_come_from_the_training_frame_only():
    X, _ = make_frame()
    prep = TabularPrep("robust", 0, 2).fit(X, ["cat"])
    before = json.dumps(prep.numeric)
    prep.transform(X.assign(a=X["a"] + 1000))
    assert json.dumps(prep.numeric) == before


def test_prep_spiky_column_keeps_resolution():
    x = np.zeros(1000)
    x[:80] = np.arange(80)
    prep = TabularPrep("robust", 0, 2).fit(pd.DataFrame({"delay": x}), [])
    num, _ = prep.transform(pd.DataFrame({"delay": [0.0, 10.0]}))
    assert abs(num[1, 0] - num[0, 0]) > 0.1


def test_exact_value_categories_need_enough_rows_per_value():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"discrete": rng.integers(0, 10, 1000).astype("float32"), "sparse": rng.integers(0, 200, 1000)})
    assert list(TabularPrep("quantile", 10_000, 2).fit(X, []).value_cats) == ["discrete"]
    assert not TabularPrep("quantile", 0, 2).fit(X, []).value_cats


# Fitting

@pytest.mark.parametrize("name", NEURAL_FAMILIES)
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_fit_predict_pickle(name, task, tmp_path):
    pytest.importorskip("torch")
    X, s = make_frame()
    y = target(task, s)
    fit, cut = fit_tiny(name, task, X, y)
    fam = get_family(name)
    p = fam.predict(fit.model, X, task)
    assert np.isfinite(p).all() and p.dtype == float
    va = slice(cut, None)
    if task == "regression":
        assert p.shape == (len(X),) and np.corrcoef(p[va], y[va])[0, 1] > 0.6
        assert y[:cut].min() <= p.min() and p.max() <= y[:cut].max()
    elif task == "multiclass":
        assert p.shape == (len(X), 3) and np.allclose(p.sum(1), 1) and (p[va].argmax(1) == y[va]).mean() > 0.5
    else:
        from sklearn.metrics import roc_auc_score
        assert p.shape == (len(X),) and p.min() >= 0 and p.max() <= 1 and roc_auc_score(y[va], p[va]) > 0.8
    assert 1 <= fit.best_iteration <= TINY[name]["epochs"]
    assert set(fit.importance) <= set(X.columns) and sum(fit.importance.values()) == pytest.approx(1)
    joblib.dump(fit.model, tmp_path / "m.joblib", compress=3)
    assert np.allclose(fam.predict(joblib.load(tmp_path / "m.joblib"), X, task), p)


@pytest.mark.parametrize("name", NEURAL_FAMILIES)
def test_same_seed_reproduces_and_global_rng_is_untouched(name):
    torch = pytest.importorskip("torch")
    X, s = make_frame(300)
    y = target("binary", s)
    torch.manual_seed(5)
    state = torch.get_rng_state()
    a = fit_tiny(name, "binary", X, y, seed=1, epochs=2)[0].model.predict(X)
    assert torch.equal(torch.get_rng_state(), state)
    assert np.allclose(a, fit_tiny(name, "binary", X, y, seed=1, epochs=2)[0].model.predict(X))
    assert not np.allclose(a, fit_tiny(name, "binary", X, y, seed=2, epochs=2)[0].model.predict(X))


@pytest.mark.parametrize("name", NEURAL_FAMILIES)
@pytest.mark.parametrize("columns", [["a", "holes"], ["cat", "extra_cat"]])
def test_numeric_only_and_categorical_only(name, columns):
    pytest.importorskip("torch")
    X, s = make_frame(300)
    p = fit_tiny(name, "binary", X[columns], target("binary", s), epochs=2, value_cat_max=0)[0].model.predict(X)
    assert np.isfinite(p).all()


def test_auc_matches_sklearn_with_ties():
    torch = pytest.importorskip("torch")
    from sklearn.metrics import roc_auc_score
    from models.neural_nets import _auc
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.integers(0, 20, 500) / 20
    assert _auc(torch.tensor(y), torch.tensor(p)) == pytest.approx(roc_auc_score(y, p))


def test_clear_errors(monkeypatch):
    X, s = make_frame(60)
    y = target("binary", s)
    with monkeypatch.context() as m:
        m.setattr(neural, "torch_installed", lambda: False)
        with pytest.raises(RuntimeError, match="needs PyTorch"):
            fit_tiny("realmlp", "binary", X, y)
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="es_metric"):
        fit_tiny("realmlp", "binary", X, y, es_metric="rmse")
    monkeypatch.setattr(neural, "CPU_MAX_ROWS", 10)
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        fit_tiny("tabm", "binary", X, y)


def test_oom_retries_with_smaller_batches(monkeypatch):
    torch = pytest.importorskip("torch")
    import models.neural_nets as nets
    real, seen = nets.train, []

    def flaky(*args, **kw):
        seen.append(kw["batch"])
        if len(seen) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*args, **kw)
    monkeypatch.setattr(nets, "train", flaky)
    X, s = make_frame(300)
    fit_tiny("realmlp", "binary", X, target("binary", s), epochs=1)
    assert seen == [64, 32]


# Routing, specs and proposals (no torch needed)

def test_resolve_resource(monkeypatch):
    monkeypatch.setattr(neural, "torch_installed", lambda: True)
    spec = normalize_spec({"model": "realmlp"})
    assert resolve_resource(spec, 500, {"torch": True}, CPU_SETTINGS) == "gpu"      # no gpu_min_rows
    assert resolve_resource(spec, 500, {"torch": False}, CPU_SETTINGS) == "cpu"
    with pytest.raises(SpecError, match="CUDA"):
        resolve_resource(spec, 600_000, {"torch": False}, CPU_SETTINGS)
    with pytest.raises(SpecError, match="CUDA"):
        resolve_resource({**spec, "device": "cpu"}, 600_000, {"torch": True}, CPU_SETTINGS)
    off = {"resources": {"use_gpu": False}}
    assert resolve_resource(spec, 500, {"torch": True}, off) == "cpu"
    monkeypatch.setattr(neural, "torch_installed", lambda: False)
    with pytest.raises(SpecError, match="PyTorch"):
        resolve_resource(spec, 500, {"torch": True}, CPU_SETTINGS)


def test_baseline_families_are_opt_in():
    assert not set(NEURAL_FAMILIES) & set(baseline_families(600_000, 40))
    assert set(NEURAL_FAMILIES) <= set(baseline_families(600_000, 40, neural=True))
    assert not set(NEURAL_FAMILIES) & set(baseline_families(300, 40, neural=True))
    assert set(NEURAL_FAMILIES) <= set(FAMILIES)


def test_heuristic_proposes_neural_only_with_cuda(make_comp, tracker, monkeypatch):
    ws = make_comp("binary", n_train=2500)
    ctx = build_context(ws, tracker)
    assert not {p.spec["model"] for p in HeuristicAgent().propose(ctx, 20)} & set(NEURAL_FAMILIES)
    monkeypatch.setattr("agents.heuristic.neural_available", lambda: True)
    assert {p.spec["model"] for p in HeuristicAgent().propose(ctx, 20)} >= set(NEURAL_FAMILIES)


def _finished(id, model, cv, **kw):
    return {"id": id, "kind": "train", "model": model, "status": "succeeded", "fingerprint": f"f{id}",
            "arm": f"baseline:{model}", "features": [], "feature_params": {}, "target_transform": "none", "seed": 42,
            "spec_params": {}, "params": {}, "cv_score": cv, "train_seconds": 100.0, "improved": False,
            "finished_at": f"2026-01-01T00:00:{id:02d}", "error": None, "n_seeds": 1, "use_original": False,
            "top_features": [], "resource": "gpu", **kw}


def test_heuristic_tunes_best_neural_family_with_its_own_budget(make_comp, tracker, monkeypatch):
    monkeypatch.setattr("agents.heuristic.neural_available", lambda: True)
    ctx = build_context(make_comp("binary", n_train=2500), tracker)
    ctx.experiments = [_finished(1, "lgbm", .95), _finished(2, "xgb", .949), _finished(3, "catboost", .948),
                       _finished(4, "realmlp", .947), _finished(5, "tabm", .946)]
    ctx.best_by_family = {e["model"]: e for e in ctx.experiments}
    tunes = {p.spec["model"]: p.spec for p, _ in HeuristicAgent().candidates(ctx) if p.spec["kind"] == "tune"}
    assert set(tunes) == {"lgbm", "xgb", "realmlp"}
    assert tunes["realmlp"]["n_trials"] == ctx.loop["neural_tune_trials"] < tunes["lgbm"]["n_trials"]
    assert tunes["realmlp"]["timeout"] == ctx.loop["neural_tune_seconds"]


def test_auto_members_always_include_neural_families(make_comp, tracker):
    ws = make_comp("binary")
    ids = {}
    for i, (model, cv) in enumerate([("lgbm", .95)] * 5 + [("realmlp", .90), ("realmlp", .91), ("tabm", .92)]):
        out = service.queue_experiment(ws, tracker, {"model": "lgbm", "seed": i}, "x")
        tracker.update_experiment(out["experiment_id"], status="succeeded", cv_score=cv, model_family=model)
        ids[(model, cv)] = out["experiment_id"]
    members = service.auto_members(tracker, ws, 2)
    assert len(members) == 6 and ids[("realmlp", .91)] in members and ids[("tabm", .92)] in members
    assert ids[("realmlp", .90)] not in members


@pytest.mark.parametrize("name", NEURAL_FAMILIES)
def test_end_to_end_experiment_on_cpu(name, make_comp, tracker):
    pytest.importorskip("torch")
    ws = make_comp("binary")
    out = service.queue_experiment(ws, tracker, {"model": name, "params": TINY[name] | {"epochs": 3}}, "smoke")
    assert out["resource"] == "cpu"
    assert service.execute(out["experiment_id"], tracker)["status"] == "succeeded"
    assert tracker.get_experiment(out["experiment_id"])["cv_score"] > 0.6
