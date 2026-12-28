"""GenTF, the generative transformer family. Fitting tests skip without torch; the rest always run."""
import joblib
import numpy as np
import pandas as pd
import pytest

import models.neural as neural
from agents.base import build_context
from agents.heuristic import GENTF_MIN_ROWS, HeuristicAgent
from experiments import service
from experiments.scheduler import Scheduler
from experiments.spec import SpecError, normalize_spec, resolve_resource
from models.gentf import FIRST, MISSING, UNKNOWN, RowTokenizer
from models.tabular import get_family

TINY = dict(epochs=6, width=32, n_layers=1, n_heads=2, batch_size=128, n_orders=4, lr=0.01, n_bins=8, dropout=0.0)


def tokenizer(X, cats=(), **over):
    return RowTokenizer(**{"max_vocab": 256, "n_bins": 8, "min_count": 1, **over}).fit(X, list(cats))


def decode(tok, col, codes):
    """Slot codes of a numeric column -> the parts they stand for."""
    j = list(tok.columns).index(col)
    slots = np.flatnonzero(tok.slot_column == j)
    return np.stack([t[codes[:, s] - FIRST] for s, t in zip(slots, tok.columns[col]["tables"])], 1)


# Tokenizer

def test_numbers_split_into_digits():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"score": (rng.integers(-50, 100, 20_000) / 10).astype("float32"),
                      "income": rng.integers(2000, 3500, 20_000) * 10, "age": rng.integers(18, 80, 20_000),
                      "price": rng.integers(0, 1000, 20_000) / 100, "real": rng.normal(size=20_000)})
    tok = tokenizer(X)
    codes = tok.transform(X)
    assert codes.dtype == np.int16 and codes.min() >= FIRST
    s, i, p = (decode(tok, c, codes) for c in ("score", "income", "price"))
    assert s.shape[1] == i.shape[1] == p.shape[1] == 2
    assert np.allclose(s[:, 0] + s[:, 1] / 10, X["score"], atol=1e-5) and s[:, 1].min() == 0 and s[:, 1].max() == 9
    assert (i[:, 0] * 100 + i[:, 1] == X["income"]).all() and np.allclose(p[:, 0] + p[:, 1] / 100, X["price"])
    assert (decode(tok, "age", codes)[:, 0] == X["age"]).all()
    assert tok.columns["real"]["kind"] == "bins" and len(tok.columns["real"]["tables"][0]) == 8


def test_wide_numbers_without_repeats_are_binned():
    X = pd.DataFrame({"x": np.arange(2000) * 7})
    assert tokenizer(X).columns["x"]["kind"] == "bins"


def test_missing_unknown_rare_and_out_of_range():
    X = pd.DataFrame({"c": ["a"] * 50 + ["b"] * 49 + ["rare"], "n": [1.0] * 60 + [2.0] * 39 + [9.0], "const": 1})
    tok = tokenizer(X, ["c"], min_count=2)
    assert list(tok.columns) == ["c", "n"]
    new = pd.DataFrame({"c": ["a", "rare", "new", None], "n": [np.nan, 9.0, -np.inf, 1.4], "const": 5})
    codes = tok.transform(new)
    assert list(codes[1:, 0]) == [UNKNOWN, UNKNOWN, MISSING] and codes[0, 0] >= FIRST
    assert codes[0, 1] == codes[2, 1] == MISSING
    assert codes[1, 1] == FIRST + 1 and codes[3, 1] == FIRST          # nearest common value
    assert tok.valid[0, UNKNOWN] and not tok.valid[0, MISSING] and not tok.valid[1, MISSING]


def test_vocabulary_comes_from_the_training_frame_only():
    X = pd.DataFrame({"c": ["a", "b"] * 50, "n": [1, 2] * 50})
    tok = tokenizer(X)
    before = joblib.hash(tok.__dict__)
    tok.transform(pd.DataFrame({"c": ["z", "b"], "n": [77, 2]}))
    assert joblib.hash(tok.__dict__) == before
    with pytest.raises(ValueError, match="No usable"):
        tokenizer(pd.DataFrame({"x": np.ones(5), "empty": np.nan}))


# Network

def test_orders_keep_each_columns_tokens_together():
    torch = pytest.importorskip("torch")
    from models.gentf_net import random_orders, scoring_orders
    columns = torch.tensor([0, 0, 1, 2, 2, 2])
    gen = torch.Generator().manual_seed(0)
    fixed = scoring_orders(4, columns, True, gen)
    assert fixed[0].tolist() == [0, 1, 2, 3, 4, 5] and fixed[1].tolist() == [3, 4, 5, 2, 0, 1]
    for order in [*random_orders(50, columns, gen), *fixed]:
        assert sorted(order.tolist()) == list(range(6))
        text = "".join(map(str, order.tolist()))
        assert "01" in text and "345" in text
    assert len({tuple(o.tolist()) for o in random_orders(50, columns, gen)}) == 6


def test_token_probabilities_form_a_joint_distribution():
    """Summed over every possible row, P(row | label) must be 1. That only holds if no position sees its own or a
    later token, and it is what makes the likelihood ratio meaningful."""
    torch = pytest.importorskip("torch")
    from models.gentf_net import GenTF
    valid = torch.tensor([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=torch.bool)
    cfg = dict(width=16, n_layers=2, n_heads=2, ff_mult=2, dropout=0.1)
    net = GenTF(valid, torch.arange(3)[None], False, cfg).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.5)                          # far from the uniform start
    rows = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1, 2) for c in (1, 2)])
    for order in ([0, 1, 2], [2, 0, 1]):
        for label in (0, 1):
            z = net.log_probs(rows, torch.full((12,), label), torch.tensor([order]), None).log_softmax(-1)
            total = z.gather(2, rows.T[..., None]).sum((0, 2)).exp()
            assert float(total.sum().detach()) == pytest.approx(1, abs=1e-4) and total.std() > 1e-3


# Fitting

def make_xor(n, seed=0):
    """b depends on a, and the class decides how: neither column says anything on its own."""
    rng = np.random.default_rng(seed)
    y, a = rng.integers(0, 2, n), rng.integers(0, 2, n)
    b = np.where(rng.random(n) < 0.9, a ^ y, 1 - (a ^ y))
    X = pd.DataFrame({"a": a, "b": pd.Categorical(np.where(b, "yes", "no")), "noise": rng.normal(size=n),
                      "score": rng.integers(10, 100, n) / 10})
    X.loc[::17, "score"] = np.nan
    return X, y, ((a ^ b) == 1)


def fit_tiny(X, y, seed=0, device="cpu", **over):
    fam = get_family("gentf")
    return fam.fit(X, y, X, y, {**fam.defaults("binary"), **TINY, **over}, "binary", 2, ["b"], device, seed)


@pytest.mark.parametrize("order", ["random", "fixed"])
def test_learns_an_interaction_and_the_prior(order, tmp_path):
    pytest.importorskip("torch")
    from sklearn.metrics import roc_auc_score
    X, y, _ = make_xor(4000)
    fit = fit_tiny(X, y, order=order, epochs=20, batch_size=64, lr=5e-3)
    new, y_new, says_one = make_xor(1000, seed=1)
    fam = get_family("gentf")
    p = fam.predict(fit.model, new, "binary")
    assert roc_auc_score(y_new, p) > 0.85                              # 0.9 is the best possible
    if order == "random":                                              # few fixed orders need more steps for this
        assert abs(p[says_one].mean() - 0.9) < 0.06 and abs(p[~says_one].mean() - 0.1) < 0.06
    assert fit.best_iteration == 20 and list(fit.importance)[:2] in (["a", "b"], ["b", "a"])
    assert sum(fit.importance.values()) == pytest.approx(1)
    joblib.dump(fit.model, tmp_path / "m.joblib", compress=3)
    assert np.allclose(fam.predict(joblib.load(tmp_path / "m.joblib"), new, "binary"), p)
    odd = new.head(3).assign(b=["never seen", None, "yes"], a=np.nan, noise=np.inf)
    assert np.isfinite(fam.predict(fit.model, odd, "binary")).all()
    assert len(fam.predict(fit.model, new.head(0), "binary")) == 0


def test_same_seed_reproduces_and_global_state_is_untouched():
    torch = pytest.importorskip("torch")
    X, y, _ = make_xor(400)
    state, precision = torch.get_rng_state(), torch.get_float32_matmul_precision()
    a = fit_tiny(X, y, seed=1, epochs=1).model.predict(X)
    assert torch.equal(torch.get_rng_state(), state) and torch.get_float32_matmul_precision() == precision
    assert np.allclose(a, fit_tiny(X, y, seed=1, epochs=1).model.predict(X))
    assert not np.allclose(a, fit_tiny(X, y, seed=2, epochs=1).model.predict(X))


def test_training_ignores_the_validation_fold():
    pytest.importorskip("torch")
    X, y, _ = make_xor(400)
    fam = get_family("gentf")
    params = {**fam.defaults("binary"), **TINY, "epochs": 1}
    one = fam.fit(X, y, X.head(50), y[:50], params, "binary", 2, ["b"], "cpu", 0).model
    two = fam.fit(X, y, X.tail(90), 1 - y[-90:], params, "binary", 2, ["b"], "cpu", 0).model
    assert np.array_equal(one.predict(X), two.predict(X))


def test_oom_halves_training_and_scoring_batches(monkeypatch):
    torch = pytest.importorskip("torch")
    import models.gentf_net as nets
    train, score, seen = nets.train, nets.score, []

    def flaky(real, size):
        def run(*args, **kw):
            seen.append(size(args, kw))
            if len(seen) in (1, 3):
                raise torch.OutOfMemoryError("CUDA out of memory")
            return real(*args, **kw)
        return run
    monkeypatch.setattr(nets, "train", flaky(train, lambda a, k: k["batch"]))
    monkeypatch.setattr(nets, "score", flaky(score, lambda a, k: a[3]))
    X, y, _ = make_xor(400)
    fit_tiny(X, y, epochs=1)
    assert seen == [128, 64, 4096, 2048]


def test_clear_errors(monkeypatch):
    X, y, _ = make_xor(60)
    fam = get_family("gentf")
    for over, message in ((dict(order="sorted"), "order"), (dict(width=33), "multiple")):
        with pytest.raises(ValueError, match=message):
            fit_tiny(X, y, **over)
    with pytest.raises(ValueError, match="binary"):
        fam.fit(X, y, X, y, fam.defaults("binary"), "multiclass", 3, [], "cpu", 0)
    with monkeypatch.context() as m:
        m.setattr(neural, "torch_installed", lambda: False)
        m.setattr("models.gentf.torch_installed", lambda: False)
        with pytest.raises(RuntimeError, match="needs PyTorch"):
            fit_tiny(X, y)
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="both classes"):
        fit_tiny(X, np.zeros(60))
    monkeypatch.setattr(neural, "CPU_MAX_ROWS", 10)
    with pytest.raises(RuntimeError, match="needs a CUDA GPU"):
        fit_tiny(X, y)


# Specs, routing, proposals and time limits (no torch needed)

def test_spec_is_binary_only_and_routes_to_the_gpu(monkeypatch):
    monkeypatch.setattr(neural, "torch_installed", lambda: True)
    spec = normalize_spec({"model": "gentf", "params": {"order": "fixed", "n_orders": 4}}, "binary")
    settings = {"resources": {"use_gpu": "auto", "gpu_min_rows": 50000}}
    assert resolve_resource(spec, 500, {"torch": True}, settings) == "gpu"
    with pytest.raises(SpecError, match="CUDA"):
        resolve_resource(spec, 600_000, {"torch": False}, settings)
    with pytest.raises(SpecError, match="binary"):
        normalize_spec({"model": "gentf"}, "regression")


def _run(id, model, cv):
    return {"id": id, "kind": "train", "model": model, "status": "succeeded", "fingerprint": f"f{id}",
            "arm": f"baseline:{model}", "features": [], "feature_params": {}, "target_transform": "none", "seed": 42,
            "spec_params": {}, "params": {}, "cv_score": cv, "train_seconds": 100.0, "improved": False,
            "finished_at": f"2026-01-01T00:00:{id:02d}", "error": None, "n_seeds": 1, "use_original": False,
            "top_features": [], "resource": "gpu"}


def test_heuristic_proposes_gentf_after_the_neural_baselines(make_comp, tracker, monkeypatch):
    def arms(**changes):
        ctx = build_context(ws, tracker)
        ctx.n_train_rows = GENTF_MIN_ROWS
        for k, v in changes.items():
            setattr(ctx, k, v)
        ctx.best_by_family = {e["model"]: e for e in ctx.experiments}
        return {p.arm: (p, s) for p, s in HeuristicAgent().candidates(ctx)}
    ws = make_comp("binary")
    done = [_run(1, "lgbm", .95), _run(2, "realmlp", .947), _run(3, "tabm", .946)]
    assert "baseline:gentf" not in arms(experiments=done)                          # no CUDA
    monkeypatch.setattr("agents.heuristic.neural_available", lambda: True)
    prop, seconds = arms(experiments=done)["baseline:gentf"]
    assert normalize_spec(prop.spec, "binary") and 60 <= seconds < 600
    assert 1500 < arms(experiments=done, n_train_rows=700_000, n_features=27)["baseline:gentf"][1] < 4000
    for changes in (dict(experiments=done[:2]), dict(experiments=done, task_type="multiclass"),
                    dict(experiments=done, n_train_rows=GENTF_MIN_ROWS - 1),
                    dict(experiments=done, n_train_rows=4_000_000, n_features=50),
                    dict(experiments=[*done, _run(4, "gentf", .96)])):
        assert "baseline:gentf" not in arms(**changes)
    # The best model so far, but tuning or varying it would take days.
    after = arms(experiments=[*done, _run(4, "gentf", .96), _run(5, "xgb", .95), _run(6, "catboost", .94)])
    assert {a for a, (p, _) in after.items() if p.spec.get("model") == "gentf"} == {"seed:gentf"}


def test_gentf_gets_a_longer_time_limit(make_comp, tracker):
    daemon = Scheduler(make_comp("binary"), tracker)
    assert daemon._default_seconds({"model": "lgbm"}) == daemon.default_max_seconds == 7200
    assert daemon._default_seconds({"model": "gentf"}) == 14400
    assert daemon._default_seconds({"model": "gentf", "n_seeds": 3}) == 43200


def test_end_to_end_experiment_on_cpu(make_comp, tracker):
    pytest.importorskip("torch")
    ws = make_comp("binary")
    out = service.queue_experiment(ws, tracker, {"model": "gentf", "params": TINY | {"epochs": 3}}, "smoke")
    assert out["resource"] == "cpu"
    assert service.execute(out["experiment_id"], tracker)["status"] == "succeeded"
    assert tracker.get_experiment(out["experiment_id"])["cv_score"] > 0.55
