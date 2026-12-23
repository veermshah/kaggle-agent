"""Target encoding on integer codes: equality with the original implementation, te_columns and te_pairs."""
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from experiments import service
from experiments.encoding import (EncodingPlan, combine, encode_codes, factorize, inner_folds, numeric_part, parse_part,
                                  rank_pairs, split_key)
from experiments.features import build_features
from experiments.spec import SpecError, fingerprint, normalize_spec
from experiments.trainer import cross_validate, load_context

FAST = {"n_estimators": 60, "learning_rate": 0.1}


def _reference_encode(train_col, y, others, smoothing=20.0, seed=0):
    """The string-based encoder this module replaced; old experiments must stay reproducible."""
    prior = float(np.mean(y))

    def table(keys, target):
        agg = pd.DataFrame({"c": keys.to_numpy(), "y": target}).groupby("c")["y"].agg(["sum", "count"])
        return (agg["sum"] + prior * smoothing) / (agg["count"] + smoothing)

    def as_keys(s):
        return s.astype("string").fillna("__nan__").reset_index(drop=True)

    keys, out = as_keys(train_col), np.full(len(train_col), prior, dtype="float32")
    for tr, va in KFold(5, shuffle=True, random_state=seed).split(keys):
        out[va] = keys.iloc[va].map(table(keys.iloc[tr], y[tr])).fillna(prior).to_numpy(dtype="float32")
    full = table(keys, y)
    return out, [as_keys(o).map(full).fillna(prior).to_numpy(dtype="float32") for o in others]


@pytest.mark.parametrize("kind", ["category", "float32"])
@pytest.mark.parametrize("regression", [False, True])
def test_matches_the_original_encoder(kind, regression):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 40, 1500)
    if kind == "category":
        col = pd.Series(raw).map(lambda v: None if v == 3 else f"v{v}").astype("category")
    else:
        col = pd.Series(np.where(raw == 3, np.nan, raw / 7), dtype="float32")
    y = rng.normal(size=1000) if regression else rng.integers(0, 2, 1000).astype(float)
    tr, va, te = np.arange(1000), np.arange(1000, 1200), np.arange(1200, 1500)
    want, want_others = _reference_encode(col[tr], y, [col[va], col[te]], seed=7)
    codes = factorize(col)
    got, got_others = encode_codes(codes[tr], y, inner_folds(1000, 7), [codes[va], codes[te]])
    np.testing.assert_allclose(got[0], want, atol=1e-6)
    for g, w in zip(got_others, want_others):
        np.testing.assert_allclose(g[0], w, atol=1e-6)


def test_no_row_sees_its_own_target():
    # Unique keys carry no information: with out-of-fold statistics every training row gets the prior.
    y = np.random.default_rng(0).integers(0, 2, 300).astype(float)
    own, others = encode_codes(np.arange(300), y, inner_folds(300, 0), [np.arange(300)], [1.0])
    np.testing.assert_allclose(own[0], y.mean(), atol=1e-6)
    assert np.corrcoef(others[0][0], y)[0, 1] > 0.99      # full statistics are only for rows outside the fit


def test_dense_cells_do_not_reveal_the_inner_fold():
    """Out-of-fold means of a big cell differ only by the fold left out, and move against that fold's targets."""
    rng = np.random.default_rng(0)
    codes, y = np.repeat([0, 1], [5000, 40]), rng.integers(0, 2, 5040).astype(float)
    inner = inner_folds(5040, 0)
    legacy = encode_codes(codes, y, inner, [])[0][0]
    shared, _ = encode_codes(codes, y, inner, [], dense=1000)
    big = codes == 0
    assert len(np.unique(legacy[big])) == 5 and np.corrcoef(legacy[big], y[big])[0, 1] < 0
    assert len(np.unique(shared[0][big])) == 1
    np.testing.assert_array_equal(shared[0][~big], legacy[~big])          # small cells stay out-of-fold


def test_only_the_older_recipes_keep_strict_folds(make_comp):
    ctx = load_context(make_comp("binary"))
    old = build_features(ctx.data, ["target_encoding"], {}).encoding
    assert old.strict == set(old.keys) != set()
    new = build_features(ctx.data, ["target_encoding"], {"te_columns": ["cat_a"]}).encoding
    assert "cat_a" in new.keys and "cat_a" not in new.strict and new.keys.count("cat_a") == 1


def test_zero_smoothing_and_unseen_keys_fall_back_to_the_prior():
    y = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    codes = np.array([0, 0, 0, 1, 1, 2])
    own, others = encode_codes(codes, y, np.array([0, 1, 2, 3, 4, 0]), [np.array([9])], [0.0])
    assert np.isfinite(own[0]).all() and own[0][5] == pytest.approx(y.mean())
    assert others[0][0][0] == pytest.approx(y.mean())


def test_combine_and_split_key():
    a, b = np.array([0, 0, 1, 1, 0]), np.array([0, 2, 0, 2, 0])
    assert len(np.unique(combine(a, b))) == 4 and combine(a, b)[0] == combine(a, b)[4]
    assert split_key("a+b", ["a", "b"]) == ["a", "b"]
    assert split_key("a+b", ["a+b", "a", "b"]) == ["a+b"]     # a real column name wins
    with pytest.raises(ValueError, match="unknown"):
        split_key("a+zzz", ["a", "b"])


def test_spec_validates_te_params():
    a = normalize_spec({"model": "lgbm", "feature_params": {"te_columns": ["b", "a", "a+b", "a"]}})
    b = normalize_spec({"model": "lgbm", "feature_params": {"te_columns": ["a", "a+b", "b"]}})
    assert fingerprint(a) == fingerprint(b)
    for bad in ({"te_columns": "a"}, {"te_columns": ["a+b+c+d"]}, {"te_smoothing": []}, {"te_smoothing": [-1]},
                {"te_stats": ["std"]}, {"te_n_pairs": 0}, {"te_smoothing": "x"}):
        with pytest.raises(SpecError):
            normalize_spec({"model": "lgbm", "feature_params": bad})


def test_te_columns_train_end_to_end(make_comp):
    ctx = load_context(make_comp("binary", n_train=2500))
    params = {"te_columns": ["cat_a", "num_0", "cat_a+cat_b"], "te_smoothing": [5, 50], "te_stats": ["count"]}
    spec = normalize_spec({"model": "lgbm", "feature_params": params}, "binary")
    res = cross_validate(ctx, spec, FAST)
    ff = ctx.features([], spec["feature_params"])
    assert res.n_features == ff.train.shape[1] + 9
    tr = np.arange(500)
    own, rest = ff.encoding.encode(tr, ctx.data.y[tr].astype(float), {"va": np.arange(500, 900)}, 0)
    assert {"cat_a_te", "cat_a_te_s50", "cat_a_te_count", "cat_a+cat_b_te"} <= set(own.columns)
    assert list(own.columns) == list(rest["va"].columns) and not rest["va"].isna().any().any()
    assert any(name.endswith("_te") for name in res.importance)


def test_te_columns_checks(make_comp, tracker):
    ws = make_comp("binary")
    with pytest.raises(service.ExperimentError, match="Unknown column"):
        service.queue_experiment(ws, tracker, {"model": "lgbm", "feature_params": {"te_columns": ["Typo"]}}, "x")
    ctx = load_context(make_comp("multiclass"))
    with pytest.raises(ValueError, match="binary and regression"):
        build_features(ctx.data, ["te_pairs"], {})


def _interaction_data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    codes = {c: rng.integers(0, 6, n) for c in "abcd"}
    logit = 2.0 * ((codes["a"] + codes["b"]) % 2) + 0.8 * (codes["c"] > 3) - 1.2      # a, b matter only jointly
    return codes, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)


def test_rank_pairs_finds_the_interaction_and_ignores_additive_pairs():
    codes, y = _interaction_data()
    ranked = rank_pairs(codes, y)
    assert ranked[0][:2] == ("a", "b")
    assert len(ranked) == 1 or ranked[0][2] > 20 * ranked[1][2]


def test_pairs_are_chosen_from_training_rows_only():
    codes, y = _interaction_data()
    tr, va = np.arange(4000), np.arange(4000, 6000)
    plan = EncodingPlan(codes=dict(codes), pair_columns=list("abcd"), n_pairs=1)
    own, rest = plan.encode(tr, y[tr], {"va": va}, 0)
    assert list(own.columns) == ["a+b_te"] == list(rest["va"].columns)
    assert len(plan._picked) == 1
    plan.encode(tr, y[tr], {"va": va}, 0)       # the choice is cached per fold (tuning asks again and again)
    assert len(plan._picked) == 1


def test_te_pairs_recipe_runs(make_comp):
    ctx = load_context(make_comp("regression"))
    spec = normalize_spec({"model": "lgbm", "features": ["te_pairs"], "feature_params": {"te_n_pairs": 3}})
    assert np.isfinite(cross_validate(ctx, spec, FAST).cv_score)


# Digit keys: floor(), digit(), binN(), leadN(), lastN()

@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_numeric_parts(dtype):
    x = np.round(np.arange(-20, 1000) / 10, 1).astype(dtype)
    tenths = np.round(x.astype("float64") * 10).astype(int)
    np.testing.assert_array_equal(numeric_part(x, "floor"), tenths // 10)
    np.testing.assert_array_equal(numeric_part(x, "digit"), tenths % 10)
    income = np.array([6472, 12345, 7, 99.9, np.nan], dtype=dtype)
    np.testing.assert_array_equal(numeric_part(income, "lead", 2), [6400, 12000, 7, 99, np.nan])
    np.testing.assert_array_equal(numeric_part(income, "last", 1), [2, 5, 7, 9, np.nan])
    bins = numeric_part(np.append(np.arange(1000.0), np.nan), "bin", 10)
    assert np.isnan(bins[-1]) and set(np.bincount(bins[:-1].astype(int))) == {100}


def test_digit_key_names():
    assert parse_part("bin20(Flight Distance)") == ("bin", 20, "Flight Distance")
    assert parse_part("lead(x)") == ("lead", 2, "x") and parse_part("floor(x)") == ("floor", None, "x")
    for bad in ("x", "sqrt(x)", "floor3(x)", "bin1(x)", "lead0(x)"):
        assert parse_part(bad) is None
    assert split_key("floor(a)+digit(b)+c", ["a", "b", "c"]) == ["floor(a)", "digit(b)", "c"]
    assert split_key("floor(a)", ["floor(a)", "a"]) == ["floor(a)"]
    with pytest.raises(ValueError, match="unknown"):
        split_key("floor(zzz)", ["a"])


def test_digit_keys_leave_older_fingerprints_alone():
    """Values from the commit before digit keys existed: old experiments must still count as duplicates."""
    specs = [{"model": "lgbm"},
             {"model": "lgbm", "feature_params": {"te_columns": ["b", "a", "a+b"], "te_smoothing": [5, 100],
                                                  "te_stats": ["count"]}},
             {"model": "xgb", "features": ["te_pairs", "target_encoding"], "n_seeds": 3,
              "feature_params": {"te_n_pairs": 8, "te_pair_columns": ["a", "b", "c"]}}]
    assert [fingerprint(normalize_spec(s)) for s in specs] == ["d363db6d3f5c6b88", "1f53e90e1d4e0354",
                                                               "34f124df8272d85d"]


def test_digit_keys_in_te_columns_and_te_pairs(make_comp, tracker):
    ws = make_comp("binary", n_train=2500)
    ctx = load_context(ws)
    params = {"te_columns": ["floor(num_0)+floor(num_1)", "digit(num_0)", "bin5(num_1)+cat_a"],
              "te_pair_columns": ["floor(num_0)", "bin4(num_1)", "cat_b"], "te_n_pairs": 2}
    enc = build_features(ctx.data, ["te_pairs"], params).encoding
    assert enc.keys == params["te_columns"]
    raw = pd.concat([ctx.data.train, ctx.data.test], ignore_index=True)["num_0"]
    same = pd.Series(enc.codes["digit(num_0)"]).groupby(numeric_part(raw, "digit")).nunique()
    assert (same == 1).all()
    spec = normalize_spec({"model": "lgbm", "features": ["te_pairs"], "feature_params": params}, "binary")
    assert np.isfinite(cross_validate(ctx, spec, FAST).cv_score)
    with pytest.raises(service.ExperimentError, match="Unknown column"):
        service.queue_experiment(ws, tracker, {"model": "lgbm", "feature_params": {"te_columns": ["floor(Typo)"]}}, "x")
    with pytest.raises(ValueError, match="numeric column"):
        build_features(ctx.data, [], {"te_columns": ["floor(cat_a)"]})
