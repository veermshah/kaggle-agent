"""GLM-boosted shallow trees: a linear model on per-value target encodings, then a small-tree booster that starts
from the linear model's margin and only has to learn what it missed.

Synthetic tables (Kaggle Playground) are often close to additive, with a separate target rate for every exact value and
jumps at integers. One regularized coefficient per encoding captures that at once, where a normal GBDT rebuilds it
split by split. The idea was popular in the S6E11 and S6E12 public notebooks (georgymamarin, goodpjw2008, megayak,
next2060, davutkursun, youssefsalemishere); this is an independent implementation that differs from most of them in
one way: the training rows' margins are fully out-of-fold.

How one fold is fitted (only the fold's training rows are used, apart from early stopping):
1. Keys. Every column gives its exact values, and numeric columns also their integer part, first decimal digit or
   leading / last digits, and quantile bins. Coarse pairs are ranked by what they add to a linear model on all the
   single keys, not by their own two-column table.
2. Encodings. Out-of-fold over K inner folds for the training rows, full-training tables for all other rows.
3. Margins. For each inner fold, encodings and linear model are rebuilt from the other K-1 folds and applied to it, so
   a training row's margin comes from a model that saw neither its target nor encodings made with it, and looks like
   the margin of a validation row. (With ~100 coefficients on 100k+ rows an in-sample margin scores about the same; the
   nested one stays safe on small data and with many keys.) Other rows get the margin of the linear model fitted on
   all training rows.
4. Trees on the raw columns, encodings and value counts, starting from the margins.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from experiments.encoding import bin_edges, encode_codes, inner_folds, numeric_part

log = logging.getLogger("kaggle_agent.glmboost")

DENSE = 5000                    # see experiments.encoding.DENSE_COUNT
MIN_ROWS_PER_VALUE = 20         # average rows per exact value below which only the coarser keys are used
SCREEN_ROWS = 200_000           # rows used to rank candidate pairs
PAIR_MAX_LEVELS = 30            # finer columns enter pairs as quantile bins
MAX_PAIR_COLUMNS = 40
ONEHOT_MAX_LEVELS = 50
AUTO_STRENGTH_ROWS = 100_000    # up to here the L2 strength is chosen by the out-of-fold loss of the margins
GLM_C = (0.3, 0.03, 0.003)      # the first one is used on larger data, where the strength hardly matters
GLM_ALPHA = (10.0, 100.0, 1000.0)
PAIR_MIN_Z = 2.0                # a pair's gain must be this many standard errors above zero
OWN_PARAMS = ("booster", "glm_c", "glm_alpha", "glm_onehot", "te_smoothing", "n_pairs", "pairs_to_trees", "n_inner",
              "early_stopping")


def glmboost_defaults(task: str) -> dict[str, Any]:
    out = dict(booster="lgbm", n_estimators=10000, learning_rate=0.05, num_leaves=4, min_child_samples=100, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.5, reg_alpha=0.0, reg_lambda=1.0, te_smoothing=20.0, n_pairs=20,
               pairs_to_trees=True, n_inner=5, early_stopping=True, glm_onehot=0)
    return {**out, "glm_alpha" if task == "regression" else "glm_c": None}


def glmboost_space(trial, task: str) -> dict[str, Any]:
    strength = (dict(glm_alpha=trial.suggest_float("glm_alpha", 0.1, 1e3, log=True)) if task == "regression"
                else dict(glm_c=trial.suggest_float("glm_c", 1e-3, 3.0, log=True)))
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
        num_leaves=trial.suggest_int("num_leaves", 3, 64, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.9),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
        te_smoothing=trial.suggest_float("te_smoothing", 5.0, 200.0, log=True),
        n_pairs=trial.suggest_int("n_pairs", 0, 40),
        **strength,
    )


# Keys

@dataclass
class Key:
    """Maps a column (or a pair of coarse keys) to integer codes. Values not seen in training share the last code,
    which has no training rows and therefore gets the overall mean."""
    name: str
    column: str
    part: str = "exact"             # exact, or a digit key of experiments.encoding.numeric_part
    size: int | None = None
    levels: Any = None              # sorted numbers, or category labels
    edges: np.ndarray | None = None
    pair: tuple["Key", "Key"] | None = None

    @property
    def n(self) -> int:
        """Number of codes, with the ones for missing (n - 2) and unseen (n - 1) values."""
        return len(self.levels) + 2 if self.pair is None else self.pair[0].n * self.pair[1].n

    def _numbers(self, X: pd.DataFrame) -> np.ndarray:
        x = X[self.column].to_numpy(dtype=np.float64, na_value=np.nan)
        if self.part == "exact":
            return x
        if self.part == "bin":
            return np.where(np.isnan(x), np.nan, np.searchsorted(self.edges, x, side="right"))
        return numeric_part(x, self.part, self.size)

    def fit(self, X: pd.DataFrame) -> "Key":
        s = X[self.column]
        if not pd.api.types.is_numeric_dtype(s):
            self.levels = pd.Index(sorted(s.dropna().astype(str).unique()))
            return self
        if self.part == "bin":
            self.edges = bin_edges(s.to_numpy(dtype=np.float64, na_value=np.nan), self.size)
        x = self._numbers(X)
        self.levels = np.unique(x[~np.isnan(x)])
        return self

    def codes(self, X: pd.DataFrame, cache: dict[str, np.ndarray] | None = None) -> np.ndarray:
        if cache is not None and self.name in cache:
            return cache[self.name]
        if self.pair is not None:
            a, b = (k.codes(X, cache) for k in self.pair)
            out = (a * self.pair[1].n + b).astype(np.int32)
        elif isinstance(self.levels, pd.Index):
            s = X[self.column]
            if isinstance(s.dtype, pd.CategoricalDtype):        # look each category up once, not each row
                table = np.append(self.levels.get_indexer(s.cat.categories.astype(str)), -2)
                found = table[s.cat.codes.to_numpy()]
            else:
                found = np.where(s.isna(), -2, self.levels.get_indexer(s.astype(str)))
            out = self._shift(found)
        else:
            x, n = self._numbers(X), len(self.levels)
            at = np.minimum(np.searchsorted(self.levels, x), max(n - 1, 0))
            hit = self.levels[at] == x if n else np.zeros(len(x), dtype=bool)
            out = self._shift(np.where(hit, at, np.where(np.isnan(x), -2, -1)))
        if cache is not None:
            cache[self.name] = out
        return out

    def _shift(self, found: np.ndarray) -> np.ndarray:
        n = len(self.levels)
        return np.where(found == -2, n, np.where(found == -1, n + 1, found)).astype(np.int32)


def plan_keys(X: pd.DataFrame, skip: set[str]) -> tuple[list[Key], list[Key]]:
    """(single keys, one coarse key per column for building pairs). Columns in `skip` are already target encodings:
    encoding them again would regroup rows by inner fold."""
    single, coarse = [], []
    for c in X.columns:
        if c in skip:
            continue
        exact = Key(c, c).fit(X)
        n = len(exact.levels)
        if n < 2 and not X[c].isna().any():
            continue
        if n <= len(X) / MIN_ROWS_PER_VALUE:
            single.append(exact)
        rough = exact
        if isinstance(exact.levels, np.ndarray) and n > 2:
            parts = []
            whole = bool(np.allclose(exact.levels, np.floor(exact.levels), atol=1e-6))
            if not whole:
                parts += [("floor", None), ("digit", None)]
            elif n > 100:
                parts += [("lead", 2), ("lead", 3), ("last", 1)]
            if n > 2 * PAIR_MAX_LEVELS:
                parts.append(("bin", int(np.clip(len(X) // 200, 5, 50))))
            made = {}
            for part, size in parts:
                k = made[part] = Key(f"{part}{size or ''}({c})", c, part, size).fit(X)
                if 2 <= len(k.levels) < n and len(k.levels) <= len(X) / MIN_ROWS_PER_VALUE:
                    single.append(k)
            if n > PAIR_MAX_LEVELS:
                floor = made.get("floor")
                fits = floor is not None and 2 <= len(floor.levels) <= PAIR_MAX_LEVELS
                rough = floor if fits else Key(f"bin10({c})", c, "bin", 10).fit(X)
        if 2 <= len(rough.levels) <= 2 * PAIR_MAX_LEVELS:
            coarse.append(rough)
    return single, coarse


# Linear model

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Linear:
    """Ridge or L2 logistic regression on standardized columns."""
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, D: np.ndarray, y: np.ndarray, task: str, strength: float) -> "Linear":
        from sklearn.linear_model import LogisticRegression, Ridge
        mean, scale = D.mean(axis=0, dtype=np.float64), D.std(axis=0, dtype=np.float64)
        scale[scale < 1e-9] = 1.0
        Z = ((D - mean.astype(np.float32)) / scale.astype(np.float32)).astype(np.float32)
        if task == "regression":
            est = Ridge(alpha=strength, solver="cholesky").fit(Z, y.astype(np.float32))
        else:
            est = LogisticRegression(C=strength, solver="newton-cholesky", max_iter=50, tol=1e-5).fit(Z, y.astype(int))
        return cls(mean, scale, np.ravel(est.coef_).astype(np.float64), float(np.ravel(est.intercept_)[0]))

    def margin(self, D: np.ndarray) -> np.ndarray:
        return D @ (self.coef / self.scale) + self.intercept - float(self.mean @ (self.coef / self.scale))


# Model

@dataclass
class GLMBoostModel:
    task: str
    keys: list[Key]                 # single keys, then the chosen pairs
    n_single: int
    columns: list[str]              # input columns, as given to fit
    encoded: list[str]              # input columns that are target encodings already
    onehot_max: int
    pairs_to_trees: bool
    tables: list[np.ndarray] = field(default_factory=list)      # encoding of each key's codes
    counts: list[np.ndarray | None] = field(default_factory=list)
    fill: dict[str, float] = field(default_factory=dict)        # medians of the numeric inputs
    linear: Linear | None = None
    booster: Any = None
    kind: str = "lgbm"
    best_iteration: int | None = None

    def design(self, X: pd.DataFrame, codes: list[np.ndarray], enc: list[np.ndarray]) -> np.ndarray:
        """Inputs of the linear model: encodings (as log-odds), the numbers themselves, and the levels of small
        categorical columns."""
        link = _logit if self.task == "binary" else (lambda v: v)
        out = [link(e) for e in enc]
        for c, median in self.fill.items():
            x = X[c].to_numpy(dtype=np.float32, na_value=np.nan)
            x = np.where(np.isfinite(x), x, median)
            if c in self.encoded and self.task == "binary" and not c.endswith("_count"):
                x = _logit(x)
            out.append(x)
        for k, code in zip(self.keys, codes):
            if k.pair is None and len(k.levels) <= (ONEHOT_MAX_LEVELS if isinstance(k.levels, pd.Index) else self.onehot_max):
                out += [(code == i) for i in range(1, len(k.levels))]
        return np.column_stack(out).astype(np.float32)

    def tree_view(self, X: pd.DataFrame, codes: list[np.ndarray], enc: list[np.ndarray]) -> pd.DataFrame:
        n = len(self.keys) if self.pairs_to_trees else self.n_single
        extra = {}
        for k, code, e, count in zip(self.keys[:n], codes, enc, self.counts):
            extra[f"{k.name}|enc"] = e
            if k.part == "digit":
                extra[f"{k.name}|raw"] = code.astype(np.float32)
            if count is not None:
                extra[f"{k.name}|count"] = count[code]
        return pd.concat([X[self.columns].reset_index(drop=True), pd.DataFrame(extra)], axis=1)

    def prepare(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """(tree inputs, starting margin) for rows outside the fit."""
        cache: dict[str, np.ndarray] = {}
        codes = [k.codes(X, cache) for k in self.keys]
        enc = [t[c] for t, c in zip(self.tables, codes)]
        return self.tree_view(X, codes, enc), self.linear.margin(self.design(X, codes, enc))

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        view, margin = self.prepare(X)
        if self.kind == "xgb":
            return margin + _xgb_trees(self.booster, view, self.best_iteration)
        return margin + self.booster.predict(view, raw_score=True, num_iteration=self.best_iteration)


def _encode_all(codes: list[np.ndarray], sizes: list[int], y: np.ndarray, inner: np.ndarray, smoothing: float
                ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Out-of-fold values for the training rows and the full-training table over every code, for each key."""
    own, tables = [], []
    for c, n in zip(codes, sizes):
        o, t = encode_codes(c, y, inner, [np.arange(n)], [smoothing], DENSE)
        own.append(o[0])
        tables.append(t[0][0])
    return own, tables


def rank_pairs(coarse: dict[str, np.ndarray], sizes: dict[str, int], y: np.ndarray, margin: np.ndarray, task: str,
               inner: np.ndarray, smoothing: float) -> list[tuple[str, str, float]]:
    """Pairs of coarse keys by the loss an out-of-fold correction per cell removes from the additive model's residual.
    Judging a pair against the full additive model leaves out those that only repeat what correlated columns
    already explain. Only gains clearly above zero are returned."""
    if task == "binary":
        p = 1 / (1 + np.exp(-margin))
        residual, weight = y - p, p * (1 - p)
        ridge = smoothing * float(weight.mean())
    else:
        residual, weight, ridge = y - margin, np.ones(len(y)), smoothing
    k_inner = int(inner.max()) + 1
    out = []
    for a, b in combinations(coarse, 2):
        n = sizes[a] * sizes[b]
        cell = inner * n + coarse[a].astype(np.int64) * sizes[b] + coarse[b]
        top = np.bincount(cell, weights=residual, minlength=k_inner * n).reshape(k_inner, n)
        bottom = np.bincount(cell, weights=weight, minlength=k_inner * n).reshape(k_inner, n)
        step = ((top.sum(0) - top) / (bottom.sum(0) - bottom + ridge)).ravel()
        # A row's gain is residual * step - weight * step^2 / 2, summed cell by cell; folds give the standard error.
        gain = (top.ravel() * step - bottom.ravel() * step ** 2 / 2).reshape(k_inner, n)
        per_fold = gain.sum(axis=1)
        spread = per_fold.std(ddof=1) * np.sqrt(k_inner)
        if per_fold.sum() > PAIR_MIN_Z * spread:
            out.append((a, b, float(per_fold.sum() / len(y))))
    return sorted(out, key=lambda t: -t[2])


def glmboost_fit(X_tr, y_tr, X_va, y_va, params, task, n_classes, cat_cols, device, seed):
    from threadpoolctl import threadpool_limits

    from models.tabular import FitResult, _importance, _threads
    if task not in ("binary", "regression"):
        raise ValueError("glmboost supports binary and regression targets only")
    own = {k: params.get(k, v) for k, v in glmboost_defaults(task).items() if k in OWN_PARAMS}
    tree_params = {k: v for k, v in params.items() if k not in OWN_PARAMS}
    given = params.get("glm_alpha" if task == "regression" else "glm_c")
    grid = [float(given)] if given is not None else list(GLM_ALPHA if task == "regression" else GLM_C)
    if len(y_tr) > AUTO_STRENGTH_ROWS:
        grid = grid[:1]
    y = np.asarray(y_tr, dtype=np.float64)
    smoothing, k_inner = float(own["te_smoothing"]), int(own["n_inner"])
    t0 = time.time()

    encoded = [c for c in X_tr.attrs.get("target_encoded", []) if c in X_tr.columns]
    with threadpool_limits(_threads()):
        single, coarse = plan_keys(X_tr, set(encoded))
        cache: dict[str, np.ndarray] = {}
        codes = [k.codes(X_tr, cache) for k in single]
        inner = inner_folds(len(y), seed, k_inner)
        numeric = [c for c in X_tr.columns if pd.api.types.is_numeric_dtype(X_tr[c])]
        fill = {c: float(np.nan_to_num(X_tr[c].replace([np.inf, -np.inf], np.nan).median())) for c in numeric}
        model = GLMBoostModel(task, single, len(single), list(X_tr.columns), encoded, int(own["glm_onehot"]),
                              bool(own["pairs_to_trees"]), fill=fill)
        enc, tables = _encode_all(codes, [k.n for k in single], y, inner, smoothing)

        if int(own["n_pairs"]) > 0 and len(coarse) > 1:
            pairs = _choose_pairs(X_tr, y, model, codes, enc, coarse, cache, inner, smoothing, grid[0], int(own["n_pairs"]),
                                  seed)
            pair_codes = [k.codes(X_tr, cache) for k in pairs]
            more, more_tables = _encode_all(pair_codes, [k.n for k in pairs], y, inner, smoothing)
            model.keys, codes = single + pairs, codes + pair_codes
            enc, tables = enc + more, tables + more_tables
        model.tables = tables
        model.counts = [np.bincount(c, minlength=k.n).astype(np.float32) if k.part == "exact" and k.pair is None
                        and len(k.levels) > PAIR_MAX_LEVELS else None for k, c in zip(model.keys, codes)]
        margins = {g: _cross_margins(X_tr, y, model, codes, inner, smoothing, g) for g in grid}
        strength = min(margins, key=lambda g: _loss(task, y, margins[g]))
        margin = margins[strength]
        model.linear = Linear.fit(model.design(X_tr, codes, enc), y, task, strength)
        view = model.tree_view(X_tr, codes, enc)
    log.info("glmboost: %d single keys, pairs %s, linear stage %.1fs", model.n_single,
             [k.name for k in model.keys[model.n_single:]], time.time() - t0)
    log.info("glmboost: linear strength %g, out-of-fold loss %.6f", strength, _loss(task, y, margin))

    stopping = bool(own["early_stopping"])
    valid = (*model.prepare(X_va), y_va) if stopping else None
    model.kind = str(own["booster"])
    fit = {"lgbm": _fit_lgbm, "xgb": _fit_xgb}.get(model.kind)
    if fit is None:
        raise ValueError("glmboost: booster must be lgbm or xgb")
    names, gains = fit(model, view, y, margin, valid, tree_params, task, cat_cols, device, seed)
    return FitResult(model, model.best_iteration, _importance(names, gains))


def _loss(task: str, y: np.ndarray, margin: np.ndarray) -> float:
    return float(np.mean((y - margin) ** 2) if task == "regression" else np.mean(np.logaddexp(0, margin) - y * margin))


def _choose_pairs(X, y, model, codes, enc, coarse, cache, inner, smoothing, strength, n_pairs, seed) -> list[Key]:
    rows = np.arange(len(y))
    if len(y) > SCREEN_ROWS:
        rows = np.sort(np.random.default_rng(seed).choice(len(y), SCREEN_ROWS, replace=False))
    D = model.design(X.iloc[rows], [c[rows] for c in codes], [e[rows] for e in enc])
    additive = Linear.fit(D, y[rows], model.task, strength)
    by_name = {k.name: k for k in coarse}
    if len(coarse) > MAX_PAIR_COLUMNS:
        spread = {k.name: float(np.std(encode_codes(k.codes(X, cache)[rows], y[rows], inner[rows], [])[0][0])) for k in coarse}
        by_name = {n: by_name[n] for n in sorted(by_name, key=lambda n: -spread[n])[:MAX_PAIR_COLUMNS]}
    ranked = rank_pairs({n: k.codes(X, cache)[rows] for n, k in by_name.items()}, {n: k.n for n, k in by_name.items()},
                        y[rows], additive.margin(D), model.task, inner[rows], smoothing)
    return [Key(f"{a}+{b}", "", pair=(by_name[a], by_name[b])) for a, b, _ in ranked[:n_pairs]]


def _cross_margins(X, y, model, codes, inner, smoothing, strength) -> np.ndarray:
    """Margins of the training rows, each from encodings and a linear model built without its inner fold."""
    out = np.empty(len(y))
    sizes = [k.n for k in model.keys]
    for f in range(int(inner.max()) + 1):
        a, b = np.flatnonzero(inner != f), np.flatnonzero(inner == f)
        folds = inner[a] - (inner[a] > f)                       # the other folds, renumbered 0..K-2
        codes_a, codes_b = [c[a] for c in codes], [c[b] for c in codes]
        enc_a, tables = _encode_all(codes_a, sizes, y[a], folds, smoothing)
        linear = Linear.fit(model.design(X.iloc[a], codes_a, enc_a), y[a], model.task, strength)
        out[b] = linear.margin(model.design(X.iloc[b], codes_b, [t[c] for t, c in zip(tables, codes_b)]))
    return out


# Boosters

def _fit_lgbm(model, view, y, margin, valid, params, task, cat_cols, device, seed):
    import lightgbm as lgb

    from models.tabular import EARLY_STOP, _threads
    params = {"objective": "regression" if task == "regression" else "binary", **params, "seed": seed,
              "num_threads": _threads(), "verbose": -1}
    rounds = int(params.pop("n_estimators"))
    cats = [c for c in cat_cols if c in view.columns] or "auto"
    train = lgb.Dataset(view, label=y, init_score=margin, categorical_feature=cats, free_raw_data=True)
    if valid is None:
        model.booster = lgb.train(params, train, num_boost_round=rounds)
        model.best_iteration = None
    else:
        view_va, margin_va, y_va = valid
        held = lgb.Dataset(view_va, label=y_va, init_score=margin_va, reference=train)
        model.booster = lgb.train(params, train, num_boost_round=rounds, valid_sets=[held],
                                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        model.best_iteration = int(model.booster.best_iteration)
    return model.booster.feature_name(), model.booster.feature_importance("gain")


def _fit_xgb(model, view, y, margin, valid, params, task, cat_cols, device, seed):
    import xgboost as xgb

    from models.tabular import EARLY_STOP, _threads
    params = dict(params)
    rounds = int(params.pop("n_estimators"))
    # The defaults are written for LightGBM; its names are translated so one spec works with both boosters.
    leaves = int(params.pop("num_leaves", 4))
    params.setdefault("max_depth", max(2, int(np.ceil(np.log2(leaves)))))
    child = params.pop("min_child_samples", None)
    if child is not None:       # LightGBM counts rows; XGBoost sums the hessian
        params.setdefault("min_child_weight", child * (1.0 if task == "regression" else float(np.mean(y) * (1 - np.mean(y)))))
    params.pop("subsample_freq", None)
    params = {"objective": "reg:squarederror" if task == "regression" else "binary:logistic", "max_bin": 256, **params,
              "tree_method": "hist", "device": "cuda" if device == "gpu" else "cpu", "nthread": _threads(), "seed": seed}
    train = xgb.QuantileDMatrix(view, label=y, base_margin=margin, enable_categorical=True, max_bin=params["max_bin"])
    if valid is None:
        model.booster = xgb.train(params, train, rounds)
        model.best_iteration = None
    else:
        view_va, margin_va, y_va = valid
        held = xgb.QuantileDMatrix(view_va, label=y_va, base_margin=margin_va, enable_categorical=True, ref=train)
        model.booster = xgb.train(params, train, rounds, evals=[(held, "valid")], early_stopping_rounds=EARLY_STOP,
                                  verbose_eval=False)
        model.best_iteration = int(model.booster.best_iteration)
    model.booster.set_param({"device": "cpu"})
    score = model.booster.get_score(importance_type="total_gain")
    return list(score), list(score.values())


def _xgb_trees(booster, view: pd.DataFrame, best_iteration: int | None) -> np.ndarray:
    import xgboost as xgb
    data = xgb.DMatrix(view, base_margin=np.zeros(len(view)), enable_categorical=True)
    stop = 0 if best_iteration is None else best_iteration + 1
    return booster.predict(data, output_margin=True, iteration_range=(0, stop)).astype(np.float64)


def glmboost_predict(model: GLMBoostModel, X: pd.DataFrame, task: str) -> np.ndarray:
    raw = model.raw_score(X)
    return raw if task == "regression" else 1 / (1 + np.exp(-raw))
