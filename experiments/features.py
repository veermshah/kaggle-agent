"""Named, deterministic feature recipes.

Unsupervised recipes run on train+test together (they never see the target). Target encodings are only planned
here; experiments/encoding.py computes them inside the CV loop, out-of-fold. `custom:<name>` loads an approved module from
the workspace's custom_features directory (see experiments/custom_code.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from competitions.tabular import TabularData
from experiments.encoding import (DEFAULT_N_PAIRS, DEFAULT_SMOOTHING, EncodingPlan, combine, factorize,
                                  known_part, numeric_part, parse_part, split_key)

RECIPES = {
    "missing_indicators": "binary is-missing flags plus a per-row missing count",
    "count_encoding": "frequency of each categorical / low-cardinality value across train+test",
    "datetime_parts": "year, month, day, weekday, hour, day-of-year from datetime columns",
    "row_stats": "row-wise mean/std/min/max/zero-count over numeric columns",
    "numeric_interactions": "pairwise products and ratios of the most important numeric columns",
    "log_numeric": "log1p of skewed non-negative numeric columns",
    "text_basic": "character and word counts of free-text columns",
    "target_encoding": "out-of-fold smoothed target mean for categorical columns (binary/regression)",
    "numeric_target_encoding": "out-of-fold target mean of each exact numeric value (Playground trick: synthetic "
                               "rows keep the original data's value-target links)",
    "te_pairs": "out-of-fold target mean of the column pairs whose joint value explains most beyond the two columns "
                "alone, chosen inside each training fold (feature_params: te_n_pairs, te_pair_columns)",
    "categorical_combos": "pairwise combinations of the categorical / low-cardinality columns as new categoricals",
    "original_target_stats": "per-value target mean and count looked up in the original dataset "
                             "(needs `original add`; counts as external data)",
}
ORIGINAL_RECIPES = {"original_target_stats"}
COMBO_MAX_CARD = 64
RARE_MIN_COUNT = 3


@dataclass
class FeatureFrame:
    train: pd.DataFrame
    test: pd.DataFrame
    categorical: list[str]
    encoding: EncodingPlan = field(default_factory=EncodingPlan)
    original: pd.DataFrame | None = None       # features for the original dataset's rows (if included)

    @property
    def target_encode(self) -> list[str]:
        """Keys that are target-encoded in every fold (te_pairs adds its own per fold)."""
        return self.encoding.keys


def validate_recipes(recipes: list[str]) -> list[str]:
    bad = [r for r in recipes if r not in RECIPES and not r.startswith("custom:")]
    if bad:
        raise ValueError(f"Unknown feature recipes {bad}. Available: {sorted(RECIPES)} or custom:<name>")
    return sorted(set(recipes))


def build_features(data: TabularData, recipes: list[str], params: dict[str, Any] | None = None,
                   custom_loader=None, include_original: bool = False) -> FeatureFrame:
    """Features for train and test, plus the original dataset's rows when `include_original` (they are then
    part of every unsupervised statistic, and the trainer can append them to each training fold)."""
    params = params or {}
    recipes = validate_recipes(recipes)
    if (include_original or ORIGINAL_RECIPES & set(recipes)) and data.original is None:
        raise ValueError("This experiment uses the original dataset, but none is registered: "
                         "python main.py original add ...")
    ctypes = data.column_types
    n_train, n_test = len(data.train), len(data.test)
    frames = [data.train, data.test] + ([data.original] if include_original else [])
    df = pd.concat(frames, ignore_index=True)
    out: dict[str, pd.Series] = {}
    numeric = [c for c in ctypes.get("numeric", []) if c in df.columns]
    categorical = [c for c in ctypes.get("categorical", []) if c in df.columns]

    for c in numeric:
        out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")

    cat_cols = []
    for c in categorical:
        s = df[c].astype("string")
        counts = s.value_counts()
        rare = counts.index[counts < RARE_MIN_COUNT]
        if len(rare):
            s = s.where(~s.isin(rare), "__rare__")
        out[c] = s.astype("category")
        cat_cols.append(c)

    for c in ctypes.get("datetime", []):
        if c not in df.columns:
            continue
        dt = pd.to_datetime(df[c], errors="coerce", format="mixed")
        out[f"{c}_ts"] = (dt.astype("int64") // 10**9).where(dt.notna()).astype("float32")
        if "datetime_parts" in recipes:
            out[f"{c}_year"] = dt.dt.year.astype("float32")
            out[f"{c}_month"] = dt.dt.month.astype("float32")
            out[f"{c}_day"] = dt.dt.day.astype("float32")
            out[f"{c}_weekday"] = dt.dt.weekday.astype("float32")
            out[f"{c}_dayofyear"] = dt.dt.dayofyear.astype("float32")
            if (dt.dt.hour.fillna(0) != 0).any():
                out[f"{c}_hour"] = dt.dt.hour.astype("float32")

    if "text_basic" in recipes:
        for c in ctypes.get("text", []):
            s = df[c].fillna("").astype(str)
            out[f"{c}_len"] = s.str.len().astype("float32")
            out[f"{c}_words"] = s.str.split().str.len().astype("float32")

    if "missing_indicators" in recipes:
        miss_cols = [c for c in numeric + categorical if df[c].isna().any()]
        for c in miss_cols:
            out[f"{c}_isna"] = df[c].isna().astype("uint8")
        if miss_cols:
            out["row_n_missing"] = df[miss_cols].isna().sum(axis=1).astype("float32")

    if "count_encoding" in recipes:
        for c in categorical + [c for c in numeric if df[c].nunique() <= 255]:
            out[f"{c}_count"] = df[c].map(df[c].value_counts(dropna=False)).astype("float32")

    if "row_stats" in recipes and len(numeric) >= 3:
        m = df[numeric].astype("float32")
        out["row_mean"] = m.mean(axis=1)
        out["row_std"] = m.std(axis=1)
        out["row_min"] = m.min(axis=1)
        out["row_max"] = m.max(axis=1)
        out["row_n_zero"] = (m == 0).sum(axis=1).astype("float32")

    if "categorical_combos" in recipes:
        pool = [c for c in categorical if df[c].nunique() <= COMBO_MAX_CARD]
        pool += [c for c in numeric if 2 < df[c].nunique() <= COMBO_MAX_CARD]
        pool = [c for c in params.get("combo_columns", []) if c in pool] or pool[:6]
        for a, b in combinations(pool, 2):
            name = f"{a}__{b}"
            combo = df[a].astype("string").fillna("nan") + "|" + df[b].astype("string").fillna("nan")
            counts = combo.value_counts()
            combo = combo.where(~combo.isin(counts.index[counts < RARE_MIN_COUNT]), "__rare__")
            out[name] = combo.astype("category")
            cat_cols.append(name)

    if "original_target_stats" in recipes:
        out.update(_original_target_stats(data, df, numeric + categorical, n_train + n_test, include_original))

    if "numeric_interactions" in recipes:
        cols = [c for c in params.get("interaction_columns", []) if c in numeric] or numeric[:6]
        for a, b in combinations(cols[:6], 2):
            x, y = out[a], out[b]
            out[f"{a}_x_{b}"] = (x * y).astype("float32")
            out[f"{a}_div_{b}"] = (x / y.where(y != 0)).astype("float32")

    if "log_numeric" in recipes:
        for c in numeric:
            s = out[c]
            if s.min() >= 0 and s.skew() > 2:
                out[f"{c}_log1p"] = np.log1p(s).astype("float32")

    for r in recipes:
        if r.startswith("custom:"):
            if custom_loader is None:
                raise ValueError(f"Recipe {r} needs a custom feature loader")
            custom_df = df.copy()
            if data.id_column and data.train_ids is not None and data.test_ids is not None:
                ids = [data.train_ids, data.test_ids]
                if include_original:
                    ids.append(pd.Series([None] * len(data.original), dtype=data.train_ids.dtype
                                         if data.train_ids.dtype.kind in "OSU" else "float64"))
                custom_df.insert(0, data.id_column, pd.concat(ids, ignore_index=True))
            extra = custom_loader(r.split(":", 1)[1])(custom_df)
            if len(extra) != len(df):
                raise ValueError(f"Custom feature {r} returned {len(extra)} rows, expected {len(df)}")
            for c in extra.columns:
                out[f"{r.split(':', 1)[1]}__{c}"] = extra[c].reset_index(drop=True)

    X = pd.DataFrame(out)
    encoding = _encoding_plan(data, df, X, recipes, params, cat_cols, numeric, categorical)
    orig = X.iloc[n_train + n_test:].reset_index(drop=True) if include_original else None
    return FeatureFrame(X.iloc[:n_train].reset_index(drop=True),
                        X.iloc[n_train:n_train + n_test].reset_index(drop=True), cat_cols, encoding, orig)


def _encoding_plan(data: TabularData, df: pd.DataFrame, X: pd.DataFrame, recipes: list[str], params: dict[str, Any],
                   cat_cols: list[str], numeric: list[str], categorical: list[str]) -> EncodingPlan:
    """Collect the keys to target-encode and factorize them once. The older recipes encode the model's own
    columns (rare levels merged, float32); te_columns and te_pairs use the raw values, or a generated column
    such as custom:route's `route__key` when the name is not a raw one."""
    if data.task_type not in ("binary", "regression"):
        if params.get("te_columns") or "te_pairs" in recipes:
            raise ValueError("te_columns and te_pairs support binary and regression targets only")
        return EncodingPlan()
    keys: list[str] = []
    if "target_encoding" in recipes:
        keys += cat_cols
    if "numeric_target_encoding" in recipes:
        keys += [c for c in numeric if 2 < df[c].nunique() <= max(50, len(df) // 4)]
    # A column named in te_columns as well gets the newer encoding (raw values, shared value for dense cells).
    keys = [c for c in keys if c not in params.get("te_columns", [])]
    codes = {c: factorize(X[c]) for c in keys}
    strict = set(keys)

    names = list(dict.fromkeys([*df.columns, *X.columns]))
    raw: dict[str, np.ndarray] = {}

    def raw_codes(c: str) -> np.ndarray:
        if c not in raw:
            part = None if c in names else parse_part(c)
            column = part[2] if part else c
            values = df[column] if column in df.columns else X[column]
            if part:
                if not pd.api.types.is_numeric_dtype(values):
                    raise ValueError(f"{c}: digit keys need a numeric column")
                values = pd.Series(numeric_part(values.to_numpy(dtype=float, na_value=np.nan), part[0], part[1]))
            raw[c] = factorize(values)
        return raw[c]

    for key in params.get("te_columns", []):
        parts = split_key(key, names)
        joint = raw_codes(parts[0])
        for p in parts[1:]:
            joint = combine(joint, raw_codes(p))
        keys.append(key)
        codes[key] = joint

    pair_columns: list[str] = []
    if "te_pairs" in recipes:
        pair_columns = params.get("te_pair_columns") or numeric + categorical
        unknown = [c for c in pair_columns if not known_part(c, names)]
        if unknown:
            raise ValueError(f"te_pair_columns: unknown column(s) {unknown}")
        pair_columns = [c for c in pair_columns if raw_codes(c).max() > 0]
        for c in pair_columns:
            codes.setdefault(c, raw_codes(c))
    smoothing = params.get("te_smoothing", DEFAULT_SMOOTHING)
    return EncodingPlan(keys, codes, list(smoothing) if isinstance(smoothing, (list, tuple)) else [float(smoothing)],
                        "count" in params.get("te_stats", []), pair_columns,
                        int(params.get("te_n_pairs", DEFAULT_N_PAIRS)) if pair_columns else 0, strict)


def _original_target_stats(data: TabularData, df: pd.DataFrame, columns: list[str], n_comp: int,
                           include_original: bool, n_inner: int = 5) -> dict[str, pd.Series]:
    """For each column, the original dataset's target mean (per class for multiclass) and row count for
    that exact value. Competition rows look values up in the whole original dataset. When the original
    rows are themselves in the frame (to be trained on), they get out-of-fold values so a row never sees
    its own target."""
    orig, y = data.original, data.y_original
    if data.task_type == "multiclass":
        targets = {f"p{k}": (y == k).astype(float) for k in range(data.n_classes)}
    else:
        targets = {"mean": y.astype(float)}
    out: dict[str, pd.Series] = {}
    folds = np.arange(len(orig)) % n_inner
    np.random.default_rng(0).shuffle(folds)
    for c in columns:
        keys_orig = orig[c].astype("string").fillna("__nan__").reset_index(drop=True)
        keys_all = df[c].astype("string").fillna("__nan__").reset_index(drop=True)
        counts = keys_orig.value_counts()
        cnt = keys_all.map(counts).astype("float32")
        for tname, t in targets.items():
            table = pd.Series(t).groupby(keys_orig.to_numpy()).mean()
            col = keys_all.map(table).astype("float32")
            if include_original:
                own = np.full(len(orig), np.nan, dtype="float32")
                for f in range(n_inner):
                    fit, app = folds != f, folds == f
                    sub = pd.Series(t[fit]).groupby(keys_orig[fit].to_numpy()).mean()
                    own[app] = keys_orig[app].map(sub).to_numpy(dtype="float32", na_value=np.nan)
                col.iloc[n_comp:] = own
            out[f"orig_{tname}_{c}"] = col
        if include_original:
            own_cnt = cnt.iloc[n_comp:].to_numpy() * (n_inner - 1) / n_inner
            cnt.iloc[n_comp:] = own_cnt.astype("float32")
        out[f"orig_count_{c}"] = cnt
    return out
