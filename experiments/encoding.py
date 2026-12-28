"""Fold-aware target encoding on integer codes.

Every key (a column's exact values, or a combination like "A+B") is factorized once over all rows; each fold
then only needs a few bincounts. Training rows are encoded out-of-fold with an inner K-fold, so the model does not
see a row's own target (except as one of thousands in very big cells, see DENSE_COUNT); validation, holdout and
test rows use statistics from the fold's training rows only, so scores stay honest either way.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

log = logging.getLogger("kaggle_agent.encoding")

DEFAULT_SMOOTHING = 20.0
DEFAULT_N_PAIRS = 12
N_INNER = 5
# Cells with at least this many training rows share one value (see encode_codes). Lower limits let a row's own target
# through. AUC lost to a pure-noise column on 700k rows, with this rule against strict folds: 0.00077 vs 0.00016 at
# 100, 0.00024 vs 0.00014 at 1000, 0.00018 vs 0.00013 at 5000 (columns sized so that every cell passes the limit).
DENSE_COUNT = 5000
PAIR_SCREEN_ROWS = 300_000      # rows used to rank candidate pairs inside a fold
PAIR_SCREEN_COLUMNS = 20        # strongest single columns that are combined into candidate pairs
# Digit keys: a part of a numeric column, usable wherever a column name is, e.g. "floor(a)+bin10(b)".
KEY_FUNCTIONS = {"floor": None, "digit": None, "bin": 10, "lead": 2, "last": 1}     # name -> default size
KEY_PART = re.compile(r"^(floor|digit|bin|lead|last)(\d{0,3})\((.+)\)$")


def factorize(s: pd.Series) -> np.ndarray:
    """Codes 0..k-1 for each distinct value, with missing values as their own level."""
    codes, _ = pd.factorize(s, use_na_sentinel=True)
    return (codes + 1 if (codes < 0).any() else codes).astype(np.int32)


def combine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Codes for the pair of two keys, compacted to the combinations that occur."""
    joint = a.astype(np.int64) * (int(b.max()) + 1) + b
    return pd.factorize(joint)[0].astype(np.int32)


def parse_part(part: str) -> tuple[str, int | None, str] | None:
    """'bin20(Age)' -> ('bin', 20, 'Age'); None when the text is not a digit key."""
    m = KEY_PART.match(part)
    if not m:
        return None
    name, size, column = m.group(1), m.group(2), m.group(3).strip()
    if KEY_FUNCTIONS[name] is None:
        return None if size else (name, None, column)
    n = int(size) if size else KEY_FUNCTIONS[name]
    return (name, n, column) if (2 <= n if name == "bin" else 1 <= n <= 9) else None


def base_column(part: str) -> str:
    """The column a key part reads: 'floor(Age)' -> 'Age', 'Age' -> 'Age'."""
    parsed = parse_part(part)
    return parsed[2] if parsed else part


def known_part(part: str, columns: Sequence[str]) -> bool:
    return part in columns or base_column(part) in columns


def numeric_part(values: Any, name: str, size: int | None = None) -> np.ndarray:
    """One part of each number, as floats with NaN for missing values:
    floor = integer part; digit = first decimal digit; binN = quantile bin out of N; leadN = first N digits
    with their magnitude (6472 -> 64 hundreds); lastN = last N digits of the integer part.

    Synthetic tables often change their target rate at integers and by decimal digit, which neither the raw number
    nor its exact value shows directly. The tolerance keeps 5.8 stored as float32 at digit 8, not 7."""
    x = np.asarray(values, dtype=np.float64)
    x = np.where(np.isfinite(x), x, np.nan)
    tol = 1e-6 + 1.2e-7 * np.abs(x)
    whole = np.floor(x + tol)
    if name == "floor":
        return whole
    if name == "digit":
        return np.clip(np.floor((x - whole) * 10 + 10 * tol), 0, 9)
    if name == "last":
        return np.mod(np.abs(whole), 10.0 ** size)
    if name == "lead":
        size_of = np.floor(np.log10(np.maximum(np.abs(whole), 1)) + 1e-12)
        unit = 10.0 ** np.maximum(size_of - size + 1, 0)
        return np.floor(whole / unit) * unit
    if name == "bin":
        return np.where(np.isnan(x), np.nan, np.searchsorted(bin_edges(x, size), x, side="right"))
    raise ValueError(f"unknown digit key {name!r}")


def bin_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Inner quantile edges; repeated values collapse, so a skewed column gets fewer bins."""
    seen = x[np.isfinite(x)]
    if not len(seen):
        return np.empty(0)
    return np.unique(np.quantile(seen, np.arange(1, n_bins) / n_bins, method="higher"))


def split_key(key: str, columns: Sequence[str]) -> list[str]:
    """'A+B' -> ['A', 'B'] and 'floor(A)+B' -> ['floor(A)', 'B']; an exact column name wins, so a column that
    contains '+' or looks like a digit key still works."""
    parts = [key] if known_part(key, columns) else [p.strip() for p in key.split("+")]
    unknown = [p for p in parts if not known_part(p, columns)]
    if unknown:
        raise ValueError(f"te_columns: unknown column(s) {unknown} in {key!r}")
    return parts


def inner_folds(n: int, seed: int, n_inner: int = N_INNER) -> np.ndarray:
    out = np.empty(n, dtype=np.int64)
    for i, (_, va) in enumerate(KFold(n_inner, shuffle=True, random_state=seed).split(np.empty(n))):
        out[va] = i
    return out


def encode_codes(codes: np.ndarray, y: np.ndarray, inner: np.ndarray, others: Sequence[np.ndarray],
                 smoothings: Sequence[float] = (DEFAULT_SMOOTHING,), dense: float = np.inf
                 ) -> tuple[list[np.ndarray], list[list[np.ndarray]]]:
    """Smoothed target means, (sum + prior * s) / (count + s), one array per smoothing level: out-of-fold for
    the training rows, full-training statistics for each array of codes in `others`.

    Training rows in cells of at least `dense` rows also get the full statistics. Out-of-fold values of a big
    cell differ only by which inner fold was left out, and a fold with more positives gets a lower value: with
    few distinct cells, trees split on exactly that and learn it backwards. One shared value per cell removes
    it, and in a cell that size a row's own target is a negligible part of the mean."""
    k = 1 + max([int(codes.max())] + [int(o.max()) for o in others if len(o)])
    n_inner = int(inner.max()) + 1
    cell = inner * k + codes
    count = np.bincount(cell, minlength=n_inner * k).reshape(n_inner, k).astype(float)
    total = np.bincount(cell, weights=y, minlength=n_inner * k).reshape(n_inner, k)
    prior = float(np.mean(y))
    count_all, total_all = count.sum(axis=0), total.sum(axis=0)
    out_count, out_total = count_all - count, total_all - total      # statistics without each inner fold

    def smooth(t: np.ndarray, c: np.ndarray, s: float) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            table = (t + prior * s) / (c + s)
        return np.where(c + s > 0, table, prior).astype(np.float32)

    tables = [smooth(total_all, count_all, s) for s in smoothings]
    own = [np.where(count_all >= dense, table, smooth(out_total, out_count, s)).ravel()[cell]
           for table, s in zip(tables, smoothings)]
    return own, [[t[o] for t in tables] for o in others]


@dataclass
class EncodingPlan:
    """What to encode, with the integer codes of every key over all rows (train, then test, then original)."""
    keys: list[str] = field(default_factory=list)
    codes: dict[str, np.ndarray] = field(default_factory=dict)
    smoothings: list[float] = field(default_factory=lambda: [DEFAULT_SMOOTHING])
    counts: bool = False
    pair_columns: list[str] = field(default_factory=list)     # non-empty: pick n_pairs of them inside each fold
    n_pairs: int = 0
    strict: set[str] = field(default_factory=set)     # keys of the older recipes: always out-of-fold, as before
    _picked: dict[tuple, list[str]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.keys or self.pair_columns)

    @property
    def n_features(self) -> int:
        possible = len(self.pair_columns) * (len(self.pair_columns) - 1) // 2
        return (len(self.keys) + min(self.n_pairs, possible)) * (len(self.smoothings) + self.counts)

    def key_codes(self, key: str) -> np.ndarray:
        if key not in self.codes:
            a, b = next(p for p in combinations(self.pair_columns, 2) if "+".join(p) == key)
            self.codes[key] = combine(self.codes[a], self.codes[b])
        return self.codes[key]

    def fold_keys(self, tr: np.ndarray, y: np.ndarray, seed: int) -> list[str]:
        """The fixed keys plus the pairs chosen from this fold's training rows only, so pair selection cannot
        leak validation targets. Cached per fold: a tuning run asks for the same folds again and again."""
        if not self.pair_columns:
            return self.keys
        ident = (len(tr), int(tr[0]), int(tr.sum()), float(np.sum(y)), seed)
        if ident not in self._picked:
            picked = rank_pairs({c: self.codes[c][tr] for c in self.pair_columns}, y, seed)[: self.n_pairs]
            self._picked[ident] = [f"{a}+{b}" for a, b, _ in picked]
            log.info("te_pairs picked %s", self._picked[ident])
        return self.keys + [p for p in self._picked[ident] if p not in self.keys]

    def encode(self, tr: np.ndarray, y: np.ndarray, others: dict[str, np.ndarray], seed: int
               ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        """Encoded columns for the training rows `tr` (global row numbers, y aligned with them) and for each
        other set of rows."""
        inner = inner_folds(len(tr), seed)
        own: dict[str, np.ndarray] = {}
        rest: dict[str, dict[str, np.ndarray]] = {name: {} for name in others}
        for key in self.fold_keys(tr, y, seed):
            codes = self.key_codes(key)
            enc, enc_others = encode_codes(codes[tr], y, inner, [codes[r] for r in others.values()], self.smoothings,
                                           np.inf if key in self.strict else DENSE_COUNT)
            names = [f"{key}_te"] + [f"{key}_te_s{s:g}" for s in self.smoothings[1:]]
            own.update(zip(names, enc))
            for name, cols in zip(others, enc_others):
                rest[name].update(zip(names, cols))
            if self.counts:                 # frequency over all rows; uses no target, so no fold handling
                freq = np.bincount(codes).astype(np.float32)
                own[f"{key}_te_count"] = freq[codes[tr]]
                for name, rows in others.items():
                    rest[name][f"{key}_te_count"] = freq[codes[rows]]
        return pd.DataFrame(own), {name: pd.DataFrame(cols) for name, cols in rest.items()}


def rank_pairs(codes: dict[str, np.ndarray], y: np.ndarray, seed: int = 0) -> list[tuple[str, str, float]]:
    """Column pairs ordered by how much their joint value explains beyond both columns on their own.

    Each column gets an out-of-fold encoding; y is regressed on the two encodings, and the gain is the squared
    error an out-of-fold encoding of the pair removes from that residual. Only pairs with a positive gain are
    returned, so noise-only pairs (which hurt out of fold) never make the list."""
    if len(y) > PAIR_SCREEN_ROWS:
        rows = np.random.default_rng(seed).choice(len(y), PAIR_SCREEN_ROWS, replace=False)
        codes, y = {c: v[rows] for c, v in codes.items()}, y[rows]
    inner = inner_folds(len(y), seed)
    centered = y - y.mean()
    single = {c: encode_codes(v, centered, inner, [])[0][0].astype(float) for c, v in codes.items()}

    def gain(target: np.ndarray, enc: np.ndarray) -> float:
        return float(np.mean(2 * target * enc - enc * enc))

    strongest = sorted(codes, key=lambda c: -gain(centered, single[c]))[:PAIR_SCREEN_COLUMNS]
    out = []
    for a, b in combinations([c for c in codes if c in strongest], 2):
        A = np.column_stack([single[a], single[b]])
        beta = np.linalg.lstsq(A.T @ A, A.T @ centered, rcond=None)[0]
        residual = centered - A @ beta
        g = gain(residual, encode_codes(combine(codes[a], codes[b]), residual, inner, [])[0][0].astype(float))
        if g > 0:
            out.append((a, b, g))
    return sorted(out, key=lambda t: -t[2])


def check_params(params: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the te_* keys of feature_params (other keys pass through untouched)."""
    out = dict(params)

    def names(key: str, limit: int) -> list[str]:
        v = out[key]
        if not isinstance(v, (list, tuple)) or not all(isinstance(c, str) and c.strip() for c in v):
            raise ValueError(f"feature_params.{key} must be a list of column names")
        if len(v) > limit:
            raise ValueError(f"feature_params.{key} accepts at most {limit} entries")
        return sorted(set(v))

    if "te_columns" in out:
        out["te_columns"] = names("te_columns", 200)
        too_deep = [k for k in out["te_columns"] if k.count("+") > 2]
        if too_deep:
            raise ValueError(f"te_columns combine at most three columns: {too_deep[:3]}")
    if "te_pair_columns" in out:
        out["te_pair_columns"] = names("te_pair_columns", 40)
    if "te_n_pairs" in out:
        out["te_n_pairs"] = int(out["te_n_pairs"])
        if not 1 <= out["te_n_pairs"] <= 100:
            raise ValueError("feature_params.te_n_pairs must be between 1 and 100")
    if "te_smoothing" in out:
        v = out["te_smoothing"]
        v = list(v) if isinstance(v, (list, tuple)) else [v]
        if not 1 <= len(v) <= 4 or not all(isinstance(s, (int, float)) and not isinstance(s, bool)
                                           and 0 <= s < 1e9 for s in v):
            raise ValueError("feature_params.te_smoothing must be one to four non-negative numbers")
        out["te_smoothing"] = [float(s) for s in dict.fromkeys(v)]
    if "te_stats" in out:
        if not isinstance(out["te_stats"], (list, tuple)) or set(out["te_stats"]) - {"mean", "count"}:
            raise ValueError("feature_params.te_stats must be a list drawn from ['mean', 'count']")
        out["te_stats"] = sorted(set(out["te_stats"]) | {"mean"})
    return out
