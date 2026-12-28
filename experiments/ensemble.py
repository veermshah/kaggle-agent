"""Blending out-of-fold predictions.

Weights are fit with nested cross-validation over the same folds: for each fold, weights come from the
other folds' OOF rows only, so the reported ensemble CV score is not inflated by fitting weights on the
rows it is scored on. Everything chosen from data (weights, the stacker's regularization, calibration) is
chosen inside that nesting. Final weights (for test/holdout) are then fit on all OOF rows.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from evaluation.metrics import Metric, fit_threshold
from evaluation.validation import fold_ids, fold_split
from experiments.blending import (L2_GRID, L2_GRID_REGRESSION, Objective, apply_linear, fit_linear, from_space,
                                  hill_climb, to_space)
from experiments.trainer import CVContext, CVResult, load_predictions, oof_mask

log = logging.getLogger("kaggle_agent.ensemble")

DEFAULT_MAX_CORR = 0.9999      # automatic selection only: near-copies of one model, not merely strong ones
MULTICLASS_STACK_ROWS = 100_000


def _platt(p_fit: np.ndarray, y_fit: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    def x(p: np.ndarray) -> np.ndarray:
        return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(C=1e4).fit(x(p_fit), y_fit)
    return lambda p: lr.predict_proba(x(p))[:, 1]


def blend_space(spec: dict[str, Any], metric: Metric | None = None) -> str:
    """The space members are averaged in. rank_mean is the older name for a mean in rank space. RMSLE is always
    blended on logs: on raw values a few large targets decide the weights and blends lose to their best member."""
    if metric is not None and metric.name == "rmsle":
        return "log"
    if spec["method"] == "rank_mean":
        return "rank"
    return spec.get("space", "logit" if spec["method"] == "stack" else "prob")


def check_ensemble(ctx: CVContext, spec: dict[str, Any], members: list[dict]) -> None:
    if len(members) < 2:
        raise ValueError(f"An ensemble needs at least two successful member experiments, got {len(members)} "
                         "(automatic selection also drops near-copies above max_corr)")
    method, space, metric = spec["method"], blend_space(spec), ctx.metric
    if space == "rank" and not (metric.name == "roc_auc" and ctx.task == "binary"):
        raise ValueError(f"{'rank_mean' if method == 'rank_mean' else 'rank space'} is only meaningful for "
                         "rank-based metrics (binary roc_auc)")
    if space == "logit" and ctx.task == "regression" and method != "stack":
        raise ValueError("logit space needs class probabilities; regression blends use the raw values")
    if spec.get("allow_negative") and ctx.task != "regression" and space != "logit":
        raise ValueError("allow_negative needs space=logit: a negative weight can push averaged probabilities "
                         "or ranks outside [0, 1]")
    if spec.get("calibrate") and method == "stack":
        raise ValueError("stacking already fits a logistic meta-model; calibrate is not needed")
    if spec.get("calibrate") and not (ctx.task == "binary" and metric.needs == "proba"):
        raise ValueError("calibration applies to binary probability metrics only")


def nested_groups(folds: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Group id per row (-1 = unused) for the nested CV: the competition folds, or five random groups when a
    single validation fold leaves nothing else to fit weights on."""
    groups = np.where(mask & (folds >= 0), folds, -1)
    if len(fold_ids(groups)) < 2:
        rows = np.flatnonzero(groups >= 0)
        groups[rows] = np.random.default_rng(0).permutation(len(rows)) % 5
    return groups


# Blenders: fit(rows) learns weights on those rows only and returns them.

class WeightedBlend:
    """mean / rank_mean / hill_climb: weights summing to one, applied in the blend space."""

    def __init__(self, ctx: CVContext, spec: dict[str, Any], Z: list[np.ndarray], groups: np.ndarray):
        self.ctx, self.spec, self.Z, self.space = ctx, spec, Z, blend_space(spec, ctx.metric)

    def fit(self, rows: np.ndarray) -> np.ndarray:
        m = len(self.Z)
        if self.spec["method"] in ("mean", "rank_mean"):
            return np.full(m, 1 / m)
        y = self.ctx.data.y[rows]
        objective = Objective(self.ctx.metric, self.ctx.task, self.space, y, self.ctx.score)
        return hill_climb([z[rows] for z in self.Z], objective, bool(self.spec.get("allow_negative")))

    def apply(self, w: np.ndarray, Z: list[np.ndarray]) -> np.ndarray:
        return from_space(self.ctx.task, self.space, sum(a * z for a, z in zip(w, Z) if a))

    def describe(self, w: np.ndarray) -> list[float]:
        return [float(a) for a in w]


class LinearStack:
    """Ridge-regularized linear meta-model on member logits (raw values for regression). The regularization
    is chosen by cross-validation over the groups inside the rows it is fit on."""

    def __init__(self, ctx: CVContext, spec: dict[str, Any], Z: list[np.ndarray], groups: np.ndarray):
        self.ctx, self.groups = ctx, groups
        self.X, self.y = np.column_stack(Z), ctx.data.y
        self.space = "log" if blend_space(spec, ctx.metric) == "log" else None
        self.target = to_space(ctx.task, "log", self.y) if self.space else self.y
        self.ids = fold_ids(groups)
        self.cache: dict[tuple, np.ndarray] = {}      # (excluded groups, l2) -> coefficients
        self.chosen: list[float] = []

    def _coef(self, excluded: tuple[int, ...], l2: float) -> np.ndarray:
        key = (tuple(sorted(excluded)), l2)
        if key not in self.cache:
            rows = (self.groups >= 0) & ~np.isin(self.groups, excluded)
            near = [c for (e, _), c in self.cache.items() if e == key[0]]     # warm start from the last strength
            self.cache[key] = fit_linear(self.ctx.task, self.X[rows], self.target[rows], l2,
                                         start=near[-1] if near else None)
        return self.cache[key]

    def _predict(self, coef: np.ndarray, X: np.ndarray) -> np.ndarray:
        out = apply_linear(self.ctx.task, X, coef)
        return from_space(self.ctx.task, self.space, out) if self.space else out

    def _inner_score(self, outer: tuple[int, ...], l2: float) -> float:
        """Every remaining group is predicted by a model fit without it and without the outer group. The
        (outer, inner) pairs are symmetric, so the cache halves the work."""
        inner = [g for g in self.ids if g not in outer]
        pred = np.full(len(self.y), np.nan)
        for g in inner:
            rows = self.groups == g
            pred[rows] = self._predict(self._coef((*outer, g), l2), self.X[rows])
        rows = ~np.isnan(pred)
        if self.ctx.metric.needs == "label" and self.ctx.task == "binary":   # smooth stand-in for label metrics
            p = np.clip(np.where(self.y[rows] == 1, pred[rows], 1 - pred[rows]), 1e-15, 1)
            return float(np.log(p).mean())
        s = self.ctx.score(self.y[rows], pred[rows])
        return s if self.ctx.metric.greater_is_better else -s

    def fit(self, rows: np.ndarray) -> np.ndarray:
        outer = tuple(g for g in self.ids if not (rows & (self.groups == g)).any())
        inner = [g for g in self.ids if g not in outer]
        strengths = L2_GRID_REGRESSION if self.ctx.task == "regression" else L2_GRID
        grid = sorted(strengths, reverse=True)        # strong to weak: each fit warm-starts the next
        scores = [self._inner_score(outer, l2) for l2 in grid] if len(inner) > 1 else [0.0]
        l2 = grid[int(np.argmax(scores))]             # ties go to the stronger penalty
        self.chosen.append(l2)
        return self._coef(outer, l2)

    def apply(self, coef: np.ndarray, Z: list[np.ndarray]) -> np.ndarray:
        return self._predict(coef, np.column_stack(Z))

    def describe(self, coef: np.ndarray) -> list[float]:
        return [float(a) for a in coef[:-1]]


class MulticlassStack:
    """Multinomial logistic regression on every member's log-probabilities. C is picked on one held-out group
    inside the fit rows, and rows are capped, because lbfgs over members x classes columns is slow."""
    C_GRID = (0.001, 0.01, 0.1, 1.0)

    def __init__(self, ctx: CVContext, spec: dict[str, Any], Z: list[np.ndarray], groups: np.ndarray):
        self.ctx, self.groups, self.X, self.y = ctx, groups, np.hstack(Z), ctx.data.y
        self.m = len(Z)
        self.chosen: list[float] = []

    def _model(self, rows: np.ndarray, C: float) -> LogisticRegression:
        idx = np.flatnonzero(rows)
        if len(idx) > MULTICLASS_STACK_ROWS:
            idx = np.random.default_rng(0).choice(idx, MULTICLASS_STACK_ROWS, replace=False)
        return LogisticRegression(C=C, max_iter=1000).fit(self.X[idx], self.y[idx])

    def fit(self, rows: np.ndarray) -> LogisticRegression:
        present = fold_ids(np.where(rows, self.groups, -1))
        C = self.C_GRID[-1]
        if len(present) > 1:
            va = rows & (self.groups == present[-1])
            scores = [-float(np.log(np.clip(self._model(rows & ~va, c).predict_proba(self.X[va])[
                np.arange(int(va.sum())), self.y[va]], 1e-15, 1)).mean()) for c in self.C_GRID]
            C = self.C_GRID[int(np.argmin(scores))]
        self.chosen.append(C)
        return self._model(rows, C)

    def apply(self, model: LogisticRegression, Z: list[np.ndarray]) -> np.ndarray:
        return model.predict_proba(np.hstack(Z))

    def describe(self, model: LogisticRegression) -> list[float]:
        return [float(np.abs(b).mean()) for b in np.array_split(model.coef_, self.m, axis=1)]


def run_ensemble(ctx: CVContext, spec: dict[str, Any], members: list[dict]) -> tuple[CVResult, dict[str, Any]]:
    check_ensemble(ctx, spec, members)
    method, space, task, y = spec["method"], blend_space(spec, ctx.metric), ctx.task, ctx.data.y
    loaded = [load_predictions(ctx.ws.experiment_dir(m["id"])) for m in members]
    mask = np.logical_and.reduce([oof_mask(p["oof"]) for p in loaded])
    have_hold = all(p["holdout"] is not None for p in loaded)
    if method == "stack" and task == "regression" and space != "log":
        space = "prob"

    Z = []
    for p in loaded:
        z = np.full(p["oof"].shape, np.nan)
        z[mask] = to_space(task, space, p.pop("oof")[mask])      # pop: 50+ members should not be held twice
        Z.append(z)
    tests = [to_space(task, space, p["test"]) for p in loaded]
    holds = [to_space(task, space, p["holdout"]) for p in loaded] if have_hold else None

    ids = [str(m["id"]) for m in members]
    if spec.get("outside"):
        from experiments import outside
        others = outside.load(ctx.ws, spec["outside"])
        ids += [f"outside:{name}" for name in others.names]
        Z += list(np.array(others.oof).T)                        # float32: hundreds of members must fit in memory
        tests += list(np.array(others.test).T)
        if holds is not None:                                    # out-of-fold there too, unlike our own members
            holds += list(np.array(others.oof[ctx.holdout_idx]).T)

    groups = nested_groups(ctx.folds, mask)
    cls = WeightedBlend if method != "stack" else MulticlassStack if task == "multiclass" else LinearStack
    blender = cls(ctx, spec, Z, groups)

    def fit(rows: np.ndarray) -> tuple[Any, Callable[[list[np.ndarray]], np.ndarray]]:
        """Learn everything the ensemble needs from these rows; returns the weights and a predictor."""
        weights = blender.fit(rows)
        if not spec.get("calibrate"):
            return weights, lambda preds: blender.apply(weights, preds)
        platt = _platt(blender.apply(weights, [z[rows] for z in Z]), y[rows])
        return weights, lambda preds: platt(blender.apply(weights, preds))

    ens_oof = np.full(Z[0].shape, np.nan)
    for g in fold_ids(groups):
        rows = groups == g
        _, predict = fit((groups >= 0) & ~rows)
        ens_oof[rows] = predict([z[rows] for z in Z])
    weights, predict = fit(groups >= 0)
    test_pred, hold_pred = predict(tests), predict(holds) if have_hold else None
    if task == "regression" and ctx.config.get("target_non_negative"):
        ens_oof, test_pred = np.clip(ens_oof, 0, None), np.clip(test_pred, 0, None)
        hold_pred = np.clip(hold_pred, 0, None) if have_hold else None

    shares = {i: round(w, 4) for i, w in zip(ids, blender.describe(weights))}
    params = {"weights": shares, "method": method, "calibrate": bool(spec.get("calibrate")), "space": space}
    if method == "stack":
        params["regularization"] = {"nested": blender.chosen[:-1], "final": blender.chosen[-1]}
    result = _score(ctx, ens_oof, test_pred, hold_pred, len(ids), params)
    return result, {"weights": shares, "method": method, "space": space,
                    "member_cv": {str(m["id"]): m["cv_score"] for m in members}}


def _score(ctx: CVContext, oof: np.ndarray, test_pred: np.ndarray, hold_pred: np.ndarray | None, n_members: int,
           params: dict[str, Any]) -> CVResult:
    y, mask = ctx.data.y, oof_mask(oof)
    threshold = fit_threshold(ctx.metric, y[mask], oof[mask]) if ctx.task == "binary" else 0.5
    fold_scores = []
    for f in fold_ids(ctx.folds):
        va = fold_split(ctx.folds, f, ctx.scheme["strategy"])[1]
        va = va[mask[va]]
        fold_scores.append(float(ctx.score(y[va], oof[va], threshold)))
    hold = ctx.holdout_idx
    hold_score = ctx.score(y[hold], hold_pred, threshold) if hold_pred is not None and len(hold) else None
    return CVResult(oof, test_pred, hold_pred, fold_scores, float(ctx.score(y[mask], oof[mask], threshold)),
                    float(np.std(fold_scores)), hold_score, threshold, [], {}, n_members, params)


# Member selection

def diverse_order(experiments: list[dict], greater_is_better: bool) -> list[dict]:
    """Best first, but with the best of each model family up front, then the best of each family + feature set,
    then everything else: a blend gains more from a different kind of model than from a tenth variant of the
    leader, and a plain score ranking never reaches those."""
    ranked = sorted(experiments, key=lambda e: e["cv_score"], reverse=greater_is_better)
    seen_families, seen_sets, tiers = set(), set(), ([], [], [])
    for e in ranked:
        family = e.get("model_family")
        feature_set = (family, e.get("feature_set"))
        tier = 0 if family not in seen_families else 1 if feature_set not in seen_sets else 2
        seen_families.add(family)
        seen_sets.add(feature_set)
        tiers[tier].append(e)
    return [e for tier in tiers for e in tier]


def select_members(ctx: CVContext, candidates: list[dict], top_k: int,
                   max_corr: float = DEFAULT_MAX_CORR) -> list[dict]:
    """Pick up to top_k members automatically: diverse families and feature sets first, skipping near-copies
    (OOF correlation above max_corr). Members a spec lists explicitly never come through here."""
    chosen, columns = [], []
    ordered = diverse_order(candidates, ctx.metric.greater_is_better)
    for i, exp in enumerate(ordered):
        path = ctx.ws.experiment_dir(exp["id"]) / "oof.npy"
        if len(chosen) >= top_k:
            rest = sorted(ordered[i:], key=lambda e: e["cv_score"], reverse=ctx.metric.greater_is_better)
            log.info("no room for %d more candidates (top_k %d); name one with `ensemble --members` to use it: %s",
                     len(rest), top_k, ", ".join(f"{e['id']} ({e['cv_score']:.6f})" for e in rest))
            break
        if not path.exists():
            continue
        oof = np.load(path)
        flat = oof.reshape(len(oof), -1)[oof_mask(oof)].ravel()
        z = ((flat - flat.mean()) / (flat.std() + 1e-12)).astype(np.float32)
        if any(len(z) == len(c) and float(z @ c) / len(z) > max_corr for c in columns):
            log.info("member %s skipped: near-copy of an already selected model", exp["id"])
            continue
        chosen.append(exp)
        columns.append(z)
    return sorted(chosen, key=lambda e: e["cv_score"], reverse=ctx.metric.greater_is_better)
