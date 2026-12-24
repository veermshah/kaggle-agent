"""Numerical core of ensembling: blend spaces, fast repeated scoring, hill climbing and linear stacking.

Nothing here knows about experiments or folds beyond plain arrays; experiments/ensemble.py decides which rows
weights may be fit on, so the nested-CV honesty lives in one place.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import expit, log_softmax, logit
from scipy.stats import rankdata

SPACES = ("prob", "logit", "rank")
STEPS = (0.5, 0.25, 0.1, 0.05, 0.02, 0.01)
MAX_NEGATIVE = 0.2            # most negative weight one member may get when negative weights are allowed
AUC_BINS = 1 << 16
EXACT_AUC_ROWS = 20_000       # below this, exact AUC is just as fast as the binned one
SLOW_METRIC_ROWS = 100_000    # search subsample for metrics without a fast implementation
# Ridge strengths for the stacker, per row, so the same grid suits 800 rows and 800k rows.
L2_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
BLOCK_ROWS = 50_000           # Newton steps sum over blocks: a second weighted copy of X would double the memory
L2_GRID_REGRESSION = L2_GRID + (1.0, 10.0)     # with few rows, only a near-average survives outliers


def ranks(p: np.ndarray) -> np.ndarray:
    """Ranks scaled into (0, 1); ties share their average rank."""
    return (rankdata(p) - 0.5) / len(p)


def to_space(task: str, space: str, p: np.ndarray) -> np.ndarray:
    """Map predictions to the space they are averaged in. 'logit' weighs confident predictions properly
    (averaging probabilities shrinks them towards the middle); 'rank' ignores calibration altogether; 'log' suits
    relative errors, where being 10% off matters the same for small and large targets."""
    if space == "rank":
        return ranks(p)
    if space == "logit" and task == "binary":
        return logit(np.clip(p, 1e-7, 1 - 1e-7))
    if space == "logit" and task == "multiclass":
        return np.log(np.clip(p, 1e-9, 1.0))
    if space == "log":
        return np.log1p(np.clip(p, 0, None))
    return np.asarray(p, dtype=float)


def from_space(task: str, space: str, z: np.ndarray) -> np.ndarray:
    if space == "logit" and task == "binary":
        return expit(z)
    if space == "logit" and task == "multiclass":
        return np.exp(log_softmax(z, axis=1))
    if space == "log":
        return np.expm1(z)
    if task == "multiclass":
        return z / z.sum(axis=1, keepdims=True)
    return z


class FastAUC:
    """ROC AUC for many score vectors over the same rows. Sorting 700k rows per candidate made hill climbing
    take minutes; counting scores into 65k equal bins is ~20x faster and, because pairs sharing a bin count as
    half, off by far less than any difference worth acting on. Final scores always use the exact metric."""

    def __init__(self, y: np.ndarray):
        self.order = np.concatenate([np.flatnonzero(y == 0), np.flatnonzero(y == 1)])
        self.n_neg = int((y == 0).sum())
        self.n_pos = len(y) - self.n_neg

    def __call__(self, z: np.ndarray) -> float:
        """z must already be in self.order (negatives first)."""
        if not self.n_neg or not self.n_pos:
            return 0.5
        if len(z) <= EXACT_AUC_ROWS:
            pos = rankdata(z)[self.n_neg:].sum()
            return float((pos - self.n_pos * (self.n_pos + 1) / 2) / (self.n_pos * self.n_neg))
        lo, hi = float(z.min()), float(z.max())
        if hi <= lo:
            return 0.5
        bins = ((z - lo) * ((AUC_BINS - 1) / (hi - lo))).astype(np.intp)
        neg = np.bincount(bins[: self.n_neg], minlength=AUC_BINS)
        pos = np.bincount(bins[self.n_neg:], minlength=AUC_BINS)
        return float(pos @ (np.cumsum(neg) - 0.5 * neg) / (self.n_pos * self.n_neg))


class Objective:
    """Scores blends of a fixed set of rows; higher is always better. `take` reorders (and for slow metrics
    subsamples) member predictions once, so each evaluation only touches contiguous memory."""

    def __init__(self, metric: Any, task: str, space: str, y: np.ndarray, full_score: Callable, seed: int = 0):
        self.metric, self.task, self.space = metric, task, space
        self.full_score = full_score
        self.auc = FastAUC(y) if metric.name == "roc_auc" and task == "binary" else None
        if self.auc is not None:
            self.rows = self.auc.order
        elif len(y) > SLOW_METRIC_ROWS and metric.name not in ("logloss", "rmse", "mse", "mae"):
            self.rows = np.sort(np.random.default_rng(seed).choice(len(y), SLOW_METRIC_ROWS, replace=False))
        else:
            self.rows = np.arange(len(y))
        self.y = y[self.rows]
        if metric.name == "logloss" and task == "binary":
            self.sign = np.where(self.y == 1, 1.0, -1.0).astype(np.float32)

    def take(self, z: np.ndarray) -> np.ndarray:
        return z[self.rows].astype(np.float32)

    def __call__(self, z: np.ndarray) -> float:
        if self.auc is not None:
            return self.auc(z)       # rank metric: any monotone space scores the same
        if self.metric.name == "logloss" and self.task == "binary" and self.space == "logit":
            return -float(np.logaddexp(0.0, -self.sign * z).mean(dtype=float))
        p = from_space(self.task, self.space, z)
        if self.metric.name == "logloss":
            own = p[np.arange(len(p)), self.y] if p.ndim == 2 else np.where(self.y == 1, p, 1 - p)
            return float(np.log(np.clip(own, 1e-15, 1.0)).mean(dtype=float))
        if self.metric.name in ("rmse", "mse"):
            return -float(np.mean((self.y - p) ** 2))
        if self.metric.name == "mae":
            return -float(np.mean(np.abs(self.y - p)))
        s = self.full_score(self.y, p)
        return s if self.metric.greater_is_better else -s


def hill_climb(preds: list[np.ndarray], objective: Objective, allow_negative: bool = False,
               max_iter: int = 200) -> np.ndarray:
    """Greedy blend: start at the best single model, then repeatedly move a share `step` of the weight to (or
    away from) whichever member helps most, shrinking the step when nothing helps. Weights sum to 1 and stay
    >= 0, or >= -MAX_NEGATIVE with allow_negative (subtracting a model that repeats another one's mistakes)."""
    M = [objective.take(p) for p in preds]
    scores = [objective(m) for m in M]
    best = int(np.argmax(scores))
    w = np.zeros(len(M))
    w[best] = 1.0
    current, score = M[best].copy(), scores[best]
    floor = -MAX_NEGATIVE if allow_negative else 0.0
    tol = 1e-7 * max(abs(score), 1e-3)
    level = 0
    for _ in range(max_iter):
        step = STEPS[level]
        top = (score + tol, None)
        for j, m in enumerate(M):
            for s in (step, -step / (1 - step)):      # the second one undoes the first exactly
                moved = w * (1 - s)
                moved[j] += s
                if moved.min() < floor - 1e-12:
                    continue
                cand = objective((1 - np.float32(s)) * current + np.float32(s) * m)
                if cand > top[0]:
                    top = (cand, (j, s))
        if top[1] is None:
            level += 1
            if level == len(STEPS):
                break
            continue
        j, s = top[1]
        w *= 1 - s
        w[j] += s
        w[np.abs(w) < 1e-9] = 0.0
        # Rebuild from the weights so float32 rounding cannot accumulate over many moves.
        current = sum(np.float32(a) * m for a, m in zip(w, M) if a)
        score = objective(current)
    return w / w.sum()


# Linear stacking

def fit_linear(task: str, X: np.ndarray, y: np.ndarray, l2: float, start: np.ndarray | None = None,
               max_iter: int = 25) -> np.ndarray:
    """Logistic (Newton) or least-squares regression of y on member columns, intercept last. The ridge penalty
    pulls towards the plain average (every weight 1/m) and not towards zero: members are near-copies of each
    other, so the average is the natural answer when the data cannot tell them apart."""
    n, m = X.shape
    prior = np.append(np.full(m, 1.0 / m), 0.0)
    A = np.column_stack([X, np.ones(n)])
    if task == "regression":
        reg = np.append(np.full(m, l2 * n * max(float(np.var(y)), 1e-12)), 0.0)
        return np.linalg.lstsq(A.T @ A + np.diag(reg), A.T @ y + reg * prior, rcond=None)[0]
    reg = np.append(np.full(m, l2 * n), 1e-9 * n)

    def loss(b: np.ndarray) -> float:
        z = A @ b
        return float(np.logaddexp(0, z).sum() - y @ z + 0.5 * reg @ (b - prior) ** 2)

    coef = prior.copy() if start is None else start.copy()
    value = loss(coef)
    for _ in range(max_iter):
        p = expit(A @ coef)
        grad = A.T @ (p - y) + reg * (coef - prior)
        hess, curve = np.diag(reg + 1e-9 * n), p * (1 - p)
        for i in range(0, n, BLOCK_ROWS):
            block = A[i:i + BLOCK_ROWS]
            hess += (block * curve[i:i + BLOCK_ROWS, None]).T @ block
        step = np.linalg.solve(hess, grad)
        t, new = 1.0, loss(coef - step)
        while new > value and t > 1e-4:               # damping: plain Newton can overshoot on separable data
            t /= 2
            new = loss(coef - t * step)
        if new > value:
            break
        done = value - new < 1e-9 * n
        coef, value = coef - t * step, new
        if done:
            break
    return coef


def apply_linear(task: str, X: np.ndarray, coef: np.ndarray) -> np.ndarray:
    z = X @ coef[:-1] + coef[-1]
    return expit(z) if task == "binary" else z
