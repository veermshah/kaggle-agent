"""Survival rankers for a small, censored table. Every model has fit(X, t, e) and predict(X); higher = earlier event.

Only numpy, scipy, scikit-learn, lightgbm, xgboost and catboost are used, all of which are in Kaggle's offline image (lifelines
and scikit-survival are not). Ideas that public notebooks also use, written from scratch here: extra trees on
martingale residuals (prvsiyan), the pair loss and the degree-2 kernel (caoyupeng), several yearly horizons with
censoring weights (AlekseiProvorov, goodpjw2008).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor


# ---------------------------------------------------------------- metric and survival helpers
def comparable(t, e) -> np.ndarray:
    """comparable[i, j]: patient i progressed before j's time (or on the day j was censored)."""
    t, e = np.asarray(t, float), np.asarray(e).astype(bool)
    return ((t[:, None] < t[None]) | ((t[:, None] == t[None]) & ~e[None])) & e[:, None]


def c_index(t, e, risk) -> float:
    """Harrell's C, the same value as lifelines.utils.concordance_index(t, -risk, e)."""
    ok, r = comparable(t, e), np.asarray(risk, float)
    d = r[:, None] - r[None]
    n = ok.sum()
    return float(((d > 0) & ok).sum() + 0.5 * ((d == 0) & ok).sum()) / n if n else 0.5


def rank_score(x) -> np.ndarray:
    """Ranks as normal scores, so that both ends of a ranking count more than its middle when models are averaged."""
    x = np.asarray(x, float)
    return ndtri((rankdata(x) - 0.5) / len(x)) if len(x) else x


def nelson_aalen(t, e, at) -> np.ndarray:
    """Cumulative hazard of the sample (t, e) at the times ``at``."""
    times, inv = np.unique(t, return_inverse=True)
    d = np.bincount(inv, weights=np.asarray(e, float))
    risk = len(t) - np.concatenate([[0], np.cumsum(np.bincount(inv))[:-1]])
    return np.concatenate([[0], np.cumsum(d / risk)])[np.searchsorted(times, at, side="right")]


def martingale(t, e) -> np.ndarray:
    """Events a patient had beyond what the average hazard expects by that time: positive = progressed early."""
    return np.asarray(e, float) - nelson_aalen(t, e, t)


# ---------------------------------------------------------------- preprocessing
class Prep:
    """Median fill, winsorise at 1% and 99%, standardise. Fitted on the training rows only."""

    def fit(self, X: pd.DataFrame):
        A = X.to_numpy(float)
        self.cols = list(X)
        self.med = X.replace([np.inf, -np.inf], np.nan).median().fillna(0).to_numpy(float)
        A = self._fill(A)
        self.lo, self.hi = np.quantile(A, 0.01, axis=0), np.quantile(A, 0.99, axis=0)
        # a rare flag (under 1%) must not be clipped away
        flat = self.lo == self.hi
        self.lo[flat], self.hi[flat] = A.min(0)[flat], A.max(0)[flat]
        A = A.clip(self.lo, self.hi)
        self.mu, self.sd = A.mean(0), A.std(0)
        self.sd[self.sd < 1e-9] = 1.0
        return self

    def _fill(self, A):
        return np.where(np.isfinite(A), A, self.med)

    def __call__(self, X: pd.DataFrame) -> np.ndarray:
        return (self._fill(X[self.cols].to_numpy(float)).clip(self.lo, self.hi) - self.mu) / self.sd


# ---------------------------------------------------------------- losses on a risk score s (value, gradient)
class CoxLoss:
    """Negative Breslow log partial likelihood per event. ``weight`` optionally weighs each event."""

    def __init__(self, t, e, weight=None):
        self.order = np.argsort(-np.asarray(t, float), kind="stable")
        ts = np.asarray(t, float)[self.order]
        self.w = (np.asarray(e, float) * (1 if weight is None else weight))[self.order]
        self.last = np.searchsorted(-ts, -ts, side="right") - 1      # end of each tied block (times fall along order)
        self.first = np.searchsorted(-ts, -ts, side="left")
        self.n = self.w.sum()

    def __call__(self, s):
        s = np.asarray(s)[self.order]
        top = s.max()
        ex = np.exp(s - top)
        at_risk = np.cumsum(ex)[self.last]
        value = -(self.w * (s - top - np.log(at_risk))).sum() / self.n
        tail = np.cumsum((self.w / at_risk)[::-1])[::-1]             # events at or before each patient's own time
        g = np.empty_like(s)
        g[self.order] = -(self.w - ex * tail[self.first]) / self.n
        return value, g


class PairLoss:
    """Logistic loss over comparable pairs, a smooth stand-in for 1 - C."""

    def __init__(self, t, e, weight=None):
        self.ev = np.flatnonzero(np.asarray(e).astype(bool))
        ok = comparable(t, e)[self.ev].astype(float)
        self.ok = ok if weight is None else ok * np.asarray(weight)[self.ev][:, None]
        self.n = self.ok.sum()

    def __call__(self, s):
        m = s[self.ev][:, None] - s[None]
        p = expit(-m) * self.ok
        value = (np.logaddexp(0, -m) * self.ok).sum() / self.n
        g = p.sum(0) / self.n
        g[self.ev] -= p.sum(1) / self.n
        return value, g


LOSSES = {"cox": CoxLoss, "pair": PairLoss}


class Ridge:
    """Penalised linear model with a Cox or a pair loss. kernel="poly2" lets every pair of features interact, with the
    same treatment for every column; ``mix`` is the share of the plain linear part in that kernel."""

    def __init__(self, loss="cox", l2=0.1, kernel=None, mix=0.5):
        self.loss, self.l2, self.kernel, self.mix = loss, l2, kernel, mix

    def _gram(self, A, B):
        lin = A @ B.T / A.shape[1]
        return lin if self.kernel is None else self.mix * lin + (1 - self.mix) * lin ** 2

    def _solve(self, P, t, e):
        loss = LOSSES[self.loss](t, e)

        def objective(w):
            v, g = loss(P @ w)
            return v + 0.5 * self.l2 * w @ w, P.T @ g + self.l2 * w
        return minimize(objective, np.zeros(P.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x

    def fit(self, X, t, e):
        self.prep = Prep().fit(X)
        Z = self.prep(X)
        if self.kernel is None:
            P = Z
        else:                                                        # the fit becomes linear in the kernel's eigenvectors
            K = self._gram(Z, Z)
            self.Z, self.mean = Z, K.mean(0)
            K = K - self.mean - (K.mean(1, keepdims=True) - K.mean())
            val, vec = np.linalg.eigh(K)
            keep = val > val.max() * 1e-6
            P = vec[:, keep] * np.sqrt(val[keep])
            self.back = vec[:, keep] / np.sqrt(val[keep])
        self.w = self._solve(P, t, e)
        return self

    def predict(self, X):
        Z = self.prep(X)
        if self.kernel is None:
            return Z @ self.w
        K = self._gram(Z, self.Z) - self.mean
        return (K - K.mean(1, keepdims=True)) @ (self.back @ self.w)


class StudentAFT(Ridge):
    """Penalised accelerated failure time model: log time = b - risk + sigma * noise, where the noise is Student's t with
    2 degrees of freedom. Its heavy tails keep a few unexpectedly early events from steering the fit. The idea is from a
    forum post by najiama; the code is our own."""

    def __init__(self, l2=0.6, kernel=None, mix=0.5):
        super().__init__(None, l2, kernel, mix)

    def objective(self, P, y, e):
        """Mean negative log likelihood of (weights, b, log sigma) for log times y, with its gradient."""
        n, p = P.shape

        def f(th):
            w, sigma = th[:p], np.exp(th[p + 1])
            z = (y - th[p] + P @ w) / sigma
            q = 2 + z * z
            r = np.sqrt(q)
            tail = 1 / (r * (r + np.abs(z)))                         # P(noise > |z|), written without cancellation
            surv = np.where(z > 0, tail, 1 - tail)
            value = np.where(e, th[p + 1] + 1.5 * np.log(q), -np.log(surv)).mean() + 0.5 * self.l2 * w @ w
            dz = np.where(e, 3 * z / q, q ** -1.5 / surv)
            return value, np.r_[P.T @ dz / sigma / n + self.l2 * w, -dz.mean() / sigma, (e - dz * z).mean()]
        return f

    def _solve(self, P, t, e):
        y, e = np.log(np.asarray(t, float)), np.asarray(e).astype(bool)
        start = np.r_[np.zeros(P.shape[1]), np.median(y), 0.0]
        th = minimize(self.objective(P, y, e), start, jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
        return th[:-2]


class ClinicalScore:
    """A short sum of documented risk factors with signs from the literature and no fitted weights (each is scaled to
    unit spread). It cannot overfit, so it shows how much of the signal needs any training at all."""
    SIGNS = {"grade": 1, "relapse_recency": 1, "med_end_rec3": 1, "therapy1": 1, "ecog_last": 1,
             "qol_function_mean": -1, "weight_pct": -1, "age": -1}

    def fit(self, X, t, e):
        self.cols = [c for c in self.SIGNS if c in X]
        self.prep = Prep().fit(X[self.cols])
        return self

    def predict(self, X):
        return self.prep(X) @ np.array([self.SIGNS[c] for c in self.cols], float)


# ---------------------------------------------------------------- trees
class XGBSurvival:
    def __init__(self, objective="cox", rounds=300, lr=0.02, depth=2, seeds=(0, 1), threads=3, scale=0.8, **params):
        self.objective, self.rounds, self.seeds, self.scale = objective, rounds, seeds, scale
        self.params = {"eta": lr, "max_depth": depth, "min_child_weight": 8, "subsample": 0.7, "colsample_bytree": 0.3,
                       "lambda": 8.0, "tree_method": "hist", "nthread": threads, "verbosity": 0, **params}

    def fit(self, X, t, e):
        import xgboost as xgb
        self.cols, t, e = list(X), np.asarray(t, float), np.asarray(e).astype(bool)
        d = xgb.DMatrix(X.to_numpy(float), feature_names=self.cols)
        p = dict(self.params)
        if self.objective == "cox":
            d.set_label(np.where(e, t, -t))
            p.update(objective="survival:cox")
        else:
            t = t / np.exp(np.log(t).mean())                 # the booster starts near log-time 0, so centre it there
            d.set_float_info("label_lower_bound", t)
            d.set_float_info("label_upper_bound", np.where(e, t, np.inf))
            p.update(objective="survival:aft", aft_loss_distribution="normal", aft_loss_distribution_scale=self.scale)
        self.sign = 1 if self.objective == "cox" else -1
        self.models = [xgb.train({**p, "seed": s}, d, self.rounds) for s in self.seeds]
        return self

    def predict(self, X):
        import xgboost as xgb
        d = xgb.DMatrix(X[self.cols].to_numpy(float), feature_names=self.cols)
        return self.sign * np.mean([m.predict(d, output_margin=True) for m in self.models], axis=0)


class MartingaleForest:
    """Extra trees on the martingale residual: an ordinary regression target that already accounts for censoring."""

    def __init__(self, n=400, leaf=15, max_features=0.3, seed=0, threads=3):
        self.model = ExtraTreesRegressor(n, min_samples_leaf=leaf, max_features=max_features, random_state=seed,
                                         n_jobs=threads)

    def fit(self, X, t, e):
        self.prep = Prep().fit(X)
        self.model.fit(self.prep(X), martingale(t, e))
        return self

    def predict(self, X):
        return self.model.predict(self.prep(X))


class SurvivalForest:
    """A random survival forest: trees grown on the martingale residual, and in each leaf the Nelson-Aalen cumulative
    hazard of its training patients, averaged over the event times and over the trees."""

    def __init__(self, n=300, leaf=20, max_features=0.25, seed=0, threads=3):
        self.model = RandomForestRegressor(n, min_samples_leaf=leaf, max_features=max_features, random_state=seed,
                                           n_jobs=threads)

    def fit(self, X, t, e):
        t, e = np.asarray(t, float), np.asarray(e).astype(bool)
        self.prep = Prep().fit(X)
        Z = self.prep(X)
        self.model.fit(Z, martingale(t, e))
        grid = np.quantile(t[e], np.linspace(0.05, 0.9, 18))
        leaves = self.model.apply(Z)
        self.hazard = []
        for k in range(leaves.shape[1]):
            table = np.zeros(leaves[:, k].max() + 1)
            for leaf in np.unique(leaves[:, k]):
                at = leaves[:, k] == leaf
                table[leaf] = nelson_aalen(t[at], e[at], grid).mean()
            self.hazard.append(table)
        return self

    def predict(self, X):
        leaves = self.model.apply(self.prep(X))
        return np.mean([h[leaves[:, k]] for k, h in enumerate(self.hazard)], axis=0)


def censoring_weights(t, e, h):
    """(rows whose state at day h is known, progressed by h, weight). Patients lost before h are left out, and the
    others count for more in return (inverse probability of censoring)."""
    t, e = np.asarray(t, float), np.asarray(e).astype(bool)
    y = e & (t < h)
    stay = np.exp(-nelson_aalen(t, ~e, np.minimum(t, h) - 1e-9))
    return y | (t >= h), y.astype(int), 1 / np.clip(stay, 0.2, None)


class HorizonTrees:
    """'Has it progressed by day h?' for several h, averaged over days and seeds. kind="cat" is CatBoost with symmetric
    trees, kind="lgb" LightGBM. Blanks are filled with the training median, so that a gap in the record is no signal."""

    def __init__(self, kind="cat", horizons=(180, 250, 350, 450, 600, 800, 1100), rounds=250, lr=0.035, depth=4,
                 l2=12.0, seeds=(0,), threads=3):
        self.kind, self.horizons, self.rounds, self.lr, self.depth = kind, horizons, rounds, lr, depth
        self.l2, self.seeds, self.threads = l2, seeds, threads

    def _model(self, seed):
        if self.kind == "cat":
            from catboost import CatBoostClassifier
            return CatBoostClassifier(iterations=self.rounds, depth=self.depth, learning_rate=self.lr, verbose=False,
                                      l2_leaf_reg=self.l2, random_seed=seed, thread_count=self.threads,
                                      allow_writing_files=False)
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=self.rounds, num_leaves=4, learning_rate=self.lr, min_child_samples=25,
                              colsample_bytree=0.3, subsample=0.7, subsample_freq=1, reg_lambda=self.l2, verbosity=-1,
                              random_state=seed, n_jobs=self.threads)

    def fit(self, X, t, e):
        self.cols, self.med = list(X), X.median().fillna(0)
        A, self.models = X.fillna(self.med).to_numpy(float), []
        for h in self.horizons:
            known, y, w = censoring_weights(t, e, h)
            if min(y[known].sum(), (1 - y[known]).sum()) < 5:
                continue
            self.models += [self._model(s).fit(A[known], y[known], sample_weight=w[known]) for s in self.seeds]
        if not self.models:
            raise ValueError("no horizon has enough events to learn from")
        return self

    def predict(self, X):
        A = X[self.cols].fillna(self.med).to_numpy(float)
        return np.mean([m.predict_proba(A)[:, 1] for m in self.models], axis=0)
