"""Combine members and turn scores into labels.

Members are blended in log space with one weight each plus a small per-class offset: 2,699 rows cannot support a freer
stacker. The label is the argmax of p(text | model), because balanced accuracy weights every model the same whatever the
mix of the test set. That also means predictions must NOT be forced to a uniform label count on a test set whose mix is
known to be uneven (see `mix_experiment`).
"""
import numpy as np
from scipy.optimize import minimize

from .cv import balanced_accuracy
from .labels import K


def log_softmax(z):
    z = np.asarray(z, float)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


class Blend:
    """log p = sum_m w_m * score_m / scale_m + bias, fitted by class-balanced cross-entropy with an L2 penalty."""

    def __init__(self, l2=0.003):
        self.l2 = l2

    @staticmethod
    def _centre(z):
        return z - z.mean(1, keepdims=True)

    def fit(self, scores, y, sample_weight=None):
        self.names = sorted(scores)
        Z = np.stack([self._centre(np.asarray(scores[n], float)) for n in self.names])
        self.scale = Z.std((1, 2)) + 1e-9
        Z = Z / self.scale[:, None, None]
        m, _, k = Z.shape
        y = np.asarray(y)
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        w = w / np.bincount(y, w, minlength=k)[y]
        w /= w.sum()
        Y = np.eye(k)[y]

        def loss(p):
            L = log_softmax(np.tensordot(p[:m], Z, 1) + p[m:])
            G = (np.exp(L) - Y) * w[:, None]
            return -(w * L[np.arange(len(y)), y]).sum() + self.l2 / 2 * (p @ p), np.r_[(Z * G).sum((1, 2)), G.sum(0)] + self.l2 * p

        p = minimize(loss, np.r_[np.ones(m) / m, np.zeros(k)], jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * m + [(None, None)] * k).x
        self.weights, self.bias = p[:m], p[m:]
        return self

    def predict(self, scores):
        """Log-probabilities (n, K)."""
        out = sum(w / s * self._centre(np.asarray(scores[n], float)) for n, w, s in zip(self.names, self.weights, self.scale))
        return log_softmax(out + self.bias)


def tune_bias(logp, y, rounds=3, step=0.15, shrink=0.5):
    """Per-class offsets that raise balanced accuracy, found by coordinate search, then shrunk. Fit on training folds only."""
    b = np.zeros(logp.shape[1])
    best = balanced_accuracy(y, (logp + b).argmax(1))
    for _ in range(rounds):
        for c in range(len(b)):
            for d in (-2 * step, -step, step, 2 * step):
                t = b.copy()
                t[c] += d
                s = balanced_accuracy(y, (logp + t).argmax(1))
                if s > best + 1e-9:
                    best, b = s, t
    return shrink * b


def sinkhorn(logp, strength=1.0, iters=100):
    """Push predicted class totals to uniform by per-class offsets; strength 0 leaves the scores alone."""
    b = np.zeros(logp.shape[1])
    for _ in range(iters):
        b -= np.log(np.exp(log_softmax(logp + b)).mean(0) * logp.shape[1] + 1e-12)
    return log_softmax(logp + strength * b)


def mix_experiment(logp, y, skew=(0.0, 0.5, 1.0), strengths=(0.0, 0.3, 1.0), n=40, seed=0):
    """Balanced accuracy of balancing the batch when its model mix is uneven: class sizes ~ exp(skew * normal)."""
    rng, y, out = np.random.RandomState(seed), np.asarray(y), {}
    for s in skew:
        acc = {t: [] for t in strengths}
        for _ in range(n):
            share = np.exp(s * rng.randn(K))
            share /= share.max()
            idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[: max(2, int(share[c] * (y == c).sum()))] for c in range(K)])
            for t in strengths:
                acc[t].append(balanced_accuracy(y[idx], sinkhorn(logp[idx], t).argmax(1)))
        out[s] = {t: round(float(np.mean(v)), 4) for t, v in acc.items()}
    return out
