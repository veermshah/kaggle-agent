"""GenTF: a generative transformer used as a binary classifier.

A row becomes a sentence: a label token, then the tokens of every feature value. A small causal transformer learns
to predict each next token, i.e. it models P(row | label). A row is classified by comparing how likely it is under
both labels: log P(row | 1) - log P(row | 0) + the prior log-odds (Bayes' rule). No loss ever looks at the label as a
target, so its mistakes differ from those of boosted trees and discriminative nets, which is what a blend needs.

The idea comes from the public Kaggle notebooks of Playground S6E12: jindata (jinusun) introduced the target-first
field-token transformer, goodpjw2008 averaged it over random column orders and seeds, Dimitrios Tsiakoulias and samets
(sametsssx) trained it on a few fixed orders. This is an independent implementation for arbitrary binary tables.

Like `models/neural.py`, this module imports without torch and its fitted models hold only numpy arrays.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from models.neural import (CPU_MAX_ROWS, _cat_codes, _is_categorical, _to_float, cpu_too_slow, retry_smaller_batches,
                           torch_installed)

log = logging.getLogger("kaggle_agent.neural")

UNKNOWN, MISSING, FIRST = 0, 1, 2     # codes of every slot; known values start at FIRST
SINGLE_TOKEN_MAX = 32                 # columns with at most this many distinct values always get one token
MIN_ROWS_PER_VALUE = 10               # below this, exact digits are noise and the column is binned
MAX_TAILS = 3                         # two-digit tail tokens per column, at most
GRID = 1e5                            # decimals are only looked for in columns with smaller scaled values
IMPORTANCE_ROWS, IMPORTANCE_ORDERS = 10_000, 8


# Tokenizer (fit on the training fold only)

def _decimals(v: np.ndarray) -> int | None:
    """Decimal places (0-2) that reproduce the values, or None for continuous numbers."""
    for d in range(3):
        z = v * 10.0 ** d
        if d and np.abs(z).max() > GRID:
            return None
        if (np.abs(z - np.round(z)) <= 1e-4 + 1e-6 * np.abs(z)).mean() >= 0.999 and np.abs(z).max() < 2 ** 53:
            return d
    return None


def _split(v: np.ndarray, info: dict[str, Any]) -> list[np.ndarray]:
    """The parts of each finite value: leading digits, two-digit tails, decimals; or the value or its bin."""
    if info["kind"] == "value":
        return [v]
    if info["kind"] == "bins":
        return [np.searchsorted(info["edges"], v, side="right").astype(float)]
    m = np.round(np.clip(v * 10.0 ** info["decimals"], -2.0 ** 53, 2.0 ** 53))
    parts = []
    if info["decimals"]:
        base = 10.0 ** info["decimals"]
        parts, m = [m % base], np.floor(m / base)
    for _ in range(info["tails"]):
        parts, m = [m % 100, *parts], np.floor(m / 100)
    return [m, *parts]


class RowTokenizer:
    """Turns a feature frame into an integer code matrix with one or more token slots per column.

    - categorical, few distinct values, or integers with a small range: one token
    - one or two decimals: integer part, then decimals
    - longer integers: leading digits, then two digits per token
    - continuous numbers, or too few rows per distinct value: quantile bins
    Numbers rarer than `min_count` take the nearest common value; rare or unseen categories become UNKNOWN."""

    def __init__(self, max_vocab: int, n_bins: int, min_count: int):
        self.max_vocab, self.n_bins, self.min_count = int(max_vocab), int(n_bins), int(min_count)

    def fit(self, X: pd.DataFrame, cat_cols: list[str]) -> "RowTokenizer":
        self.columns: dict[str, dict[str, Any]] = {}
        for c in X.columns:
            s = X[c]
            if c in cat_cols or _is_categorical(s):
                codes, names = _cat_codes(s)
                counts = np.bincount(codes[codes >= 0], minlength=len(names))
                top = [i for i in np.argsort(-counts, kind="stable")[: self.max_vocab] if counts[i] >= self.min_count]
                info: dict[str, Any] = {"kind": "cat", "map": {names[i]: FIRST + j for j, i in enumerate(top)}}
            else:
                v = _to_float(s)
                ok = v[~np.isnan(v)]
                info = self._fit_numeric(ok) if len(ok) else {"kind": "value", "tables": [np.zeros(1)]}
            if len(np.unique(self._encode(s, info), axis=0)) > 1:                   # constant: nothing to learn
                self.columns[c] = info
        if not self.columns:
            raise ValueError("No usable feature columns: every column is constant or empty")
        self.slot_column = np.repeat(np.arange(len(self.columns)), [self._n_slots(i) for i in self.columns.values()])
        codes = self.transform(X)
        self.valid = np.zeros((codes.shape[1], int(codes.max()) + 1), dtype=bool)
        for j in range(codes.shape[1]):
            self.valid[j, np.unique(codes[:, j])] = True
        return self

    def _fit_numeric(self, ok: np.ndarray) -> dict[str, Any]:
        info, distinct, d = {"kind": "value"}, len(np.unique(ok)), _decimals(ok)
        if distinct > SINGLE_TOKEN_MAX and (d != 0 or distinct > self.max_vocab):
            info = {"kind": "digits", "decimals": d, "tails": 0}
            if d is not None and len(ok) >= MIN_ROWS_PER_VALUE * distinct:
                while info["tails"] < MAX_TAILS and len(np.unique(_split(ok, info)[0])) > self.max_vocab:
                    info["tails"] += 1
            if d is None or len(ok) < MIN_ROWS_PER_VALUE * distinct or \
                    len(np.unique(_split(ok, info)[0])) > self.max_vocab:
                probs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
                info = {"kind": "bins", "edges": np.unique(np.quantile(ok, probs))}
        info["tables"] = []
        for part in _split(ok, info):
            values, counts = np.unique(part, return_counts=True)
            common = values[counts >= self.min_count]
            info["tables"].append(common if len(common) else values)
        return info

    @staticmethod
    def _n_slots(info: dict[str, Any]) -> int:
        return 1 if info["kind"] == "cat" else len(info["tables"])

    def _encode(self, s: pd.Series, info: dict[str, Any]) -> np.ndarray:
        if info["kind"] == "cat":
            codes, names = _cat_codes(s)
            lut = np.array([info["map"].get(n, UNKNOWN) for n in names] + [MISSING], dtype="int16")
            return lut[codes][:, None]                                               # last entry: missing (-1)
        v = _to_float(s)
        miss = np.isnan(v)
        out = np.full((len(v), len(info["tables"])), MISSING, dtype="int16")
        for j, (part, table) in enumerate(zip(_split(np.where(miss, 0.0, v), info), info["tables"])):
            hi = np.searchsorted(table, part).clip(0, len(table) - 1)
            lo = np.maximum(hi - 1, 0)
            nearest = np.where(np.abs(part - table[lo]) <= np.abs(table[hi] - part), lo, hi)
            out[~miss, j] = nearest[~miss] + FIRST
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Codes (rows, slots). Categories the training fold never had can only map to UNKNOWN."""
        return np.concatenate([self._encode(X[c], info) for c, info in self.columns.items()], axis=1)


# Fitted model

class GenTFModel:
    """Everything needed to predict, as plain Python/numpy objects."""

    def __init__(self, cfg: dict[str, Any], tok: RowTokenizer, state: dict[str, np.ndarray], prior: float,
                 device: str):
        self.cfg, self.tok, self.state, self.prior, self.device = cfg, tok, state, prior, device

    def llr(self, X: pd.DataFrame, n_orders: int | None = None) -> np.ndarray:
        """log P(token | 1) - log P(token | 0) for each row and token slot, averaged over the first n_orders."""
        import torch
        from models.gentf_net import SCORE_TOKENS, GenTF, score
        dev = torch.device("cuda" if self.device == "gpu" and torch.cuda.is_available() else "cpu")
        state = {k: torch.as_tensor(v) for k, v in self.state.items()}
        with torch.random.fork_rng(devices=[]):
            net = GenTF(state["valid"], state["orders"], self.cfg["order"] == "fixed", self.cfg).to(dev)
        net.load_state_dict(state)
        codes = torch.as_tensor(self.tok.transform(X), device=dev)
        batch = min(4096, SCORE_TOKENS // codes.shape[1])
        return retry_smaller_batches("gentf scoring", dev, batch, len(X),
                                     lambda rows: score(net, codes, n_orders, rows).cpu().numpy())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        logit = self.llr(X).astype(float).sum(1) + self.prior
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))

    def importance(self, X: pd.DataFrame) -> dict[str, float]:
        """How much evidence each column contributes: the spread of its log-likelihood ratio over sample rows."""
        llr = self.llr(X.head(IMPORTANCE_ROWS), IMPORTANCE_ORDERS)
        spread = [float(llr[:, self.tok.slot_column == j].sum(1).std()) for j in range(len(self.tok.columns))]
        total = sum(spread) or 1.0
        return {c: v / total for v, c in sorted(zip(spread, self.tok.columns), key=lambda t: -t[0])}


def _auto_batch(n: int) -> int:
    for limit, size in ((3_000, 64), (10_000, 128), (32_000, 256), (110_000, 512)):
        if n < limit:
            return size
    return 1024


def _auto_epochs(n: int, batch: int) -> int:
    """20 passes, as in the public S6E12 models; more on small data, where 20 passes are too few steps."""
    return int(np.clip(round(3_000 * batch / n), 20, 60))


def fit(X_tr, y_tr, X_va, y_va, params, task, n_classes, cat_cols, device, seed):
    from models.tabular import FitResult, _threads
    if task != "binary":
        raise ValueError(f"gentf only supports binary targets, not {task}")
    cfg = dict(params)
    if cfg["order"] not in ("random", "fixed"):
        raise ValueError(f"gentf order must be 'random' or 'fixed', got {cfg['order']!r}")
    if int(cfg["width"]) % int(cfg["n_heads"]):
        raise ValueError(f"gentf width ({cfg['width']}) must be a multiple of n_heads ({cfg['n_heads']})")
    if not torch_installed():
        raise RuntimeError("The gentf family needs PyTorch, which is not installed. Install the CUDA build "
                           "(see requirements.txt) or use another model family.")
    import torch
    from models import gentf_net

    t0, n = time.time(), len(X_tr)
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("gentf was scheduled on the GPU, but this PyTorch build sees no CUDA device")
    if device != "gpu" and cpu_too_slow(n):
        raise RuntimeError(f"gentf on {n} rows needs a CUDA GPU (the CPU path is limited to {CPU_MAX_ROWS} rows)")
    y = np.asarray(y_tr).astype("int64")
    positives = int(y.sum())
    if not 0 < positives < n:
        raise ValueError("gentf needs training rows of both classes")
    prior = float(np.log(positives) - np.log(n - positives))
    fixed = cfg["order"] == "fixed"
    n_orders = int(cfg.get("n_orders") or (4 if fixed else 32))
    batch = int(cfg.get("batch_size") or _auto_batch(n))
    epochs = int(cfg.get("epochs") or _auto_epochs(n, batch))

    tok = RowTokenizer(cfg["max_vocab"], cfg["n_bins"], min(int(cfg["min_count"]), 1 + n // 2000))
    tok.fit(X_tr, list(cat_cols or []))
    codes = tok.transform(X_tr)
    prep_s = time.time() - t0
    dev = torch.device("cuda" if device == "gpu" else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(_threads())
    else:
        torch.cuda.reset_peak_memory_stats()

    def attempt(batch: int) -> dict[str, np.ndarray]:
        with torch.random.fork_rng(devices=[0] if dev.type == "cuda" else []):
            torch.manual_seed(seed)
            gen = torch.Generator(device=dev).manual_seed(seed)
            columns = torch.as_tensor(tok.slot_column, device=dev)
            orders = gentf_net.scoring_orders(n_orders, columns, fixed, gen)
            net = gentf_net.GenTF(torch.as_tensor(tok.valid, device=dev), orders, fixed, cfg).to(dev)
            gentf_net.train(net, torch.as_tensor(codes, device=dev), torch.as_tensor(y, device=dev), columns, cfg,
                            epochs=epochs, batch=batch, gen=gen)
            return {k: v.cpu().numpy() for k, v in net.state_dict().items()}

    state = retry_smaller_batches("gentf", dev, batch, n, attempt)
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
    model = GenTFModel(cfg, tok, state, prior, device)
    model.vram_mb = round(vram, 1)
    log.info("gentf: %d rows, %d columns as %d tokens (largest vocabulary %d), %d epochs, %s order x%d, %.1fs "
             "(prep %.1fs), peak VRAM %.0f MB", n, len(tok.columns), *tok.valid.shape, epochs, cfg["order"], n_orders,
             time.time() - t0, prep_s, vram)
    # The last epoch is kept: the validation fold has no say in training, so its score is not optimistic.
    return FitResult(model, epochs, model.importance(X_va))


def predict(model: GenTFModel, X: pd.DataFrame, task: str) -> np.ndarray:
    return model.predict(X)


def defaults(task):
    return dict(order="random", n_orders=None, epochs=None, batch_size=None, lr=2e-3, width=192, n_layers=4, n_heads=6,
                ff_mult=4, dropout=0.1, wd=0.01, grad_clip=1.0, max_vocab=256, n_bins=64, min_count=10)


def space(trial, task):
    return dict(
        lr=trial.suggest_float("lr", 5e-4, 4e-3, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
        wd=trial.suggest_float("wd", 1e-3, 0.1, log=True),
        n_layers=trial.suggest_int("n_layers", 2, 6),
        width=trial.suggest_categorical("width", [96, 192, 288]),
        n_bins=trial.suggest_categorical("n_bins", [32, 64, 128]),
    )
