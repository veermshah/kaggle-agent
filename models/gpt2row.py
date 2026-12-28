"""gpt2row: GPT-2 small reads a table row as text and classifies it by Bayes' rule.

A row becomes "label Yes, age 34, score 3.6, ...": the label first, then every column in one fixed order. GPT-2 is
fine-tuned to predict each next token, i.e. it models P(row | label), and a row is scored by asking twice, once with
each label in front: log P(row | 1) - log P(row | 0) + the prior log-odds.

- Each column name is one new token whose embedding starts as the mean of GPT-2's tokens for ", name is". Values keep
  the GPT-2 tokens of their text. Both keep the rows short without losing the pretrained number and word pieces.
- The vocabulary is cut to the tokens in use: those of the training fold, the numbers 0-999 and the 256 single bytes,
  so that every value can be written, seen or not. A token a column never had in training counts as no evidence.
- With `use_original`, GPT-2 first trains on the original dataset with all columns, the label included, shuffled anew
  for every row; the training fold follows. That first stage is the same for every fold, so its weights are cached.
- The column order comes from the seed, so `n_seeds` averages models that read the row in different orders.

The recipe is public: Chris Deotte won Playground S6E10 with it, Masaya Kawamata brought it to S6E12, and vedant26s
found that one fixed column order beats shuffled ones there and that a single token per column name is enough. This
is an independent implementation for any binary table, with GPT-2 itself written in plain PyTorch (`gpt2row_net.py`).

Like `models/gentf.py`, this module imports without torch and its fitted models hold only numpy arrays.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models import gpt2_files
from models.gpt2_files import cache_dir, gpt2_dir, missing_packages
from models.neural import (CPU_MAX_ROWS, _cat_codes, _is_categorical, _to_float, cpu_limit, cpu_too_slow,
                           retry_smaller_batches, torch_installed)

log = logging.getLogger("kaggle_agent.neural")

MAX_DECIMALS = 3
FLOAT32_DIGITS = 2 ** 23              # scaled values beyond this are not exact in a float32 feature frame
CONTINUOUS_DIGITS = 4                 # significant digits written for numbers without a fixed number of decimals
MAX_VALUE_TOKENS = 48                 # longer texts are cut
MISSING_TEXT = "missing"
LABELS = ("No", "Yes")
END = "<|endoftext|>"
IMPORTANCE_ROWS = 10_000
PRETRAIN_SEED = 1000                  # one first stage for all folds and seeds; only its weights are shared
PRETRAIN_VERSION = 1                  # raise when a change to the training code makes cached stages stale
PRETRAIN_KEEP = 4                     # cached first stages kept on disk (350 MB each)


# Tokenizer (fit on the training fold only)

def _decimals(v: np.ndarray) -> int | None:
    """Decimal places (0 to MAX_DECIMALS) that reproduce the values, or None for continuous numbers."""
    for d in range(MAX_DECIMALS + 1):
        z = v * 10.0 ** d
        if d and np.abs(z).max() > FLOAT32_DIGITS:
            return None
        if (np.abs(z - np.round(z)) <= 1e-4 + 2e-7 * np.abs(z)).mean() >= 0.999:
            return d
    return None


def _number_text(v: float, decimals: int | None) -> str:
    if decimals is None:
        return np.format_float_positional(v, precision=CONTINUOUS_DIGITS, fractional=False, trim="-")
    return f"{v:.{decimals}f}"


class RowText:
    """Turns a feature frame into GPT-2 tokens.

    A value becomes a piece: the token of its column's name, then the tokens of " value". `encode` returns which piece
    each cell uses, so each distinct value is tokenized once. Token ids are positions in `vocab` (GPT-2 ids, sorted);
    the column names follow, then the name of the label."""

    def __init__(self, tokenizer_json: str):
        self.tokenizer_json = tokenizer_json

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    # GPT-2's tokenizer
    def _gpt2(self) -> Any:
        if "_bpe" not in self.__dict__:
            from tokenizers import Tokenizer
            bpe = Tokenizer.from_str(self.tokenizer_json)
            self._bpe = bpe.compile() if hasattr(bpe, "compile") else bpe       # tokenizers 1.x; 0.x encodes directly
        return self._bpe

    def gpt2_ids(self, texts: list[str]) -> list[list[int]]:
        return [list(e.ids) for e in self._gpt2().encode_batch(texts)] if texts else []

    def _small_ids(self, texts: list[str]) -> list[list[int]]:
        """Ids in the cut vocabulary. A token outside it is spelled out in bytes, which are always inside."""
        if "_position" not in self.__dict__:
            self._position = {int(t): i for i, t in enumerate(self.vocab)}
        out = []
        for ids in self.gpt2_ids(texts):
            row: list[int] = []
            for t in ids:
                if t in self._position:
                    row.append(self._position[t])
                else:
                    row += [self._position[self._gpt2().token_to_id(ch)] for ch in self._gpt2().id_to_token(t)]
            out.append(row[:MAX_VALUE_TOKENS])
        return out

    # Values as text
    def _values(self, s: pd.Series, info: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
        """For each row the number of its value, and the values' texts. Only values present in `s` are listed."""
        if info["kind"] == "cat":
            codes, names = _cat_codes(s)
            used, inverse = np.unique(codes, return_inverse=True)
            texts = [MISSING_TEXT if c < 0 else names[c] for c in used]
        else:
            v, d = _to_float(s), info["decimals"]
            used, inverse = np.unique(np.where(np.isnan(v), np.nan, (np.round(v, d) if d is not None else v) + 0.0),
                                      return_inverse=True)
            texts = [MISSING_TEXT if np.isnan(x) else _number_text(x, d) for x in used]
        # Continuous numbers share texts once rounded.
        distinct, where = np.unique(np.asarray(texts, dtype=object).astype(str), return_inverse=True)
        return where[inverse.reshape(-1)], [f" {t}" for t in distinct]

    def fit(self, X: pd.DataFrame, cat_cols: list[str]) -> "RowText":
        self.columns: dict[str, dict[str, Any]] = {}
        texts: list[list[str]] = []
        for c in X.columns:
            if c in cat_cols or _is_categorical(X[c]):
                info: dict[str, Any] = {"kind": "cat"}
            else:
                v = _to_float(X[c])
                ok = v[~np.isnan(v)]
                info = {"kind": "number", "decimals": _decimals(ok) if len(ok) else 0}
            _, values = self._values(X[c], info)
            if len(values) > 1:                                    # constant: nothing to learn
                self.columns[str(c)] = info
                texts.append(values)
        if not self.columns:
            raise ValueError("No usable feature columns: every column is constant or empty")
        gpt2 = self._gpt2()
        numbers = [ids[0] for ids in self.gpt2_ids([f"{sp}{x}" for x in range(1000) for sp in ("", " ")])
                   if len(ids) == 1]
        known = gpt2.get_vocab()
        single_bytes = [i for t, i in known.items() if len(t) == 1]
        labels = self.gpt2_ids([f" {x}" for x in LABELS])
        used = {t for column in texts for ids in self.gpt2_ids(column) for t in ids[:MAX_VALUE_TOKENS]}
        self.vocab = np.array(sorted({known[END], *single_bytes, *numbers, *used, *(t for ids in labels for t in ids)}),
                              dtype="int32")
        self.end = int(np.searchsorted(self.vocab, known[END]))
        self.names = [*self.columns, "label"]
        self.name_ids = self.gpt2_ids([f", {c} is" for c in self.names])          # full GPT-2 ids, for the embeddings
        self.label_pieces = [[self.name_token(len(self.columns)), *ids] for ids in
                             self._small_ids([f" {x}" for x in LABELS])]
        if len({len(p) for p in self.label_pieces}) != 1:
            raise ValueError("The two label words need the same number of tokens")
        _, pieces, owner = self.encode(X)
        self.seen = np.zeros((len(self.names) + 1, self.size), dtype=bool)
        for j in range(len(self.columns)):
            ids = pieces[owner == j]
            self.seen[j, ids[ids >= 0]] = True
        self.seen[-1, self.end] = True
        return self

    def name_token(self, j: int) -> int:
        return len(self.vocab) + j

    @property
    def size(self) -> int:
        return len(self.vocab) + len(self.names)

    def encode(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, columns) numbers of pieces, the pieces (padded with -1), and the column each piece belongs to."""
        codes, pieces, owner = np.empty((len(X), len(self.columns)), dtype="int32"), [], []
        for j, (c, info) in enumerate(self.columns.items()):
            rows, texts = self._values(X[c], info)
            codes[:, j] = rows + len(pieces)
            pieces += [[self.name_token(j), *ids] for ids in self._small_ids(texts)]
            owner += [j] * len(texts)
        return codes, pad(pieces), np.array(owner, dtype="int64")


def pad(rows: list[list[int]]) -> np.ndarray:
    out = np.full((len(rows), max(map(len, rows), default=1)), -1, dtype="int32")
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


# Fitted model

class Gpt2RowModel:
    """Everything needed to predict, as plain Python/numpy objects (weights in half precision)."""

    def __init__(self, text: RowText, order: np.ndarray, state: dict[str, np.ndarray], heads: int, prior: float,
                 device: str):
        self.text, self.order, self.state, self.heads, self.prior = text, order, state, heads, prior
        self.device = device

    def evidence(self, X: pd.DataFrame) -> np.ndarray:
        """log P(column | label 1, columns read before) - the same for label 0, for every row and column."""
        import torch
        from models import gpt2row_net as nets
        if not len(X):
            return np.zeros((0, len(self.text.columns)), dtype="float32")
        dev = torch.device("cuda" if self.device == "gpu" and torch.cuda.is_available() else "cpu")
        net = nets.GPT2.from_state({k: torch.as_tensor(v) for k, v in self.state.items()}, self.heads).to(dev)
        t0 = time.time()
        rows = nets.Rows(*self.text.encode(X)[:2], self.text, dev)
        out = retry_smaller_batches("gpt2row scoring", dev, nets.SCORE_TOKENS, _retry_rows(len(X)),
                                    lambda tokens: nets.score(net, rows, self.order, tokens).cpu().numpy())
        log.info("gpt2row: scored %d rows under both labels in %.1fs (%.0f rows/s)", len(X), time.time() - t0,
                 len(X) / (time.time() - t0))
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        logit = self.evidence(X).astype(float).sum(1) + self.prior
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -500, 500)))

    def importance(self, X: pd.DataFrame) -> dict[str, float]:
        """How much evidence each column contributes: the spread of its log-likelihood ratio over sample rows."""
        spread = self.evidence(X.head(IMPORTANCE_ROWS)).std(0) if len(X) else np.ones(len(self.text.columns))
        total = float(spread.sum()) or 1.0
        return {c: float(v) / total for v, c in sorted(zip(spread, self.text.columns), key=lambda t: -t[0])}


def _retry_rows(n: int) -> int:
    """`retry_smaller_batches` leaves small jobs to the worker's CPU fallback; here only tiny ones can go there."""
    return n if n <= cpu_limit("gpt2row") else CPU_MAX_ROWS + 1


def _auto_batch(n: int) -> int:
    return 16 if n < 20_000 else 64


def _auto_epochs(n: int) -> int:
    """5 passes as in the public models; more on small data, where 5 passes are too few steps."""
    return int(np.clip(round(300_000 / n), 5, 60))


# First stage: the original dataset

def _pretrained_state(text: RowText, X: pd.DataFrame, y: np.ndarray, cfg: dict[str, Any], folder: Path,
                      dev: Any) -> tuple[RowText, dict[str, np.ndarray]]:
    """GPT-2 after reading the original rows, and the vocabulary it was trained with. Depends on nothing but those
    rows and the parameters, so folds, seeds and experiments share one cached copy."""
    import torch
    from safetensors.numpy import load_file, save_file
    from models import gpt2row_net as nets
    own = RowText(text.tokenizer_json)
    own.fit(X, [c for c, info in text.columns.items() if info["kind"] == "cat"])
    codes, pieces, _ = own.encode(X)
    epochs, batch, lr = int(cfg["pretrain_epochs"]), int(cfg["pretrain_batch_size"]), float(cfg["pretrain_lr"])
    key = hashlib.sha256(repr([PRETRAIN_VERSION, epochs, batch, lr, cfg["dropout"], cfg["wd"], cfg["grad_clip"],
                               cfg["warmup_steps"], own.names, _digest(folder)]).encode())
    for a in (own.vocab, codes, pieces, y):
        key.update(np.ascontiguousarray(a).astype("int64").tobytes())
    path = cache_dir() / "gpt2row-original" / f"{key.hexdigest()[:24]}.safetensors"
    if path.exists():
        log.info("gpt2row: first stage (original rows) loaded from %s", path)
        os.utime(path)
        return own, load_file(str(path))

    t0 = time.time()
    rows = nets.Rows(codes, pieces, own, dev, y)

    def attempt(batch: int) -> dict[str, np.ndarray]:
        with nets.seeded(PRETRAIN_SEED, dev) as gen:
            net = nets.GPT2.from_pretrained(folder, own, float(cfg["dropout"])).to(dev)
            nets.train(net, rows, None, cfg, epochs=epochs, batch=batch, lr=lr, gen=gen, seed=PRETRAIN_SEED)
            return {k: v.float().cpu().numpy() for k, v in net.state_dict().items()}
    state = retry_smaller_batches("gpt2row first stage", dev, batch, _retry_rows(len(X)), attempt)
    log.info("gpt2row: first stage, %d epochs on %d original rows in %.1fs", epochs, len(X), time.time() - t0)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    save_file(state, str(part))
    os.replace(part, path)
    for old in sorted(path.parent.glob("*.safetensors"), key=lambda p: -p.stat().st_mtime)[PRETRAIN_KEEP:]:
        old.unlink(missing_ok=True)
    return own, state


def _digest(folder: Path) -> str:
    """Tells GPT-2 weights apart without hashing 550 MB each time."""
    file = folder / "model.safetensors"
    with open(file, "rb") as f:
        return hashlib.sha256(f.read(1 << 20)).hexdigest() + str(file.stat().st_size)


# Family interface

def _check(params: dict[str, Any], y: np.ndarray, n: int, task: str, device: str) -> None:
    if task != "binary":
        raise ValueError(f"gpt2row only supports binary targets, not {task}")
    if not 0 <= float(params["dropout"]) < 1:
        raise ValueError(f"gpt2row dropout must be in [0, 1), got {params['dropout']}")
    if not torch_installed():
        raise RuntimeError("The gpt2row family needs PyTorch, which is not installed. Install the CUDA build "
                           "(see requirements.txt) or use another model family.")
    if missing_packages():
        raise RuntimeError(f"The gpt2row family needs {' and '.join(missing_packages())}: "
                           "pip install tokenizers safetensors")
    import torch
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("gpt2row was scheduled on the GPU, but this PyTorch build sees no CUDA device")
    if device != "gpu" and cpu_too_slow(n, "gpt2row"):
        raise RuntimeError(f"gpt2row on {n} rows needs a CUDA GPU (the CPU path is limited to {cpu_limit('gpt2row')} "
                           "rows)")
    if not 0 < int(y.sum()) < len(y):
        raise ValueError("gpt2row needs training rows of both classes")


def fit(X_tr, y_tr, X_va, y_va, params, task, n_classes, cat_cols, device, seed):
    from models.tabular import FitResult, _threads
    cfg, t0 = dict(params), time.time()
    y = np.asarray(y_tr).astype("int64")
    n_orig = int(X_tr.attrs.get("n_original", 0))                  # the trainer appends the original rows at the end
    n = len(X_tr) - n_orig
    _check(cfg, y[:n], n, task, device)
    import torch
    from models import gpt2row_net as nets
    folder = gpt2_dir()
    batch = int(cfg.get("batch_size") or _auto_batch(n))
    epochs = int(cfg.get("epochs") or _auto_epochs(n))
    dev = torch.device("cuda" if device == "gpu" else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(_threads())
    else:
        torch.cuda.reset_peak_memory_stats()

    text = RowText((folder / "tokenizer.json").read_text(encoding="utf-8")).fit(X_tr, list(cat_cols or []))
    order = np.random.default_rng(seed).permutation(len(text.columns))
    first = None
    if n_orig and int(cfg["pretrain_epochs"]):
        first = _pretrained_state(text, X_tr.iloc[n:], y[n:], cfg, folder, dev)
    stage1_s = time.time() - t0
    codes, pieces, _ = text.encode(X_tr.iloc[:n])
    rows = nets.Rows(codes, pieces, text, dev, y[:n])
    t1 = time.time()

    def attempt(batch: int) -> dict[str, np.ndarray]:
        with nets.seeded(seed, dev) as gen:
            net = nets.GPT2.from_pretrained(folder, text, float(cfg["dropout"]), first).to(dev)
            nets.train(net, rows, order, cfg, epochs=epochs, batch=batch, lr=float(cfg["lr"]), gen=gen, seed=seed)
            return {k: v.half().cpu().numpy() for k, v in net.state_dict().items()}

    state = retry_smaller_batches("gpt2row", dev, batch, _retry_rows(n), attempt)
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
    del rows
    positives = int(y[:n].sum())
    prior = float(np.log(positives) - np.log(n - positives))
    model = Gpt2RowModel(text, order, state, gpt2_files.load_config(folder)["n_head"], prior, device)
    model.vram_mb = round(vram, 1)
    log.info("gpt2row: %d rows, %d columns, vocabulary %d, %d epochs at %.0f rows/s, first stage %s, %.1fs in all, "
             "peak VRAM %.0f MB", n, len(text.columns), text.size, epochs, n * epochs / (time.time() - t1),
             f"on {n_orig} original rows ({stage1_s:.0f}s)" if first else "skipped", time.time() - t0, vram)
    # The last epoch is kept: the validation fold has no say in training, so its score is not optimistic.
    return FitResult(model, epochs, model.importance(X_va))


def predict(model: Gpt2RowModel, X: pd.DataFrame, task: str) -> np.ndarray:
    return model.predict(X)


def defaults(task):
    return dict(epochs=None, batch_size=None, lr=7e-5, warmup_steps=300, dropout=0.1, wd=0.0, grad_clip=1.0,
                pretrain_epochs=60, pretrain_batch_size=16, pretrain_lr=5e-5)


def space(trial, task):
    return dict(lr=trial.suggest_float("lr", 2e-5, 2e-4, log=True), dropout=trial.suggest_float("dropout", 0.0, 0.2))
