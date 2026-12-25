"""Neural families for tabular data: RealMLP and TabM, trained on the GPU.

This module stays importable without torch (requirements-cloud.txt has none): torch and the network code in
`models/neural_nets.py` are only imported when a model is fitted or used for prediction. Fitted models hold
plain numpy arrays, so joblib can store them and a CPU-only machine can load them.
"""
from __future__ import annotations

import gc
import importlib.util
import logging
import os
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

log = logging.getLogger("kaggle_agent.neural")

NEURAL_FAMILIES = ("realmlp", "tabm")
GENERATIVE_FAMILIES = ("gentf", "gpt2row")    # score P(row | label); too slow to tune or vary automatically
TORCH_FAMILIES = (*NEURAL_FAMILIES, *GENERATIVE_FAMILIES)      # everything that needs PyTorch
CPU_MAX_ROWS = 20_000            # above this, CPU training takes hours instead of minutes
CPU_MAX_ROWS_BY_MODEL = {"gpt2row": 1_000}
VALUE_CAT_MIN_ROWS = 50          # average rows per distinct value a numeric column needs to get value embeddings
OOM_RETRIES = 3                  # halve the batch size this many times before giving up
CLIP = 3.0                       # RealMLP smooth-clips scaled numerics into (-3, 3)
METRICS = {"binary": ("auc", "logloss", "accuracy"), "multiclass": ("logloss", "accuracy"), "regression": ("rmse", "mae")}


def torch_installed() -> bool:
    return importlib.util.find_spec("torch") is not None


def neural_available() -> bool:
    """True when PyTorch can train on this machine's GPU and the settings allow GPU use."""
    from core.resources import gpu_capabilities, gpu_enabled
    return torch_installed() and gpu_enabled() and bool(gpu_capabilities().get("torch"))


def cpu_limit(model: str | None = None) -> int:
    return min(CPU_MAX_ROWS, CPU_MAX_ROWS_BY_MODEL.get(model, CPU_MAX_ROWS))


def cpu_too_slow(n_rows: int, model: str | None = None) -> bool:
    return n_rows > cpu_limit(model)


# Preprocessing (fit on the training fold only)

def _is_categorical(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype))


def _to_float(s: pd.Series) -> np.ndarray:
    v = s.to_numpy(dtype="float64", na_value=np.nan)
    return np.where(np.isfinite(v), np.clip(v, -1e100, 1e100), np.nan)


def _cat_codes(s: pd.Series) -> tuple[np.ndarray, list[str]]:
    c = s if isinstance(s.dtype, pd.CategoricalDtype) else s.astype("object").where(s.notna(), None).astype("category")
    return np.asarray(c.cat.codes), [str(v) for v in c.cat.categories]


class TabularPrep:
    """Turns a feature frame into (float32 matrix, integer code matrix) for a network.

    Numeric columns: missing/infinite values become the training median plus a missing flag; values are scaled
    either robustly with smooth clipping or through training quantiles to a normal shape. Numeric columns with few
    distinct values are also given category codes, because Playground targets often depend on the exact value.
    That needs at least VALUE_CAT_MIN_ROWS rows per value on average.
    Codes: 0 = missing, unseen or rare; 1.. = categories seen at least `min_count` times in training."""

    def __init__(self, scaler: str, value_cat_max: int, min_count: int):
        self.scaler, self.value_cat_max, self.min_count = scaler, int(value_cat_max or 0), int(min_count)

    def fit(self, X: pd.DataFrame, cat_cols: list[str]) -> "TabularPrep":
        self.numeric: dict[str, dict[str, Any]] = {}
        self.value_cats: dict[str, np.ndarray] = {}
        self.cats: dict[str, dict[str, int]] = {}
        for c in X.columns:
            s = X[c]
            if c in cat_cols or _is_categorical(s):
                codes, names = _cat_codes(s)
                counts = np.bincount(codes[codes >= 0], minlength=len(names))
                keep = [n for n, k in zip(names, counts) if k >= self.min_count]
                if keep:
                    self.cats[c] = {n: i + 1 for i, n in enumerate(keep)}
                continue
            v = _to_float(s)
            ok = v[~np.isnan(v)]
            has_nan = len(ok) < len(v)
            if len(ok) == 0 or ((ok[0] == ok).all() and not has_nan):
                continue                                       # constant: nothing to learn
            info = {"median": float(np.median(ok)), "flag": bool(has_nan)}
            if self.scaler == "robust":
                info["scale"] = self._robust_scale(ok)
            else:
                q = np.linspace(0, 1, min(1000, max(10, len(ok) // 30)))
                info["probs"], info["quantiles"] = q, np.quantile(ok, q)
            self.numeric[c] = info
            if self.value_cat_max:
                with np.errstate(over="ignore"):
                    values, counts = np.unique(ok.astype("float32"), return_counts=True)
                if 2 < len(values) <= min(self.value_cat_max, len(ok) / VALUE_CAT_MIN_ROWS):
                    values = values[counts >= self.min_count]
                    if len(values):
                        self.value_cats[c] = values
        self.cards = [len(m) + 1 for m in self.cats.values()] + [len(v) + 1 for v in self.value_cats.values()]
        self.n_num = len(self.numeric) + sum(i["flag"] for i in self.numeric.values())
        if not self.n_num and not self.cards:
            raise ValueError("No usable feature columns: every column is constant or empty")
        return self

    @staticmethod
    def _robust_scale(ok: np.ndarray) -> float:
        # Inter-quartile range; for spiky columns (e.g. mostly zeros) widen it until it is non-zero.
        for tail in (0.25, 0.1, 0.05, 0.01):
            spread = float(np.subtract(*np.quantile(ok, [1 - tail, tail])))
            if spread > 0:
                return 1.0 / spread
        spread = float(ok.max() - ok.min())
        return 2.0 / spread if spread > 0 else 0.0

    def _scale(self, v: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        if self.scaler == "robust":
            z = np.clip((v - info["median"]) * info["scale"], -1e6, 1e6)
            return z / np.sqrt(1 + (z / CLIP) ** 2)
        from scipy.special import ndtri
        q, p = info["quantiles"], info["probs"]
        # Averaging both directions puts tied values at the middle of their quantile range.
        u = 0.5 * (np.interp(v, q, p) - np.interp(-v, -q[::-1], -p[::-1]))
        return ndtri(np.clip(u, 1e-7, 1 - 1e-7))

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        num = np.zeros((len(X), self.n_num), dtype="float32")
        cat = np.zeros((len(X), len(self.cards)), dtype="int32")
        j = 0
        raw = {}
        for c, info in self.numeric.items():
            v = raw[c] = _to_float(X[c])
            miss = np.isnan(v)
            num[:, j] = self._scale(np.where(miss, info["median"], v), info)
            j += 1
            if info["flag"]:
                num[:, j] = miss
                j += 1
        for i, (c, mapping) in enumerate(self.cats.items()):
            codes, names = _cat_codes(X[c])
            lut = np.array([mapping.get(n, 0) for n in names] + [0], dtype="int32")   # last slot: missing (-1)
            cat[:, i] = lut[codes]
        for i, (c, values) in enumerate(self.value_cats.items(), start=len(self.cats)):
            with np.errstate(over="ignore"):
                v = raw[c].astype("float32")
            pos = np.searchsorted(values, v).clip(0, len(values) - 1)
            cat[:, i] = np.where(values[pos] == v, pos + 1, 0)
        return num, cat

    @property
    def num_names(self) -> list[str]:
        return [c for c, i in self.numeric.items() for _ in range(1 + i["flag"])]

    @property
    def cat_names(self) -> list[str]:
        return [*self.cats, *self.value_cats]


# Fitted model

class NeuralModel:
    """Everything needed to predict, as plain Python/numpy objects."""

    def __init__(self, arch: str, cfg: dict[str, Any], prep: TabularPrep, state: dict[str, np.ndarray], task: str,
                 d_out: int, n_bins: int, y_stats: tuple[float, float, float, float], device: str):
        self.arch, self.cfg, self.prep, self.state, self.task = arch, cfg, prep, state, task
        self.d_out, self.n_bins, self.y_stats, self.device = d_out, n_bins, y_stats, device

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import torch
        from models.neural_nets import ARCHS, predict_batches
        dev = torch.device("cuda" if self.device == "gpu" and torch.cuda.is_available() else "cpu")
        num, cat = self.prep.transform(X)
        with torch.random.fork_rng(devices=[]):
            net = ARCHS[self.arch](self.prep.n_num, self.prep.cards, self.d_out, self.cfg, self.task,
                                   n_bins=self.n_bins).to(dev)
        net.load_state_dict({k: torch.as_tensor(v) for k, v in self.state.items()})
        parts = []
        step = 1_000_000                                       # bound VRAM for very large test sets
        for i in range(0, len(num), step):
            pred = predict_batches(net, torch.as_tensor(num[i:i + step], device=dev),
                                   torch.as_tensor(cat[i:i + step], device=dev), self.task == "regression")
            parts.append(pred.cpu().numpy())
        out = np.concatenate(parts).astype(float) if parts else np.zeros((0, self.d_out))
        if self.task == "regression":
            mean, std, lo, hi = self.y_stats
            return np.clip(out.reshape(-1) * std + mean, lo, hi)
        return out[:, 1] if self.task == "binary" else out


def _auto_batch(n: int, arch: str) -> int:
    for limit, size in ((3_000, 64), (10_000, 128), (32_000, 256), (110_000, 512)):
        if n < limit:
            return size
    return 1024 if arch == "realmlp" else 2048


def _auto_epochs(n: int, batch: int, arch: str) -> int:
    """Small data needs many epochs, large data a fixed number of steps. Beyond ~16 epochs on 500k rows both
    architectures start to overfit, so more time is better spent on seeds."""
    steps, most = (8_000, 200) if arch == "realmlp" else (4_000, 100)
    return int(np.clip(round(steps * batch / n), 16 if n < 1_500_000 else 8, most))


def _importance(net, data, metric: str, regression: bool, prep: TabularPrep, gen) -> dict[str, float]:
    """Permutation importance on up to 10k validation rows: the metric lost when one source column is shuffled."""
    import torch
    from models.neural_nets import predict_batches, val_score
    num, cat, y = data["num_va"][:10_000], data["cat_va"][:10_000], data["y_va"][:10_000]
    base = val_score(metric, y, predict_batches(net, num, cat, regression))
    if not np.isfinite(base):
        return {}
    drops = {}
    for name in dict.fromkeys(prep.num_names + prep.cat_names):
        perm = torch.randperm(len(y), generator=gen, device=y.device)
        a, b = num.clone(), cat.clone()
        for j in [j for j, c in enumerate(prep.num_names) if c == name]:
            a[:, j] = num[perm, j]
        for j in [j for j, c in enumerate(prep.cat_names) if c == name]:
            b[:, j] = cat[perm, j]
        drops[name] = max(0.0, base - val_score(metric, y, predict_batches(net, a, b, regression)))
    total = sum(drops.values()) or 1.0
    return {k: v / total for k, v in sorted(drops.items(), key=lambda t: -t[1])}


def retry_smaller_batches(name: str, dev, batch: int, n_rows: int, run: Callable[[int], Any]) -> Any:
    """Calls run(batch), halving the batch each time the GPU runs out of memory."""
    import torch
    for left in range(OOM_RETRIES, -1, -1):
        try:
            return run(batch)
        except torch.OutOfMemoryError:
            if not left and not cpu_too_slow(n_rows):
                raise                                          # small enough for the worker's CPU fallback
        finally:
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        if left:
            batch = max(16, batch // 2)
            log.warning("%s ran out of GPU memory; retrying with batch size %d", name, batch)
    # Worded to avoid the worker's OOM detection, which would re-queue this on the CPU.
    raise RuntimeError(f"{name} does not fit in GPU memory even with batch size {batch}; free VRAM or lower "
                       "width / n_ens / k")


def _fit(arch: str, X_tr, y_tr, X_va, y_va, params, task, n_classes, cat_cols, device, seed):
    from models.tabular import FitResult, _threads
    if not torch_installed():
        raise RuntimeError(f"The {arch} family needs PyTorch, which is not installed. Install the CUDA build "
                           "(see requirements.txt) or use another model family.")
    import torch
    from models import neural_nets
    from models.neural_nets import ARCHS

    t0 = time.time()
    n = len(X_tr)
    if device == "gpu" and not torch.cuda.is_available():
        raise RuntimeError(f"{arch} was scheduled on the GPU, but this PyTorch build sees no CUDA device")
    if device != "gpu" and cpu_too_slow(n):
        raise RuntimeError(f"{arch} on {n} rows needs a CUDA GPU (the CPU path is limited to {CPU_MAX_ROWS} rows)")
    cfg = dict(params)
    metric = cfg.get("es_metric") or "auto"
    metric = METRICS[task][0] if metric == "auto" else metric
    if metric not in METRICS[task]:
        raise ValueError(f"es_metric for {task} must be one of {METRICS[task]}, got {metric!r}")
    regression = task == "regression"
    d_out = 1 if regression else (2 if task == "binary" else int(n_classes))
    batch = int(cfg.get("batch_size") or _auto_batch(n, arch))
    epochs = int(cfg.get("epochs") or _auto_epochs(n, batch, arch))

    prep = TabularPrep(cfg["scaler"], cfg.get("value_cat_max") or 0, min(int(cfg["cat_min_count"]), 1 + n // 2000))
    prep.fit(X_tr, list(cat_cols or []))
    (num_tr, cat_tr), (num_va, cat_va) = prep.transform(X_tr), prep.transform(X_va)
    if regression:
        y_tr, y_va = np.asarray(y_tr, dtype=float), np.asarray(y_va, dtype=float)
        stats = (float(y_tr.mean()), float(y_tr.std()) or 1.0, float(y_tr.min()), float(y_tr.max()))
        y_tr, y_va = [((v - stats[0]) / stats[1]).astype("float32") for v in (y_tr, y_va)]
    else:
        stats = (0.0, 1.0, 0.0, 1.0)
        y_tr, y_va = np.asarray(y_tr).astype("int64"), np.asarray(y_va).astype("int64")
    bins = _quantile_bins(num_tr, int(cfg["n_bins"])) if arch == "tabm" else None
    n_bins = max((len(b) - 1 for b in bins), default=1) if bins else 1
    arrays = {"num": num_tr, "cat": cat_tr, "y": y_tr, "num_va": num_va, "cat_va": cat_va, "y_va": y_va}
    prep_s = time.time() - t0

    dev = torch.device("cuda" if device == "gpu" else "cpu")
    if dev.type == "cpu":
        torch.set_num_threads(_threads())
    else:
        torch.cuda.reset_peak_memory_stats()

    def attempt(batch: int):
        with torch.random.fork_rng(devices=[0] if dev.type == "cuda" else []):
            torch.manual_seed(seed)
            data = {k: torch.as_tensor(v, device=dev) for k, v in arrays.items()}
            net = ARCHS[arch](prep.n_num, prep.cards, d_out, cfg, task, bins=bins, n_bins=n_bins).to(dev)
            gen = torch.Generator(device=dev).manual_seed(seed)
            state, best_epoch, history = neural_nets.train(net, data, cfg, regression=regression, metric=metric,
                                                           epochs=epochs, batch=batch, gen=gen)
            net.load_state_dict(state)
            importance = _importance(net, data, metric, regression, prep, gen)
            return {k: v.cpu().numpy() for k, v in state.items()}, best_epoch, history, importance, batch

    state, best_epoch, history, importance, batch = retry_smaller_batches(arch, dev, batch, n, attempt)
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else 0.0
    log.info("%s: %d rows, %d numeric + %d categorical inputs, batch %d, best epoch %d/%d, val %s=%.6f, "
             "%.1fs (prep %.1fs), peak VRAM %.0f MB", arch, n, prep.n_num, len(prep.cards), batch, best_epoch,
             len(history), metric, max(history), time.time() - t0, prep_s, vram)
    model = NeuralModel(arch, cfg, prep, state, task, d_out, n_bins, stats, device)
    model.vram_mb = round(vram, 1)
    return FitResult(model, best_epoch, importance)


def _quantile_bins(num: np.ndarray, n_bins: int) -> list[np.ndarray]:
    probs = np.linspace(0, 1, n_bins + 1)
    out = []
    for j in range(num.shape[1]):
        edges = np.unique(np.quantile(num[:, j], probs).astype("float32"))
        out.append(edges if len(edges) > 1 else np.array([edges[0], edges[0] + 1], dtype="float32"))
    return out


def realmlp_fit(*args):
    return _fit("realmlp", *args)


def tabm_fit(*args):
    return _fit("tabm", *args)


def predict(model: NeuralModel, X: pd.DataFrame, task: str) -> np.ndarray:
    return model.predict(X)


# Defaults and search spaces

# Tuned on one 500k-row Playground fold, starting from the papers' defaults. `epochs` and `batch_size` of None
# scale with the number of training rows. `value_cat_max` had the largest effect by far: embedding the exact
# values of discrete numeric columns captured signal that binned splits and smooth functions both miss. It is
# limited to columns with many rows per value, because on small continuous data it overfits.

def realmlp_defaults(task):
    reg = task == "regression"
    return dict(epochs=None, batch_size=None, lr=0.1 if reg else 0.04, n_ens=8, width=256, n_layers=3,
                act="mish" if reg else "selu", dropout=0.15, wd=0.02, lr_sched="coslog4", reg_sched="flat_cos",
                beta2=0.95, plr_sigma=3.0, plr_hidden=32, plr_out=8, plr_lr_factor=0.1, embedding_size=8,
                emb_lr_factor=1.0, onehot_max=9, label_smoothing=0.0, scaler="quantile", value_cat_max=10000,
                cat_min_count=10, grad_clip=None, patience=None, es_metric="auto")


def tabm_defaults(task):
    return dict(epochs=None, batch_size=None, lr=2e-3, k=32, width=512, n_layers=2, dropout=0.1, wd=3e-4,
                lr_sched="cos", reg_sched="constant", beta2=0.999, d_embedding=16, n_bins=48, onehot_max=9,
                label_smoothing=0.0, scaler="quantile", value_cat_max=10000, cat_min_count=10, grad_clip=1.0,
                patience=None, es_metric="auto")


def realmlp_space(trial, task):
    return dict(
        lr=trial.suggest_float("lr", 0.015, 0.3 if task == "regression" else 0.1, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        wd=trial.suggest_float("wd", 1e-3, 0.2, log=True),
        width=trial.suggest_categorical("width", [128, 256, 384, 512]),
        n_layers=trial.suggest_int("n_layers", 2, 4),
        plr_sigma=trial.suggest_float("plr_sigma", 0.05, 10.0, log=True),
        embedding_size=trial.suggest_categorical("embedding_size", [4, 8, 16]),
        value_cat_max=trial.suggest_categorical("value_cat_max", [0, 200, 10000]),
        lr_sched=trial.suggest_categorical("lr_sched", ["coslog4", "flat_cos"]),
    )


def tabm_space(trial, task):
    return dict(
        lr=trial.suggest_float("lr", 3e-4, 6e-3, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.4),
        wd=trial.suggest_float("wd", 1e-5, 0.1, log=True),
        width=trial.suggest_categorical("width", [256, 384, 512, 768]),
        n_layers=trial.suggest_int("n_layers", 1, 4),
        n_bins=trial.suggest_int("n_bins", 8, 128, log=True),
        d_embedding=trial.suggest_categorical("d_embedding", [8, 16, 24]),
        value_cat_max=trial.suggest_categorical("value_cat_max", [0, 200, 10000]),
    )
