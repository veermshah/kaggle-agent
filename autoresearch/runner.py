"""Score one pipeline on the competition's frozen folds. The code runs in autoresearch/child.py; labels it is judged on
stay here."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from core.proc import kill_tree
from core.settings import PROJECT_ROOT
from evaluation.validation import fold_ids, fold_split
from experiments.blending import to_space
from experiments.ensemble import LinearStack, _score, blend_space, nested_groups
from experiments.sandbox import sanitized_env
from experiments.trainer import CVContext, CVResult, _empty_like, load_predictions, oof_mask

GRACE = 60.0            # seconds on top of 1.5 times the budget: imports and saving on a busy machine


class PipelineError(RuntimeError):
    """The pipeline failed; the message is for the editor."""


@dataclass(frozen=True)
class Options:
    seconds: float = 300.0          # per fold, told to the code; it is stopped at 1.5 times this plus GRACE
    threads: int = 6
    gpu: bool = False
    seed: int = 0
    memory_gb: float = 16.0
    objective: str = "solo"         # or "blend": what the pipeline adds to `base`
    base: int | None = None         # experiment whose predictions the blend starts from


def allowed_losses(k: int) -> int:
    """Folds on which a better pipeline may still lose."""
    return 1 if k >= 4 else 0


def verdict(new: list[float], old: list[float], greater_is_better: bool) -> dict[str, Any]:
    """Is `new` really better? Compared fold by fold, because a hard fold is hard for both. The gain must exceed its own
    standard error and hold on all folds but one; a plain "higher is better" would keep every second lucky draw."""
    d = (np.array(new) - np.array(old)) * (1 if greater_is_better else -1)
    error = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    won = int((d > 0).sum())
    keep = bool(d.mean() > max(error, 0.0) and won >= len(d) - allowed_losses(len(d)))
    return {"keep": keep, "gain": float(d.mean()), "gain_error": error, "folds_won": won, "folds": len(d)}


def decide(new: dict[str, Any], old: dict[str, Any], greater_is_better: bool) -> dict[str, Any]:
    """The verdict on `judged`. When that is the blend, a model that is clearly better alone is kept too, as long as the
    blend does not get clearly worse: weak models add nothing, so without this step no chain of small gains could start."""
    out = verdict(new["judged"], old["judged"], greater_is_better)
    out["kept_for"] = "judged" if out["keep"] else None
    if not out["keep"] and new["judged"] != new["fold_scores"]:
        alone = verdict(new["fold_scores"], old["fold_scores"], greater_is_better)
        worse = verdict(old["judged"], new["judged"], greater_is_better)["keep"]
        if alone["keep"] and not worse:
            out.update(keep=True, kept_for="alone")
    return out


def _frames(ctx: CVContext, with_original: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Train, test and original rows with one dtype per column. Numbers that are integers in one table and floats in the other
    would otherwise turn into different strings."""
    data = ctx.data
    parts = [data.train, data.test] + ([data.original[list(data.train.columns)]] if with_original else [])
    full = pd.concat(parts, ignore_index=True)
    for c in full.columns:
        if full[c].dtype == object and pd.api.types.infer_dtype(full[c], skipna=True).startswith("mixed"):
            full[c] = full[c].map(str, na_action="ignore")
    n, m = len(data.train), len(data.train) + len(data.test)
    return full.iloc[:n], full.iloc[n:m], full.iloc[m:].reset_index(drop=True) if with_original else None


def has_original(ctx: CVContext) -> bool:
    return ctx.data.original is not None and (ctx.config.get("rules") or {}).get("external_data") == "allowed"


def time_limit(options: Options) -> float:
    return options.seconds * 1.5 + GRACE


def _write_fold(ctx: CVContext, source: bytes, work: Path, fold: int, options: Options) -> tuple[np.ndarray, np.ndarray]:
    """Everything the child may see. Returns the validation rows and the order of the rows to predict."""
    work.mkdir(parents=True)
    data, (tr, va) = ctx.data, fold_split(ctx.folds, fold, ctx.scheme["strategy"])
    train, test, original = _frames(ctx, has_original(ctx))
    new = pd.concat([train.iloc[va], train.iloc[ctx.holdout_idx], test], ignore_index=True)
    order = np.random.default_rng().permutation(len(new))       # unseeded: the code could repeat a seeded one
    (work / "pipeline.py").write_bytes(source)
    train.iloc[tr].reset_index(drop=True).to_parquet(work / "X.parquet")
    np.save(work / "y.npy", data.y[tr])
    new.iloc[order].reset_index(drop=True).to_parquet(work / "X_new.parquet")
    if original is not None:
        original.to_parquet(work / "X_original.parquet")
        np.save(work / "y_original.npy", data.y_original)
    kinds, columns = data.column_types, set(data.train.columns)
    (work / "info.json").write_text(json.dumps({
        "task": ctx.task, "metric": ctx.metric.name, "direction": ctx.metric.direction, "n_classes": data.n_classes,
        "categorical": [c for kind in ("categorical", "text") for c in kinds.get(kind, []) if c in columns],
        "numeric": [c for c in kinds.get("numeric", []) if c in columns], "threads": options.threads,
        "device": "cuda" if options.gpu else "cpu", "seed": options.seed, "seconds": options.seconds,
        "limit": time_limit(options) + 15}), encoding="utf-8")
    return va, order


def _child_env(options: Options) -> dict[str, str]:
    n = str(options.threads)
    env = {**sanitized_env(), "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n,
           "LOKY_MAX_CPU_COUNT": n, "PYTHONUTF8": "1"}
    return env if options.gpu else {**env, "CUDA_VISIBLE_DEVICES": "-1"}


def _memory(pid: int) -> int:
    """Of the process and its children: a venv's python.exe on Windows only starts the real one."""
    total = 0
    try:
        proc = psutil.Process(pid)
        for p in [proc, *proc.children(recursive=True)]:
            total += p.memory_info().rss
    except psutil.Error:
        pass
    return total


def _short(message: str) -> str:
    """An error for the editor, without long runs of numbers: they could be labels or rows."""
    return re.sub(r"(?:[-+.\deE]+[\s,;\[\]()]+){12,}", "[numbers left out] ", message)


def _run_child(work: Path, options: Options) -> dict[str, Any]:
    limit, started = time_limit(options), time.monotonic()
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    with open(work / "output.txt", "wb") as output:
        proc = subprocess.Popen([sys.executable, "-m", "autoresearch.child", str(work)], cwd=PROJECT_ROOT,
                                env=_child_env(options), stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                creationflags=flags)
        try:
            while True:
                try:
                    proc.wait(timeout=1.0)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if time.monotonic() - started > limit:
                    raise PipelineError(f"stopped after {limit:.0f} s; the budget is {options.seconds:.0f} s per fold. "
                                        "Use data.time_left()")
                if _memory(proc.pid) > options.memory_gb * 2**30:
                    raise PipelineError(f"used more than {options.memory_gb:.0f} GB of memory")
        finally:
            if proc.poll() is None:
                kill_tree(proc.pid)
                proc.wait(timeout=30)
    try:
        reply = json.loads((work / "reply.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tail = (work / "output.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
        raise PipelineError(f"the process ended with code {proc.returncode} and no answer. {_short(tail)}") from None
    if not reply.get("ok"):
        raise PipelineError(_short(f"{reply.get('error')}\n{reply.get('trace') or ''}"))
    return reply


def run_fold(ctx: CVContext, source: bytes, work: Path, fold: int, options: Options
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """(validation rows, their predictions, holdout predictions, test predictions, seconds)"""
    work = work / f"{fold}-{uuid.uuid4().hex[:8]}"      # a new one, since a leftover process may still sit in an old one
    va, order = _write_fold(ctx, source, work, fold, options)
    seconds = _run_child(work, options)["seconds"]
    shuffled = np.load(work / "pred.npy", allow_pickle=False)
    if shuffled.shape[0] != len(order) or not np.isfinite(shuffled).all():
        raise PipelineError("the predictions have the wrong length or missing values")
    pred = np.empty_like(shuffled)
    pred[order] = shuffled
    n_hold = len(ctx.holdout_idx)
    return va, pred[:len(va)], pred[len(va):len(va) + n_hold], pred[len(va) + n_hold:], float(seconds)


def _scored(score: Any) -> Any:
    """Predictions a metric refuses are the pipeline's failure, and must not end the whole run."""
    try:
        return score()
    except Exception as exc:
        raise PipelineError(_short(f"the metric refused the predictions: {type(exc).__name__}: {str(exc)[:500]}")) from exc


def evaluate(ctx: CVContext, source: bytes, work: Path, options: Options, rival: list[float] | None = None
             ) -> dict[str, Any]:
    """Cross-validate a pipeline. With a `rival` (the kept pipeline's scores per fold) it stops as soon as so many folds
    are lost that it cannot be kept any more. Returns {"result": CVResult or None, "fold_scores", "seconds"}."""
    task, folds, y = ctx.task, fold_ids(ctx.folds), ctx.data.y
    k, sign = ctx.data.n_classes, 1 if ctx.metric.greater_is_better else -1
    oof, hold = _empty_like(task, len(y), k), _empty_like(task, len(ctx.holdout_idx), k, 0.0)
    test = _empty_like(task, len(ctx.data.test), k, 0.0)
    scores, seconds, lost = [], 0.0, 0
    # A binary label metric needs a threshold fitted on all folds, so single folds say too little.
    can_stop = rival is not None and not (ctx.metric.needs == "label" and task == "binary")
    try:
        for i, fold in enumerate(folds):
            va, p_va, p_hold, p_test, took = run_fold(ctx, source, work, fold, options)
            if task == "regression" and ctx.config.get("target_non_negative"):
                p_va, p_hold, p_test = (np.clip(p, 0, None) for p in (p_va, p_hold, p_test))
            oof[va], seconds = p_va, seconds + took
            hold += p_hold / len(folds)
            test += p_test / len(folds)
            scores.append(_scored(lambda: float(ctx.score(y[va], p_va))))
            lost += can_stop and sign * scores[-1] <= sign * rival[i]
            if can_stop and lost > allowed_losses(len(folds)) and i + 1 < len(folds):
                return {"result": None, "fold_scores": scores, "seconds": round(seconds, 1)}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = _scored(lambda: _score(ctx, oof, test, hold if len(hold) else None, ctx.data.train.shape[1], asdict(options)))
    return {"result": result, "fold_scores": result.fold_scores, "seconds": round(seconds, 1)}


def blend(ctx: CVContext, oof: np.ndarray, base: int) -> CVResult:
    """Score of a two-member linear stack of `base` and this pipeline, with weights fitted on the other folds."""
    if ctx.task == "multiclass":
        raise ValueError("the blend objective supports binary and regression targets")
    spec = {"method": "stack"}
    space = blend_space(spec, ctx.metric)
    space = "prob" if ctx.task == "regression" and space != "log" else space
    members = [load_predictions(ctx.ws.experiment_dir(base))["oof"], oof]
    mask = np.logical_and.reduce([oof_mask(m) for m in members])
    Z = []
    for m in members:
        z = np.full(m.shape, np.nan)
        z[mask] = to_space(ctx.task, space, m[mask])
        Z.append(z)
    groups = nested_groups(ctx.folds, mask)
    stack = LinearStack(ctx, spec, Z, groups)
    out = np.full(oof.shape, np.nan)
    for g in fold_ids(groups):
        rows = groups == g
        out[rows] = stack.apply(stack.fit((groups >= 0) & ~rows), [z[rows] for z in Z])
    if ctx.task == "regression" and ctx.config.get("target_non_negative"):
        out = np.clip(out, 0, None)
    return _score(ctx, out, np.zeros(1), None, 2, {})


def default_threads() -> int:
    return max(2, min(8, (os.cpu_count() or 8) // 4))
