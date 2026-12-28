"""Replays a research policy on the benchmark tasks and scores what it would have submitted.

The clock is simulated: every experiment is charged for the work it did (evolution/cost.py), so scores do not depend on
how busy the machine is. Results are cached by content and shared by every variant. A repeated experiment has the same
score and duration for all of them, and differences between variants come from their decisions alone.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from importlib.metadata import version as package_version
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

import numpy as np

from agents.base import Proposal, ResearchContext, build_context
from agents.heuristic import HeuristicAgent
from core.proc import kill_tree
from core.workspace import Workspace
from evaluation.metrics import get_metric
from evaluation.metrics import score as metric_score
from evolution import tasks as bench_tasks
from evolution.cost import ONE_HOT, RATES, metered, overhead
from evolution.tasks import THREADS, Task, code_hash, hash_files, hidden_target, isolated, prepare
from experiments.service import ExperimentError, _warm_start, execute, queue_experiment
from experiments.spec import normalize_spec
from tracking.db import Tracker

BENCH_VERSION = 1       # raise it when the meaning of a cached result changes
COMPETITION = "benchmark"       # the name every task shows to a policy
REFERENCES = Path(__file__).with_name("references.json")
POLICY = "evolution.policy:PolicyProcess"
NOT_CONTENT = ("members", "device", "max_seconds", "timeout", "requires", "notes")    # cannot change a result
CHECKPOINTS = {"25": 0.25, "50": 0.5, "100": 1.0}
PROPOSALS_PER_ROUND = 3
MAX_IDLE_ROUNDS = 2     # rounds without a new experiment before a replay ends
# Searches are cut by trial count only. A time limit would make their result depend on how busy the machine is.
LOOP = {"tune_trials": 5, "tune_seconds": 600}
MAX_TRIALS = 20
NO_TIMEOUT = 10 ** 6
# One runaway fit would block an evaluation for hours, so extreme settings are refused like any invalid spec.
PARAM_LIMITS = {"n_estimators": (1, 10_000), "iterations": (1, 10_000), "learning_rate": (0.005, 1.0),
                "num_leaves": (2, 512), "max_depth": (-1, 64), "depth": (1, 10), "max_bin": (2, 1024),
                "border_count": (1, 254), "one_hot_max_size": (ONE_HOT, ONE_HOT)}
FOREST_TREES = 1000
TRANSIENT = ("MemoryError", "OSError", "PermissionError", "OperationalError", "TimeoutError")
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
WALL_LIMIT = (300.0, 10.0)      # a replay is killed after this many seconds plus this many times its budget

Propose = Callable[[ResearchContext, int], list[Proposal]]


@dataclass
class Replay:
    task: str
    split: str
    score: float
    checkpoints: dict[str, float]
    experiments: list[dict[str, Any]]
    error: str | None = None
    seed: int = 0
    info: dict[str, Any] = field(default_factory=dict)      # metric, simulated seconds used, wall time, cache hits


# Result cache

class Cache:
    """One .npz per experiment. A file appears under its final name only when it is complete, and the first one to
    arrive wins, so processes that ran the same experiment at once agree on its duration."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def get(self, key: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
        try:
            with np.load(self.path(key), allow_pickle=False) as z:
                return json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}
        except Exception:       # missing, or damaged by a power cut: run the experiment again
            return None

    def put(self, key: str, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> tuple[dict, dict]:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{key}-{uuid.uuid4().hex}.npz")
        try:
            np.savez(tmp, meta=json.dumps(meta), **arrays)
            if self.get(key) is None:
                try:
                    os.replace(tmp, path)
                except PermissionError:     # Windows: another process has just written it and is reading it
                    pass
        finally:
            tmp.unlink(missing_ok=True)
        return self.get(key) or (meta, arrays)


@lru_cache(maxsize=1)
def _environment() -> str:
    libraries = [f"{p}={package_version(p)}" for p in ("lightgbm", "xgboost", "catboost", "scikit-learn", "optuna")]
    costs = [Path(__file__).with_name("cost.py")]
    return "|".join([str(BENCH_VERSION), code_hash(), hash_files(costs), str(THREADS), *libraries])


def content_key(data: str, spec: dict[str, Any], members: list[str], warm_start: dict[str, Any] | None) -> str:
    """Identifies a result by everything that decides it. Experiment ids differ between replays, so ensemble members
    count by their own content; a search also depends on the parameters it starts from."""
    body = {k: v for k, v in spec.items() if k not in NOT_CONTENT}
    text = json.dumps([_environment(), data, body, sorted(members), warm_start], sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _rename(payload: Any, names: dict[str, str]) -> Any:
    """Ensemble results name their members by experiment id. Swap ids for content keys (or back) wherever they occur."""
    out = dict(payload or {})
    for field_name in ("weights", "member_cv"):
        if isinstance(out.get(field_name), dict):
            out[field_name] = {names.get(k, k): v for k, v in out[field_name].items()}
    if "left_out" in out:
        out["left_out"] = [names.get(str(i), str(i)) for i in out["left_out"]]
    if isinstance(out.get("params"), dict):
        out["params"] = _rename(out["params"], names)
    return out


# Replay

def _refuse(spec: dict[str, Any]) -> str | None:
    """Why the benchmark will not run a spec that the real queue might accept."""
    if spec["kind"] == "ensemble":
        return None
    if spec["model"] not in RATES:
        return f"{spec['model']} is switched off in the benchmark: small CPU tasks only"
    limits = {**PARAM_LIMITS, **({"n_estimators": (1, FOREST_TREES)} if spec["model"] in ("rf", "extratrees") else {})}
    for name, (low, high) in limits.items():
        value = spec["params"].get(name)
        if isinstance(value, (int, float)) and not low <= value <= high:
            return f"{name}={value} is outside the benchmark's limits {low}..{high}"
    return None


class _Run:
    """One policy working on one task: the same steps as the daemon in experiments/scheduler.py, on one CPU slot."""

    def __init__(self, ws: Workspace, cache: Cache, budget: float):
        self.ws, self.cache, self.budget, self.tracker = ws, cache, budget, Tracker()
        config = ws.load_config()
        self.metric, self.task_type = get_metric(config["metric"]), config["task_type"]
        # The budget decides where an experiment is cut off, so it is part of what identifies a result.
        self.data = f"{config['dataset_version']}|{ws.load_validation()['version']}|{budget}"
        self.clock, self.hits = 0.0, 0
        self.keys: dict[int, str] = {}              # experiment id -> content key
        self.finished: list[tuple[float, float, int]] = []      # clock, CV, experiment id
        self.ended: dict[int, float] = {}
        self.rejected: list[dict[str, Any]] = []

    def run(self, propose: Propose) -> None:
        idle = 0
        while self.clock < self.budget and idle < MAX_IDLE_ROUNDS:
            proposals = propose(build_context(self.ws, self.tracker), PROPOSALS_PER_ROUND)
            idle = 0 if self._queue(proposals) else idle + 1
            while self.clock < self.budget and (exp := self.tracker.claim_next(self.ws.slug, "cpu")):
                self._step(exp)

    def _queue(self, proposals: list[Proposal]) -> int:
        queued = 0
        for prop in list(proposals)[:PROPOSALS_PER_ROUND]:
            try:
                spec = normalize_spec(prop.spec, self.task_type)
                if spec["kind"] == "tune":
                    spec.update(n_trials=min(max(spec["n_trials"], 1), MAX_TRIALS), timeout=NO_TIMEOUT)
                problem = _refuse(spec)
                out = {} if problem else queue_experiment(
                    self.ws, self.tracker, spec, prop.hypothesis, arm=prop.arm, proposed_by="policy",
                    priority=prop.priority, parent_id=prop.parent_id)
                if out.get("duplicate"):
                    problem = f"duplicate of experiment {out['experiment_id']}"
                elif out.get("status") == "blocked":
                    problem = "; ".join(out["blocked_reasons"])
            except (ExperimentError, ValueError, TypeError) as exc:
                problem = str(exc)
            if problem:
                self.rejected.append({"id": None, "arm": prop.arm, "hypothesis": prop.hypothesis, "spec": prop.spec,
                                      "status": "rejected", "cv": None, "improved": None, "seconds": 0.0,
                                      "at": round(self.clock, 2), "error": problem[:300]})
            else:
                queued += 1
        return queued

    def _step(self, exp: dict[str, Any]) -> None:
        meta, arrays = self._result(exp)
        end = self.clock + max(meta["seconds"], 0.01)
        if end > self.budget:
            # The result exists, but in simulated time it does not: nobody may see it.
            self.tracker.update_experiment(
                exp["id"], status="timeout", error="did not finish within the time budget", cv_score=None, cv_std=None,
                fold_scores=None, params=None, holdout_score=None, artifact_dir=None,
                train_seconds=round(self.budget - self.clock, 2), finished_at=self._stamp(self.budget))
            self.clock = self.ended[exp["id"]] = self.budget
            return
        self.clock = self.ended[exp["id"]] = end
        self._store(exp["id"], meta, arrays)
        if meta["status"] == "succeeded":
            self.finished.append((end, meta["cv_score"], exp["id"]))

    @staticmethod
    def _stamp(clock: float) -> str:
        return (EPOCH + timedelta(seconds=clock)).isoformat(timespec="milliseconds")

    def _key(self, exp: dict[str, Any]) -> str:
        spec, warm, members = exp["spec"], None, []
        if spec["kind"] == "ensemble":
            usable = {i for _, _, i in self.finished}
            members = [self.keys[m] for m in spec["members"] if m in usable]
        elif spec["kind"] == "tune":
            warm = _warm_start(self.tracker, exp, self.ws)
        return content_key(self.data, spec, members, warm)

    def _result(self, exp: dict[str, Any]) -> tuple[dict, dict]:
        key = self.keys[exp["id"]] = self._key(exp)
        cached = self.cache.get(key)
        if cached:
            self.hits += 1
            return cached
        with metered(self.budget) as meter:     # cut off long before a hopeless search has really finished
            execute(exp["id"], self.tracker)
        seconds = round(meter.seconds + overhead(exp["spec"]), 3)
        row, out = self.tracker.get_experiment(exp["id"]), self.ws.experiment_dir(exp["id"])
        names = {str(i): k for i, k in self.keys.items()}
        # The local holdout is left out: nothing here reads it, and it would add to every file.
        meta = {"status": row["status"], "seconds": seconds, "error": (row["error"] or "").splitlines()[:1],
                **{k: row[k] for k in ("cv_score", "cv_std", "fold_scores")}, "params": _rename(row["params"], names),
                "result": None}
        arrays = {}
        if row["status"] == "succeeded":
            result = json.loads((out / "result.json").read_text())
            meta["result"] = _rename({k: v for k, v in result.items() if k != "holdout_score"}, names)
            arrays = {n: np.load(out / f"{n}.npy") for n in ("oof", "test")}
        shutil.rmtree(out, ignore_errors=True)      # checkpoints and models: only what the cache holds is used
        if (meta["error"] or [""])[0].startswith(TRANSIENT):
            return meta, arrays
        return self.cache.put(key, meta, arrays)

    def _store(self, exp_id: int, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
        """Fresh and cached results take this same path, so both look identical to the policy. Finish times come from
        the simulated clock: the heuristic compares them, and real ones would depend on what was cached."""
        names, out = {k: str(i) for i, k in self.keys.items()}, self.ws.experiment_dir(exp_id)
        out.mkdir(parents=True, exist_ok=True)
        for name, values in arrays.items():
            np.save(out / f"{name}.npy", values)
        if meta["result"] is not None:
            (out / "result.json").write_text(json.dumps(_rename(meta["result"], names)))
        self.tracker.update_experiment(
            exp_id, status=meta["status"], cv_score=meta["cv_score"], cv_std=meta["cv_std"],
            fold_scores=meta["fold_scores"], params=_rename(meta["params"], names) or None, holdout_score=None,
            train_seconds=meta["seconds"], artifact_dir=str(out), error="".join(meta["error"]) or None,
            finished_at=self._stamp(self.clock))

    def chosen_at(self, clock: float) -> int | None:
        """The experiment with the best CV among those finished by then."""
        best = None
        for end, cv, exp_id in self.finished:
            if end <= clock + 1e-9 and (best is None or self.metric.better(cv, best[0])):
                best = (cv, exp_id)
        return best[1] if best else None

    def hidden_score(self, exp_id: int, truth: np.ndarray, rows: Any = slice(None)) -> float:
        """Raw score on the hidden test set, or on some of its rows. For the evaluator only."""
        out = self.ws.experiment_dir(exp_id)
        threshold = json.loads((out / "result.json").read_text())["threshold"]
        span = (int(np.floor(truth.min())), int(np.ceil(truth.max()))) if self.task_type == "regression" else None
        return metric_score(self.metric, self.task_type, truth[rows], np.load(out / "test.npy")[rows], threshold, span)

    def log(self) -> list[dict[str, Any]]:
        """What an editor may learn from. CV only: hidden scores would teach it to fit the hidden sets."""
        rows = []
        for e in build_context(self.ws, self.tracker).experiments:
            if e["id"] not in self.ended:       # still queued at the end, or blocked and so listed as rejected
                continue
            spec = self.tracker.get_experiment(e["id"])["spec"]
            rows.append({"id": e["id"], "arm": e["arm"], "hypothesis": e["hypothesis"], "spec": spec,
                         "status": e["status"], "cv": e["cv_score"], "improved": e["improved"],
                         "seconds": e["train_seconds"], "at": round(self.ended[e["id"]], 2), "error": e["error"]})
        return sorted(rows + self.rejected, key=lambda r: r["at"])


def _simulate(propose: Propose, task: Task, home: Path, score: Callable[[_Run, np.ndarray], None],
              out: dict[str, Any]) -> None:
    """Run `propose` on a private copy of the task and hand the finished run to `score` before the copy is deleted.
    `out` receives the experiment log even when the policy crashes half-way."""
    from threadpoolctl import threadpool_limits
    template = prepare(task, home)
    (Path(home) / "runs").mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(dir=Path(home) / "runs"))
    try:
        with isolated(private) as root, threadpool_limits(THREADS):
            shutil.copytree(template.root, root / COMPETITION)
            ws = Workspace(COMPETITION)
            ws.save_config({**ws.load_config(), "slug": COMPETITION,
                            "loop": {**LOOP, "max_hours": task.budget_seconds / 3600}})
            run = _Run(ws, Cache(Path(home) / "cache"), task.budget_seconds)
            try:
                run.run(propose)
            finally:
                out.update(experiments=run.log(), info={
                    "metric": run.metric.name, "direction": run.metric.direction, "seconds": round(run.clock, 2),
                    "budget": task.budget_seconds, "cache_hits": run.hits, "runs": len(run.ended)})
            score(run, hidden_target(task, ws.load_config()))
    finally:
        shutil.rmtree(private, ignore_errors=True)


def replay(propose: Propose, task: Task, home: Path) -> Replay:
    """Score a policy on one task. Whatever raises on the way gives 0 and the reason."""
    scale, started = reference(task), time.time()
    out = Replay(task.name, task.split, 0.0, {}, [], None, task.seed)

    def score(run: _Run, truth: np.ndarray) -> None:
        for name, share in CHECKPOINTS.items():
            chosen = run.chosen_at(share * task.budget_seconds)
            value = 0.0 if chosen is None else normalise(run.hidden_score(chosen, truth), scale)
            out.checkpoints[name] = round(value, 4)

    found: dict[str, Any] = {}
    try:
        _simulate(propose, task, home, score, found)
        out.score = round(float(np.mean(list(out.checkpoints.values()))), 4)
    except Exception as exc:
        out.error = f"{type(exc).__name__}: {exc}"[:500]
    out.experiments = found.get("experiments", [])
    out.info = {**found.get("info", {}), "wall": round(time.time() - started, 2)}
    return out


# Scale: 0 is a default LightGBM on the raw columns, 1 a frozen strong solution that knows how the data was made

def normalise(raw: float, scale: dict[str, Any]) -> float:
    """Below 0 counts as 0: a policy must never gain by crashing (also 0) instead of finishing badly."""
    return max(0.0, (raw - scale["low"]) / (scale["high"] - scale["low"]))


@lru_cache(maxsize=1)
def scale() -> str:
    """Changes whenever a score would mean something else: the tasks, what a solution costs, or the reference scores."""
    here = Path(__file__).parent
    return hash_files([here / "tasks.py", here / "cost.py", here / "references.json"])


@lru_cache(maxsize=1)
def _references() -> dict[str, Any]:
    return json.loads(REFERENCES.read_text(encoding="utf-8"))


def reference(task: Task) -> dict[str, Any]:
    try:
        scale = _references()[f"{task.name}:{task.seed}"]
    except (FileNotFoundError, KeyError):
        raise ValueError(f"{task.name} has no reference scores for seed {task.seed}; "
                         "run: python -m evolution.bench references") from None
    data = bench_tasks.summary(task)
    if len(scale["data"]) != len(data) or not np.allclose(scale["data"], data, rtol=1e-3):
        raise ValueError(f"the reference scores of {task.name}:{task.seed} are out of date: its data has changed")
    return scale


def _fit(model: str, *features: str, params: dict[str, Any] | None = None, te: dict[str, Any] | None = None,
         **rest: Any) -> dict[str, Any]:
    return {"kind": "train", "model": model, "features": list(features), "params": params or {},
            "feature_params": te or {}, "n_seeds": 1 if model == "linear" else 3, **rest}


def _small(*features: str, **rest: Any) -> list[dict[str, Any]]:
    """Slow, well-regularised versions of the three boosting libraries, three seeds each."""
    return [_fit("lgbm", *features, params={"learning_rate": 0.02, "num_leaves": 8, "colsample_bytree": 0.4,
                                            "min_child_samples": 40}, **rest),
            _fit("xgb", *features, params={"learning_rate": 0.03, "max_depth": 3, "colsample_bytree": 0.4,
                                           "min_child_weight": 5}, **rest),
            _fit("catboost", *features, params={"learning_rate": 0.03, "depth": 4}, **rest)]


_PAIRS = {"te_columns": [f"cat_{i}+cat_{j}" for i in range(4) for j in range(i)]}
_LINES = [_fit("linear", params={"alpha": a, "l1": True}) for a in (0.01, 0.03)] + [_fit("linear")]
_ROBUST = [_fit("linear", params={"alpha": 0.005, "l1": True, "trim": k}) for k in (3.5, 2.5)]
_GLM = _fit("glmboost")
# What somebody who knows how each task's data was made would run.
EXPERTS: dict[str, list[dict[str, Any]]] = {
    "high-cardinality": [*_small(), *_small("target_encoding"), _fit("linear", "target_encoding"), _GLM],
    "sparse-linear": [*_LINES, *_small(), _GLM, _fit("linear", "target_encoding")],
    "ratios": [*_small(), *_small("numeric_interactions"), _fit("catboost"), _fit("catboost", "numeric_interactions")],
    "digits": [*_small(), _fit("lgbm"), _fit("catboost"), _fit("extratrees", params={"max_features": 0.5}), _GLM],
    "pair-effects": [_GLM, *_small(te=_PAIRS), _fit("lgbm", "te_pairs"), _fit("linear", te=_PAIRS),
                     _fit("xgb", "categorical_combos")],
    "skewed-target": [*_small("target_encoding", target_transform="log1p"), _fit("linear", target_transform="log1p"),
                      _fit("extratrees", target_transform="log1p"), _fit("glmboost", target_transform="log1p")],
    "irrelevant-columns": [*_small(), _fit("catboost"), _GLM, _fit("extratrees", params={"max_features": 0.8})],
    "centres": [*_small(), _fit("catboost"), _fit("extratrees", params={"max_features": 0.8}), _fit("lgbm"), _GLM],
    "exact-values": [*_small("numeric_target_encoding"), _fit("linear", "numeric_target_encoding"), _GLM,
                     _fit("extratrees", "numeric_target_encoding")],
    "missing-values": [*_small("missing_indicators"), *_small("missing_indicators", "row_stats"),
                       _fit("linear", "missing_indicators"), _fit("glmboost", "missing_indicators")],
    "segments": [*_small(), _fit("catboost"), _fit("extratrees", params={"max_features": 0.8}), _fit("linear")],
    "photo": [*_small(), *_small("row_stats"), _fit("extratrees"), _fit("catboost"), _fit("lgbm")],
    "row-aggregates": [*_small("row_stats"), _fit("linear", "row_stats"), _fit("extratrees", "row_stats"),
                       _fit("glmboost", "row_stats")],
    "additive-waves": [*_small(), _GLM, _fit("xgb", params={"max_depth": 1, "learning_rate": 0.1}),
                       _fit("lgbm", params={"num_leaves": 3, "learning_rate": 0.05})],
    "outliers": [*_ROBUST, _fit("linear"), *_small(), _GLM],
    "value-frequency": [*_small("count_encoding"), _fit("extratrees", "count_encoding"),
                        _fit("glmboost", "count_encoding"), _fit("lgbm", "count_encoding", "target_encoding")],
}
EXPERT_ENSEMBLES = [{"kind": "ensemble", "method": "stack", "top_k": 30},
                    {"kind": "ensemble", "method": "hill_climb", "top_k": 30}]


def _expert_run(task: Task, home: Path) -> dict[str, Any]:
    """Run the task's expert list without a time limit and score its best CV model and the default LightGBM."""
    rounds = [list(r) for r in ([{"kind": "train", "model": "lgbm", "features": []}],
                                *(EXPERTS[task.name][i:i + 3] for i in range(0, len(EXPERTS[task.name]), 3)),
                                *([e] for e in EXPERT_ENSEMBLES))]
    out: dict[str, Any] = {}

    def propose(ctx: ResearchContext, n: int) -> list[Proposal]:
        specs = rounds.pop(0) if rounds else []
        return [Proposal(s, "expert", "expert", priority=-i) for i, s in enumerate(specs)]

    def score(run: _Run, truth: np.ndarray) -> None:
        best = run.chosen_at(np.inf)
        low, high = run.hidden_score(1, truth), run.hidden_score(best, truth)
        # Paired bootstrap over the hidden rows: how far the gap could move with other rows of the same kind.
        rng, gaps = np.random.default_rng(0), []
        for _ in range(100):
            rows = rng.integers(0, len(truth), len(truth))
            gaps.append(run.hidden_score(best, truth, rows) - run.hidden_score(1, truth, rows))
        spec = run.tracker.get_experiment(best)["spec"]
        out.update(metric=run.metric.name, data=[float(f"{v:.6g}") for v in bench_tasks.summary(task)],
                   low=round(low, 6), high=round(high, 6),
                   gap_in_noise=round(abs(high - low) / float(np.std(gaps)), 1),
                   best={k: spec[k] for k in ("model", "method", "features") if spec.get(k)})
        if not run.metric.better(high, low):
            raise RuntimeError(f"the expert list does not beat a default LightGBM on {task.name}:{task.seed}")

    log: dict[str, Any] = {}
    _simulate(propose, replace(task, budget_seconds=1e6), home, score, log)
    failed = [e["error"] for e in log["experiments"] if e["error"]]
    if failed:
        raise RuntimeError(f"{task.name}: expert experiment failed: {failed[0]}")
    return out


def compute_references(todo: list[Task], home: Path, workers: int = 2) -> dict[str, Any]:
    """Reference scores for these tasks, merged into references.json. Run it after changing a generator or an expert
    list, and never for a better number: a moved scale makes older scores incomparable."""
    found = _parallel([(_expert_run, (t, Path(home)), 3600.0) for t in todo], workers)
    lost = [f"{t.name}:{t.seed}: {r}" for t, r in zip(todo, found) if isinstance(r, _Lost)]
    merged = json.loads(REFERENCES.read_text(encoding="utf-8")) if REFERENCES.exists() else {}
    merged.update({f"{t.name}:{t.seed}": r for t, r in zip(todo, found) if not isinstance(r, _Lost)})
    REFERENCES.write_text(json.dumps(dict(sorted(merged.items())), indent=1) + "\n", encoding="utf-8")
    _references.cache_clear()
    if lost:
        raise RuntimeError("; ".join(lost))
    return merged


# Evaluation of a variant

@dataclass
class _Lost:
    """What is left of a call whose process raised, died or ran over its time."""
    error: str

    def __str__(self) -> str:
        return self.error


def _serve(conn: Any) -> None:
    import logging

    import psutil
    logging.disable(logging.CRITICAL)
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
    while (call := conn.recv()) is not None:
        fn, args = call
        try:
            conn.send(fn(*args))
        except Exception as exc:
            conn.send(_Lost(f"{type(exc).__name__}: {exc}"[:500]))


def _parallel(calls: list[tuple[Callable, tuple, float]], workers: int) -> list[Any]:
    """Results in order. Own processes and not a pool: a hung or crashed call must cost only itself, and killing it has
    to take the policy process it started along."""
    context, todo, results = mp.get_context("spawn"), deque(enumerate(calls)), [None] * len(calls)
    busy: dict[Any, tuple[Any, int, float]] = {}        # connection -> process, call number, deadline
    idle: list[tuple[Any, Any]] = []
    try:
        while todo or busy:
            while todo and len(busy) < max(1, workers):
                if not idle:
                    ours, theirs = context.Pipe()
                    proc = context.Process(target=_serve, args=(theirs,))
                    with _single_threaded():
                        proc.start()
                    theirs.close()
                    idle.append((ours, proc))
                (conn, proc), (number, (fn, args, limit)) = idle.pop(), todo.popleft()
                conn.send((fn, args))
                busy[conn] = (proc, number, time.time() + limit)
            for conn in wait(list(busy), timeout=1.0):
                proc, number, _ = busy.pop(conn)
                try:
                    results[number] = conn.recv()
                    idle.append((conn, proc))
                except (EOFError, OSError):
                    proc.join(5)        # the pipe closes a moment before the exit code is known
                    results[number] = _Lost(f"the process ended with exit code {proc.exitcode}")
            for conn, (proc, number, deadline) in list(busy.items()):
                if time.time() > deadline:
                    del busy[conn]
                    kill_tree(proc.pid)
                    results[number] = _Lost("ran over its wall-clock limit and was stopped")
    finally:
        for conn, proc in idle:
            conn.send(None)
        for proc, *_ in busy.values():
            kill_tree(proc.pid)
    return results


@contextmanager
def _single_threaded() -> Iterator[None]:
    """OpenMP and BLAS read these once, when a process loads them, so they must be set before it starts."""
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {k: os.environ.get(k) for k in names}
    os.environ.update({k: str(THREADS) for k in names})
    try:
        yield
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


class Builtin:
    """The heuristic agent as it ships, behind PolicyProcess's interface: the baseline every variant has to beat."""

    def __init__(self, variant_dir: Path | None = None, *, numeric_columns: list[str] | None = None,
                 has_categorical: bool = True):
        self.propose = HeuristicAgent(numeric_columns, has_categorical).propose

    def __enter__(self) -> Builtin:
        return self

    def __exit__(self, *exc: Any) -> None:
        pass


def _evaluate_one(variant_dir: Path, task: Task, home: Path, policy: str) -> Replay:
    module, name = policy.split(":")
    dropped: list[str] = []
    try:
        features = prepare(task, home).load_config()["features"]
        with isolated(home), getattr(importlib.import_module(module), name)(
                variant_dir, numeric_columns=features.get("numeric", []),        # as agents.command.make_agent does
                has_categorical=bool(features.get("categorical"))) as agent:

            def propose(ctx: ResearchContext, n: int) -> list[Proposal]:
                proposals = agent.propose(ctx, n)
                dropped.extend(getattr(agent, "dropped", []))
                return proposals

            out = replay(propose, task, home)
        out.info["dropped"] = dropped[:50]      # proposals the policy runner refused, for the editor to learn from
        return out
    except Exception as exc:
        return _failed(task, f"{type(exc).__name__}: {exc}"[:500])


def _failed(task: Task, error: str) -> Replay:
    return Replay(task.name, task.split, 0.0, {}, [], error, task.seed)


def evaluate(variant_dir: Path, tasks: list[Task], home: Path, workers: int = 2, policy: str = POLICY) -> list[Replay]:
    """One replay per task, in order, each with a fresh policy. `policy` is "module:class"; workers=0 runs in this
    process, without a wall-clock limit."""
    for task in tasks:
        reference(task)         # a missing reference is our mistake, not a bad variant
    home = Path(home).resolve()
    if workers == 0:
        return [_evaluate_one(variant_dir, t, home, policy) for t in tasks]
    fixed, per_second = WALL_LIMIT
    found = _parallel([(_evaluate_one, (variant_dir, t, home, policy), fixed + per_second * t.budget_seconds)
                       for t in tasks], workers)
    return [_failed(t, r.error) if isinstance(r, _Lost) else r for t, r in zip(tasks, found)]


def compare(a: list[Replay], b: list[Replay], seed: int = 0) -> dict[str, Any]:
    """Mean of a - b over the (task, seed) pairs both have, with a bootstrap 95% interval. Tasks are resampled, not
    pairs: two seeds of one task are the same kind of problem, so they are not independent evidence."""
    left, right = ({(r.task, r.seed): r.score for r in side} for side in (a, b))
    by_task: dict[str, list[float]] = {}
    for key in sorted(left.keys() & right.keys()):
        by_task.setdefault(key[0], []).append(left[key] - right[key])
    if not by_task:
        raise ValueError("the two sides have no task and seed in common")
    diffs = np.array([np.mean(d) for d in by_task.values()])
    draws = np.random.default_rng(seed).integers(0, len(diffs), (10_000, len(diffs)))
    low, high = np.quantile(diffs[draws].mean(axis=1), [0.025, 0.975])
    return {"mean": float(diffs.mean()), "low": float(low), "high": float(high), "n": sum(map(len, by_task.values()))}


def main() -> None:
    """python -m evolution.bench references|measure --home DIR [--split S] [--seeds 0 1 2] [--tasks NAME ...]"""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m evolution.bench", description=main.__doc__)
    parser.add_argument("what", choices=("references", "measure"))
    parser.add_argument("--home", type=Path, required=True)
    parser.add_argument("--split", choices=bench_tasks.SPLITS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    todo = [t for t in bench_tasks.tasks(args.split, tuple(args.seeds)) if not args.tasks or t.name in args.tasks]
    started = time.time()
    if args.what == "references":
        compute_references(todo, args.home.resolve(), args.workers)
        for t in todo:
            print(f"{t.name}:{t.seed}", json.dumps(reference(t)))
    else:
        for r in evaluate(Path("."), todo, args.home, args.workers, policy=f"{__spec__.name}:Builtin"):
            print(json.dumps({"task": r.task, "seed": r.seed, "score": r.score, **r.checkpoints, **r.info,
                              "error": r.error}))
    print(f"wall {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
