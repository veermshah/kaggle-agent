"""Research agent interface and the shared research context.

An agent sees a JSON-serializable summary of the competition and experiment history and returns
proposals: declarative specs with a hypothesis. Specs are validated before anything runs, so agents
(heuristic, LLM via CLI, Devin, MCP clients) never execute code directly.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

from core.settings import load_settings
from core.workspace import Workspace
from evaluation.metrics import Metric, get_metric
from tracking.db import EXTERNAL_KINDS, Tracker


@dataclass
class Proposal:
    spec: dict[str, Any]
    hypothesis: str
    arm: str
    priority: float = 0.0
    parent_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchContext:
    competition: str
    task_type: str
    metric: str
    direction: str
    n_train_rows: int
    n_features: int
    column_types: dict[str, int]
    has_datetime: bool
    has_text: bool
    target_stats: dict[str, Any]
    validation: dict[str, Any]
    experiments: list[dict[str, Any]]           # finished + active, current validation version, chronological
    best: dict[str, Any] | None
    best_by_family: dict[str, dict[str, Any]]
    queued: int
    running: int
    loop: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    has_original: bool = False      # an original dataset is registered and external data is allowed
    outside: str | None = None      # set of published predictions a person chose for the loop's stacks
    cardinality: dict[str, int] = field(default_factory=dict)      # distinct values per raw column in train

    @property
    def metric_obj(self) -> Metric:
        return get_metric(self.metric)

    def succeeded(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [e for e in self.experiments if e["status"] == "succeeded" and (kind is None or e["kind"] == kind)]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResearchAgent(Protocol):
    name: str

    def propose(self, ctx: ResearchContext, n: int) -> list[Proposal]: ...


def loop_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Global loop settings with per-competition overrides from competition.yaml `loop:`."""
    return {**load_settings()["loop"], **(config.get("loop") or {})}


def improvement_threshold(loop: dict[str, Any], best: dict[str, Any] | None, candidate: dict[str, Any]) -> float:
    """CV gain over `best` that counts as real. Fold scores move together (a hard fold is hard for every model),
    so the noise that matters is the spread of the per-fold differences, not cv_std: on 700k rows that resolves
    gains in the 5th decimal, and on small data it stays strict without retuning a constant."""
    if best is None:
        return 0.0
    scale = abs(best["cv_score"] or 0.0)
    if str(loop["min_improvement"]).lower() != "auto":
        return float(loop["min_improvement"]) * max(1.0, scale)
    threshold = 1e-5 * scale
    a, b = candidate.get("fold_scores") or [], best.get("fold_scores") or []
    if len(a) == len(b) > 1:
        diffs = np.array(a) - np.array(b)
        threshold = max(threshold, float(loop.get("improvement_noise", 1.0)) * diffs.std(ddof=1) / np.sqrt(len(diffs)))
    return float(threshold)


def build_context(ws: Workspace, tracker: Tracker) -> ResearchContext:
    import json

    from experiments import outside

    config, profile = ws.load_config(), ws.load_profile()
    validation = ws.load_validation()
    if config.get("external"):
        raise RuntimeError(f"{ws.slug} is scored outside the training loop; its candidates come from "
                           "`solver register` or `notebook build`")
    metric = get_metric(config["metric"])
    loop = loop_settings(config)
    rows = [e for e in tracker.list_experiments(ws.slug, validation_version=validation["version"])
            if e["kind"] not in (*EXTERNAL_KINDS, "pipeline")]     # a strategy cannot build on code
    best_so_far, best_row = None, None
    experiments = []
    for e in sorted(rows, key=lambda r: (r["finished_at"] or "9999", r["id"])):
        improved = None
        if e["status"] == "succeeded" and e["cv_score"] is not None:
            improved = metric.better(e["cv_score"], best_so_far, improvement_threshold(loop, best_row, e))
            prev = best_so_far
            if metric.better(e["cv_score"], best_so_far):
                best_so_far, best_row = e["cv_score"], e
        else:
            prev = best_so_far
        top_features = None
        if e["status"] == "succeeded" and e["kind"] != "ensemble" and e["artifact_dir"]:
            try:
                result = json.loads((ws.experiment_dir(e["id"]) / "result.json").read_text())
                top_features = list(result.get("top_features", {}))[:15]
            except (OSError, ValueError):
                pass
        experiments.append({
            "id": e["id"], "kind": e["kind"], "model": e["model_family"], "status": e["status"],
            "fingerprint": e["fingerprint"],
            "arm": e["arm"], "parent_id": e["parent_id"], "hypothesis": e["hypothesis"],
            "features": e["spec"].get("features", []),
            "feature_params": e["spec"].get("feature_params", {}),
            "target_transform": e["spec"].get("target_transform", "none"), "seed": e["spec"].get("seed"),
            "spec_params": e["spec"].get("params", {}), "params": e["params"],
            "members": e["spec"].get("members"), "method": e["spec"].get("method"),
            "calibrate": e["spec"].get("calibrate"), "n_seeds": e["spec"].get("n_seeds", 1),
            "use_original": bool(e["spec"].get("use_original")),
            "cv_score": e["cv_score"], "cv_std": e["cv_std"], "train_seconds": e["train_seconds"],
            "improved": improved, "best_before": prev, "proposed_by": e["proposed_by"],
            "error": (e["error"] or "").splitlines()[0][:200] if e["error"] else None,
            "top_features": top_features, "finished_at": e["finished_at"],
        })
    done = [x for x in experiments if x["status"] == "succeeded" and x["cv_score"] is not None]
    order = sorted(done, key=lambda x: x["cv_score"], reverse=metric.greater_is_better)
    best = order[0] if order else None
    best_by_family: dict[str, dict] = {}
    for x in order:
        if x["kind"] != "ensemble":
            best_by_family.setdefault(x["model"], x)
    return ResearchContext(
        competition=ws.slug, task_type=config["task_type"], metric=metric.name, direction=metric.direction,
        n_train_rows=profile.get("n_train_rows", 0), n_features=profile.get("n_features", 0),
        column_types={k: len(v) for k, v in config["features"].items()},
        has_datetime=bool(config["features"].get("datetime")), has_text=bool(config["features"].get("text")),
        target_stats=profile.get("target_stats", {}),
        validation={k: validation[k] for k in ("strategy", "n_splits", "holdout_fraction", "version")},
        experiments=experiments, best=best, best_by_family=best_by_family,
        queued=sum(x["status"] == "queued" for x in experiments),
        running=sum(x["status"] == "running" for x in experiments),
        loop=loop, warnings=profile.get("warnings", []),
        cardinality={c: int(v["nunique"]) for c, v in (profile.get("columns") or {}).items() if v.get("nunique")},
        outside=outside.in_use(ws, config),
        has_original=bool(config.get("original")) and config.get("rules", {}).get("external_data") == "allowed",
    )
