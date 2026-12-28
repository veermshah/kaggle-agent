"""Builds the public live snapshot described in docs/live-snapshot.md (shape v1).

The site is public, so this is a strict allow-list: every published field is named here and copied one by one,
and every sentence comes from publishing/wording.py. Never pass a database row or a config through.
"""
from __future__ import annotations

import getpass
import logging
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import psutil
import yaml

from agents.claude_research import research_settings
from core.workspace import Workspace, WorkspaceError
from evaluation.metrics import METRICS
from experiments.features import RECIPES
from publishing.wording import (competition_words, describe, fmt_score, in_sentence, model_key, model_label,
                                with_article)
from tracking.db import EXTERNAL_KINDS, Tracker

log = logging.getLogger("kaggle_agent.publish")

MAX_EXPERIMENTS, MAX_SUBMISSIONS, MAX_ACTIVITY, MAX_NOTE = 200, 200, 60, 400
STALE_HEARTBEAT = 600.0      # same limit the scheduler uses to call a worker hung
SPAWN_GRACE = 60.0           # a claimed experiment has no PID until its worker is spawned
PRACTICE_AFTER = timedelta(days=365)   # Getting Started competitions carry a far-away placeholder deadline
TASKS = {"binary", "multiclass", "regression"}
STATUSES = {"queued", "running", "succeeded", "failed", "timeout"}   # cancelled and blocked are not published
SUBMISSION_STATUSES = {"submitting": "submitted", "uncertain": "submitted", "submitted": "submitted", "scored": "scored", "error": "error"}
NO_POSITION = {"rank": None, "teams": None, "leader_score": None}


class ReadOnlyTracker(Tracker):
    """The publisher only ever looks: SQLite itself refuses writes on this connection."""

    def __init__(self, path: Path | str | None = None):  # no super().__init__(): that creates the schema
        from core.settings import database_path
        self.path = Path(path) if path else database_path()

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()


# Small converters

def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        t = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def _iso(value: Any) -> str | None:
    t = parse_time(value)
    return t.isoformat(timespec="seconds") if t else None


def _num(value: Any, digits: int = 6) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def _count(value: Any) -> int | None:
    value = _num(value, 0)
    return int(value) if value and value > 0 else None


# Liveness. PIDs are reused, so a live PID counts only if that process is old enough to be the one we mean.

def _process_started(pid: int | None) -> float | None:
    try:
        return psutil.Process(pid).create_time() if pid else None
    except (psutil.Error, ValueError, OverflowError):
        return None


def worker_alive(exp: dict[str, Any], now: float) -> bool:
    started = parse_time(exp["started_at"])
    beat = exp["heartbeat_at"] or (started.timestamp() if started else 0.0)
    if not exp["pid"]:
        return now - beat < SPAWN_GRACE
    if now - beat > STALE_HEARTBEAT:
        return False
    created = _process_started(exp["pid"])
    return created is not None and created <= beat + SPAWN_GRACE


def daemon_alive(ws: Workspace) -> bool:
    lock = ws.root / "daemon.lock"
    try:
        created = _process_started(int(lock.read_text().strip()))
        return created is not None and created <= lock.stat().st_mtime + 5
    except (OSError, ValueError):
        return False


def research_since(ws: Workspace, tracker: Tracker, config: dict[str, Any], now: float) -> datetime | None:
    """Start of the research session in progress, if any. A killed session never logs its end, so it also expires."""
    start = next(iter(tracker.list_events(ws.slug, 1, "research_start")), None)
    end = next(iter(tracker.list_events(ws.slug, 1, "research_end")), None)
    if not start or (end and end["id"] > start["id"]):
        return None
    t = parse_time(start["ts"])
    limit = float(research_settings(config)["session_timeout"]) + 60
    return t if t and now - t.timestamp() < limit else None


# Notes (hypotheses) are free text written by an LLM: publish one only when nothing in it looks private.

_PRIVATE = re.compile("|".join([
    r"[A-Za-z]:[\\/]", r"\\", r"~/", r"(?:^|[\s\"'(=])\.{0,2}/\w", r"\w+/[\w.\-]+/\w", r"\w+://",      # paths, URLs
    r"\b(?:workspaces|runs|experiments|config|submissions)/", r"\w(?:Error|Exception)\b", r"\btraceback\b",
    r"\.(?:py|csv|npy|npz|json|ya?ml|db|log|txt|parquet|joblib|env|zip|md)\b",                         # file names
    r"\S+@\S+",                                                                                        # e-mail
    r"\b(?=[\w\-]*\d)(?=[\w\-]*[A-Za-z])[\w\-]{20,}", r"\b(?=\w*\d)[0-9a-f]{12,}\b",                   # tokens, hashes
    r"\b(?:sk|pk|ghp|gho|hf|kgat|xox[a-z]|eyj)[_\-]\w", r"\b(?:tokens?|secrets?|passwords?|api[ _\-]?keys?|bearer)\b",
    r"h[eo]ld[ _\-]*out", r"custom:", r"[A-Za-z0-9]_[A-Za-z0-9]",                      # code identifiers: feature modules etc.
    r"\b(?:lr|learning rate|depth|leaves|trees|iterations|estimators|max bin|trials)\b\W*\d",         # settings, "lr 0.02"
    r"\d[\d,.]*k?\s+(?:leaves|trees|iterations|estimators|trials)\b",                               # "127 leaves"
]), re.IGNORECASE)


def _usernames() -> set[str]:
    names = {Path.home().name, os.environ.get("KAGGLE_USERNAME", "")}
    try:
        names.add(getpass.getuser())
    except (OSError, KeyError, ImportError):
        pass
    return {n.lower() for n in names if len(n) >= 3}


def _private_words(config: dict[str, Any], spec: dict[str, Any], params: dict[str, Any] | None) -> set[str]:
    """Column names, feature names and hyperparameter names: the contract never allows these, notes included."""
    validation = config.get("validation") or {}
    words = {config.get("target"), config.get("id_column"), validation.get("group_column"),
             validation.get("time_column"), *RECIPES, *(spec.get("features") or []), *(spec.get("params") or {}),
             *(params or {})}
    for columns in (config.get("features") or {}).values():
        words.update(columns if isinstance(columns, list) else [])
    return {str(w) for w in words if w}


def safe_note(text: str | None, private_words: set[str]) -> str | None:
    text = " ".join((text or "").split())
    if not text or _PRIVATE.search(text):
        return None
    lowered = text.lower()
    if any(name in lowered for name in _usernames()):
        return None
    flat = re.sub(r"[_\s]+", " ", lowered)
    for word in private_words:
        word = re.escape(re.sub(r"[_\s]+", " ", word.lower()).strip())
        if re.search(rf"(?<!\w){word}(?!\w)", flat):
            return None
    return text if len(text) <= MAX_NOTE else text[: MAX_NOTE - 1].rstrip() + "…"


# Sections

def competition_status(deadline: datetime | None, now: datetime) -> str:
    if deadline is None or deadline - now > PRACTICE_AFTER or (deadline.year >= 2030 and deadline > now):
        return "practice"
    return "finished" if deadline <= now else "live"


def _fold_progress(ws: Workspace, exp: dict, total: int | None, now: float) -> tuple[int | None, int | None, int | None]:
    """(done, total, eta seconds) from the fold checkpoints on disk."""
    if exp["kind"] == "ensemble":
        return None, None, None
    times = []
    for path in ws.experiment_dir(exp["id"]).glob("fold_*.npz"):
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            pass
    done = min(len(times), total) if total else len(times)
    if exp["kind"] == "tune" and not done:
        return None, None, None      # still searching; folds are only saved for the final refit
    started = parse_time(exp["started_at"])
    if not total or not started:
        return done, total, None
    # Folds restored from an earlier attempt took no time in this one, so only this attempt's folds set the pace.
    fresh = sorted(t for t in times if t >= started.timestamp())
    if exp["kind"] == "tune":        # the first fold's time includes the whole search
        pace = (fresh[-1] - fresh[0]) / (len(fresh) - 1) if len(fresh) > 1 else None
    else:
        pace = (fresh[-1] - started.timestamp()) / len(fresh) if fresh else None
    if pace is None:
        return done, total, None
    return done, total, max(0, round(pace * (total - done) - (now - fresh[-1])))


def _best(values: list[float | None], maximize: bool) -> float | None:
    values = [v for v in values if v is not None]
    return (max(values) if maximize else min(values)) if values else None


def _competition(ws: Workspace, tracker: Tracker, config: dict[str, Any], now: datetime,
                 position: dict[str, Any] | None) -> dict[str, Any]:
    """Public entry for one competition plus the private context (keys starting with '_') used further down."""
    scheme = ws.load_validation()
    counts = scheme.get("fold_counts")
    folds = sum(int(k) >= 0 for k in counts) if counts else scheme.get("n_splits")
    maximize = config["direction"] == "maximize"
    deadline = parse_time(config.get("deadline"))
    status = competition_status(deadline, now)

    exps = [e for e in tracker.list_experiments(ws.slug) if e["status"] in STATUSES]
    for e in exps:
        if e["status"] == "running" and not worker_alive(e, now.timestamp()):
            e["status"] = "queued"   # its worker died; the scheduler re-queues it on the next start
    subs = [s for s in tracker.list_submissions(ws.slug) if s["status"] in SUBMISSION_STATUSES]

    scored = [e for e in exps if e["status"] == "succeeded" and _num(e["cv_score"]) is not None
              and e["validation_version"] == scheme["version"]]
    scored.sort(key=lambda e: (_iso(e["finished_at"]) or "", e["id"]))
    progress, best, models = [], None, {}
    for e in scored:
        key, cv = model_key(e["model_family"], e["kind"]), e["cv_score"]
        entry = models.setdefault(key, {"model": key, "label": model_label(key), "best_cv": cv, "runs": 0})
        entry["runs"] += 1
        entry["best_cv"] = _best([entry["best_cv"], cv], maximize)
        if best is None or (cv > best if maximize else cv < best):
            best = cv
            progress.append({"t": _iso(e["finished_at"]), "score": _num(cv), "id": e["id"],
                             "model_label": model_label(key)})
    ranked = sorted(models.values(), key=lambda m: m["best_cv"], reverse=maximize)
    position = position or NO_POSITION
    metric = config["metric"] if config["metric"] in METRICS else "score"      # never a name we do not know
    label, explain, about = competition_words(ws.slug, metric)
    public = {
        "slug": ws.slug, "title": str(config.get("title") or ws.slug)[:200],
        "url": f"https://www.kaggle.com/competitions/{ws.slug}", "status": status,
        "deadline": None if status == "practice" else _iso(deadline), "format": "scored", "about": about,
        "task": config["task_type"] if config["task_type"] in TASKS else None,
        "metric": {"name": metric, "label": label, "direction": config["direction"], "explain": explain},
        "best_cv": _num(best),
        "best_public": _num(_best([_num(s["public_score"]) for s in subs], maximize)),
        "best_private": _num(_best([_num(s["private_score"]) for s in subs], maximize)),
        "rank": _count(position.get("rank")), "teams": _count(position.get("teams")),
        "leader_score": _num(position.get("leader_score")),
        "experiments": sum(e["status"] != "queued" for e in exps),
        "submissions": sum(s["status"] != "error" for s in subs),
        "progress": progress, "models": [{**m, "best_cv": _num(m["best_cv"])} for m in ranked],
    }
    return {"public": public, "ws": ws, "config": config, "exps": exps, "subs": subs, "folds": folds,
            "new_best": {p["id"] for p in progress}}


def _judged(entry: Any, now: datetime) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    """(public entry, activity) for a competition that people judge. There is nothing to train, score or rank here, so it
    has no workspace and comes from publish.judged in the settings: {slug, title, deadline, joined}."""
    slug = str(entry.get("slug") or "") if isinstance(entry, dict) else ""
    if not re.fullmatch(r"[a-z0-9][a-z0-9\-]{0,99}", slug):
        return None
    deadline, title = parse_time(entry.get("deadline")), str(entry.get("title") or slug)[:200]
    status = competition_status(deadline, now)
    label, explain, about = competition_words(slug, "score")
    public = {
        "slug": slug, "title": title, "url": f"https://www.kaggle.com/competitions/{slug}", "status": status,
        "deadline": None if status == "practice" else _iso(deadline), "format": "judged", "about": about, "task": None,
        "metric": {"name": "score", "label": label, "direction": "maximize", "explain": explain},
        "best_cv": None, "best_public": None, "best_private": None, **NO_POSITION,
        "experiments": 0, "submissions": 0, "progress": [], "models": [],
    }
    joined = _iso(entry.get("joined"))
    return public, [{"t": joined, "type": "joined", "competition": slug, "text": f"Started working on {title}."}] if joined else []


def _experiment(comp: dict[str, Any], e: dict[str, Any]) -> dict[str, Any]:
    key, spec = model_key(e["model_family"], e["kind"]), e["spec"] or {}
    note = None
    # What a solver or notebook does is the user's own code and notes, so it stays private even afterwards.
    # Retries quote errors.
    if comp["public"]["status"] == "finished" and e["kind"] not in (*EXTERNAL_KINDS, "pipeline") \
            and not (e["arm"] or "").startswith("retry"):
        note = safe_note(e["hypothesis"], _private_words(comp["config"], spec, e["params"]))
    return {
        "id": e["id"], "competition": comp["public"]["slug"], "model": key,
        "kind": e["kind"] if e["kind"] in ("tune", "ensemble") else "train",     # the contract's three kinds
        "model_label": model_label(key), "status": e["status"],
        "cv": _num(e["cv_score"]) if e["status"] == "succeeded" else None,
        "new_best": e["id"] in comp["new_best"], "seconds": _num(e["train_seconds"], 1),
        "resource": "gpu" if e["resource"] == "gpu" else "cpu",
        "created_at": _iso(e["created_at"]),
        "finished_at": _iso(e["finished_at"]) if e["status"] not in ("queued", "running") else None,
        "plain": _plain(comp, e), "note": note,
    }


def _plain(comp: dict[str, Any], e: dict[str, Any]) -> str:
    spec = e["spec"] or {}
    return describe(e["kind"], model_key(e["model_family"], e["kind"]), e["status"],
                    n_features=len(spec.get("features") or []), bagged=int(spec.get("n_seeds") or 1) > 1,
                    folds=comp["folds"], outside=bool(spec.get("outside")))


def _running(comp: dict[str, Any], e: dict[str, Any], now: datetime) -> dict[str, Any]:
    key = model_key(e["model_family"], e["kind"])
    done, total, eta = _fold_progress(comp["ws"], e, comp["folds"], now.timestamp())
    return {
        "id": e["id"], "competition": comp["public"]["slug"], "kind": e["kind"], "model": key,
        "model_label": model_label(key), "resource": "gpu" if e["resource"] == "gpu" else "cpu",
        "started_at": _iso(e["started_at"]), "folds_done": done, "folds_total": total, "eta_seconds": eta,
        "plain": _plain(comp, e),
    }


def _submission(comp: dict[str, Any], s: dict[str, Any], family: dict[int, str]) -> dict[str, Any]:
    return {
        "id": s["id"], "competition": comp["public"]["slug"], "submitted_at": _iso(s["submitted_at"]),
        "cv": _num(s["cv_score"]), "public": _num(s["public_score"]), "private": _num(s["private_score"]),
        "status": SUBMISSION_STATUSES[s["status"]],
        "model_label": model_label(family.get(s["experiment_id"], "other")),
        "by": "agent" if s["autonomous"] else "human",
    }


def _activity(comp: dict[str, Any], tracker: Tracker, joined_at: str | None) -> list[dict[str, Any]]:
    slug, title, out = comp["public"]["slug"], comp["public"]["title"], []

    def add(t: Any, kind: str, text: str) -> None:
        if _iso(t):
            out.append({"t": _iso(t), "type": kind, "competition": slug, "text": text})

    add(joined_at, "joined", f"Started working on {title}.")
    for e in comp["exps"]:
        name, status = in_sentence(model_key(e["model_family"], e["kind"])), e["status"]
        if status == "running":
            add(e["started_at"], "started", _plain(comp, e))
        elif e["id"] in comp["new_best"]:
            add(e["finished_at"], "new_best", f"New best score: {fmt_score(e['cv_score'])} with {name}.")
        elif status == "succeeded":
            score = f" Score: {fmt_score(e['cv_score'])}." if _num(e["cv_score"]) is not None else ""
            add(e["finished_at"], "finished", _plain(comp, e) + score)
        elif status in ("failed", "timeout"):
            add(e["finished_at"], "failed", _plain(comp, e))
    what = "a solution" if (comp["config"].get("external") or {}).get("kind") == "exact" else "predictions"
    for s in comp["subs"]:
        if s["status"] == "error":
            add(s["submitted_at"], "failed", "A submission to Kaggle did not go through.")
            continue
        add(s["submitted_at"], "submitted", f"Sent {what} to Kaggle for scoring.")
        if s["status"] == "scored" and _num(s["public_score"]) is not None:
            add(s["scored_at"], "scored", f"Kaggle scored a submission: {fmt_score(s['public_score'])} on the public "
                                          "leaderboard.")
    for event in tracker.list_events(slug, 10, "daemon_stop"):
        add(event["ts"], "paused", f"Finished a work session on {title}.")
    return out


def _agent(comps: list[dict[str, Any]], tracker: Tracker, live: list[tuple[dict, dict]], now: datetime) -> dict[str, Any]:
    exps = [(c, e) for c in comps for e in c["exps"]]
    done = [(parse_time(e["finished_at"]), c) for c, e in exps if parse_time(e["finished_at"])]
    if live:
        state, since = "training", min(filter(None, (parse_time(e["started_at"]) for _, e in live)), default=None)
        comp, e = live[0]
        key, title = model_key(e["model_family"], e["kind"]), comp["public"]["title"]
        headline = {"ensemble": f"Blending models for {title}",
                    "tune": f"Searching for better {model_label(key)} settings on {title}",
                    }.get(e["kind"], f"Training {with_article(key)} on {title}")
        if len(live) > 1:
            headline += f", plus {len(live) - 1} more"
    else:
        thinking = []
        for c in comps:
            begun = research_since(c["ws"], tracker, c["config"], now.timestamp())
            if begun or daemon_alive(c["ws"]):
                finished = max((t for t, owner in done if owner is c), default=None)
                daemon = next(iter(tracker.list_events(c["ws"].slug, 1, "daemon_start")), None)
                thinking.append((max(filter(None, (begun, finished, parse_time(daemon and daemon["ts"]))),
                                     default=None), c))
        if thinking:
            state = "thinking"
            since, comp = max(thinking, key=lambda tc: tc[0] or datetime.min.replace(tzinfo=timezone.utc))
            headline = f"Deciding what to try next on {comp['public']['title']}"
        else:
            stops = [(parse_time(ev["ts"]), c) for c in comps
                     for ev in tracker.list_events(c["ws"].slug, 1, "daemon_stop")]
            state, (since, comp) = "idle", max(done + [s for s in stops if s[0]], key=lambda tc: tc[0],
                                               default=(None, None))
            headline = f"Taking a break after working on {comp['public']['title']}" if comp else "Waiting for a competition"
    return {
        "state": state, "headline": headline, "since": since.isoformat(timespec="seconds") if since else None,
        "totals": {
            "experiments": sum(c["public"]["experiments"] for c in comps),
            "succeeded": sum(e["status"] == "succeeded" for _, e in exps),
            "compute_hours": round(sum(_num(e["train_seconds"]) or 0.0 for _, e in exps) / 3600, 1),
            "submissions": sum(c["public"]["submissions"] for c in comps), "competitions": len(comps),
        },
    }


def build_snapshot(tracker: Tracker, root: Path, *, machine: dict[str, Any] | None = None,
                   leaderboard: Callable[[str], dict[str, Any] | None] | None = None,
                   now: float | None = None, include_simulated: bool = False, judged: Any = None) -> dict[str, Any]:
    """The v1 document. Reads the database and workspaces, writes nothing and never touches the network."""
    t = datetime.fromtimestamp(now if now is not None else time.time(), timezone.utc)
    with tracker.conn() as c:
        rows = c.execute("SELECT id, created_at FROM competitions ORDER BY created_at, id").fetchall()
    comps, activity = [], []
    for row in rows:
        ws = Workspace(row["id"], root)
        if not ws.exists() or not ws.validation_path.exists():
            continue
        try:
            config = ws.load_config()
        except (OSError, yaml.YAMLError) as exc:
            log.warning("skipping %s: unreadable config (%s)", ws.slug, type(exc).__name__)
            continue
        simulated = config.get("data_source", "kaggle") != "kaggle"
        known = config.get("metric") in METRICS or config.get("external")
        if (simulated and not include_simulated) or not known:
            continue
        position = leaderboard(ws.slug) if leaderboard and not simulated else None
        try:
            comp = _competition(ws, tracker, config, t, position)
        except (WorkspaceError, KeyError, ValueError, OSError) as exc:   # one half-written workspace, not the site
            log.warning("skipping %s: %s", ws.slug, type(exc).__name__)
            continue
        comps.append(comp)
        activity += _activity(comp, tracker, row["created_at"])

    exps = sorted(((c, e) for c in comps for e in c["exps"]), key=lambda ce: ce[1]["id"], reverse=True)
    order = {"live": 0, "practice": 1, "finished": 2}
    # The site features the first job and the headline names it, so the order is decided once, here.
    live = sorted(((c, e) for c, e in exps if e["status"] == "running"),
                  key=lambda ce: (order[ce[0]["public"]["status"]], ce[1]["resource"] != "gpu", ce[1]["id"]))
    family = {e["id"]: model_key(e["model_family"], e["kind"]) for _, e in exps}
    subs = sorted(((c, s) for c in comps for s in c["subs"]), key=lambda cs: cs[1]["id"], reverse=True)
    public = [c["public"] for c in reversed(comps)]
    for entry in judged if isinstance(judged, list) else []:
        made = _judged(entry, t)
        if made and made[0]["slug"] not in {c["slug"] for c in public}:
            public.insert(0, made[0])
            activity += made[1]
    agent = _agent(comps, tracker, live, t)
    agent["totals"]["competitions"] = len(public)
    return {
        "v": 1, "generated_at": t.isoformat(timespec="seconds"),
        "agent": agent,
        "machine": machine or {"gpu": None, "cpu_pct": None, "ram_pct": None, "history": [], "others": []},
        "running": [_running(c, e, t) for c, e in live],
        "competitions": sorted(public, key=lambda c: order[c["status"]]),
        "experiments": [_experiment(c, e) for c, e in exps[:MAX_EXPERIMENTS]],
        "submissions": [_submission(c, s, family) for c, s in subs[:MAX_SUBMISSIONS]],
        "activity": sorted(activity, key=lambda a: a["t"], reverse=True)[:MAX_ACTIVITY],
    }
