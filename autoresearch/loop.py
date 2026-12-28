"""The research loop: edit the pipeline, score it, keep it or go back. After Karpathy's autoresearch (no code is taken).

What differs: the code never sees the labels it is judged on, a gain has to beat the noise fold by fold, and the notes of
failed attempts are kept. Everything here only measures. A pipeline joins the competition's experiments, and with them the
ensembles and submissions, when a person approves it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from autoresearch.editor import FILES, PipelineEditor
from autoresearch.remote import RemoteError
from autoresearch.runner import Options, PipelineError, blend, decide, evaluate, has_original
from autoresearch.screen import screen_model
from core.proc import PidLock, pid_alive
from core.settings import workspaces_root
from core.workspace import Workspace
from evaluation.validation import fold_ids
from evolution.editor import EditorError, settle, snapshot
from evolution.loop import WAIT_SECONDS, _append, _Budget, _pause, _spent_today
from experiments.trainer import CVContext, load_context, save_result
from tracking.db import Tracker, utcnow

log = logging.getLogger("kaggle_agent.autoresearch")
START = Path(__file__).parent / "start"
MAX_FAILURES = 3
REPAIRS = 1                 # a crash is usually a typo, and the idea deserves a run
SHOWN = 60                  # attempts in the table an editor reads
PROFILE_CHARS = 24_000
GPU_POLL = 5.0


class ResearchError(RuntimeError):
    pass


class Lab:
    """The files of one competition's research, in workspaces/<slug>/autoresearch/."""

    def __init__(self, ws: Workspace):
        self.ws, self.root = ws, ws.root / "autoresearch"
        self.program, self.notes, self.log = (self.root / n for n in ("program.md", "notes.md", "log.jsonl"))
        self.waiting = self.root / "waiting.json"       # an attempt that was written, but not scored yet

    def attempt(self, i: int) -> Path:
        return self.root / "attempts" / f"{i:04d}"

    def meta(self, i: int) -> dict[str, Any]:
        path = self.attempt(i) / "meta.json"
        if not path.exists():
            raise ResearchError(f"No attempt {i}; see `autoresearch status`")
        return json.loads(path.read_text(encoding="utf-8"))

    def attempts(self) -> list[dict[str, Any]]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.root / "attempts").glob("*/meta.json"))]

    def best(self) -> dict[str, Any] | None:
        return next((m for m in reversed(self.attempts()) if m["status"] in ("start", "kept")), None)

    @property
    def settings(self) -> dict[str, Any]:
        return json.loads((self.root / "settings.json").read_text(encoding="utf-8"))

    def options(self) -> Options:
        return Options(**self.settings["options"])

    def add(self, source: bytes, result: Any = None, **meta: Any) -> dict[str, Any]:
        """Written under another name first: a folder with a meta.json is always complete."""
        i = max((m["id"] for m in self.attempts()), default=-1) + 1
        folder = self.attempt(i)
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "pipeline.py").write_bytes(source)
        if result is not None:
            save_result(folder / "predictions", result)
        meta = {"id": i, "at": utcnow(), "sha256": hashlib.sha256(source).hexdigest(), **meta}
        (folder / "meta.tmp").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (folder / "meta.tmp").replace(folder / "meta.json")
        return meta


@contextmanager
def _exclusive(lab: Lab) -> Iterator[None]:
    lock = PidLock(lab.root / "loop.lock")
    if not lock.acquire():
        raise ResearchError(f"Autoresearch is already running here (PID {lock.owner()}); `autoresearch stop` ends it")
    try:
        yield
    finally:
        shutil.rmtree(lab.root / "work", ignore_errors=True)
        lock.release()


@contextmanager
def _gpu(lab: Lab, options: Options) -> Iterator[None]:
    """One program at a time on this machine's GPU: the lock is the one the daemons use."""
    lock = PidLock(workspaces_root() / ".gpu.lock")
    if options.gpu and not options.on:
        while not lock.acquire():
            if (lab.root / "STOP").exists():
                raise KeyboardInterrupt
            time.sleep(GPU_POLL)
    try:
        yield
    finally:
        lock.release()


def _judged(ctx: CVContext, out: dict[str, Any], options: Options) -> dict[str, Any]:
    """The numbers of a finished run. `judged` holds the fold scores that decide."""
    result, scores = out["result"], {"fold_scores": out["fold_scores"], "seconds": out["seconds"]}
    if result is None:
        return scores
    scores.update(cv_score=result.cv_score, judged=result.fold_scores, on=options.on)
    if options.base is not None and ctx.task != "multiclass":
        both = blend(ctx, result.oof, options.base)
        scores.update(blend_score=both.cv_score)
        if options.objective == "blend":
            scores["judged"] = both.fold_scores
    return scores


def _start(lab: Lab, ctx: CVContext, options: Options) -> None:
    """Create the lab and score the first pipeline, once. Settings are fixed from then on: scores have to compare."""
    lab.root.mkdir(parents=True, exist_ok=True)
    if lab.best():
        kept = lab.settings
        if kept["validation"] != ctx.validation_version:
            raise ResearchError(f"The validation folds changed, so earlier scores do not compare. Move {lab.root} away")
        changed = {k for k, v in asdict(options).items() if kept["options"].get(k) != v}
        if changed <= {"gpu", "threads", "on"}:       # where it runs, not what is measured
            (lab.root / "settings.json").write_text(json.dumps({**kept, "options": asdict(options)}, indent=1),
                                                    encoding="utf-8")
        else:
            raise ResearchError(f"This research was started with {kept['options']}. Use the same options (--gpu, --threads "
                                f"and --on may change), or move {lab.root} away to start again")
        return
    if len(fold_ids(ctx.folds)) < 3:
        raise ResearchError("Autoresearch needs at least 3 validation folds to tell a gain from noise")
    if options.objective == "blend" and (options.base is None or ctx.task == "multiclass"):
        raise ResearchError("--objective blend needs --base-exp and a binary or regression target")
    for name in ("pipeline.py", "program.md"):
        if not (lab.root / name).exists():      # a person may have put their own there
            shutil.copyfile(START / name, lab.root / name)
    if not lab.notes.exists():
        lab.notes.write_text("# Notes\n", encoding="utf-8")
    (lab.root / "settings.json").write_text(json.dumps(
        {"options": asdict(options), "validation": ctx.validation_version}, indent=1), encoding="utf-8")
    source = (lab.root / "pipeline.py").read_bytes()
    problems = screen_model(source)[1]
    if problems:
        raise ResearchError(f"The first pipeline does not pass the screen: {problems}")
    with _gpu(lab, options):
        out = evaluate(ctx, source, lab.root / "work" / "fold", options, None, (lab.root / "STOP").exists)
    lab.add(source, out["result"], status="start", summary="The first pipeline", parent=None,
            **_judged(ctx, out, options))


def _rescore(lab: Lab, ctx: CVContext, options: Options) -> str | None:
    """Score the best pipeline again when the folds now train on another machine: other library versions and speeds move
    its score by as much as a late gain. Returns why it cannot run there, before a session is paid for."""
    best = lab.best()
    if best.get("on") == options.on:
        return None
    where, source = options.on or "this machine", (lab.attempt(best["id"]) / "pipeline.py").read_bytes()
    log.info("scoring attempt %s again on %s", best["id"], where)
    try:
        with _gpu(lab, options):
            out = evaluate(ctx, source, lab.root / "work" / "fold", options, None, (lab.root / "STOP").exists)
    except PipelineError as exc:
        return f"attempt {best['id']} does not run on {where}: {exc}"
    again = lab.add(source, out["result"], status="kept", parent=best["id"], **_judged(ctx, out, options),
                    summary=f"Attempt {best['id']} unchanged, scored again because the folds now train on {where}")
    if lab.waiting.exists():
        waiting = json.loads(lab.waiting.read_text(encoding="utf-8"))
        if waiting["parent"] == best["id"]:
            lab.waiting.write_text(json.dumps({**waiting, "parent": again["id"]}), encoding="utf-8")
    log.info("attempt %s: cv %s there, %s before", again["id"], _number(again["cv_score"]), _number(best["cv_score"]))
    return None


def _number(value: Any, digits: int = 6) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_feedback(lab: Lab, ctx: CVContext, folder: Path) -> None:
    """What the editor reads. The holdout score never appears here or in a command's output."""
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "attempts").mkdir(parents=True)
    attempts, best, profile = lab.attempts(), lab.best(), ctx.ws.load_profile()
    rows = [f"| {m['id']} | {m['status']} | {_number(m.get('cv_score'))} | {_number(m.get('gain'))} | "
            f"{m.get('folds_won', '')} | {_number(m.get('blend_score'))} | {m.get('seconds') or ''} | "
            f"{' '.join(str(m.get('summary') or '').split())[:300].replace('|', '/')} |" for m in attempts[-SHOWN:]]
    failed = [f"- {m['id']}: {m['error'][:600]}" for m in attempts[-8:] if m.get("error")]
    (folder / "README.md").write_text("\n".join([
        f"# {ctx.ws.slug}", "",
        f"{len(ctx.data.train)} training rows, {len(ctx.data.test)} test rows, metric {ctx.metric.name} "
        f"({ctx.metric.direction}). `data.X_original` is " + ("there" if has_original(ctx) else "None") + " here.", "",
        f"The version you edit is attempt {best['id']}: fold scores {[round(s, 6) for s in best['fold_scores']]}, "
        f"{best['seconds']} s for all folds.", "",
        "## Attempts", "",
        "`gain` is the mean difference per fold to the version it was compared with, in the right direction; `blend` is "
        "the score together with the competition's best ensemble. Without a score, an attempt lost too many folds to go "
        "on.", "",
        "| id | status | cv | gain | folds won | blend | seconds | summary |", "|---|---|---|---|---|---|---|---|", *rows,
        "", "## Recent errors", "", *(failed or ["None."]), "", "## Data profile", "", "```json",
        json.dumps({k: profile.get(k) for k in ("target_stats", "warnings", "columns")}, default=str,
                   indent=0)[:PROFILE_CHARS], "```", ""]), encoding="utf-8")
    for m in attempts[-6:]:
        shutil.copyfile(lab.attempt(m["id"]) / "pipeline.py", folder / "attempts" / f"{m['id']}_{m['status']}.py")


def _attempt(lab: Lab, ctx: CVContext, editor: Any, budget: _Budget, options: Options) -> dict[str, Any]:
    """One experiment. Its cost is part of the record whatever happens. When it cannot be scored, because the other
    machine is out of reach or the run is stopped, the next call scores it before anything new is written."""
    best, started = lab.best(), time.time()
    child, feedback = lab.root / "work" / "child", lab.root / "work" / "feedback"
    shutil.rmtree(child, ignore_errors=True)
    child.mkdir(parents=True)
    shutil.copyfile(lab.attempt(best["id"]) / "pipeline.py", child / "pipeline.py")
    shutil.copyfile(lab.notes, child / "notes.md")
    write_feedback(lab, ctx, feedback)
    cost, summary, error, out = 0.0, "", None, None
    source = before = (child / "pipeline.py").read_bytes()
    waiting = json.loads(lab.waiting.read_text(encoding="utf-8")) if lab.waiting.exists() else {}
    if waiting.get("parent") == best["id"]:
        source, summary, cost = waiting["source"].encode("utf-8"), waiting["summary"], waiting["cost"]
        (child / "pipeline.py").write_bytes(source)
    for _ in range(1 + REPAIRS):
        if source == before or error:       # otherwise an earlier call wrote it
            editor.error = error
            budget.tell(editor)
            files = snapshot(child, FILES)
            try:
                info = editor.edit(child, feedback, 1) or {}
            except EditorError as exc:
                budget.spend(exc.info)
                _append(lab.log, {"status": "session", "cost": exc.info.get("cost"), "cost_bound": exc.info.get("cost_bound")})
                cost += float(exc.info.get("cost") or exc.info.get("cost_bound") or 0.0)
                if source == before:        # nothing was written yet; after a crash the attempt still counts as failed
                    return {"id": None, "status": "editor failed", "error": str(exc), "cost": round(cost, 4)}
                break
            settle(child, files)
            budget.spend(info)
            # Written at once: training can take an hour, and a run that is stopped meanwhile has still spent this.
            _append(lab.log, {"status": "session", "cost": info.get("cost"), "cost_bound": info.get("cost_bound")})
            shutil.copyfile(child / "notes.md", lab.notes)
            cost += float(info["cost"] if info.get("cost") is not None else info.get("cost_bound") or 0.0)
            summary = summary or str(info.get("summary") or "")[:1500]
            source, error = (child / "pipeline.py").read_bytes(), None
            if source == before:
                break
        problems = screen_model(source)[1]
        if problems:
            error = "refused by the screen: " + "; ".join(problems)
            continue
        try:
            with _gpu(lab, options):
                out = evaluate(ctx, source, lab.root / "work" / "fold", options, None if options.objective == "blend"
                               else best["judged"], (lab.root / "STOP").exists)
            break
        except PipelineError as exc:
            error = str(exc)
        except (RemoteError, KeyboardInterrupt):
            lab.waiting.write_text(json.dumps({"parent": best["id"], "source": source.decode("utf-8"), "summary": summary,
                                               "cost": cost}), encoding="utf-8")
            raise
    record: dict[str, Any] = {"parent": best["id"], "summary": summary, "cost": round(cost, 4)}
    if source == before:
        return {"id": None, "status": "unchanged", **record}
    result = None
    if out is None:
        record.update(status="crashed", error=(error or "")[-3000:])
    else:
        scores = _judged(ctx, out, options)
        record.update(scores)
        if "judged" in scores:
            decision = decide(scores, best, ctx.metric.greater_is_better)
            record.update({k: v for k, v in decision.items() if k != "keep"})
        keep = "judged" in scores and decision["keep"]
        record["status"], result = ("kept", out["result"]) if keep else ("discarded", None)
    meta = lab.add(source, result, total_seconds=round(time.time() - started, 1), **record)
    lab.waiting.unlink(missing_ok=True)
    return meta


def run(ws: Workspace, options: Options, attempts: int | None = 10, *, editor: Any = None, model: str | None = None,
        max_hours: float | None = None, max_cost: float | None = None, daily_cost: float = 10.0) -> dict[str, Any]:
    """Make `attempts` experiments, or go on until `autoresearch stop` when that is None (see evolution.loop.run)."""
    if ws.load_config().get("external"):
        raise ResearchError(f"{ws.slug} is not trained in this repo, so there are no folds to score a pipeline on")
    lab, continuous, reason, done, failures = Lab(ws), attempts is None, "all attempts done", [], 0
    lab.root.mkdir(parents=True, exist_ok=True)
    stop = lab.root / "STOP"
    with _exclusive(lab):
        stop.unlink(missing_ok=True)
        ctx, budget = load_context(ws), _Budget(max_hours, max_cost)
        try:
            _start(lab, ctx, options)
            unusable = _rescore(lab, ctx, options)
            if unusable:
                reason, continuous, attempts = unusable, False, 0
            editor = editor or PipelineEditor({
                "slug": ws.slug, "metric": ctx.metric.name, "direction": ctx.metric.direction, "seconds": options.seconds,
                "device": "cuda" if options.gpu else "cpu",
                "objective": "What counts is the score of a blend with our best ensemble, so a model that makes other "
                             "errors can win with a lower score of its own. A version that is clearly better alone and "
                             "does the blend no harm is kept as well, as a step on the way." if options.objective == "blend" else ""},
                lab.program, model=model)
            while continuous or len(done) < attempts:
                if continuous and _spent_today(lab.log) >= daily_cost:
                    log.info("%.2f USD used in the last 24 hours: waiting", _spent_today(lab.log))
                    _pause(stop, budget, lambda: _spent_today(lab.log) < daily_cost)
                if stop.exists() or budget.reached():
                    reason = budget.reached() or "STOP file"
                    break
                try:
                    record = _attempt(lab, ctx, editor, budget, options)
                except RemoteError as exc:      # the attempt is in lab.waiting
                    if not continuous:
                        reason = f"{exc} The attempt is kept and is scored first next time, there or here"
                        break
                    log.warning("%s Waiting", exc)
                    resume = time.monotonic() + WAIT_SECONDS[-1]
                    _pause(stop, budget, lambda: time.monotonic() >= resume)
                    continue
                _append(lab.log, {k: record.get(k) for k in ("id", "status", "cv_score", "gain")})
                done.append(record)
                log.info("attempt %s: %s cv %s gain %s", record["id"], record["status"], _number(record.get("cv_score")),
                         _number(record.get("gain")))
                failures = failures + 1 if record["status"] in ("editor failed", "unchanged") else 0
                if continuous and failures:
                    resume = time.monotonic() + WAIT_SECONDS[min(failures, len(WAIT_SECONDS)) - 1]
                    _pause(stop, budget, lambda: time.monotonic() >= resume)
                elif failures >= MAX_FAILURES:
                    reason = f"no new version {failures} times in a row: {record.get('error') or record['status']}"
                    break
        except KeyboardInterrupt:
            reason = "interrupted"
        except RemoteError as exc:      # before the first attempt; later ones are handled above
            reason = str(exc)
        finally:
            stop.unlink(missing_ok=True)
    return {"stopped": reason, "attempts": len(done), "kept": [r["id"] for r in done if r["status"] == "kept"],
            "cost": round(budget.cost, 4), **status(ws, 5)}


PUBLIC = ("id", "status", "kept_for", "cv_score", "gain", "gain_error", "folds_won", "blend_score", "seconds", "cost", "summary",
          "error", "experiment")


def status(ws: Workspace, limit: int = 20) -> dict[str, Any]:
    lab = Lab(ws)
    attempts, best = lab.attempts(), lab.best()
    if not best:
        return {"started": False, "note": "Start with `autoresearch run`"}

    def view(m: dict[str, Any]) -> dict[str, Any]:
        return {k: m[k][:300] if isinstance(m[k], str) else m[k] for k in PUBLIC if m.get(k) not in (None, "")}
    counts: dict[str, int] = {}
    for m in attempts:
        counts[m["status"]] = counts.get(m["status"], 0) + 1
    return {"running": pid_alive(PidLock(lab.root / "loop.lock").owner()), "options": lab.settings["options"],
            "counts": counts, "first": view(attempts[0]), "best": view(best), "best_file":
            str(lab.attempt(best["id"]) / "pipeline.py"), "recent": [view(m) for m in attempts[-limit:]],
            "cost_24h": round(_spent_today(lab.log), 2)}


def stop(ws: Workspace) -> dict[str, Any]:
    lab = Lab(ws)
    pid = PidLock(lab.root / "loop.lock").owner()
    if not pid_alive(pid):
        return {"running": False, "note": "Autoresearch is not running here."}
    (lab.root / "STOP").write_text(utcnow())
    return {"running": True, "pid": pid, "note": "It stops after the current attempt."}


def check_base(ws: Workspace, tracker: Tracker, base: int | None) -> None:
    exp = tracker.get_experiment(base) if base is not None else None
    if base is not None and (not exp or exp["competition_id"] != ws.slug or exp["status"] != "succeeded"
                             or exp["validation_version"] != ws.load_validation()["version"]):
        raise ResearchError(f"--base-exp {base} is not a finished experiment of {ws.slug} on the current folds")


def approvable(ws: Workspace, attempt: int | None = None) -> dict[str, Any]:
    """The attempt a person is about to approve, with the path of its code."""
    lab = Lab(ws)
    meta = lab.meta(attempt) if attempt is not None else lab.best()
    if not meta or meta["status"] not in ("start", "kept"):
        raise ResearchError("Only a pipeline that was kept has predictions to register")
    return {**meta, "file": str(lab.attempt(meta["id"]) / "pipeline.py")}


def approve(ws: Workspace, tracker: Tracker, attempt: int | None = None) -> dict[str, Any]:
    """Register a kept pipeline's predictions as an experiment. Only a person may do this, after reading the code."""
    lab, meta = Lab(ws), approvable(ws, attempt)
    folder, version = lab.attempt(meta["id"]), ws.load_validation()["version"]
    source = (folder / "pipeline.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != meta["sha256"]:
        raise ResearchError(f"{folder / 'pipeline.py'} changed since it was scored")
    if lab.settings["validation"] != version:
        raise ResearchError("The validation folds changed since this was scored")
    fingerprint = f"pipeline:{meta['sha256']}"
    known = tracker.find_by_fingerprint(ws.slug, fingerprint, version)
    if known and known["status"] == "succeeded":
        return {"experiment_id": known["id"], "duplicate": True}
    needs = ["external_data"] if b"_original" in source and ws.load_config().get("original") else []
    result = json.loads((folder / "predictions" / "result.json").read_text(encoding="utf-8"))
    spec = {"kind": "pipeline", "model": "pipeline", "attempt": meta["id"], "sha256": meta["sha256"], "requires": needs}
    exp_id = tracker.create_experiment(
        ws.slug, spec, fingerprint=fingerprint, validation_version=version, status="cancelled", arm="autoresearch",
        hypothesis=(meta.get("summary") or "Autoresearch pipeline")[:2000], proposed_by="autoresearch")
    exp_dir = ws.experiment_dir(exp_id)
    shutil.copytree(folder / "predictions", exp_dir, dirs_exist_ok=True)
    shutil.copyfile(folder / "pipeline.py", exp_dir / "pipeline.py")
    tracker.update_experiment(
        exp_id, status="succeeded", cv_score=result["cv_score"], cv_std=result["cv_std"],
        fold_scores=result["fold_scores"], holdout_score=result["holdout_score"], train_seconds=meta["seconds"],
        artifact_dir=str(exp_dir), finished_at=utcnow())
    tracker.log_event(ws.slug, "pipeline_approved", f"exp {exp_id}: attempt {meta['id']}, sha256 {meta['sha256']}")
    return {"experiment_id": exp_id, "duplicate": False, "cv_score": result["cv_score"],
            "next_step": "It now joins automatic ensembles and may be submitted like any experiment"}


__all__ = ["Lab", "Options", "ResearchError", "approve", "run", "status", "stop"]
