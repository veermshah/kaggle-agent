"""Submission queue: prepare -> (human approval | authorized autonomous mode) -> submit -> score refresh.

Daily usage is counted per UTC day (Kaggle's reset) from both our records and, for real competitions, the
submissions Kaggle reports, so submissions made by hand on the website also count against the budget.

A candidate is an experiment: a model trained here, a solver's file with its exact score (submissions/solvers.py), or
a notebook that ran on Kaggle (submissions/notebooks.py). All of them pass the same gates.

An upload can fail after Kaggle has accepted the file. Such a submission is `uncertain`: it counts as sent (budget,
best submitted score, duplicates) until Kaggle's own list, searched for our [ka:N] tag, settles it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from competitions.kaggle_client import KaggleClient, KaggleError, NotSubmittedError
from competitions.onboarding import client_for
from core.compliance import spec_violations, submission_violations
from core.settings import load_settings
from core.workspace import Workspace
from evaluation.metrics import Metric
from submissions.builder import SubmissionError, build_submission, validate_submission
from submissions.notebooks import privacy_problem, validate_output
from submissions.policy import autosubmit_settings, pacing_hold, parse_utc, worth_submitting
from submissions.solvers import run_verifier
from tracking.db import EXTERNAL_KINDS, Tracker, utcnow

log = logging.getLogger("kaggle_agent.submissions")

UNSETTLED = ("submitting", "uncertain")     # sent or not? Kaggle's list decides
USED_STATUSES = UNSETTLED + ("submitted", "scored")
SETTLE_MINUTES = 15         # a submission Kaggle still does not list after this long never arrived
MAX_ERRORS = 2              # autonomous attempts per experiment before it is left to a human
MAX_CANDIDATES = 3          # experiments tried per check when the best ones turn out to be duplicates


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _tag(sub_id: int) -> str:
    return f"[ka:{sub_id}]"


def _match(sub: dict[str, Any], remote: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Our submission in Kaggle's list, by the tag in its description or by its reference."""
    return next((r for r in remote if _tag(sub["id"]) in (r.get("description") or "")
                 or (sub["kaggle_ref"] and r.get("ref") == sub["kaggle_ref"])), None)


class SubmissionManager:
    def __init__(self, ws: Workspace, tracker: Tracker, client: KaggleClient | None = None):
        self.ws, self.tracker = ws, tracker
        self.config = ws.load_config()
        self._client = client
        self.settings = load_settings()["submissions"]

    @property
    def client(self) -> KaggleClient:
        if self._client is None:
            self._client = client_for(self.config)
        return self._client

    # Budget
    def _remote(self) -> list[dict[str, Any]] | None:
        """Everything Kaggle has from us, or None when it cannot be asked."""
        try:
            return self.client.submissions(self.ws.slug)
        except Exception as exc:  # offline or auth problems should not hide the local count
            log.warning("could not list remote submissions: %s", exc)
            return None

    @staticmethod
    def _used_today(rows: list[dict[str, Any]], remote: list[dict[str, Any]] | None) -> tuple[int, int, int | None]:
        """(slots used, ours, reported by Kaggle). Ours that Kaggle does not list yet are added to its count."""
        today = _today()
        ours = [s for s in rows if (s["submitted_at"] or "").startswith(today)
                and (s["status"] in USED_STATUSES or (s["status"] == "error" and s["kaggle_ref"]))]
        if remote is None:
            return len(ours), len(ours), None
        listed = sum(1 for r in remote if (r.get("date") or "").startswith(today))
        return listed + sum(_match(s, remote) is None for s in ours), len(ours), listed

    def usage_today(self, autonomous: bool = False) -> dict[str, Any]:
        return self._usage(autonomous, self._remote())

    def _usage(self, autonomous: bool, remote: list[dict[str, Any]] | None) -> dict[str, Any]:
        used, ours, listed = self._used_today(self.tracker.list_submissions(self.ws.slug), remote)
        kaggle_limit = int(self.config.get("max_daily_submissions") or 5)
        limit = kaggle_limit
        if self.config.get("submission_budget"):
            limit = min(limit, int(self.config["submission_budget"]))
        if autonomous:
            limit = min(limit, int(self.config.get("autosubmit", {}).get("max_daily", 0)))
        return {"date_utc": _today(), "used": used, "used_by_agent": ours, "used_reported_by_kaggle": listed,
                "limit": limit, "kaggle_limit": kaggle_limit, "remaining": max(0, limit - used)}

    # Duplicate detection
    def _near_duplicate(self, df: pd.DataFrame, sha: str) -> dict | None:
        """A past submission that `df` repeats. The limit depends on the format: blends of strong models
        correlate above 0.9995 with their own members and still rank rows better, so probabilities are only
        refused when they are practically the same numbers (or, for AUC, the same ranking)."""
        id_col = self.config["submission"]["id_column"]
        fmt = self.config["submission"]["format"]
        proba = fmt in ("probability", "class_probabilities")
        threshold = (float(self.settings.get("duplicate_correlation_probability", 0.99999)) if proba
                     else float(self.settings.get("duplicate_correlation", 0.9995)))
        ranked = fmt == "probability" and self.config.get("metric") == "roc_auc"
        cols = [c for c in df.columns if c != id_col]
        for prev in self.tracker.list_submissions(self.ws.slug, ("pending_approval",) + USED_STATUSES):
            if prev["file_sha256"] == sha:
                return {"submission_id": prev["id"], "reason": "identical file"}
            try:
                other = pd.read_csv(prev["file_path"])
            except (OSError, ValueError):
                continue
            if list(other.columns) != list(df.columns) or len(other) != len(df):
                continue
            if fmt == "label":
                agree = float((other[cols[0]].astype(str).to_numpy() == df[cols[0]].astype(str).to_numpy()).mean())
                if agree >= threshold:
                    return {"submission_id": prev["id"], "reason": f"{agree:.4%} identical labels"}
            else:
                a, b = other[cols].to_numpy(dtype=float).ravel(), df[cols].to_numpy(dtype=float).ravel()
                if a.std() > 0 and b.std() > 0:
                    corr = float(np.corrcoef(a, b)[0, 1])
                    if corr >= threshold:
                        return {"submission_id": prev["id"], "reason": f"prediction correlation {corr:.6f}"}
                    if ranked and np.array_equal(rankdata(a), rankdata(b)):
                        return {"submission_id": prev["id"], "reason": "identical ranking, so the same AUC"}
        return None

    # Candidates that were not trained here
    def _external_file(self, exp: dict[str, Any], path: Path) -> str:
        """Copy the file of a solver result or notebook run to `path` and check it once more. Returns its hash."""
        spec = exp["spec"]
        shutil.copyfile(self.ws.experiment_dir(exp["id"]) / spec["file"], path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != spec["sha256"]:
            raise SubmissionError(f"The file of experiment {exp['id']} changed after it was checked")
        if exp["kind"] == "solver":
            score = run_verifier(self.ws, path)
            if not math.isclose(score, exp["cv_score"], rel_tol=1e-9, abs_tol=1e-9):
                raise SubmissionError(f"The verifier now scores this file {score}, not {exp['cv_score']}; register it again")
        else:
            errors = validate_output(self.ws, self.config, path)
            if errors:
                raise SubmissionError("Submission failed validation: " + "; ".join(errors))
        return sha

    def _external_duplicate(self, exp: dict[str, Any], sha: str) -> dict | None:
        """Notebooks are compared by code and settings: their output covers only the few test rows that are visible,
        on which two different models can agree."""
        for prev in self.tracker.list_submissions(self.ws.slug, ("pending_approval",) + USED_STATUSES):
            if exp["kind"] == "solver" and prev["file_sha256"] == sha:
                return {"submission_id": prev["id"], "reason": "identical file"}
            other = self.tracker.get_experiment(prev["experiment_id"]) if prev["experiment_id"] else None
            if exp["kind"] == "notebook" and other and other["spec"].get("work") == exp["spec"]["work"]:
                return {"submission_id": prev["id"], "reason": "the same notebook"}
        return None

    # Workflow
    def prepare(self, exp_id: int, message: str = "", force: bool = False, autonomous: bool = False) -> dict[str, Any]:
        exp = self.tracker.get_experiment(exp_id)
        if not exp or exp["competition_id"] != self.ws.slug or exp["status"] != "succeeded":
            raise SubmissionError(f"Experiment {exp_id} is not a succeeded experiment of {self.ws.slug}")
        external = exp["kind"] in EXTERNAL_KINDS
        self.ws.submissions_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        suffix = Path(exp["spec"]["file"]).suffix if external else ".csv"
        path = self.ws.submissions_dir / f"sub_exp{exp_id:05d}_{stamp}{suffix}"
        if external:
            try:
                sha = self._external_file(exp, path)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            rows, dup = None, self._external_duplicate(exp, sha)
        else:
            exp_dir = self.ws.experiment_dir(exp_id)
            pred = np.load(exp_dir / "test.npy")
            threshold = json.loads((exp_dir / "result.json").read_text()).get("threshold", 0.5)
            df = build_submission(self.ws, self.config, pred, threshold)
            errors = validate_submission(df, self.ws, self.config)
            if errors:
                raise SubmissionError("Submission failed validation: " + "; ".join(errors))
            df.to_csv(path, index=False)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            rows, dup = len(df), self._near_duplicate(df, sha)
        if dup and not force:
            path.unlink()
            raise SubmissionError(f"Nearly identical to submission {dup['submission_id']} ({dup['reason']}); "
                                  "not queued. Use --force to override.")
        cv = exp["cv_score"]
        text = message or f"exp {exp_id} {exp['model_family']}" + ("" if cv is None else f" cv={cv:.6f}")
        sub_id = self.tracker.create_submission(
            self.ws.slug, experiment_id=exp_id, file_path=str(path), file_sha256=sha, status="pending_approval",
            message=text, cv_score=cv, autonomous=int(autonomous))
        self.tracker.log_event(self.ws.slug, "submission_prepared", f"submission {sub_id} from exp {exp_id}")
        return {"submission_id": sub_id, "file": str(path), "rows": rows, "status": "pending_approval",
                "cv_score": cv, "message": text,
                "next_step": f"python main.py submit approve --id {sub_id}  (or: submit reject --id {sub_id})"}

    def approve(self, sub_id: int, approver: str = "user", autonomous: bool = False) -> dict[str, Any]:
        sub = self.tracker.get_submission(sub_id)
        if not sub or sub["competition_id"] != self.ws.slug:
            raise SubmissionError(f"Submission {sub_id} not found for {self.ws.slug}")
        if sub["status"] != "pending_approval":
            raise SubmissionError(f"Submission {sub_id} is {sub['status']}, not pending approval")
        exp = self.tracker.get_experiment(sub["experiment_id"]) if sub["experiment_id"] else None
        notebook = exp["spec"] if exp and exp["kind"] == "notebook" else None
        problems = submission_violations(self.config, autonomous, notebook=notebook is not None)
        if notebook:
            problems += spec_violations(notebook, self.config)
            if not problems and (problem := privacy_problem(self.client, notebook["kernel"])):
                problems.append(problem)
        if problems:
            raise SubmissionError("Submission not allowed: " + "; ".join(problems))
        remote = self._remote()
        if remote is None and autonomous:       # submissions made by hand would go uncounted
            raise SubmissionError("Kaggle's submission list is unavailable, so today's count cannot be checked")
        usage = self._usage(autonomous, remote)
        if usage["remaining"] <= 0:
            raise SubmissionError(f"Daily submission budget exhausted ({usage['used']}/{usage['limit']} used today, "
                                  "resets 00:00 UTC). Submission stays pending.")
        with open(sub["file_path"], "rb") as fh:
            if hashlib.sha256(fh.read()).hexdigest() != sub["file_sha256"]:
                raise SubmissionError("Submission file changed after it was prepared; prepare it again")
        if not self.tracker.claim_submission(sub_id, lambda rows: self._used_today(rows, remote)[0] < usage["limit"],
                                             approved_by=approver, submitted_at=utcnow()):
            raise SubmissionError(f"Submission {sub_id} was taken, or the last slot of today used, by another process")
        text = f"{sub['message']} {_tag(sub_id)}"
        try:
            if notebook:
                resp = self.client.submit_notebook(self.ws.slug, notebook["kernel"], notebook["kernel_version"],
                                                   notebook["file"], text)
            else:
                resp = self.client.submit(self.ws.slug, sub["file_path"], text)
        except NotSubmittedError as exc:
            self.tracker.update_submission(sub_id, status="error", error=str(exc))
            self.tracker.log_event(self.ws.slug, "submission_error", f"submission {sub_id}: {exc}")
            raise SubmissionError(f"Kaggle rejected the submission: {exc}") from exc
        except Exception as exc:
            self.tracker.update_submission(sub_id, status="uncertain", error=str(exc))
            self.tracker.log_event(self.ws.slug, "submission_uncertain", f"submission {sub_id}: {exc}")
            raise SubmissionError(f"The upload failed and may or may not have reached Kaggle: {exc}. It counts as sent "
                                  "until `submit refresh` finds out.") from exc
        self.tracker.update_submission(sub_id, status="submitted", kaggle_ref=resp.get("ref"))
        self.tracker.log_event(self.ws.slug, "submitted", f"submission {sub_id} by {approver}"
                               + (" (SIMULATED)" if self.client.simulated else ""))
        out = {"submission_id": sub_id, "status": "submitted", "kaggle_ref": resp.get("ref"),
               "simulated": self.client.simulated, "kaggle_message": resp.get("message")}
        try:
            out.update(self.refresh().get(str(sub_id), {}))
        except KaggleError as exc:      # it was sent; only its score is not known yet
            log.warning("could not fetch the score yet: %s", exc)
        return out

    def reject(self, sub_id: int, reason: str = "") -> dict[str, Any]:
        sub = self.tracker.get_submission(sub_id)
        if not sub or sub["status"] != "pending_approval":
            raise SubmissionError(f"Submission {sub_id} is not pending approval")
        self.tracker.update_submission(sub_id, status="rejected", error=reason or None)
        return {"submission_id": sub_id, "status": "rejected"}

    def refresh(self) -> dict[str, Any]:
        pending = self.tracker.list_submissions(self.ws.slug, UNSETTLED + ("submitted",))
        if not pending:
            return {}
        remote = self.client.submissions(self.ws.slug)
        updates = {}
        for sub in pending:
            match = _match(sub, remote)
            if not match:
                sent = parse_utc(sub["submitted_at"])
                if sub["status"] in UNSETTLED and sent \
                        and datetime.now(timezone.utc) - sent > timedelta(minutes=SETTLE_MINUTES):
                    self.tracker.update_submission(sub["id"], status="error", error="never reached Kaggle")
                    updates[str(sub["id"])] = {"status": "error", "error": "never reached Kaggle"}
                continue
            if sub["status"] in UNSETTLED:
                self.tracker.update_submission(sub["id"], status="submitted", kaggle_ref=match.get("ref"), error=None)
                updates[str(sub["id"])] = {"status": "submitted"}
            status = (match.get("status") or "").lower()
            if status == "complete":
                self.tracker.update_submission(sub["id"], status="scored", public_score=match.get("public_score"),
                                               private_score=match.get("private_score"), scored_at=utcnow())
                updates[str(sub["id"])] = {"status": "scored", "public_score": match.get("public_score")}
            elif status == "error":
                self.tracker.update_submission(sub["id"], status="error", error=match.get("error"))
                updates[str(sub["id"])] = {"status": "error", "error": match.get("error")}
        return updates

    # Autonomous mode
    def _eligible(self, exp: dict[str, Any]) -> bool:
        """A code competition takes only notebooks, one scored exactly only solver results, any other only models."""
        if self.config["rules"].get("code_competition"):
            return exp["kind"] == "notebook"
        if self.config.get("external"):
            return exp["kind"] == "solver"
        return exp["kind"] not in EXTERNAL_KINDS

    def autosubmit_candidates(self, metric: Metric, sent_elsewhere: list[float] = ()) -> list[dict[str, Any]]:
        """Experiments that beat the best submitted CV and were never submitted, best first. Uses local CV only,
        never the holdout or the public score, and only scores from the current validation folds. (An exactly scored
        competition is the exception: there Kaggle's score of a file sent by hand is on the same scale.)"""
        version = self.ws.load_validation()["version"]
        exps = [e for e in self.tracker.list_experiments(self.ws.slug, "succeeded", version)
                if e["cv_score"] is not None and self._eligible(e)]
        ids = {e["id"] for e in exps}
        subs = self.tracker.list_submissions(self.ws.slug)
        submitted = [s["cv_score"] for s in subs if s["status"] in USED_STATUSES and s["cv_score"] is not None
                     and (s["experiment_id"] is None or s["experiment_id"] in ids)] + list(sent_elsewhere)
        best = (max(submitted) if metric.greater_is_better else min(submitted)) if submitted else None
        # Closed to autosubmit: already sent, rejected by the user, or waiting for the user's own decision.
        closed = {s["experiment_id"] for s in subs if s["status"] in USED_STATUSES + ("rejected",)
                  or (s["status"] == "pending_approval" and not s["autonomous"])}
        errors = [s["experiment_id"] for s in subs if s["status"] == "error"]
        closed |= {i for i in errors if errors.count(i) >= MAX_ERRORS}
        closed |= {(e["data"] or {}).get("experiment_id")
                   for e in self.tracker.list_events(self.ws.slug, 10_000, "autosubmit_refused")}
        out = [e for e in exps if e["id"] not in closed
               and worth_submitting(metric, self.config, e["cv_score"], best)]
        return sorted(out, key=lambda e: e["cv_score"], reverse=metric.greater_is_better)

    def _exact_check(self) -> tuple[str | None, list[float]]:
        """For an exactly scored competition: (reason to hold, Kaggle's scores of files that are not ours)."""
        remote = self._remote()
        if remote is None:
            return "Kaggle's submission list is unavailable", []
        subs = self.tracker.list_submissions(self.ws.slug)
        scored = [s for s in subs if s["status"] == "scored" and None not in (s["public_score"], s["cv_score"])]
        if scored and not math.isclose(scored[-1]["public_score"], scored[-1]["cv_score"], rel_tol=1e-4, abs_tol=1e-4):
            last = scored[-1]
            return (f"Kaggle disagrees with the verifier: {last['public_score']} instead of {last['cv_score']} for "
                    f"submission {last['id']}; only you can submit until they agree"), []
        ours = [m["ref"] for s in subs if (m := _match(s, remote))]
        return None, [r["public_score"] for r in remote if r.get("public_score") is not None and r["ref"] not in ours]

    def _hold_reason(self, now: datetime) -> str | None:
        usage = self.usage_today(autonomous=True)
        if usage["used_reported_by_kaggle"] is None:
            return "Kaggle's submission list is unavailable"
        sent = [parse_utc(s["submitted_at"]) for s in self.tracker.list_submissions(
            self.ws.slug, USED_STATUSES + ("error",)) if s["submitted_at"]]       # failed attempts back off too
        return pacing_hold(now, usage["remaining"], usage["limit"], max(sent, default=None),
                           parse_utc(self.config.get("deadline")), autosubmit_settings(self.config))

    def autosubmit(self, metric: Metric, now: datetime | None = None) -> dict[str, Any] | None:
        """Submit the best unsubmitted model if this competition is explicitly authorized for it and the pacing
        allows it now. The daemon calls this periodically, so a model that had to wait for a slot goes out
        later. Returns None when there is nothing to do, {"waiting": ...} when a better model has to wait."""
        code_competition = bool(self.config["rules"].get("code_competition"))
        if submission_violations(self.config, autonomous=True, notebook=code_competition):
            return None
        candidates, hold = self.autosubmit_candidates(metric), None
        if candidates and (self.config.get("external") or {}).get("kind") == "exact":
            hold, elsewhere = self._exact_check()
            candidates = self.autosubmit_candidates(metric, elsewhere)
        if not candidates:
            return None
        hold = hold or self._hold_reason(now or datetime.now(timezone.utc))
        if hold:
            return {"waiting": hold, "experiment_id": candidates[0]["id"], "cv_score": candidates[0]["cv_score"]}
        refused = None
        for exp in candidates[:MAX_CANDIDATES]:
            pending = [s for s in self.tracker.list_submissions(self.ws.slug, "pending_approval")
                       if s["experiment_id"] == exp["id"] and s["autonomous"]]    # left by an interrupted attempt
            try:
                sub_id = pending[-1]["id"] if pending else self.prepare(exp["id"], autonomous=True)["submission_id"]
            except (SubmissionError, FileNotFoundError) as exc:
                # Duplicates and invalid files stay that way; remember them so each check does not redo the work.
                self.tracker.log_event(self.ws.slug, "autosubmit_refused", f"exp {exp['id']}: {exc}",
                                       {"experiment_id": exp["id"]})
                refused = {"skipped": str(exc), "experiment_id": exp["id"]}
                continue
            try:
                return self.approve(sub_id, approver="autonomous", autonomous=True)
            except SubmissionError as exc:
                log.info("autosubmit of exp %s failed: %s", exp["id"], exc)
                return {"skipped": str(exc), "experiment_id": exp["id"]}
        return refused
