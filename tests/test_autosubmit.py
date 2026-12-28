"""Autonomous submission policy: gates, pacing, retrying later, and duplicate limits."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from core.settings import load_settings
from evaluation.metrics import get_metric
from experiments import service
from experiments.scheduler import Scheduler
from submissions.builder import SubmissionError
from submissions.manager import SubmissionManager
from submissions.policy import pacing_hold, required_gain

AUC = get_metric("roc_auc")
UTC = timezone.utc


@pytest.fixture
def pace(home):
    return load_settings()["autosubmit"]


def _at(hour, minute=0, day=10):
    return datetime(2026, 12, day, hour, minute, tzinfo=UTC)


def _authorize(ws, max_daily=4, **auto):
    cfg = ws.load_config()
    cfg["autosubmit"] = {"enabled": True, "max_daily": max_daily, "min_gap_minutes": 0, "reserve_late_slots": 0, **auto}
    cfg["rules"]["automated_submissions"] = "allowed"
    cfg["max_daily_submissions"] = 10
    ws.save_config(cfg)


def _fake(ws, tracker, cv, seed, version=None):
    """A finished experiment with its own random predictions, without training anything."""
    spec = {"kind": "train", "model": "lgbm", "features": [], "seed": seed}
    exp_id = tracker.create_experiment(ws.slug, spec, fingerprint=f"f{seed}", hypothesis="h", status="succeeded",
                                       validation_version=version or ws.load_validation()["version"], cv_score=cv)
    n = len((ws.data_dir / "sample_submission.csv").read_text().splitlines()) - 1
    d = ws.experiment_dir(exp_id)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "test.npy", np.random.default_rng(seed).random(n))
    (d / "result.json").write_text('{"threshold": 0.5}')
    return exp_id


def _submitted(tracker, ws):
    return [s["experiment_id"] for s in tracker.list_submissions(ws.slug, ("submitting", "submitted", "scored"))]


# Pacing

def test_pacing_keeps_a_gap_and_a_late_slot(pace):
    assert pacing_hold(_at(3), 4, 4, None, None, pace) is None
    assert "gap" in pacing_hold(_at(3), 3, 4, _at(2), None, pace)
    assert pacing_hold(_at(5), 3, 4, _at(2), None, pace) is None
    assert "18:00" in pacing_hold(_at(10), 1, 4, _at(2), None, pace)       # the last slot waits for the evening
    assert pacing_hold(_at(18, 1), 1, 4, _at(2), None, pace) is None
    assert pacing_hold(_at(20), 0, 4, None, None, pace) == "daily budget used"
    assert pacing_hold(_at(3), 1, 1, None, None, pace) is None              # a budget of one is not held back


def test_pacing_relaxes_when_time_runs_out(pace):
    # 23:00 with 3 slots left: 60 / 4 = 15 minutes apart, so unused slots are not wasted at midnight.
    assert pacing_hold(_at(23), 3, 4, _at(22, 44), None, pace) is None
    assert "gap" in pacing_hold(_at(23), 3, 4, _at(22, 50), None, pace)
    deadline = _at(12)
    assert pacing_hold(_at(10), 1, 4, _at(8, 30), deadline, pace) is None    # no reserve before the deadline
    assert pacing_hold(_at(11, 40), 1, 4, _at(11, 25), deadline, pace) is None


def test_required_gain_is_separate_from_the_loop_threshold(home):
    assert required_gain({}, 0.96) == pytest.approx(1e-5)
    assert required_gain({"autosubmit": {"min_improvement": None}}, 30_000) == pytest.approx(0.3)
    assert required_gain({"autosubmit": {"min_improvement": 0.001}}, 30_000) == 0.001


# Manager

def test_better_model_is_submitted_the_next_day(make_comp, tracker, monkeypatch):
    ws = make_comp("binary")
    _authorize(ws, max_daily=1)
    first, second = _fake(ws, tracker, 0.9600, 1), None
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["status"] == "scored"
    second = _fake(ws, tracker, 0.96002, 2)                       # a 5th-decimal gain counts
    out = SubmissionManager(ws, tracker).autosubmit(AUC)
    assert out["waiting"] == "daily budget used" and out["experiment_id"] == second
    assert _submitted(tracker, ws) == [first]

    tomorrow = datetime.now(UTC) + timedelta(days=1)
    monkeypatch.setattr("submissions.manager._today", lambda: tomorrow.date().isoformat())
    assert SubmissionManager(ws, tracker).autosubmit(AUC, now=tomorrow)["status"] == "scored"
    assert _submitted(tracker, ws) == [first, second]
    assert SubmissionManager(ws, tracker).autosubmit(AUC, now=tomorrow) is None


def test_only_the_best_model_goes_out_and_small_gains_are_ignored(make_comp, tracker):
    ws = make_comp("binary")
    _authorize(ws)
    _fake(ws, tracker, 0.950, 1)
    best = _fake(ws, tracker, 0.960, 2)
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["status"] == "scored"
    _fake(ws, tracker, 0.960001, 3)
    _fake(ws, tracker, 0.999, 4, version="older-folds")           # not comparable with today's folds
    assert SubmissionManager(ws, tracker).autosubmit(AUC) is None
    assert _submitted(tracker, ws) == [best]


@pytest.mark.parametrize("break_gate", [
    lambda c: c["autosubmit"].update(enabled=False), lambda c: c["autosubmit"].update(max_daily=0),
    lambda c: c["rules"].update(automated_submissions="unknown"),
    lambda c: c["rules"].update(automated_submissions="forbidden"),
    lambda c: c["rules"].update(joined_competition=False), lambda c: c["rules"].update(code_competition=True),
    lambda c: c["rules"].update(submissions_disabled=True), lambda c: c.update(deadline="2020-01-01T00:00:00")])
def test_every_gate_still_blocks(make_comp, tracker, break_gate):
    ws = make_comp("binary")
    _authorize(ws)
    cfg = ws.load_config()
    break_gate(cfg)
    ws.save_config(cfg)
    _fake(ws, tracker, 0.96, 1)
    assert SubmissionManager(ws, tracker).autosubmit(AUC) is None
    assert tracker.list_submissions(ws.slug) == []


def test_kaggle_limit_caps_the_autonomous_budget(make_comp, tracker):
    ws = make_comp("binary")
    _authorize(ws, max_daily=9)
    cfg = ws.load_config()
    cfg["max_daily_submissions"] = 1
    ws.save_config(cfg)
    _fake(ws, tracker, 0.95, 1)
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["status"] == "scored"
    _fake(ws, tracker, 0.96, 2)
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["waiting"] == "daily budget used"


def test_the_users_pending_and_rejected_submissions_are_left_alone(make_comp, tracker):
    ws = make_comp("binary")
    _authorize(ws)
    mgr = SubmissionManager(ws, tracker)
    rejected, pending = _fake(ws, tracker, 0.97, 1), _fake(ws, tracker, 0.96, 2)
    mgr.reject(mgr.prepare(rejected)["submission_id"])
    waiting = mgr.prepare(pending)["submission_id"]
    assert mgr.autosubmit(AUC) is None
    assert tracker.get_submission(waiting)["status"] == "pending_approval"
    # One the daemon itself prepared before being interrupted is finished, not duplicated.
    own = _fake(ws, tracker, 0.98, 3)
    sub = mgr.prepare(own, autonomous=True)["submission_id"]
    assert mgr.autosubmit(AUC)["submission_id"] == sub


def test_duplicates_are_refused_once_and_the_next_model_is_tried(make_comp, tracker):
    ws = make_comp("binary")
    _authorize(ws)
    _fake(ws, tracker, 0.95, 1)
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["status"] == "scored"
    copy, other = _fake(ws, tracker, 0.97, 1), _fake(ws, tracker, 0.96, 2)      # same seed: same predictions
    assert SubmissionManager(ws, tracker).autosubmit(AUC)["status"] == "scored"
    assert _submitted(tracker, ws)[-1] == other and copy not in _submitted(tracker, ws)
    assert SubmissionManager(ws, tracker).autosubmit(AUC) is None
    assert len(tracker.list_events(ws.slug, kind="autosubmit_refused")) == 1


def test_failed_uploads_are_retried_a_limited_number_of_times(make_comp, tracker):
    from competitions.kaggle_client import NotSubmittedError

    class Broken:
        simulated = True

        def submissions(self, slug):
            return []

        def submit(self, *a):
            raise NotSubmittedError("400")

    ws = make_comp("binary")
    _authorize(ws)
    _fake(ws, tracker, 0.95, 1)
    for _ in range(4):
        out = SubmissionManager(ws, tracker, client=Broken()).autosubmit(AUC)
    assert out is None
    assert [s["status"] for s in tracker.list_submissions(ws.slug)] == ["error", "error"]


def test_probability_duplicates_use_the_tight_limit(make_comp, tracker):
    ws = make_comp("binary")
    a = _fake(ws, tracker, 0.95, 1)
    mgr = SubmissionManager(ws, tracker)
    mgr.prepare(a)
    base = np.load(ws.experiment_dir(a) / "test.npy") * 0.8 + 0.1

    def variant(pred, seed):
        exp = _fake(ws, tracker, 0.96, seed)
        np.save(ws.experiment_dir(exp) / "test.npy", pred)
        return exp
    blend = base + np.random.default_rng(0).normal(size=len(base)) * 0.004
    assert 0.9995 < np.corrcoef(blend, base)[0, 1] < 0.99999                # refused by the old limit
    mgr.prepare(variant(blend, 2))
    with pytest.raises(SubmissionError, match="correlation"):
        mgr.prepare(variant(base + 1e-7 * np.arange(len(base)), 3))
    with pytest.raises(SubmissionError, match="identical ranking"):
        mgr.prepare(variant(base ** 3, 4))


# Scheduler

def test_daemon_submits_a_model_that_finished_earlier(make_comp, tracker):
    ws = make_comp("binary")
    _authorize(ws)
    exp = _fake(ws, tracker, 0.96, 1)                             # nothing new succeeds during this run
    Scheduler(ws, tracker, propose=False, poll_seconds=0.1).run()
    assert _submitted(tracker, ws) == [exp]


def test_daemon_refreshes_outstanding_scores(make_comp, tracker):
    ws = make_comp("binary")
    mgr = SubmissionManager(ws, tracker)
    sub = mgr.approve(mgr.prepare(_fake(ws, tracker, 0.96, 1))["submission_id"])["submission_id"]
    score = tracker.get_submission(sub)["public_score"]
    tracker.update_submission(sub, status="submitted", public_score=None)
    Scheduler(ws, tracker, propose=False, poll_seconds=0.1).run()
    assert tracker.get_submission(sub)["status"] == "scored" and tracker.get_submission(sub)["public_score"] == score


def test_autosubmit_checks_are_periodic_not_every_tick(make_comp, tracker, monkeypatch):
    ws = make_comp("binary")
    calls = []
    monkeypatch.setattr(SubmissionManager, "autosubmit", lambda self, m: calls.append(1))
    sched = Scheduler(ws, tracker, propose=False)
    for _ in range(5):
        sched.submission_tick()
    assert len(calls) == 1
    sched._on_success({"cv_score": 0.9})
    sched.submission_tick()
    assert len(calls) == 2


def test_research_daemon_waits_for_a_slot_instead_of_exiting(make_comp, tracker):
    ws = make_comp("binary")
    sched = Scheduler(ws, tracker, propose=True)
    sched.autosubmit_state = {"waiting": "daily budget used"}
    assert sched._submission_waiting()
    assert not Scheduler(ws, tracker, propose=False)._submission_waiting()
