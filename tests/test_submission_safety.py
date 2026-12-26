"""What happens to the daily cap and the best-submitted score when Kaggle or this machine misbehaves mid-upload."""
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from test_autosubmit import AUC, _authorize, _fake

from agents.command import CompositeAgent
from competitions.kaggle_client import UPLOAD_FAILED, KaggleApiClient, KaggleError, NotSubmittedError
from core.proc import PidLock
from experiments.scheduler import Scheduler, daemon_state
from publishing.snapshot import safe_note
from submissions.builder import SubmissionError
from submissions.manager import SubmissionManager


class Remote:
    """A scripted Kaggle that never touches the network."""
    simulated = False

    def __init__(self, by_hand=0):
        now = datetime.now(timezone.utc).isoformat()
        self.rows = [{"ref": f"m{i}", "date": now, "description": "by hand", "status": "complete"} for i in range(by_hand)]
        self.mode, self.listing, self.delay = "ok", True, 0.0

    def submissions(self, slug):
        if not self.listing:
            raise KaggleError("429")
        return list(self.rows)

    def submit(self, slug, path, message):
        time.sleep(self.delay)
        if self.mode == "refused":
            raise NotSubmittedError("400")
        if self.mode == "killed":
            raise KeyboardInterrupt
        self.rows.insert(0, {"ref": str(len(self.rows) + 1), "date": datetime.now(timezone.utc).isoformat(),
                             "description": message, "status": "pending"})
        if self.mode == "lost_reply":
            raise KaggleError("read timed out")
        return {"ref": self.rows[0]["ref"], "message": "ok"}


@pytest.fixture
def comp(make_comp):
    ws = make_comp("binary")
    _authorize(ws)
    return ws


def _auto(ws, tracker, remote):
    return SubmissionManager(ws, tracker, client=remote).autosubmit(AUC)


def _age(tracker, sub_id, minutes):
    then = datetime.now(timezone.utc) - timedelta(minutes=minutes)
    tracker.update_submission(sub_id, submitted_at=then.isoformat(timespec="seconds"))


def test_no_autosubmit_while_the_daily_count_is_unknown(comp, tracker):
    _fake(comp, tracker, .95, 1)
    remote = Remote(by_hand=4)
    assert "budget" in _auto(comp, tracker, remote)["waiting"]
    remote.listing = False
    assert "unavailable" in _auto(comp, tracker, remote)["waiting"]
    mgr = SubmissionManager(comp, tracker, client=remote)
    sub = mgr.prepare(1, autonomous=True)["submission_id"]
    with pytest.raises(SubmissionError, match="unavailable"):
        mgr.approve(sub, autonomous=True)
    assert len(remote.rows) == 4


def test_lost_reply_counts_as_sent_and_is_settled_by_tag(comp, tracker):
    _fake(comp, tracker, .95, 1)
    best = _fake(comp, tracker, .96, 2)
    remote = Remote()
    remote.mode = "lost_reply"
    assert "may or may not" in _auto(comp, tracker, remote)["skipped"]
    remote.mode = "ok"
    assert _auto(comp, tracker, remote) is None and len(remote.rows) == 1     # neither resent nor undercut by .95
    remote.rows[0].update(status="complete", public_score=.9)
    SubmissionManager(comp, tracker, client=remote).refresh()
    (sub,) = tracker.list_submissions(comp.slug)
    assert (sub["experiment_id"], sub["status"], sub["public_score"], sub["kaggle_ref"]) == (best, "scored", .9, "1")


def test_crash_before_the_upload_is_retried_after_a_grace_period(comp, tracker):
    _fake(comp, tracker, .96, 1)
    remote = Remote()
    remote.mode = "killed"
    with pytest.raises(KeyboardInterrupt):
        _auto(comp, tracker, remote)
    remote.mode = "ok"
    mgr = SubmissionManager(comp, tracker, client=remote)
    assert mgr.refresh() == {} and _auto(comp, tracker, remote) is None
    _age(tracker, 1, 20)
    assert mgr.refresh()["1"]["status"] == "error"
    assert _auto(comp, tracker, remote)["status"] == "submitted" and len(remote.rows) == 1


def test_refused_upload_does_not_use_a_slot_or_raise_the_bar(comp, tracker):
    _fake(comp, tracker, .96, 1)
    remote = Remote()
    remote.mode = "refused"
    assert "rejected" in _auto(comp, tracker, remote)["skipped"]
    assert SubmissionManager(comp, tracker, client=remote).usage_today()["used"] == 0
    remote.mode = "ok"
    assert _auto(comp, tracker, remote)["status"] == "submitted"


def test_own_submission_kaggle_does_not_list_yet_adds_to_manual_ones(comp, tracker):
    _fake(comp, tracker, .95, 1)
    remote = Remote(by_hand=3)
    _auto(comp, tracker, remote)
    remote.rows.pop(0)                          # ours is not in the list yet
    assert SubmissionManager(comp, tracker, client=remote).usage_today()["used"] == 4


@pytest.mark.parametrize("same", [True, False], ids=["same submission", "last slot"])
def test_two_approvals_at_once_upload_once(comp, tracker, same):
    cfg = comp.load_config()
    cfg["max_daily_submissions"] = 1
    comp.save_config(cfg)
    remote = Remote()
    remote.delay = .3
    mgr = SubmissionManager(comp, tracker, client=remote)
    first = mgr.prepare(_fake(comp, tracker, .96, 1))["submission_id"]
    second = first if same else mgr.prepare(_fake(comp, tracker, .95, 2))["submission_id"]
    failed = []

    def go(sub_id):
        try:
            SubmissionManager(comp, tracker, client=remote).approve(sub_id)
        except SubmissionError as exc:
            failed.append(str(exc))
    threads = [threading.Thread(target=go, args=(i,)) for i in (first, second)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(remote.rows) == 1 and len(failed) == 1


def test_sdk_reply_for_a_failed_upload_is_an_error():
    class Reply:
        def __init__(self, ref, message):
            self.ref, self.message = ref, message

    class Http400(Exception):
        response = type("R", (), {"status_code": 400})()

    def client(result):
        def submit(*a, **k):
            if isinstance(result, Exception):
                raise result
            return result
        c = KaggleApiClient()
        c._api = type("Api", (), {"competition_submit": staticmethod(submit)})()
        return c
    assert client(Reply(7, "ok")).submit("s", "f", "m")["ref"] == "7"
    for bad in (Reply(0, UPLOAD_FAILED), Http400("bad request")):
        with pytest.raises(NotSubmittedError):
            client(bad).submit("s", "f", "m")
    for unknown in (Reply(0, ""), TimeoutError("read timed out")):
        with pytest.raises(KaggleError) as exc:
            client(unknown).submit("s", "f", "m")
        assert not isinstance(exc.value, NotSubmittedError)


def test_sdk_constant_and_timeout_match_the_installed_packages(monkeypatch):
    import requests
    from competitions import kaggle_client
    seen = {}
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", lambda self, r, **k: seen.update(k) or 1 / 0)
    kaggle_client._limit_http_waits()
    with pytest.raises(ZeroDivisionError):
        requests.get("http://localhost:9")
    assert seen["timeout"] == kaggle_client.HTTP_TIMEOUT


# Daemon

def test_idle_daemon_leaves_the_gpu_to_others(comp, tracker):
    s = Scheduler(comp, tracker, propose=False)
    s.dispatch()
    assert not s.gpu_lock.held and not s.gpu_lock.path.exists()


def test_lock_of_a_dead_owner_whose_pid_was_reused_is_stale(tmp_path):
    lock = PidLock(tmp_path / "x.lock")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        lock.path.write_text(str(other.pid))
        assert lock.owner() == other.pid
        old = time.time() - 3600
        os.utime(lock.path, (old, old))
        assert lock.owner() is None and lock.acquire()
    finally:
        other.kill()


def test_daemon_state_survives_a_half_written_file(comp):
    path = comp.root / "daemon.json"
    assert daemon_state(comp) is None
    path.write_text("")
    threading.Timer(.2, lambda: path.write_text('{"pid": 1}')).start()
    assert daemon_state(comp)["pid"] == 1


def test_repeating_llm_falls_back_to_the_heuristic(comp, tracker):
    from agents.heuristic import HeuristicAgent
    s = Scheduler(comp, tracker)
    first = HeuristicAgent().propose

    class Parrot:
        name, last = "parrot", None

        def propose(self, ctx, n):
            self.last = self.last or first(ctx, n)
            return self.last
    s.agent = CompositeAgent(Parrot(), HeuristicAgent())
    assert s.propose() > 0
    for e in tracker.list_experiments(comp.slug, "queued"):
        tracker.update_experiment(e["id"], status="succeeded", cv_score=.7 + e["id"] / 1000)
    assert s.propose() > 0 and not s.exhausted


@pytest.mark.parametrize("text", ["scored 0.95 on held-out rows", "Uses workspaces/s6e12 notes",
                                  "ValueError in the worker, retry on CPU"])
def test_notes_with_errors_or_held_out_scores_stay_private(text):
    assert safe_note(text, set()) is None


@pytest.mark.parametrize("body, expected", [
    ({"code": 403, "message": "Verify your\nphone number"}, "Verify your phone number"),
    ({"error": {"message": "Missing scope"}}, "Missing scope"),
    (["odd"], "no reason given"),
    (None, "no reason given"),
])
def test_a_403_passes_on_the_reason_kaggle_gives(body, expected):
    from types import SimpleNamespace

    from competitions.kaggle_client import KaggleApiClient, KaggleError

    def refuse():
        def as_json():
            if body is None:
                raise ValueError("not JSON")
            return body
        error = RuntimeError("403 Client Error: Forbidden")
        error.response = SimpleNamespace(status_code=403, json=as_json)
        raise error

    with pytest.raises(KaggleError, match=expected):
        KaggleApiClient()._call(refuse)
