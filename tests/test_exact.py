"""Optimization competitions: a solver's file, scored exactly by a verifier, in the normal submission queue."""
import json
import sys

import pytest
from fakes import FakeKaggle

import main
from competitions.onboarding import onboard, onboard_external
from core.workspace import Workspace
from evaluation.metrics import metric_for
from experiments.scheduler import Scheduler
from submissions.builder import SubmissionError
from submissions.manager import SubmissionManager
from submissions.solvers import register_result, run_verifier

SLUG = "santa-2099"
VERIFIER = '''
import sys

def verify(path):
    lines = open(path).read().split()
    if lines[0] != "id,moves":
        raise ValueError("bad header")
    print("chatty solver output")
    return sum(float(line.split(",")[1]) for line in lines[1:])

if __name__ == "__main__":
    print('{"score": %r}' % verify(sys.argv[1]))
'''


@pytest.fixture
def verifier(home, monkeypatch):
    path = home / "toy_verifier.py"
    path.write_text(VERIFIER)
    monkeypatch.setenv("PYTHONPATH", str(home))
    return "toy_verifier:verify"


@pytest.fixture
def kaggle():
    return FakeKaggle({"puzzles.csv": "id,start\n1,3\n", "sample_submission.csv": "id,moves\n1,9\n2,9\n"})


@pytest.fixture
def comp(home, tracker, kaggle, verifier):
    onboard_external(SLUG, kaggle, tracker, kind="exact", direction="minimize", verifier=verifier)
    return Workspace(SLUG)


def _authorize(ws, **auto):
    cfg = ws.load_config()
    cfg["autosubmit"] = {"enabled": True, "max_daily": 4, "min_gap_minutes": 0, "reserve_late_slots": 0, **auto}
    cfg["rules"]["automated_submissions"] = "allowed"
    ws.save_config(cfg)


def _solve(home, ws, tracker, *moves, name="out.csv"):
    path = home / name
    path.write_text("id,moves\n" + "".join(f"{i},{m}\n" for i, m in enumerate(moves, 1)))
    return register_result(ws, tracker, path, solver="toy")


def _auto(ws, tracker, kaggle):
    return SubmissionManager(ws, tracker, client=kaggle).autosubmit(metric_for(ws.load_config()))


# Onboarding

def test_onboarding_needs_no_training_table(comp):
    cfg = comp.load_config()
    assert cfg["task_type"] is None and cfg["metric"] is None and cfg["direction"] == "minimize"
    assert cfg["rules"]["automated_submissions"] == "unknown" and not cfg["autosubmit"]["enabled"]
    assert (comp.data_dir / "puzzles.csv").exists() and comp.load_validation()["strategy"] == "exact"


def test_onboarding_again_keeps_the_users_decisions(comp, tracker, kaggle, verifier):
    _authorize(comp)
    onboard_external(SLUG, kaggle, tracker, kind="exact", direction="minimize", verifier=verifier)
    cfg = comp.load_config()
    assert cfg["autosubmit"]["enabled"] and cfg["rules"]["automated_submissions"] == "allowed"
    with pytest.raises(ValueError, match="--kind exact"):
        onboard(SLUG, kaggle, tracker)
    assert comp.load_config() == cfg


@pytest.mark.parametrize("change", [{"direction": None}, {"verifier": None}, {"kind": "notebook", "verifier": None}])
def test_onboarding_refuses_what_it_cannot_know(home, tracker, kaggle, verifier, change):
    with pytest.raises(ValueError):
        onboard_external(SLUG, kaggle, tracker, **{"kind": "exact", "direction": "minimize", "verifier": verifier, **change})
    assert not Workspace(SLUG).exists()


def test_a_trained_competition_is_not_overwritten(make_comp, tracker, kaggle, verifier):
    ws = make_comp("binary")
    with pytest.raises(ValueError, match="already"):
        onboard_external(ws.slug, kaggle, tracker, kind="exact", direction="minimize", verifier=verifier)


# The verifier

def test_command_and_function_verifiers_agree(home, comp, verifier):
    path = home / "a.csv"
    path.write_text("id,moves\n1,2\n2,3.5\n")
    assert run_verifier(comp, path) == 5.5
    cfg = comp.load_config()
    cfg["external"]["verifier"] = f"python {(home / 'toy_verifier.py').as_posix()} {{file}}"
    comp.save_config(cfg)
    assert run_verifier(comp, path) == 5.5


@pytest.mark.parametrize("code", ["print('no score')", "print('{\"score\": NaN}')", "print('{\"score\": true}')",
                                  "print('{\"score\": 1}'); raise SystemExit(3)", "print('{\"points\": 1}')", "pass"])
def test_anything_but_a_finite_score_is_invalid(home, comp, code):
    (home / "bad.py").write_text(code)
    cfg = comp.load_config()
    cfg["external"]["verifier"] = f"python {(home / 'bad.py').as_posix()} {{file}}"
    comp.save_config(cfg)
    with pytest.raises(SubmissionError):
        run_verifier(comp, home / "bad.py")


def test_verifier_does_not_see_credentials(home, comp, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "x")
    (home / "env.py").write_text("import os; print('{\"score\": %d}' % ('KAGGLE_API_TOKEN' in os.environ))")
    cfg = comp.load_config()
    cfg["external"]["verifier"] = f"python {(home / 'env.py').as_posix()} {{file}}"
    comp.save_config(cfg)
    assert run_verifier(comp, home / "env.py") == 0


# Candidates and the queue

def test_result_becomes_a_candidate_once(home, comp, tracker):
    out = _solve(home, comp, tracker, 5, 5)
    assert out["score"] == 10 and _solve(home, comp, tracker, 5, 5)["experiment_id"] == out["experiment_id"]
    (exp,) = tracker.list_experiments(comp.slug, "succeeded")
    assert exp["kind"] == "solver" and exp["cv_score"] == 10
    (home / "bad.csv").write_text("nope\n")
    with pytest.raises(SubmissionError, match="bad header"):
        register_result(comp, tracker, home / "bad.csv", solver="toy")
    assert len(tracker.list_experiments(comp.slug)) == 1


def test_human_queue_takes_the_registered_file(home, comp, tracker, kaggle):
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    sub = mgr.prepare(_solve(home, comp, tracker, 5, 5)["experiment_id"])
    assert sub["status"] == "pending_approval" and sub["cv_score"] == 10 and kaggle.sent == []
    assert mgr.approve(sub["submission_id"])["status"] == "submitted"
    assert kaggle.sent[0]["file"] == "id,moves\n1,5\n2,5\n"
    with pytest.raises(SubmissionError, match="identical file"):
        mgr.prepare(1)


def test_a_changed_file_or_score_is_not_queued(home, comp, tracker, kaggle):
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    exp = _solve(home, comp, tracker, 5, 5)["experiment_id"]
    (home / "toy_verifier.py").write_text(VERIFIER.replace("return sum", "return 1 + sum"))
    with pytest.raises(SubmissionError, match="now scores"):
        mgr.prepare(exp)
    again = _solve(home, comp, tracker, 5, 5)                                   # with the corrected verifier
    assert again["score"] == 11 and again["experiment_id"] != exp
    assert [e["id"] for e in tracker.list_experiments(comp.slug, "succeeded")] == [again["experiment_id"]]
    exp = again["experiment_id"]
    (comp.experiment_dir(exp) / "submission.csv").write_text("id,moves\n1,1\n")
    with pytest.raises(SubmissionError, match="changed"):
        mgr.prepare(exp)
    assert tracker.list_submissions(comp.slug) == [] and not list(comp.submissions_dir.glob("*"))


def test_autosubmit_sends_only_exact_improvements(home, comp, tracker, kaggle):
    _solve(home, comp, tracker, 1000, 1000)
    assert _auto(comp, tracker, kaggle) is None and kaggle.sent == []         # not authorized
    _authorize(comp)
    assert _auto(comp, tracker, kaggle)["status"] == "submitted"
    _solve(home, comp, tracker, 999, 1001)                                     # as good, another file
    _solve(home, comp, tracker, 1000, 1001)                                    # worse
    assert _auto(comp, tracker, kaggle) is None
    _solve(home, comp, tracker, 1000, 999.999)                                 # a tiny gain is real here
    assert _auto(comp, tracker, kaggle)["status"] == "submitted"
    assert len(kaggle.sent) == 2


def test_autosubmit_respects_scores_sent_by_hand(home, comp, tracker, kaggle):
    _authorize(comp)
    kaggle.rows = [{"ref": "9", "date": "2026-01-01", "description": "by hand", "status": "complete", "public_score": 8.0}]
    _solve(home, comp, tracker, 5, 5)
    assert _auto(comp, tracker, kaggle) is None
    _solve(home, comp, tracker, 5, 2)
    kaggle.listing = False
    assert "unavailable" in _auto(comp, tracker, kaggle)["waiting"]
    kaggle.listing = True
    assert _auto(comp, tracker, kaggle)["status"] == "submitted"


def test_autosubmit_stops_when_kaggle_disagrees_with_the_verifier(home, comp, tracker, kaggle):
    _authorize(comp)
    _solve(home, comp, tracker, 5, 5)
    _auto(comp, tracker, kaggle)
    kaggle.rows[0].update(status="complete", public_score=12.0)
    SubmissionManager(comp, tracker, client=kaggle).refresh()
    exp = _solve(home, comp, tracker, 5, 4)["experiment_id"]
    assert "disagrees" in _auto(comp, tracker, kaggle)["waiting"] and len(kaggle.sent) == 1
    mgr = SubmissionManager(comp, tracker, client=kaggle)                       # the user may still decide to
    assert mgr.approve(mgr.prepare(exp)["submission_id"])["status"] == "submitted"


def test_rounded_public_score_is_not_a_disagreement(home, comp, tracker, kaggle):
    _authorize(comp)
    _solve(home, comp, tracker, 5.123456789, 5)
    _auto(comp, tracker, kaggle)
    kaggle.rows[0].update(status="complete", public_score=10.12346)
    SubmissionManager(comp, tracker, client=kaggle).refresh()
    _solve(home, comp, tracker, 5.1234, 5)
    assert _auto(comp, tracker, kaggle)["status"] == "submitted"


@pytest.mark.parametrize("break_gate", [
    lambda c: c["rules"].update(automated_submissions="forbidden"), lambda c: c["rules"].update(joined_competition=False),
    lambda c: c["rules"].update(code_competition=True), lambda c: c["rules"].update(submissions_disabled=True),
    lambda c: c.update(deadline="2020-01-01"), lambda c: c["autosubmit"].update(enabled=False)])
def test_every_gate_still_blocks(home, comp, tracker, kaggle, break_gate):
    _authorize(comp)
    _solve(home, comp, tracker, 5, 5)
    cfg = comp.load_config()
    break_gate(cfg)
    comp.save_config(cfg)
    assert _auto(comp, tracker, kaggle) is None and kaggle.sent == []


def test_daemon_submits_and_never_proposes_training(home, comp, tracker, kaggle, monkeypatch):
    _authorize(comp)
    _solve(home, comp, tracker, 5, 5)
    monkeypatch.setattr("submissions.manager.client_for", lambda config: kaggle)
    Scheduler(comp, tracker, propose=False, poll_seconds=0.05).run()
    assert len(kaggle.sent) == 1
    code, out = main.run(["loop", "-c", SLUG])
    assert code == 1 and "--no-propose" in out["error"]


def test_cli_registers_and_shows_the_candidate(home, comp):
    path = home / "x.csv"
    path.write_text("id,moves\n1,2\n2,2\n")
    code, out = main.run(["solver", "register", "-c", SLUG, "--file", str(path), "--name", "toy"])
    assert code == 0 and out["result"]["score"] == 4
    code, out = main.run(["status", "-c", SLUG])
    assert code == 0 and out["result"]["best"]["cv_score"] == 4 and out["result"]["kind"] == "exact"
    json.dumps(out)
    for argv in (["report"], ["exp", "suggest"]):
        code, out = main.run([*argv, "-c", SLUG])
        assert code == 1 and "outside the training loop" in out["error"]
    assert sys.modules.get("toy_verifier") is None      # the verifier only ever runs in its own process
