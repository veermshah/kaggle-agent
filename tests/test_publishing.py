import getpass
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
from competitions.kaggle_client import KaggleApiClient, KaggleError
from core.proc import PidLock
from evaluation.metrics import METRICS
from publishing import publisher as pub
from publishing.machine import History
from publishing.remote import RemoteMachines, parse_reading
from publishing.snapshot import ReadOnlyTracker, build_snapshot, safe_note
from publishing.wording import FAMILY_LABELS, METRIC_WORDS, describe, model_key, model_label, with_article

NOW = datetime(2026, 12, 23, 19, 0, tzinfo=timezone.utc).timestamp()
TOKEN = "test-token-0123456789"
SLUG = "playground-series-s6e12"


def at(minutes):
    return datetime.fromtimestamp(NOW + 60 * minutes, timezone.utc).isoformat(timespec="seconds")


@pytest.fixture
def root(home):
    return home / "workspaces"


@pytest.fixture
def add_comp(root, tracker):
    from core.workspace import Workspace

    def add(slug=SLUG, **overrides):
        ws = Workspace(slug).create()
        ws.save_config({"slug": slug, "title": "Predicting Employee Attrition", "data_source": "kaggle",
                        "task_type": "binary", "metric": "roc_auc", "direction": "maximize",
                        "deadline": "2026-12-31T23:59:00", "target": "TargetCol", "id_column": "RowKey",
                        "features": {"numeric": ["Monthly Income"], "categorical": ["JobRole"]}, **overrides})
        ws.validation_path.write_text(json.dumps({"version": "v2", "n_splits": 5, "strategy": "stratified"}))
        tracker.upsert_competition(slug, title="x")
        return ws
    return add


@pytest.fixture
def add_exp(tracker):
    def add(slug=SLUG, *, spec=None, hypothesis="More trees should help", version="v2", status="succeeded", minute=-60,
            **fields):
        spec = spec or {"kind": "train", "model": "lgbm", "features": []}
        if status in ("succeeded", "failed", "timeout"):
            fields = {"finished_at": at(minute), "train_seconds": 36.0, **fields}
        return tracker.create_experiment(slug, spec, fingerprint=os.urandom(4).hex(), hypothesis=hypothesis,
                                         validation_version=version, status=status, **fields)
    return add


@pytest.fixture
def snap(root):
    def build(**kwargs):
        doc = build_snapshot(ReadOnlyTracker(), root, now=kwargs.pop("now", NOW), **kwargs)
        json.dumps(doc, allow_nan=False)
        return doc
    return build


# What may be published

def test_nothing_private_reaches_the_snapshot(add_comp, add_exp, tracker, snap):
    ws = add_comp(notes="SENTINEL_CONFIG", dataset_version="SENTINEL_DATASET")
    spec = {"kind": "train", "model": "lgbm", "features": ["custom:SENTINEL_FEATURE"], "n_seeds": 3,
            "params": {"SENTINEL_PARAM": 1}, "feature_params": {"interaction_columns": ["SENTINEL_COLUMN"]}}
    private = dict(spec=spec, hypothesis="SENTINEL_HYPOTHESIS", params_json='{"SENTINEL_FINAL": 1}', pid=os.getpid(),
                   arm="SENTINEL_ARM", proposed_by="SENTINEL_WHO", artifact_dir="C:/SENTINEL_DIR", holdout_score=0.7654321)
    good = add_exp(cv_score=0.84, promoted=1, **private)
    add_exp(status="failed", error="SENTINEL_ERROR", **private)
    add_exp(status="running", started_at=at(-1), heartbeat_at=NOW, **private)
    add_exp(status="blocked", error="SENTINEL_BLOCKED", **private)
    tracker.create_submission(ws.slug, experiment_id=good, file_path="C:/SENTINEL_FILE.csv", file_sha256="SENTINEL_SHA",
                              status="error", message="SENTINEL_MESSAGE", kaggle_ref="SENTINEL_REF", error="SENTINEL_SUB",
                              approved_by="SENTINEL_APPROVER", submitted_at=at(-5))
    for kind in ("daemon_stop", "failed", "research_start"):
        tracker.log_event(ws.slug, kind, "SENTINEL_EVENT", {"x": "SENTINEL_DATA"})
    doc = snap(now=time.time())
    text = json.dumps(doc)
    assert len(doc["experiments"]) == 3 and doc["submissions"] and doc["activity"]
    assert "SENTINEL" not in text and "holdout" not in text and "0.7654" not in text
    assert "Monthly Income" not in text and "TargetCol" not in text
    assert str(os.getpid()) not in re.findall(r"\d+", text) and getpass.getuser().lower() not in text.lower()


def test_snapshot_has_exactly_the_contract_fields(add_comp, add_exp, tracker, snap):
    add_comp()
    exp = add_exp(cv_score=0.84)
    add_exp(status="running", started_at=at(-1), heartbeat_at=NOW)
    tracker.create_submission(SLUG, experiment_id=exp, file_path="f", status="scored", cv_score=0.84, public_score=0.85,
                              submitted_at=at(-9), scored_at=at(-8), autonomous=1)
    doc = snap()
    assert set(doc) == {"v", "generated_at", "agent", "machine", "running", "competitions", "experiments", "submissions",
                        "activity"}
    assert set(doc["agent"]) == {"state", "headline", "since", "totals"}
    assert set(doc["agent"]["totals"]) == {"experiments", "succeeded", "compute_hours", "submissions", "competitions"}
    assert set(doc["running"][0]) == {"id", "competition", "kind", "model", "model_label", "resource", "started_at",
                                      "folds_done", "folds_total", "eta_seconds", "plain"}
    assert set(doc["competitions"][0]) == {
        "slug", "title", "url", "status", "deadline", "format", "about", "task", "metric", "best_cv", "best_public", "best_private", "rank",
        "teams", "leader_score", "experiments", "submissions", "progress", "models"}
    assert set(doc["experiments"][0]) == {"id", "competition", "kind", "model", "model_label", "status", "cv", "new_best",
                                          "seconds", "resource", "created_at", "finished_at", "plain", "note"}
    assert doc["submissions"] == [{"id": 1, "competition": SLUG, "submitted_at": at(-9), "cv": 0.84, "public": 0.85,
                                   "private": None, "status": "scored", "model_label": "LightGBM", "by": "agent"}]
    assert {a["type"] for a in doc["activity"]} == {"joined", "started", "new_best", "submitted", "scored"}


def test_simulated_competitions_are_left_out_unless_asked(add_comp, snap):
    add_comp("mock-binary", data_source="local:C:/somewhere")
    asked = []
    assert snap()["competitions"] == []
    doc = snap(include_simulated=True, leaderboard=asked.append)
    assert len(doc["competitions"]) == 1 and asked == [] and "somewhere" not in json.dumps(doc)


# Notes

def test_note_only_after_the_deadline(add_comp, add_exp, snap):
    add_comp()
    add_exp(cv_score=0.84, hypothesis="Averaging a few models should cancel out their mistakes")
    assert snap()["experiments"][0]["note"] is None
    after = datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp()
    assert snap(now=after)["experiments"][0]["note"] == "Averaging a few models should cancel out their mistakes"
    add_comp(deadline="2030-01-01T00:00:00")
    assert snap()["experiments"][0]["note"] is None


@pytest.mark.parametrize("text", [
    r"see C:\Users\someone\x", "see /home/someone/x", "in ./logs", "from workspaces/a/b", "~/notes", "read notes.md",
    "ask me@example.com", "key ghp_abcdefghijkl", "use AbCd1234EfGh5678IjKl90", "hash a99f24b9fb0e", "the API key works",
    "https://example.com", "the holdout looks good", "hold-out 0.8", "custom:cabin works", f"ran by {getpass.getuser()}",
    f"in {Path.home().name}'s folder", "monthly income matters", "the TARGETCOL", "Monthly_Income ratio",
    "row_stats helps", "row stats helps", "lower num leaves", "lr 0.02 is better", "use 127 leaves",
])
def test_private_looking_notes_are_dropped_whole(text):
    words = {"Monthly Income", "TargetCol", "row_stats", "num_leaves"}
    assert safe_note(f"This may help: {text}", words) is None
    assert safe_note("A blend beats the best single model (0.9591) by 0.0003.", words)


# Scores and wording

def test_progress_for_a_metric_where_lower_is_better(add_comp, add_exp, tracker, snap):
    add_comp(metric="rmse", direction="minimize", task_type="regression")
    add_exp(cv_score=0.01, version="v1", minute=-90)          # older folds: not comparable
    first = add_exp(cv_score=0.50, minute=-80)
    add_exp(cv_score=0.60, minute=-70)
    second = add_exp(cv_score=0.40, minute=-60, spec={"kind": "ensemble", "members": [1, 2]}, model_family="ensemble")
    add_exp(cv_score=0.40, minute=-50)                        # a tie is not a new best
    for score in (0.52, 0.45):
        tracker.create_submission(SLUG, file_path="f", status="scored", public_score=score, submitted_at=at(-5))
    doc = snap()
    comp = doc["competitions"][0]
    assert [(p["id"], p["score"]) for p in comp["progress"]] == [(first, 0.5), (second, 0.4)]
    assert comp["best_cv"] == 0.4 and comp["best_public"] == 0.45 and comp["experiments"] == 5
    assert [(m["model"], m["best_cv"], m["runs"]) for m in comp["models"]] == [("lgbm", 0.4, 3), ("ensemble", 0.4, 1)]
    assert {e["id"] for e in doc["experiments"] if e["new_best"]} == {first, second}
    assert "New best score: 0.40000 with an ensemble." in [a["text"] for a in doc["activity"]]


@pytest.mark.parametrize("deadline,status", [
    ("2026-12-31T23:59:00", "live"), ("2026-12-23T18:59:00", "finished"), ("2030-01-01T00:00:00", "practice"),
    (None, "practice"), ("soon", "practice")])
def test_competition_status(add_comp, snap, deadline, status):
    add_comp(deadline=deadline)
    comp = snap()["competitions"][0]
    assert comp["status"] == status and (comp["deadline"] is None) == (status == "practice")


def test_every_metric_and_family_reads_well():
    assert set(METRIC_WORDS) == set(METRICS)
    for name, m in METRICS.items():
        assert ("Lower is better" in METRIC_WORDS[name][1]) == (m.direction == "minimize"), name
    assert model_label("mystery_net") == "Mystery net"
    assert model_label(model_key("C:/secret path")) == "Other model"
    assert with_article("xgb") == "an XGBoost model" and with_article("linear") == "a linear model"
    for key in [*FAMILY_LABELS, "other"]:
        for kind in ("train", "tune", "ensemble"):
            for status in ("queued", "running", "succeeded", "failed", "timeout"):
                text = describe(kind, key, status, n_features=2, folds=5)
                assert text[0].isupper() and text.endswith(".") and "a a" not in text and "  " not in text
    assert describe("train", "lgbm", "succeeded", n_features=2) == "Trained LightGBM with 2 extra feature sets."
    assert describe("tune", "linear", "succeeded") == "Searched for better linear model settings."


# Running work

def test_stale_running_rows_are_not_shown_as_running(add_comp, add_exp, snap):
    add_comp()
    me = os.getpid()
    add_exp(status="running", started_at=at(-30), heartbeat_at=NOW - 1800, pid=me)         # silent for 30 minutes
    add_exp(status="running", started_at=at(-2), heartbeat_at=NOW, pid=2**22 + 1)          # no such process
    add_exp(status="running", started_at=at(-5), heartbeat_at=NOW - 300, pid=None)         # never got a worker
    doc = snap()
    assert doc["running"] == [] and doc["agent"]["state"] == "idle"
    assert {e["status"] for e in doc["experiments"]} == {"queued"}


def test_reused_pid_is_not_mistaken_for_the_worker(add_comp, add_exp, snap):
    import psutil
    add_comp()
    born = psutil.Process().create_time()
    add_exp(status="running", started_at=at(-1), heartbeat_at=born - 120, pid=os.getpid())
    assert snap(now=born)["running"] == []


def test_running_progress_and_eta(add_comp, add_exp, snap):
    ws = add_comp()
    now = time.time()
    start = datetime.fromtimestamp(now - 300, timezone.utc).isoformat()
    exp = add_exp(status="running", started_at=start, heartbeat_at=now, pid=os.getpid(), resource="gpu",
                  spec={"kind": "train", "model": "catboost"})
    ws.experiment_dir(exp).mkdir(parents=True)
    for fold, age in ((0, 5000), (1, 200), (2, 100)):       # fold 0 was restored from an earlier attempt
        path = ws.experiment_dir(exp) / f"fold_{fold}.npz"
        path.write_bytes(b"")
        os.utime(path, (now - age, now - age))
    doc = snap(now=now)
    run = doc["running"][0]
    assert (run["folds_done"], run["folds_total"]) == (3, 5) and run["eta_seconds"] == pytest.approx(100, abs=2)
    assert doc["agent"]["state"] == "training"
    assert doc["agent"]["headline"] == "Training a CatBoost model on Predicting Employee Attrition"


def test_headline_names_the_first_running_job(add_comp, add_exp, snap):
    add_comp()
    live = dict(status="running", started_at=at(-1), heartbeat_at=time.time(), pid=os.getpid())
    add_exp(**live, resource="cpu", spec={"kind": "train", "model": "rf"})
    add_exp(**live, resource="gpu", spec={"kind": "train", "model": "catboost"})
    doc = snap()
    assert [r["model"] for r in doc["running"]] == ["catboost", "rf"]
    assert doc["agent"]["headline"].startswith("Training a CatBoost model") and "plus 1 more" in doc["agent"]["headline"]


def test_thinking_while_a_daemon_or_research_session_lives(add_comp, tracker, snap):
    ws = add_comp()
    now = time.time()
    lock = PidLock(ws.root / "daemon.lock")
    assert lock.acquire()
    assert snap(now=now)["agent"]["state"] == "thinking"
    lock.release()
    assert snap(now=now)["agent"]["state"] == "idle"
    tracker.log_event(ws.slug, "research_start", "session 1")
    assert snap(now=now)["agent"]["state"] == "thinking"
    assert snap(now=now + 7200)["agent"]["state"] == "idle"   # a killed session never logs its end
    tracker.log_event(ws.slug, "research_end", "session 1: ok")
    assert snap(now=now)["agent"]["state"] == "idle"


def test_publisher_connection_cannot_write(tracker):
    import sqlite3
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        ReadOnlyTracker().upsert_competition("x")


# Kaggle standings

class FakeKaggle:
    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def leaderboard_position(self, slug):
        self.calls += 1
        if self.fail:
            raise SystemExit(1) if self.calls == 1 else KaggleError("boom")
        return {"rank": 210, "teams": 2671, "leader_score": 0.8454, "team_name": "SENTINEL"}


def test_standings_are_cached_and_survive_failures(root, add_comp, snap):
    add_comp()
    clock = SimpleNamespace(t=1e9)
    good, bad = FakeKaggle(), FakeKaggle(fail=True)
    path = root / "standings.json"
    standings = pub.Standings(path, lambda: good, lambda: clock.t)
    standings.refresh([SLUG])
    clock.t += 600
    standings.refresh([SLUG])
    assert good.calls == 1
    comp = snap(leaderboard=standings.get)["competitions"][0]
    assert (comp["rank"], comp["teams"], comp["leader_score"]) == (210, 2671, 0.8454)
    restarted = pub.Standings(path, lambda: bad, lambda: clock.t)
    clock.t += 400
    restarted.refresh([SLUG])
    restarted.refresh([SLUG])
    assert bad.calls == 1 and restarted.get(SLUG)["rank"] == 210     # the last answer stays for a while
    clock.t += 7 * 3600
    restarted.refresh([SLUG])
    comp = snap(leaderboard=restarted.get)["competitions"][0]
    assert bad.calls == 2 and comp["rank"] is comp["teams"] is comp["leader_score"] is None


def test_slow_kaggle_does_not_hold_up_the_loop(root):
    release = threading.Event()
    slow = SimpleNamespace(leaderboard_position=lambda slug: release.wait(10) and {"rank": 1})
    standings = pub.Standings(root / "s.json", lambda: slow)
    began = time.monotonic()
    assert standings.get(SLUG)["rank"] is None
    standings.refresh_in_background()
    assert time.monotonic() - began < 1 and standings.get(SLUG)["rank"] is None
    release.set()
    standings.refresh_in_background(wait=10)
    assert standings.get(SLUG)["rank"] == 1


def test_api_client_reads_the_position():
    def view(slug):
        if slug == "hidden":
            raise RuntimeError("404")
        return [SimpleNamespace(score="0.8454", team_name="x")]
    comps = [SimpleNamespace(ref="https://www.kaggle.com/competitions/" + s, user_rank=r, team_count=9)
             for s, r in ((SLUG, 7), ("hidden", 0))]
    client = KaggleApiClient()
    client._api = SimpleNamespace(competitions_list=lambda **kw: SimpleNamespace(competitions=comps),
                                  competition_leaderboard_view=view)
    assert client.leaderboard_position(SLUG) == {"rank": 7, "teams": 9, "leader_score": 0.8454}
    assert client.leaderboard_position("hidden") == {"rank": None, "teams": 9, "leader_score": None}
    with pytest.raises(KaggleError):
        client.leaderboard_position("missing")


# Posting

@pytest.fixture
def site():
    """A local stand-in for the site; `site.answer` is (status, headers, body)."""
    state = SimpleNamespace(answer=(200, {}, b'{"ok": true}'), requests=[])

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state.requests.append((self.command, self.path, dict(self.headers), body))
            status, headers, reply = state.answer
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
        do_GET = do_POST = _reply

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()
    server.server_close()


def test_post_sends_the_token_and_refuses_redirects(site):
    url = pub.resolve_url(site.url)
    pub.post_snapshot(url, TOKEN, {"v": 1})
    method, path, headers, body = site.requests[0]
    assert (method, path, json.loads(body)) == ("POST", "/api/ingest", {"v": 1})
    assert headers["Authorization"] == f"Bearer {TOKEN}" and headers["Content-Type"] == "application/json"
    for answer in ((302, {"Location": site.url + "/elsewhere"}, b""), (307, {"Location": site.url + "/elsewhere"}, b""),
                   (401, {}, b""), (200, {}, b"<html>log in</html>")):
        site.answer = answer
        with pytest.raises(pub.PublishError) as err:
            pub.post_snapshot(url, TOKEN, {"v": 1})
        assert TOKEN not in str(err.value)
    assert all(path == "/api/ingest" for _, path, _, _ in site.requests)


def test_url_and_token_rules(home, monkeypatch, tmp_path):
    assert pub.resolve_url("https://kaggle.example.com") == "https://kaggle.example.com/api/ingest"
    assert pub.resolve_url("https://kaggle.example.com/custom") == "https://kaggle.example.com/custom"
    for bad in (None, "", "http://kaggle.example.com", "http://localhost.example.com", "ftp://localhost",
                "https://user:pw@example.com", "kaggle.example.com"):
        with pytest.raises(pub.PublishError):
            pub.resolve_url(bad)
    for bad in ("short", "has a space in the token", "line\nbreak-0123456789"):
        monkeypatch.setenv("KAGGLE_AGENT_PUBLISH_TOKEN", bad)
        with pytest.raises(pub.PublishError) as err:
            pub.load_token()
        assert bad not in str(err.value)
    monkeypatch.delenv("KAGGLE_AGENT_PUBLISH_TOKEN")
    (tmp_path / "token.txt").write_text(TOKEN + "\n")
    monkeypatch.setattr(pub, "load_settings", lambda: {"publish": {"token_file": str(tmp_path / "token.txt")}})
    assert pub.load_token() == TOKEN


class FakeTime:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def _doc(value, eta=5):
    return {"v": 1, "generated_at": str(time.time_ns()), "machine": {"cpu_pct": time.time_ns()},
            "running": [{"id": 1, "eta_seconds": eta}], "agent": value}


def test_posts_on_change_or_heartbeat_but_never_too_often():
    clock, sent, state = FakeTime(), [], {"value": 0}
    p = pub.Publisher(lambda: _doc(state["value"], eta=clock.t), lambda doc: sent.append(clock.t), clock=clock)
    for _ in range(30):                        # nothing changes: heartbeats only
        p.tick()
        clock.sleep(p.pause())
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    assert gaps and all(gap == pytest.approx(30, abs=1) for gap in gaps)
    sent.clear()
    for _ in range(60):                        # changes on every look
        state["value"] += 1
        p.tick()
        clock.sleep(p.pause())
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    assert gaps and all(15 <= gap <= 30 for gap in gaps)


def test_backoff_grows_then_recovers_and_never_raises(site, caplog):
    clock = FakeTime()
    url = pub.resolve_url(site.url)
    site.answer = (500, {}, b"")
    p = pub.Publisher(lambda: _doc(clock.t), lambda doc: pub.post_snapshot(url, TOKEN, doc), clock=clock, rand=lambda: 0.5)
    tried = []
    for _ in range(600):
        before = len(site.requests)
        p.tick()
        if len(site.requests) > before:
            tried.append(clock.t)
        clock.sleep(p.pause())
    gaps = [b - a for a, b in zip(tried, tried[1:])]
    assert gaps[0] >= 15 and gaps[1] > gaps[0] and gaps[2] > gaps[1]
    assert max(gaps) <= 600 * 1.25 + 10 and gaps[-1] >= 600
    site.answer = (200, {}, b'{"ok": true}')
    clock.sleep(1000)
    assert p.tick() is True
    clock.sleep(15)
    assert p.tick() is True                    # back to the normal rhythm at once
    assert TOKEN not in caplog.text

    def broken():
        raise ValueError(TOKEN)
    p.build = broken
    clock.sleep(1000)
    assert p.tick() is False and TOKEN not in caplog.text


def test_history_is_spaced_capped_and_kept(root):
    path = root / "h.json"
    h = History(path)
    for i in range(300):
        h.add(NOW + 10 * i, i % 100, None if i % 2 else 40)
    points = h.recent(NOW + 3000)
    assert len(points) == 90 and points[0]["t"] < points[-1]["t"] and points[-1]["cpu"] == 40
    times = [datetime.fromisoformat(p["t"]) for p in points]
    assert all(timedelta(seconds=20) <= b - a <= timedelta(seconds=30) for a, b in zip(times, times[1:]))
    assert History(path).points == points
    path.write_text('[{"t": "nonsense"}, 3]')
    assert History(path).points == []


# CLI

def test_cli_dry_run_uses_no_network_and_writes_nothing(root, add_comp, monkeypatch):
    add_comp()
    monkeypatch.setattr(pub, "post_snapshot", lambda *a: pytest.fail("network"))
    monkeypatch.setattr(KaggleApiClient, "leaderboard_position", lambda *a: pytest.fail("network"))
    before = {p for p in root.rglob("*") if not p.name.startswith("kaggle_agent.db")}
    code, out = main.run(["publish", "--dry-run"])
    assert code == 0 and out["ok"] and out["result"]["v"] == 1
    assert {p for p in root.rglob("*") if not p.name.startswith("kaggle_agent.db")} == before


def test_cli_once_posts_and_a_second_publisher_is_refused(root, add_comp, monkeypatch, site):
    add_comp()
    add_comp("mock-binary", data_source="local:C:/somewhere")
    asked = []
    monkeypatch.setattr(KaggleApiClient, "leaderboard_position",
                        lambda self, slug: asked.append(slug) or {"rank": 3, "teams": 4})
    code, out = main.run(["publish", "--once"])
    assert code == 1
    monkeypatch.setenv("KAGGLE_AGENT_PUBLISH_URL", site.url)
    monkeypatch.setenv("KAGGLE_AGENT_PUBLISH_TOKEN", TOKEN)
    code, out = main.run(["publish", "--once", "--include-mock"])
    assert code == 0 and out["result"]["published"] and out["result"]["competitions"] == 2, out
    assert asked == [SLUG]                     # Kaggle is never asked about a simulated competition
    assert 3 in [c["rank"] for c in json.loads(site.requests[0][3])["competitions"]]
    (root / ".publish.lock").write_text(str(os.getppid()))
    code, out = main.run(["publish", "--once"])
    assert code == 1 and "already running" in out["error"] and len(site.requests) == 1


def test_research_agents_may_not_publish(home, monkeypatch):
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    code, out = main.run(["publish", "--dry-run"])
    assert code == 1 and "reserved for the human" in out["error"]


# Competitions scored outside the training loop

SITE_TASKS, SITE_KINDS = {"binary", "multiclass", "regression", None}, {"train", "tune", "ensemble"}   # site/lib/snapshot.ts


@pytest.mark.parametrize("kind", ["exact", "notebook"])
def test_external_competitions_publish_scores_and_nothing_else(add_comp, add_exp, tracker, snap, kind):
    ws = add_comp(task_type=None, metric=None if kind == "exact" else "SENTINEL_METRIC", direction="minimize",
                  target=None, id_column=None, features={}, external={"kind": kind, "verifier": "SENTINEL.verify:verify"})
    ws.validation_path.write_text(json.dumps({"version": "v2", "strategy": kind, "n_splits": None}))
    assert snap()["competitions"][0]["best_cv"] is None                          # no candidate yet
    family = "solver" if kind == "exact" else "notebook"
    spec = {"kind": family, "model": family, "solver": "SENTINEL_SOLVER", "kernel": "SENTINEL_USER/SENTINEL_NAME",
            "file": "SENTINEL.csv", "work": "SENTINEL_WORK", "sha256": "SENTINEL_SHA"}
    good = add_exp(spec=spec, hypothesis="Swap two pieces and keep the better one", arm="SENTINEL_ARM", cv_score=71234.5)
    add_exp(spec=spec, hypothesis="Swap two pieces", cv_score=None)             # a notebook without a local score
    tracker.create_submission(SLUG, experiment_id=good, file_path="SENTINEL.csv", status="submitted", cv_score=71234.5,
                              message="SENTINEL_MESSAGE", submitted_at=at(-5), autonomous=1)
    tracker.create_submission(SLUG, experiment_id=good, file_path="x", status="submitted", cv_score=None, submitted_at=at(-4))
    tracker.log_event(SLUG, "notebook_pushed", "SENTINEL_EVENT")
    after = datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp()
    for doc in (snap(), snap(now=after)):
        text = json.dumps(doc)
        assert "SENTINEL" not in text and "Swap" not in text and "verify" not in text
        comp = doc["competitions"][0]
        assert comp["task"] in SITE_TASKS and comp["best_cv"] == 71234.5 and comp["submissions"] == 2
        assert comp["metric"]["name"] == "score" and comp["metric"]["direction"] == "minimize" and comp["metric"]["label"]
        assert {e["kind"] for e in doc["experiments"]} <= SITE_KINDS and {e["note"] for e in doc["experiments"]} == {None}
        assert [s["cv"] for s in doc["submissions"]] == [None, 71234.5]


def test_known_competitions_say_what_they_ask_for(add_comp, snap):
    add_comp("squares-in-squares", title="Squares in Squares", metric=None, task_type=None, direction="minimize",
             external={"kind": "exact", "verifier": "x.verify:verify"})
    add_comp()
    by_slug = {c["slug"]: c for c in snap()["competitions"]}
    assert "square" in by_slug["squares-in-squares"]["about"]
    assert by_slug["squares-in-squares"]["metric"]["explain"] != METRIC_WORDS_FALLBACK
    assert by_slug[SLUG]["about"] is None and by_slug[SLUG]["format"] == "scored"


METRIC_WORDS_FALLBACK = "The score this competition is judged on."


# Competitions judged by people: nothing to train or rank, so they come from the settings

def test_judged_competitions_come_from_the_settings(add_comp, snap):
    add_comp()
    judged = [{"slug": "petfinder-ai-fur-good", "title": "PetFinder: AI Fur Good", "deadline": "2027-02-28T23:59:00",
               "joined": at(-30), "secret": "SENTINEL"}, {"title": "no slug"}, "nonsense", {"slug": SLUG, "title": "Twice"}]
    asked = []
    doc = snap(judged=judged, leaderboard=lambda slug: asked.append(slug))
    comp = next(c for c in doc["competitions"] if c["slug"] == "petfinder-ai-fur-good")
    scored = next(c for c in doc["competitions"] if c["slug"] == SLUG)
    assert len(doc["competitions"]) == 2 and doc["agent"]["totals"]["competitions"] == 2
    assert set(comp) == set(scored) and comp["format"] == "judged" and comp["status"] == "live"
    assert comp["about"] and comp["rank"] is None and comp["experiments"] == 0
    assert asked == [SLUG] and "SENTINEL" not in json.dumps(doc)
    assert any(a["type"] == "joined" and a["competition"] == comp["slug"] for a in doc["activity"])


# Other computers, read over SSH

READING = """gpu NVIDIA GB10, 96, [N/A], [N/A], 79, 65.33
cpu 100 0 100 800 0 0 0 0 0 0
cpu 150 0 150 900 0 0 0 0 0 0
mem 1000 250
agent 1
"""


def test_remote_reading_is_parsed():
    assert parse_reading(READING) == {
        "gpu": {"name": "NVIDIA GB10", "util_pct": 96, "mem_used_mb": None, "mem_total_mb": None, "temp_c": 79,
                "power_w": 65}, "cpu_pct": 50, "ram_pct": 75, "agent_busy": True}
    bare = parse_reading("cpu 1 0 1 8 0 0 0 0\ncpu 1 0 1 8 0 0 0 0\nmem 0 0\nagent 0\n")
    assert bare == {"gpu": None, "cpu_pct": None, "ram_pct": None, "agent_busy": False}
    with pytest.raises(ValueError):
        parse_reading("To authenticate, visit: https://login.example.com/a/SENTINEL")


def test_remote_machine_goes_offline_without_leaking_anything(root):
    clock, replies = SimpleNamespace(now=NOW), [READING, OSError("SENTINEL host")]

    def ask(target):
        assert target == "someone@10.9.8.7"
        reply = replies.pop(0) if replies else OSError("SENTINEL")
        if isinstance(reply, Exception):
            raise reply
        return reply
    remotes = RemoteMachines([{"name": "DGX Spark", "ssh": "someone@10.9.8.7"}], root, ask=ask, clock=lambda: clock.now)
    first = remotes.snapshot()[0]
    assert first["online"] is False and first["read_at"] is None and first["history"] == []   # nothing read yet
    remotes.refresh()
    seen = remotes.snapshot()[0]
    assert set(seen) == {"name", "online", "read_at", "agent_busy", "gpu", "cpu_pct", "ram_pct", "history"}
    assert seen["online"] and seen["agent_busy"] and seen["read_at"] == at(0) and len(seen["history"]) == 1
    remotes.refresh()
    assert len(replies) == 1                                   # not due yet
    clock.now += 61
    remotes.refresh()
    gone = remotes.snapshot()[0]
    assert gone["online"] is False and gone["agent_busy"] is False and gone["read_at"] == at(0)
    clock.now += 61
    remotes.refresh()
    assert remotes.machines[0].tried_at == NOW + 61            # a failure waits longer than a success
    assert not any(word in json.dumps(gone) for word in ("SENTINEL", "10.9.8.7", "someone"))


@pytest.mark.parametrize("target", ["-oProxyCommand=calc", "a b", "", None, "x;y", "u@-h"])
def test_remote_targets_cannot_carry_options(root, target):
    assert RemoteMachines([{"name": "X", "ssh": target}], root).machines == []


def test_slow_remote_does_not_hold_up_the_loop(root):
    release = threading.Event()
    remotes = RemoteMachines([{"name": "X", "ssh": "u@h"}], root, ask=lambda t: release.wait(5) and READING)
    begun = time.monotonic()
    remotes.refresh_in_background()
    remotes.refresh_in_background()
    assert time.monotonic() - begun < 1
    release.set()
    remotes.refresh_in_background(wait=5)
    assert remotes.snapshot()[0]["online"]
