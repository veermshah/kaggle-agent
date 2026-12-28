"""Code competitions: a private notebook is pushed, run, checked and submitted behind the usual gates."""
import json
from types import SimpleNamespace

import pytest
from fakes import FakeKaggle
from test_autosubmit import _fake

import main
from competitions.kaggle_client import KaggleApiClient, KaggleError, NotSubmittedError
from competitions.onboarding import onboard_external
from core.workspace import Workspace
from evaluation.metrics import metric_for
from experiments.service import auto_members
from submissions import notebooks as nb
from submissions.builder import SubmissionError
from submissions.manager import SubmissionManager

SLUG = "name-that-thing"
SAMPLE = "id,p\n1,0.5\n2,0.5\n"


@pytest.fixture
def kaggle():
    return FakeKaggle({"test.csv": "id,x\n1,1\n2,2\n", "sample_submission.csv": SAMPLE},
                      is_kernels_submissions_only=True)


@pytest.fixture
def comp(home, tracker, kaggle):
    onboard_external(SLUG, kaggle, tracker, kind="notebook", metric="roc_auc")
    return Workspace(SLUG)


@pytest.fixture
def script(home):
    path = home / "infer.py"
    path.write_text("print('hello')\n")
    return path


def _authorize(ws, **auto):
    cfg = ws.load_config()
    cfg["autosubmit"] = {"enabled": True, "max_daily": 4, "min_gap_minutes": 0, "reserve_late_slots": 0, **auto}
    cfg["rules"]["automated_submissions"] = "allowed"
    ws.save_config(cfg)


def _edit(ws, change):
    cfg = ws.load_config()
    change(cfg)
    ws.save_config(cfg)


def _ran(ws, tracker, kaggle, script, name="first-model", text=None, **build):
    """Build, push and collect a notebook; returns its experiment id."""
    if text:
        script.write_text(text)
    nb.build(ws, tracker, kaggle, name, script, **{"cv_score": 0.8, **build})
    kaggle.kernel = None
    nb.push(ws, tracker, kaggle, name)
    return nb.check(ws, tracker, kaggle, name)["experiment_id"]


# Building

def test_build_writes_a_private_offline_notebook(comp, tracker, kaggle, script):
    out = nb.build(comp, tracker, kaggle, "first-model", script, gpu=True, datasets=["me/weights"])
    meta = json.loads((comp.root / "notebooks/first-model/kernel/kernel-metadata.json").read_text())
    assert meta["is_private"] is True and meta["enable_internet"] is False and meta["enable_gpu"] is True
    assert meta["id"] == "me/first-model" and meta["title"] == "first-model" and meta["competition_sources"] == [SLUG]
    assert meta["dataset_sources"] == ["me/weights"] and out["status"] == "built" and out["output"] == "submission.csv"
    assert kaggle.pushed == [] and tracker.list_experiments(SLUG) == []


def test_build_can_ask_for_a_machine_and_a_fixed_image(comp, tracker, kaggle, script):
    path = comp.root / "notebooks/first-model/kernel/kernel-metadata.json"
    nb.build(comp, tracker, kaggle, "first-model", script)
    plain = json.loads(path.read_text())
    assert "machine_shape" not in plain and "docker_image" not in plain and plain["enable_gpu"] is False
    image = "gcr.io/kaggle-private-byod/python@sha256:" + "0f" * 32
    nb.build(comp, tracker, kaggle, "first-model", script, machine="NvidiaTeslaT4", image=image)
    meta = json.loads(path.read_text())
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["docker_image"] == image and meta["enable_gpu"] is True


@pytest.mark.parametrize("bad", [{"machine": "T4 x2; rm"}, {"image": "docker.io/someone/python:latest"},
                                 {"image": "gcr.io/kaggle-private-byod/python:latest"}])
def test_build_refuses_other_machines_and_images(comp, tracker, kaggle, script, bad):
    with pytest.raises(SubmissionError):
        nb.build(comp, tracker, kaggle, "first-model", script, **bad)


@pytest.mark.parametrize("bad", [{"name": "Bad Name"}, {"name": "abc"}, {"datasets": ["weights"]},
                                 {"output": "../submission.csv"}, {"output": "submission.parquet"},
                                 {"cv_score": float("nan")}, {"cv_score": 0.8, "exp_id": 1}, {"requires": ["luck"]}])
def test_build_refuses_bad_input(comp, tracker, kaggle, script, bad):
    with pytest.raises(SubmissionError):
        nb.build(comp, tracker, kaggle, bad.pop("name", "first-model"), script, **bad)


def test_file_competitions_have_no_notebooks(make_comp, tracker, kaggle, script):
    with pytest.raises(SubmissionError, match="not a code competition"):
        nb.build(make_comp("binary"), tracker, kaggle, "first-model", script)


# Pushing

@pytest.mark.parametrize("break_gate", [
    lambda c: c["rules"].update(automated_submissions="unknown"), lambda c: c["autosubmit"].update(enabled=False),
    lambda c: c["autosubmit"].update(max_daily=0), lambda c: c["rules"].update(joined_competition=False),
    lambda c: c["rules"].update(submissions_disabled=True), lambda c: c.update(deadline="2020-01-01"),
    lambda c: c["rules"].update(code_competition=False)])
def test_autonomous_push_needs_everything_a_submission_needs(comp, tracker, kaggle, script, break_gate):
    _authorize(comp)
    nb.build(comp, tracker, kaggle, "first-model", script)
    _edit(comp, break_gate)
    with pytest.raises(SubmissionError):
        nb.push(comp, tracker, kaggle, "first-model", autonomous=True)
    assert kaggle.pushed == []


@pytest.mark.parametrize("sources,rule", [({"datasets": ["you/data"]}, "external_data"), ({"kernels": ["you/nb"]}, "external_data"),
                                          ({"models": ["google/gemma/pytorch/2b/1"]}, "pretrained_models"),
                                          ({"datasets": ["me/copy"], "requires": ["pretrained_models"]}, "pretrained_models")])
def test_borrowed_sources_need_a_rule_decision(comp, tracker, kaggle, script, sources, rule):
    nb.build(comp, tracker, kaggle, "first-model", script, **sources)
    with pytest.raises(SubmissionError, match=rule):
        nb.push(comp, tracker, kaggle, "first-model")
    assert kaggle.pushed == []
    _edit(comp, lambda c: c["rules"].update(external_data="allowed", pretrained_models="allowed"))
    assert nb.push(comp, tracker, kaggle, "first-model")["status"] == "running"


def test_edited_folder_is_not_pushed(comp, tracker, kaggle, script):
    nb.build(comp, tracker, kaggle, "first-model", script)
    path = comp.root / "notebooks/first-model/kernel/kernel-metadata.json"
    path.write_text(path.read_text().replace('"is_private": true', '"is_private": false'))
    with pytest.raises(SubmissionError, match="changed"):
        nb.push(comp, tracker, kaggle, "first-model")
    assert kaggle.pushed == []


def test_push_never_takes_over_an_existing_notebook(comp, tracker, kaggle, script):
    kaggle.kernel = {"private": False, "version": 7}
    nb.build(comp, tracker, kaggle, "first-model", script)
    with pytest.raises(SubmissionError, match="already"):
        nb.push(comp, tracker, kaggle, "first-model")
    assert kaggle.pushed == []


def test_a_notebook_that_is_not_private_is_never_used(comp, tracker, kaggle, script):
    exp = _ran(comp, tracker, kaggle, script)
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    sub = mgr.prepare(exp)["submission_id"]
    kaggle.kernel["private"] = False
    with pytest.raises(SubmissionError, match="private"):
        mgr.approve(sub)
    assert kaggle.sent == [] and tracker.get_submission(sub)["status"] == "pending_approval"
    nb.build(comp, tracker, kaggle, "first-model", script)
    with pytest.raises(SubmissionError, match="private"):
        nb.push(comp, tracker, kaggle, "first-model")


def test_failed_and_lost_pushes(comp, tracker, kaggle, script):
    nb.build(comp, tracker, kaggle, "first-model", script)
    kaggle.push_mode = "refused"
    with pytest.raises(SubmissionError, match="GPU session"):
        nb.push(comp, tracker, kaggle, "first-model")
    kaggle.push_mode = "lost_reply"
    with pytest.raises(SubmissionError, match="may or may not"):
        nb.push(comp, tracker, kaggle, "first-model")
    assert nb.check(comp, tracker, kaggle, "first-model")["status"] == "uncertain"      # version unknown: unusable
    kaggle.push_mode = "ok"
    assert nb.push(comp, tracker, kaggle, "first-model")["version"] == 2
    with pytest.raises(SubmissionError, match="running"):
        nb.push(comp, tracker, kaggle, "first-model")


# Collecting the run

def test_run_becomes_an_experiment_only_when_complete(comp, tracker, kaggle, script):
    nb.build(comp, tracker, kaggle, "first-model", script, cv_score=0.8)
    nb.push(comp, tracker, kaggle, "first-model")
    kaggle.run = {"status": "running", "message": None}
    assert nb.check(comp, tracker, kaggle, "first-model")["status"] == "running"
    assert tracker.list_experiments(SLUG) == []
    kaggle.run = {"status": "complete", "message": None}
    out = nb.check(comp, tracker, kaggle, "first-model")
    (exp,) = tracker.list_experiments(SLUG)
    assert out["status"] == "complete" and exp["id"] == out["experiment_id"] and exp["cv_score"] == 0.8
    assert exp["kind"] == "notebook" and exp["spec"]["kernel_version"] == 1
    assert nb.check(comp, tracker, kaggle, "first-model")["experiment_id"] == exp["id"]
    assert len(tracker.list_experiments(SLUG)) == 1


@pytest.mark.parametrize("output,why", [
    (None, "did not write"), ("id,q\n1,0.5\n2,0.5\n", "Columns"), ("id,p\n1,0.5\n", "Row count"),
    ("id,p\n1,0.5\n3,0.5\n", "ids"), ("id,p\n1,\n2,0.5\n", "missing"), ("id,p\n1,a\n2,b\n", "numbers"),
    ("id,p\n1,inf\n2,0.5\n", "finite"), ("", "read")])
def test_bad_output_is_not_a_candidate(comp, tracker, kaggle, script, output, why):
    kaggle.output = output
    nb.build(comp, tracker, kaggle, "first-model", script, cv_score=0.8)
    nb.push(comp, tracker, kaggle, "first-model")
    out = nb.check(comp, tracker, kaggle, "first-model")
    assert out["status"] == "failed" and why in out["error"] and tracker.list_experiments(SLUG) == []


@pytest.mark.parametrize("change,why", [
    (lambda k: k.run.update(status="error", message="OOM"), "OOM"), (lambda k: k.kernel.update(version=5), "version"),
    (lambda k: k.kernel.update(private=False), "private"), (lambda k: k.kernel.update(private=None), "private")])
def test_failed_or_replaced_runs_are_dropped(comp, tracker, kaggle, script, change, why):
    nb.build(comp, tracker, kaggle, "first-model", script, cv_score=0.8)
    nb.push(comp, tracker, kaggle, "first-model")
    change(kaggle)
    out = nb.check(comp, tracker, kaggle, "first-model")
    assert out["status"] == "failed" and why in out["error"] and tracker.list_experiments(SLUG) == []


# Submitting

def test_approval_submits_that_notebook_version(comp, tracker, kaggle, script):
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    sub = mgr.prepare(_ran(comp, tracker, kaggle, script))
    assert sub["status"] == "pending_approval" and kaggle.sent == []
    kaggle.kernel["version"] = 9                                  # a later version does not change what is sent
    assert mgr.approve(sub["submission_id"])["status"] == "submitted"
    (sent,) = kaggle.sent
    assert (sent["kernel"], sent["version"], sent["file_name"]) == ("me/first-model", 1, "submission.csv")
    assert f"[ka:{sub['submission_id']}]" in sent["message"]
    kaggle.rows[0].update(status="complete", public_score=0.77)
    assert mgr.refresh()[str(sub["submission_id"])]["public_score"] == 0.77


def test_lost_reply_is_uncertain_and_settled_by_tag(comp, tracker, kaggle, script):
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    sub = mgr.prepare(_ran(comp, tracker, kaggle, script))["submission_id"]
    kaggle.submit_mode = "lost_reply"
    with pytest.raises(SubmissionError, match="may or may not"):
        mgr.approve(sub)
    assert tracker.get_submission(sub)["status"] == "uncertain" and mgr.usage_today()["used"] == 1
    mgr.refresh()
    assert tracker.get_submission(sub)["status"] == "submitted" and len(kaggle.sent) == 1


def test_same_code_is_a_duplicate(comp, tracker, kaggle, script):
    mgr = SubmissionManager(comp, tracker, client=kaggle)
    mgr.prepare(_ran(comp, tracker, kaggle, script))
    again = _ran(comp, tracker, kaggle, script)
    with pytest.raises(SubmissionError, match="same notebook"):
        mgr.prepare(again)
    # Another model that happens to agree on the few visible rows is not a duplicate.
    assert mgr.prepare(_ran(comp, tracker, kaggle, script, text="print('better')"))["status"] == "pending_approval"


def test_autosubmit_uses_local_cv_and_the_daily_budget(comp, tracker, kaggle, script):
    metric = metric_for(comp.load_config())
    first = _ran(comp, tracker, kaggle, script, cv_score=0.8)
    assert SubmissionManager(comp, tracker, client=kaggle).autosubmit(metric) is None          # not authorized
    _authorize(comp, max_daily=2)

    def auto():
        return SubmissionManager(comp, tracker, client=kaggle).autosubmit(metric)
    assert auto()["status"] == "submitted" and tracker.list_submissions(SLUG)[0]["experiment_id"] == first
    _ran(comp, tracker, kaggle, script, text="print(2)", cv_score=0.79)
    _ran(comp, tracker, kaggle, script, text="print(3)", cv_score=None)                        # unknown: left to the user
    assert auto() is None
    _ran(comp, tracker, kaggle, script, text="print(4)", cv_score=0.81)
    assert auto()["status"] == "submitted"
    _ran(comp, tracker, kaggle, script, text="print(5)", cv_score=0.82)
    assert auto()["waiting"] == "daily budget used" and len(kaggle.sent) == 2


def test_withdrawn_rule_decision_stops_a_prepared_submission(comp, tracker, kaggle, script):
    _edit(comp, lambda c: c["rules"].update(external_data="allowed", pretrained_models="allowed"))
    exp = _ran(comp, tracker, kaggle, script, datasets=["you/data"])
    sub = SubmissionManager(comp, tracker, client=kaggle).prepare(exp)["submission_id"]
    _edit(comp, lambda c: c["rules"].update(external_data="forbidden"))
    with pytest.raises(SubmissionError, match="external_data"):
        SubmissionManager(comp, tracker, client=kaggle).approve(sub)
    assert kaggle.sent == []


def test_trained_models_and_notebooks_do_not_mix(make_comp, tracker, kaggle, script):
    """A tabular code competition: the models train here, only the notebook is submitted, and with their CV."""
    ws = make_comp("binary")
    model = _fake(ws, tracker, 0.9, 1)
    _edit(ws, lambda c: c["rules"].update(code_competition=True))
    sample = (ws.data_dir / "sample_submission.csv").read_text()
    kaggle.output = sample
    _authorize(ws)
    mgr = SubmissionManager(ws, tracker, client=kaggle)
    assert mgr.autosubmit(metric_for(ws.load_config())) is None                                 # never as a file
    with pytest.raises(SubmissionError, match="code competition"):
        mgr.approve(mgr.prepare(model)["submission_id"])
    exp = _ran(ws, tracker, kaggle, script, cv_score=None, exp_id=model)
    assert tracker.get_experiment(exp)["cv_score"] == 0.9
    assert auto_members(tracker, ws, 5) == [model]
    from agents.base import build_context
    assert [e["id"] for e in build_context(ws, tracker).experiments] == [model]
    assert mgr.autosubmit(metric_for(ws.load_config()))["status"] == "submitted" and kaggle.sent[0]["version"] == 1


# CLI and agents

def test_cli_push_needs_a_person_or_the_authorization(comp, tracker, kaggle, script, monkeypatch):
    monkeypatch.setattr("competitions.onboarding.client_for", lambda config: kaggle)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    assert main.run(["notebook", "build", "-c", SLUG, "--name", "first-model", "--script", str(script)])[0] == 0
    code, out = main.run(["notebook", "push", "-c", SLUG, "--name", "first-model"])
    assert code == 1 and "interactive terminal" in out["error"]
    code, out = main.run(["notebook", "push", "-c", SLUG, "--name", "first-model", "--autonomous"])
    assert code == 1 and kaggle.pushed == []
    _authorize(comp)
    assert main.run(["notebook", "push", "-c", SLUG, "--name", "first-model", "--autonomous"])[0] == 0
    code, out = main.run(["notebook", "wait", "-c", SLUG, "--name", "first-model", "--minutes", "0"])
    assert out["result"]["status"] == "complete"
    code, out = main.run(["status", "-c", SLUG])
    assert out["result"]["notebooks"][0]["name"] == "first-model"
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    for argv in (["notebook", "push", "--name", "first-model", "--autonomous"], ["start", "--kind", "notebook"]):
        assert "reserved" in main.run([*argv, "-c", SLUG])[1]["error"]


# The real client, against a fake SDK

class Http(Exception):
    def __init__(self, code):
        super().__init__(str(code))
        self.response = SimpleNamespace(status_code=code)


def _client(**api):
    c = KaggleApiClient()
    c._api = SimpleNamespace(**api)
    return c


def _raise(exc):
    def fn(*a, **k):
        raise exc
    return fn


def _folder(home, **meta):
    folder = home / "kernel"
    folder.mkdir(exist_ok=True)
    (folder / "kernel-metadata.json").write_text(json.dumps({"is_private": True, "enable_internet": False, **meta}))
    return folder


def _saved(**kw):
    return SimpleNamespace(**{"version_number": 3, "url": "u", "error": None, "invalid_dataset_sources": [],
                              "invalid_competition_sources": [], "invalid_kernel_sources": [],
                              "invalid_model_sources": [], **kw})


def test_client_refuses_public_or_online_notebooks(home):
    client = _client(kernels_push=_raise(AssertionError("must not be called")))
    for meta in ({"is_private": False}, {"is_private": "true"}, {"enable_internet": True}):
        with pytest.raises(NotSubmittedError, match="private"):
            client.push_notebook(_folder(home, **meta))


def test_client_push_replies(home):
    folder = _folder(home)
    assert _client(kernels_push=lambda f: _saved()).push_notebook(folder)["version"] == 3
    out = _client(kernels_push=lambda f: _saved(invalid_dataset_sources=["me/x"])).push_notebook(folder)
    assert out["invalid_sources"] == ["me/x"]
    for bad in (lambda f: _saved(error="no"), _raise(Http(400))):
        with pytest.raises(NotSubmittedError):
            _client(kernels_push=bad).push_notebook(folder)
    for unknown in (lambda f: _saved(version_number=None), _raise(TimeoutError("t"))):
        with pytest.raises(KaggleError) as exc:
            _client(kernels_push=unknown).push_notebook(folder)
        assert not isinstance(exc.value, NotSubmittedError)


def test_client_submits_one_exact_version():
    calls = []

    def submit(file_name, message, competition, kernel, version, quiet):
        calls.append((file_name, competition, kernel, version))
        return SimpleNamespace(ref=5, message="ok")
    client = _client(competition_submit_code=submit)
    assert client.submit_notebook("s", "me/x", 3, "submission.csv", "m")["ref"] == "5"
    assert calls == [("submission.csv", "s", "me/x", 3)]
    for version in (None, 0):                       # the SDK would silently take the latest version
        with pytest.raises(NotSubmittedError):
            client.submit_notebook("s", "me/x", version, "submission.csv", "m")
    assert len(calls) == 1


def test_client_reads_notebooks(home):
    from contextlib import nullcontext

    from kagglesdk.kernels.types.kernels_enums import KernelWorkerStatus

    def sdk(get):
        kernels = SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=get))
        return _client(build_kaggle_client=lambda: nullcontext(SimpleNamespace(kernels=kernels)))
    found = SimpleNamespace(metadata=SimpleNamespace(is_private=True, current_version_number=4))
    assert sdk(lambda r: found).notebook_info("me/x") == {"private": True, "version": 4}
    assert sdk(_raise(Http(404))).notebook_info("me/x") is None
    with pytest.raises(KaggleError):
        sdk(_raise(Http(500))).notebook_info("me/x")
    status = SimpleNamespace(status=KernelWorkerStatus.CANCEL_ACKNOWLEDGED, failure_message="stopped")
    assert _client(kernels_status=lambda k: status).notebook_status("me/x") == {"status": "cancel_acknowledged",
                                                                                "message": "stopped"}

    def output(kernel, path, file_pattern, force, quiet):
        assert file_pattern == r"^submission\.csv$"
        (home / "submission.csv").write_text(SAMPLE)
        raise UnicodeEncodeError("charmap", "x", 0, 1, "emoji in the log")      # the SDK writes the log last
    assert _client(kernels_output=output).notebook_output("me/x", home, "submission.csv").read_text() == SAMPLE


def test_sdk_has_the_calls_we_use():
    import inspect

    from kaggle.api.kaggle_api_extended import KaggleApi
    assert list(inspect.signature(KaggleApi.competition_submit_code).parameters)[1:7] == [
        "file_name", "message", "competition", "kernel", "kernel_version", "quiet"]
    assert {"file_pattern", "force", "quiet"} <= set(inspect.signature(KaggleApi.kernels_output).parameters)
    from kagglesdk.kernels.types.kernels_api_service import ApiKernelMetadata, ApiSaveKernelResponse
    assert hasattr(ApiKernelMetadata(), "current_version_number") and hasattr(ApiKernelMetadata(), "is_private")
    for field in ("version_number", "error", "invalid_dataset_sources", "invalid_competition_sources",
                  "invalid_kernel_sources", "invalid_model_sources"):
        assert hasattr(ApiSaveKernelResponse(), field)
