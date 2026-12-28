"""Registering the kinds of competition the profiler cannot handle, from a workspace that only has data/raw."""
import pytest
from fakes import FakeKaggle

import main
from core.workspace import Workspace
from submissions.solvers import run_verifier

CASES = {
    "arithmetic-puzzles": (["--kind", "exact", "--direction", "minimize", "--verifier", "solvers.x.verify:verify"],
                           "id,program\nscored_0001,[]\n", 100),
    "square-packing": (["--kind", "exact", "--direction", "minimize", "--verifier", "python v.py {file}"],
                       "id,n,square_id,x,y,angle\n0,1,0,0.5,0.5,0\n", 10),
    "clinical-c-index": (["--kind", "notebook", "--direction", "maximize"], "USUBJID,prediction\na,0.1\n", 3),
    "text-labels": (["--kind", "notebook", "--metric", "balanced_accuracy"], "id,model\nx,y\n", 5),
}


@pytest.fixture
def register(home, monkeypatch):
    def run(slug):
        argv, sample, daily = CASES[slug]
        raw = Workspace(slug).data_dir / "raw"
        raw.mkdir(parents=True)
        (raw / "sample_submission.csv").write_text(sample)
        kaggle = FakeKaggle(is_kernels_submissions_only="notebook" in argv, max_daily_submissions=daily)
        kaggle.download = lambda *a: pytest.fail("the files are already here")
        monkeypatch.setattr("competitions.kaggle_client.make_client", lambda data_dir=None: kaggle)
        return main.run(["start", "-c", slug, *argv])
    return run


@pytest.mark.parametrize("slug", CASES)
def test_registers_closed_and_the_users_commands_open_it(register, slug):
    code, out = register(slug)
    assert code == 0, out
    cfg = Workspace(slug).load_config()
    decisions = ("external_data", "pretrained_models", "automated_submissions")
    assert [cfg["rules"][k] for k in decisions] == ["unknown"] * 3 and not cfg["rules"]["confirmed_by_user"]
    assert cfg["autosubmit"]["enabled"] is False and cfg["autosubmit"]["max_daily"] == 0
    assert cfg["task_type"] is None and cfg["target"] is None and not Workspace(slug).folds_path.exists()
    assert cfg["data"]["sample_submission_file"] == "raw/sample_submission.csv"

    enable = ["autosubmit", "enable", "-c", slug, "--i-authorize", "--max-daily"]
    assert main.run([*enable, "3"])[0] == 1                                  # the rule decision comes first
    assert main.run(["rules", "set", "-c", slug, *(a for k in decisions for a in ("--" + k.replace("_", "-"), "allowed"))])[0] == 0
    assert main.run([*enable, str(cfg["max_daily_submissions"] + 1)])[0] == 1   # never above Kaggle's own limit
    assert main.run([*enable, "3"])[0] == 0
    code, out = main.run(["status", "-c", slug])
    assert code == 0 and out["result"]["autosubmit"]["max_daily"] == 3
    assert out["result"]["rules"]["external_data"] == "allowed" and out["result"]["best"] is None
    assert main.run(["loop", "-c", slug, "--no-propose"])[0] == 0             # nothing to send yet, and no error


def test_the_verifier_finds_the_data_in_a_subfolder(register, home):
    register("square-packing")
    ws = Workspace("square-packing")
    (home / "v.py").write_text("import os; from pathlib import Path\n"
                               "d = Path(os.environ['KAGGLE_AGENT_DATA_DIR'])\n"
                               "print('{\"score\": %d}' % (d / 'sample_submission.csv').exists())")
    cfg = ws.load_config()
    cfg["external"]["verifier"] = f"python {(home / 'v.py').as_posix()} {{file}}"
    ws.save_config(cfg)
    assert run_verifier(ws, home / "v.py") == 1
