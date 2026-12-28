"""The outer loop of self-improvement: archive, parent selection, editors, feedback, editor test and adoption.
The benchmark and the policy runner are small fakes here; they have their own tests."""
import ast
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

import pytest

import main
from agents.claude_research import DENIED_SUBCOMMANDS, claude_command, research_settings
from agents.heuristic import HeuristicAgent
from core.workspace import Workspace
from evolution import archive as arc
from evolution import editor as ed
from evolution import loop
from evolution.archive import Archive, ArchiveError, parent_weights
from evolution.editor import ClaudeEditor, EditorError, RandomEditor, probe_contexts
from evolution.feedback import write_feedback
from experiments.spec import normalize_spec

SEARCH, SELECT, TEST = ("wide", "tall", "steep"), ("hidden_oak", "hidden_elm"), tuple(f"secret_{x}" for x in "abcdef")
BASE = {"wide": 0.41, "tall": 0.52, "steep": 0.63, "hidden_oak": 0.3711, "hidden_elm": 0.2937,
        "secret_a": 0.5123, "secret_b": 0.4777, "secret_c": 0.6181, "secret_d": 0.4419, "secret_e": 0.5532,
        "secret_f": 0.3876}


@dataclass(frozen=True)
class Task:
    name: str
    split: str
    seed: int = 0
    budget_seconds: float = 60.0


@dataclass
class Replay:
    task: str
    split: str
    score: float
    checkpoints: dict
    experiments: list
    error: str | None = None
    seed: int = 0
    info: dict = field(default_factory=dict)


START_POLICY = ("from agents.heuristic import HeuristicAgent\n\n\nclass Policy(HeuristicAgent):\n    pass\n")


def policy_text(bonus=0.0, extra=""):
    return ("from agents.heuristic import HeuristicAgent\n\n\nclass Policy(HeuristicAgent):\n"
            f"    BONUS = {bonus}\n{extra}")


@pytest.fixture
def fakes(home, monkeypatch):
    """evolution.{tasks,bench,policy}: a policy's score is the task's base score plus the BONUS in its source."""
    tasks, bench, policy = (ModuleType(f"evolution.{n}") for n in ("tasks", "bench", "policy"))
    everything = [Task(n, s) for s, names in (("search", SEARCH), ("select", SELECT), ("test", TEST)) for n in names]
    tasks.tasks = lambda split=None, seeds=(0,): [t for t in everything if split in (None, t.split)]
    bench.calls, bench.Replay, bench.offset = [], Replay, {}
    bench.BENCH_VERSION, bench.scale = 1, lambda: "scale"

    def evaluate(variant_dir, todo, home, workers=2):
        assert sorted(p.name for p in Path(variant_dir).iterdir() if p.suffix != ".json") == sorted(arc.FILES)
        bench.calls.append([t.name for t in todo])
        source = (Path(variant_dir) / "policy.py").read_text(encoding="utf-8")
        bonus = float((re.findall(r"BONUS = (\S+)", source) or [0])[-1])
        return [Replay(t.name, t.split, BASE[t.name] + bonus + bench.offset.get(t.name, 0.0), {"100": BASE[t.name]},
                       [{"id": 1, "arm": f"baseline:{t.name}", "cv": 0.9}],
                       "ran out of ideas" if "ERRORS" in source else None) for t in todo]

    def compare(a, b, seed=0):
        diffs = [x.score - y.score for x, y in zip(a, b, strict=True)]
        assert [x.task for x in a] == [y.task for y in b] and len({x.task for x in a}) == len(a)
        half = 1.96 * statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else math.inf
        middle = statistics.mean(diffs)
        return {"mean": middle, "low": middle - half, "high": middle + half, "n": len(diffs)}
    bench.evaluate, bench.compare = evaluate, compare

    class PolicyProcess:
        def __init__(self, variant_dir, timeout=60):
            self.source = (Path(variant_dir) / "policy.py").read_text(encoding="utf-8")
            self.dropped = []
            if "NOSTART" in self.source:
                raise RuntimeError("the policy process ended: name 'x' is not defined")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def propose(self, ctx, n):
            if "CRASH" in self.source and ctx.experiments:
                raise RuntimeError("list index out of range")
            self.dropped = ["needs a rule decision: ['external_data']"] if "GREEDY" in self.source else []
            return [] if "ONLYBAD" in self.source else HeuristicAgent().propose(ctx, n)
    policy.PolicyProcess, policy.START_POLICY = PolicyProcess, START_POLICY
    problem = "line 1: import of 'os' not allowed"
    policy.screen_policy = lambda path: [problem] if "import os" in path.read_text() else []
    live = home / "workspaces" / "evolution" / "live"
    policy.installs, policy.live_dir = [], lambda: live
    policy.digest = lambda folder: json.dumps(arc.file_hashes(folder))

    def install(variant_dir, info=None):
        policy.installs.append(info["id"])
        arc.copy_files(variant_dir, live)
        (live / "live.json").write_text(json.dumps({**info, "sha256": policy.digest(live)}))
    policy.install = install

    def rollback():
        policy.installs.pop()
        previous = policy.installs.pop()
        install(home / "workspaces" / "evolution" / "variants" / str(previous), {"id": previous})
        return {"id": policy.installs[-1]}
    policy.rollback = rollback
    for m in (tasks, bench, policy):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(ed, "allowed_imports", lambda: "Import only listed names.")
    return type("F", (), {"tasks": tasks, "bench": bench, "policy": policy})


@pytest.fixture
def start(home, tmp_path, monkeypatch):
    """The files of variant 0 in a directory, for tests that need no archive."""
    monkeypatch.setitem(sys.modules, "evolution.policy", type("P", (), {"START_POLICY": START_POLICY}))
    return arc.write_start(tmp_path / "start")


@pytest.fixture
def archive(fakes, home):
    return Archive(home / "workspaces" / "evolution")


class Script:
    """An editor that does what it is told, one entry per call."""
    name = "script"

    def __init__(self, *steps):
        self.steps, self.left, self.guides = list(steps), [], []

    def edit(self, child_dir, feedback_dir, generations_left):
        self.left.append(generations_left)
        self.guides.append((child_dir / "improve.md").read_text(encoding="utf-8"))
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        if callable(step):
            step(child_dir)
        elif step is not None:
            (child_dir / "policy.py").write_text(step, encoding="utf-8")
        return {"cost": 0.4, "tokens": {"output_tokens": 7}, "summary": "tried something"}


def entry(i, score, parent=None, status="ok"):
    return {"id": i, "score": score, "parent": parent, "status": status}


def snapshot_tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}


# Archive

def test_archive_records_a_variant_and_never_changes_it(archive, tmp_path):
    assert archive.init() == archive.init() == 0
    child = tmp_path / "child"
    arc.copy_files(archive.path(0), child)
    (child / "policy.py").write_text(policy_text(0.1), encoding="utf-8")
    (child / "notes.txt").write_text("not part of a variant")
    replays = [{"task": "wide", "split": "search", "score": 0.4}, {"task": "tall", "split": "search", "score": 0.6},
               {"task": "x", "split": "select", "score": 0.8}]
    assert archive.add(child, parent=0, editor="claude", replays=replays, seconds=12.5, tokens={"output_tokens": 9},
                       cost=0.31) == 1
    got = archive.get(1)
    assert {k: got[k] for k in ("parent", "generation", "editor", "status", "seconds", "tokens", "cost")} == {
        "parent": 0, "generation": 1, "editor": "claude", "status": "ok", "seconds": 12.5,
        "tokens": {"output_tokens": 9}, "cost": 0.31}
    assert got["scores"] == {"search": pytest.approx(0.5), "select": pytest.approx(0.8)}
    assert got["score"] == pytest.approx(0.6)           # the mean over tasks, not over splits
    before = snapshot_tree(archive.variants)
    assert "1/notes.txt" not in before
    archive.add(child, parent=1, editor="claude", status=arc.FAILED_SCREEN, reason="no")
    assert {k: v for k, v in snapshot_tree(archive.variants).items() if not k.startswith("2/")} == before
    assert [e["id"] for e in archive.lineage(2)] == [0, 1, 2]
    with pytest.raises(ArchiveError, match="no variant 9"):
        archive.get(9)
    archive.record_start(replays)
    with pytest.raises(ArchiveError, match="already"):
        archive.record_start(replays)


def test_a_crash_while_adding_leaves_no_variant(archive, monkeypatch, tmp_path):
    archive.init()
    before = snapshot_tree(archive.variants)
    monkeypatch.setattr(arc.os, "rename", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        archive.add(archive.path(0), parent=0, editor="x")
    assert archive.ids() == [0] and snapshot_tree(archive.variants) == before
    monkeypatch.undo()
    # A killed process cannot clean up. Its leftovers are not a variant, and the next run removes them.
    leftover = archive.variants / ".tmp-dead"
    arc.copy_files(archive.variants / "0", leftover)
    assert archive.ids() == [0]
    archive.clean()
    assert snapshot_tree(archive.variants) == before


def test_changed_files_are_noticed(archive):
    archive.init()
    archive.record_start([{"task": "wide", "split": "search", "score": 0.4}])
    (archive.variants / "0" / "memory.md").write_text("rewritten")
    for read in (archive.get, archive.path):
        with pytest.raises(ArchiveError, match="memory.md changed"):
            read(0)
    (listed,) = archive.list()
    assert listed["status"] == "damaged" and parent_weights([listed]) == [0.0]


def test_links_are_refused(archive, tmp_path):
    child = arc.write_start(tmp_path / "child")
    (child / "memory.md").unlink()
    try:
        (child / "memory.md").symlink_to(tmp_path / "elsewhere")
    except OSError:
        pytest.skip("no permission to create links")
    with pytest.raises(ArchiveError, match="not a regular file"):
        archive.add(child, parent=None, editor="x")


# Parent selection

def test_parent_weights_follow_the_paper():
    entries = [entry(0, 0.2), entry(1, 0.5, 0), entry(2, 0.6, 0), entry(3, 0.7, 1), entry(4, None, 1, "failed screen"),
               entry(5, None, 1, "stopped early")]
    middle, sigmoid = (0.5 + 0.6 + 0.7) / 3, lambda x: 1 / (1 + math.exp(-x))
    expected = [sigmoid(10 * (0.2 - middle)) / 3,           # two working children
                sigmoid(10 * (0.5 - middle)) / 3,           # one full score, one stopped early; the failed one is free
                sigmoid(0), sigmoid(10 * (0.7 - middle)), 0, 0]
    assert parent_weights(entries) == pytest.approx(expected)
    assert parent_weights([entry(0, 0.4)]) == [0.5]
    assert parent_weights([]) == [] and parent_weights([entry(0, None)]) == [0.0]
    assert parent_weights([entry(0, 1e6), entry(1, -1e6), entry(2, None, 0, "failed screen")])[1:] == [0.0, 0.0]


def test_uniform_when_every_weight_is_zero(monkeypatch):
    monkeypatch.setattr(arc.math, "exp", lambda x: math.inf)
    assert parent_weights([entry(0, 0.1), entry(1, 0.9), entry(2, None, 0, "failed screen")]) == [1.0, 1.0, 0.0]


# Loop

def test_run_grows_the_archive_and_resumes(archive, fakes, home):
    script = Script(policy_text(0.1), policy_text(0.2), policy_text(0.05))
    out = loop.run(archive, script, 2, home / "bench")
    assert out["stopped"] == "all generations done" and out["variants"] == 3 and script.left == [2, 1]
    assert out["best"]["id"] == 2 and out["cost"] == pytest.approx(0.8)
    assert archive.get(2)["score"] == pytest.approx(statistics.mean(BASE[t] for t in SEARCH + SELECT) + 0.2)
    assert not any(set(TEST) & set(call) for call in fakes.bench.calls)
    before = snapshot_tree(archive.variants)
    loop.run(archive, script, 1, home / "bench")
    after = snapshot_tree(archive.variants)
    assert archive.ids() == [0, 1, 2, 3] and before.items() <= after.items()
    lines = [json.loads(x) for x in (archive.root / "log.jsonl").read_text().splitlines()]
    assert [x["id"] for x in lines] == [1, 2, 3]
    assert {"parent", "status", "score", "parent_score", "seconds", "cost"} <= set(lines[0])
    assert not (archive.root / "work").exists() and not (archive.root / "loop.lock").exists()


def test_failed_children_are_kept_with_a_reason_and_never_become_parents(archive, fakes, home):
    script = Script("import os\n" + policy_text(), policy_text(0.0, "    CRASH = 1\n"), "x" * (loop.MAX_FILE_BYTES + 1),
                    None, policy_text(0.1))
    loop.run(archive, script, 5, home / "bench")
    entries = archive.list()
    assert [e["status"] for e in entries] == ["ok", "failed screen", "failed smoke test", "failed screen", "unchanged",
                                              "ok"]
    assert "'os'" in entries[1]["reason"] and "baselines done" in entries[2]["reason"]
    assert "list index out of range" in entries[2]["reason"] and "limit" in entries[3]["reason"]
    assert parent_weights(entries)[1:5] == [0.0] * 4 and {e["parent"] for e in entries[1:]} == {0}
    assert len(fakes.bench.calls) == 3          # the start in one go; the last child in two steps, the others never


def test_same_behaviour_is_not_scored_again(archive, fakes, home):
    def reword(child):
        text = (child / "policy.py").read_text(encoding="utf-8")
        (child / "policy.py").write_text(f'"""Other words."""\n{text}\n# a comment\n', encoding="utf-8")
        (child / "improve.md").write_text("A better procedure", encoding="utf-8")
    loop.run(archive, Script(reword), 1, home / "bench")
    assert len(fakes.bench.calls) == 1
    child = archive.get(1)
    assert child["status"] == "ok" and child["score"] == archive.get(0)["score"] and "copied" in child["reason"]
    assert (archive.path(1) / "improve.md").read_text() == "A better procedure"     # so it can still be a parent


def test_only_a_clearly_worse_child_is_stopped_early(archive, fakes, home):
    loop.run(archive, Script(policy_text(-loop.CLEARLY_WORSE - 0.01)), 1, home / "bench")
    stopped = archive.get(1)
    assert stopped["status"] == "stopped early" and stopped["score"] is None
    assert fakes.bench.calls[-1] == list(SEARCH[:2]) and "wide 0.410 -> 0.100" in stopped["reason"]
    assert parent_weights(archive.list())[1] == 0
    # Far behind on one task only: that may be a specialist, so it gets its full score.
    fakes.bench.offset["wide"] = -0.9
    loop.run(archive, Script(policy_text(0.01)), 1, home / "bench")
    assert archive.get(2)["status"] == "ok" and archive.get(2)["score"] is not None


def test_limits_and_stop_file(archive, home):
    assert loop.run(archive, Script(policy_text(0.1)), 5, home / "bench", max_hours=0)["stopped"] == "time limit"
    assert archive.ids() == [0]

    def numbered(child):
        (child / "policy.py").write_text(policy_text(len(archive.ids()) / 100), encoding="utf-8")
    out = loop.run(archive, Script(numbered), 5, home / "bench", max_cost=0.7)
    assert out["stopped"] == "cost limit" and len(out["generations"]) == 2      # 0.4 each

    def stop_now(child):
        numbered(child)
        assert loop.stop(archive)["running"]
    out = loop.run(archive, Script(stop_now), 5, home / "bench")
    assert out["stopped"] == "STOP file" and len(out["generations"]) == 1
    assert not (archive.root / "STOP").exists() and not loop.stop(archive)["running"]


def test_a_continuous_run_waits_out_failures_and_the_daily_limit(archive, home, monkeypatch):
    monkeypatch.setattr(loop, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(loop, "WAIT_SECONDS", (0.02, 0.02, 0.02))

    def numbered(child):
        (child / "policy.py").write_text(policy_text(len(archive.ids()) / 100), encoding="utf-8")

    def last(child):
        numbered(child)
        loop.stop(archive)
    broken = EditorError("usage limit reached", {"cost": 0.0})
    script = Script(broken, broken, broken, broken, numbered, last)     # one failure more than ends a normal run
    out = loop.run(archive, script, None, home / "bench")
    assert out["stopped"] == "STOP file" and [g["id"] for g in out["generations"]] == [None] * 4 + [1, 2]
    assert set(script.left) == {loop.TEST_TASK_GENERATIONS}

    # 0.8 USD were used today, by an earlier process: nothing runs, and the time limit still ends the wait.
    idle = Script(numbered)
    out = loop.run(archive, idle, None, home / "bench", daily_cost=0.8, max_hours=0.2 / 3600)
    assert out["stopped"] == "time limit" and not idle.left
    log = archive.root / "log.jsonl"
    log.write_text(log.read_text().replace('"at": "2', '"at": "1'))      # long ago: the allowance is back
    out = loop.run(archive, Script(last), None, home / "bench", daily_cost=0.8)
    assert out["stopped"] == "STOP file" and out["generations"][-1]["id"] == 3


def test_one_run_at_a_time(archive, home):
    archive.init()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.2)
        (archive.root / "loop.lock").write_text(str(other.pid))
        with pytest.raises(loop.LoopError, match="Another evolve command"):
            loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")
    finally:
        other.kill()
        other.wait()
    loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")      # the lock of a dead process does not count


def test_a_broken_editor_ends_the_run_without_touching_the_archive(archive, home):
    out = loop.run(archive, Script(EditorError("not logged in", {"cost": None, "cost_bound": 2.0})), 9, home / "bench")
    assert "3 times in a row: not logged in" in out["stopped"] and out["cost"] == 6.0 and archive.ids() == [0]


def test_the_smoke_test_never_probes_the_gpu(archive, fakes, home, monkeypatch):
    from agents import heuristic
    monkeypatch.setattr(heuristic, "neural_available", lambda: pytest.fail("the GPU was probed"))
    loop.init(archive, home / "bench")
    assert loop.smoke_test(archive.path(0))[0] is None


def test_a_changed_benchmark_needs_a_new_archive(archive, fakes, home):
    loop.init(archive, home / "bench")
    fakes.bench.scale = lambda: "other references"
    with pytest.raises(loop.LoopError, match="benchmark changed"):
        loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")
    fakes.bench.scale = lambda: "scale"
    fakes.tasks.tasks = lambda split=None, seeds=(0,): [Task("new", split)]
    with pytest.raises(loop.LoopError, match="benchmark changed"):
        loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")


# Feedback

def test_feedback_shows_search_in_full_and_hides_the_rest(archive, fakes, home, tmp_path):
    fakes.bench.offset["hidden_oak"] = 0.123
    steps = Script(policy_text(0.05, "    ERRORS = 1\n"), "import os\n" + policy_text(), policy_text(0.09))
    loop.run(archive, steps, 3, home / "bench", seed=1)
    fakes.policy.installs.append(0)
    loop.adopt(archive, 1, home / "bench")          # test scores now exist on disk
    out = write_feedback(archive, 1, tmp_path / "feedback")
    files = {p.relative_to(out).as_posix(): p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file()}
    assert set(files) == {"README.md", "archive.md", "history.md", "failures.md",
                          *(f"experiments/{t}.jsonl" for t in SEARCH)}
    everything = "\n".join(files.values())
    for task in SELECT + TEST:
        assert task not in everything
        for variant in (0, 1, 3):
            known = [{"task": task, "score": BASE[task] + bonus} for bonus in (0, 0.05, 0.09)]
            for r in [*archive.replays(variant), *known]:
                if r["task"] == task:
                    assert f"{r['score']:.4f}" not in everything and str(r["score"]) not in everything
    first = [json.loads(x) for x in files["experiments/wide.jsonl"].splitlines()]
    assert first[0]["score"] == pytest.approx(0.46) and first[1]["arm"] == "baseline:wide"
    assert "| wide | 0.4100 | 0.4600 | +0.0500 |" in files["history.md"] and "+    BONUS = 0.05" in files["history.md"]
    assert "'os' not allowed" in files["failures.md"] and "`wide`: ran out of ideas" in files["failures.md"]
    scores = archive.get(1)["scores"]
    assert f"| 1 | 0 | 1 | script | ok | {scores['search']:.4f} | {scores['select']:.4f} |" in files["archive.md"]


# Random editor

def _random_child(tmp_path, seed, source):
    child = tmp_path / f"r{seed}"
    arc.copy_files(source, child)
    info = RandomEditor(seed).edit(child, tmp_path / "none", 3)
    return child, info


def _behaviour(folder):
    scope = {"__name__": "variant"}
    exec(compile((folder / "policy.py").read_text(encoding="utf-8"), "policy.py", "exec"), scope)
    agent = scope["Policy"](["num_0", "num_1"])
    return [[(p.arm, p.spec) for p in agent.propose(ctx, 6)] for ctx in probe_contexts().values()], agent


def test_random_editor_writes_valid_policies_that_behave_differently(start, tmp_path):
    unchanged = _behaviour(start)[0]
    seen = [unchanged]
    for seed in range(12):
        child, info = _random_child(tmp_path, seed, start)
        got, agent = _behaviour(child)
        assert got != unchanged and isinstance(agent, HeuristicAgent), info
        for proposals, ctx in zip(got, probe_contexts().values()):
            assert proposals
            for _, spec in proposals:
                normalize_spec(spec, ctx.task_type)
        assert (child / "improve.md").read_bytes() == (arc.START / "improve.md").read_bytes()
        assert info["summary"] in (child / "memory.md").read_text(encoding="utf-8")
        seen.append(got)
    assert len({json.dumps(s, sort_keys=True) for s in seen}) >= 6
    (tmp_path / "again").mkdir()
    again, _ = _random_child(tmp_path / "again", 3, start)
    assert (again / "policy.py").read_bytes() == (tmp_path / "r3" / "policy.py").read_bytes()


def test_random_changes_build_on_each_other_and_on_other_editors(start, tmp_path):
    parent = start
    text = policy_text(0.3, "    PRIORS = {**HeuristicAgent.PRIORS, 'te': 0.123}\n")
    (parent / "policy.py").write_text(text, encoding="utf-8")
    for seed in range(8):
        parent, _ = _random_child(tmp_path, seed, parent)
        text = (parent / "policy.py").read_text(encoding="utf-8")
        ast.parse(text)
    assert text.count(ed.MARK) == 1 and text.count("TWEAKS = ") == 1        # merged, not stacked
    agent = _behaviour(parent)[1]
    assert agent.BONUS == 0.3 and set(agent.PRIORS) == set(HeuristicAgent.PRIORS)


def test_heuristic_defaults_are_the_module_constants():
    from agents import heuristic as h
    for name in ("PRIORS", "EXPLORATORY", "NEVER_PARKED"):
        assert getattr(HeuristicAgent, name) == getattr(h, name)
    assert HeuristicAgent.EXPLORATION_WEIGHT is None and HeuristicAgent.ARM_PATIENCE is None


# Claude editor

FAKE_CLAUDE = r'''
import json, os, sys, time
from pathlib import Path
mode, feedback = sys.argv[1], Path(sys.argv[2])
prompt = sys.stdin.read()
assert os.environ["KAGGLE_AGENT_ROLE"] == "agent" and os.environ["KAGGLE_AGENT_NO_DOTENV"] == "1"
assert not [k for k in os.environ if k.startswith("KAGGLE_") and ("TOKEN" in k or "KEY" in k)]
assert "MY_PASSWORD" not in os.environ and os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "login"
assert "this one included: 4" in prompt and "PARENT PROCEDURE {x}" in prompt and feedback.as_posix() in prompt
assert (feedback / "source/agents/heuristic.py").exists()
if mode == "nologin":
    print(json.dumps({"is_error": True, "result": "Not logged in", "total_cost_usd": 0}))
    sys.exit(1)
Path("policy.py").write_text("class Policy: pass\n")
Path("memory.md").unlink()
Path("extra.py").write_text("print('hi')")
Path(".claude").mkdir()
Path(".claude/settings.json").write_text("{}")
if mode == "slow":
    time.sleep(60)
print(json.dumps({"result": "Hypothesis: x", "total_cost_usd": 0.12,
                  "usage": {"input_tokens": 5, "output_tokens": 7, "service_tier": "standard"}}))
'''


@pytest.fixture
def session(start, tmp_path, monkeypatch):
    script, child, feedback = tmp_path / "fake_claude.py", tmp_path / "child", tmp_path / "feedback"
    script.write_text(FAKE_CLAUDE)
    arc.copy_files(start, child)
    (child / "improve.md").write_text("PARENT PROCEDURE {x}")
    feedback.mkdir()
    monkeypatch.setenv("KAGGLE_API_TOKEN", "secret")
    monkeypatch.setenv("KAGGLE_KEY", "secret")
    monkeypatch.setenv("MY_PASSWORD", "secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "login")

    def run(mode, **options):
        editor = ClaudeEditor(command=[sys.executable, str(script), mode, str(feedback)], **options)
        return editor.edit(child, feedback, 4)
    run.child = child
    return run


def test_claude_session_keeps_only_the_three_files(session):
    info = session("ok")
    assert info["status"] == "ok" and info["cost"] == 0.12 and info["tokens"] == {"input_tokens": 5, "output_tokens": 7}
    assert info["summary"] == "Hypothesis: x"
    assert sorted(p.name for p in session.child.iterdir()) == sorted(arc.FILES)
    assert info["changed"] == ["policy.py"] and info["discarded"] == [".claude", "extra.py"]
    # It was deleted, so it is put back.
    assert (session.child / "memory.md").read_bytes() == (arc.START / "memory.md").read_bytes()


def test_claude_session_time_limit_and_login_failure(session):
    with pytest.raises(EditorError, match="Not logged in"):
        session("nologin")
    started = time.time()
    info = session("slow", timeout=4)
    assert info["status"] == "timeout" and time.time() - started < 30
    assert info["cost"] is None and info["cost_bound"] == 5.0       # unknown, so a cost limit assumes the most


def test_claude_command_has_no_shell_no_network_and_three_writable_files(home, tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "claude")
    editor = ClaudeEditor(model="opus")
    editor.cost_left = 1.5
    cmd = editor.argv(tmp_path)
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk" and cmd[cmd.index("--max-budget-usd") + 1] == "1.50"
    assert cmd[cmd.index("--tools") + 1] == "Read,Grep,Glob,Edit,Write"
    allowed = cmd[cmd.index("--allowedTools") + 1: cmd.index("--disallowedTools")]
    assert allowed == ["Edit(./policy.py)", "Edit(./improve.md)", "Edit(./memory.md)"]
    denied = cmd[cmd.index("--disallowedTools") + 1: cmd.index("--add-dir")]
    assert {"Bash", "PowerShell", "WebFetch", "WebSearch", "mcp__*"} <= set(denied)
    assert cmd[cmd.index("--add-dir") + 1:cmd.index("--model")] == [str(tmp_path.resolve())]
    assert {"--restricted", "--safe-mode", "--strict-mcp-config"} <= set(cmd) and "bypassPermissions" not in cmd


# Editor test

def _guided(gain_by_guide):
    """Writes a policy whose gain depends on the improve.md it was given, with a little spread between children."""
    count = {}

    def step(child):
        guide = (child / "improve.md").read_text(encoding="utf-8")
        count[guide] = count.get(guide, 0) + 1
        text = policy_text(gain_by_guide[guide] + 0.01 * (count[guide] % 3))
        (child / "policy.py").write_text(text, encoding="utf-8")
    return step


def test_editor_test_compares_children_of_the_same_parents(archive, fakes, home):
    def guide(text, bonus):
        def step(child):
            (child / "improve.md").write_text(text, encoding="utf-8")
            (child / "policy.py").write_text(policy_text(bonus), encoding="utf-8")
        return step
    loop.run(archive, Script(guide("good", 0.1), guide("bad", 0.02)), 2, home / "bench")
    before = snapshot_tree(archive.variants)
    editor = Script(_guided({"good": 0.3, "bad": 0.1}))
    out = loop.editor_test(archive, 1, 2, 3, home / "bench", editor=editor, children=2)
    assert out["verdict"] == "1 is the better editor" and out["pairs"] == 6 and out["difference"]["n"] == 6
    assert out["difference"]["mean"] == pytest.approx(0.2) and out["parents"] == [0, 2, 1]      # by score
    assert out["side_a"]["mean_gain"] > out["side_b"]["mean_gain"]
    assert editor.guides.count("good") == editor.guides.count("bad") == 6
    assert snapshot_tree(archive.variants) == before        # its children never join the archive
    few = loop.editor_test(archive, 1, 2, [0], home / "bench", children=5,
                           editor=Script(_guided({"good": 0.3, "bad": 0.1})))
    assert few["difference"]["low"] > 0 and "5 pairs are too few" in few["verdict"]
    same = loop.editor_test(archive, 1, 2, [0], home / "bench", children=6,
                            editor=Script(_guided({"good": 0.1, "bad": 0.1})))
    assert same["verdict"] == "no clear difference"
    broken = loop.editor_test(archive, 1, 2, [0], home / "bench", children=6,
                              editor=Script("import os\n" + policy_text()))
    assert broken["side_a"] == {"mean_child": pytest.approx(archive.get(0)["score"]), "mean_gain": 0.0, "failed": 6}
    assert broken["verdict"] == "no clear difference"
    # The editor gives up during the second pair: the first one still counts, half a pair does not.
    good = policy_text(0.2)
    cut = loop.editor_test(archive, 1, 2, [0], home / "bench", children=4,
                           editor=Script(good, good, good, EditorError("limit reached")))
    assert cut["pairs"] == 1 and "limit reached" in cut["stopped"] and "too few" in cut["verdict"]


# Adoption

def test_adopt_needs_a_clear_win_on_the_test_split(archive, fakes, home):
    loop.run(archive, Script(policy_text(0.1), policy_text(0.11), "import os\n" + policy_text()), 3, home / "bench")
    fakes.bench.offset["secret_a"] = 0.0
    real, noisy = fakes.bench.evaluate, {"secret_a": 0.5, "secret_b": -0.5}

    def spread(variant_dir, todo, *args):
        out = real(variant_dir, todo, *args)
        for r in out:
            r.score += noisy.get(r.task, 0.0) if Path(variant_dir).name == "1" else 0.0
        return out
    fakes.bench.evaluate = spread
    out = loop.adopt(archive, 1, home / "bench")
    assert not out["adopted"] and "not above zero" in out["reason"] and fakes.policy.installs == []
    assert out["test_split_uses"] == 1 and "used 1 time." in out["note"]
    fakes.bench.evaluate = real
    out = loop.adopt(archive, 1, home / "bench")
    assert out["adopted"] and out["test_split_uses"] == 2 and out["against"] == 0
    assert fakes.policy.installs == [0, 1]                  # the built-in first, so there is something to go back to
    assert loop.overview(archive)["live"] == 1
    with pytest.raises(loop.LoopError, match="same policy"):
        loop.adopt(archive, 1, home / "bench")
    with pytest.raises(loop.LoopError, match="cannot be adopted: failed screen"):
        loop.adopt(archive, 3, home / "bench")
    assert loop.adopt(archive, 2, home / "bench")["against"] == 1       # compared with what is live, not with the start
    assert loop.rollback(archive)["to"] == 1
    decisions = [json.loads(x) for x in (archive.root / "adoptions.jsonl").read_text().splitlines()]
    assert [d["event"] for d in decisions] == ["test split used", "refused", "test split used", "adopted",
                                               "test split used", "adopted", "rolled back"]
    assert {"low", "high", "mean"} <= set(decisions[1]["difference"])
    assert loop.show(archive, 1)["decisions"][0]["event"] == "test split used"


def test_adopt_refuses_a_benchmark_with_too_few_test_tasks(archive, fakes, home, monkeypatch):
    loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")
    few = [t for t in fakes.tasks.tasks("test")][:5]
    monkeypatch.setattr(fakes.tasks, "tasks", lambda split=None, seeds=(0,): few)
    with pytest.raises(loop.LoopError, match="at least 6 different test tasks"):
        loop.adopt(archive, 1, home / "bench")
    assert loop.test_uses(archive) == 0 and fakes.policy.installs == []      # refused before anyone looked


def test_an_interrupted_look_at_the_test_split_still_counts(archive, fakes, home):
    loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")
    fakes.bench.evaluate = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        loop.adopt(archive, 1, home / "bench")
    assert loop.test_uses(archive) == 1


# CLI

def test_cli(fakes, home):
    code, out = main.run(["evolve", "run", "--generations", "2", "--editor", "random", "--seed", "5"])
    assert code == 0 and out["result"]["variants"] == 3, out
    code, out = main.run(["evolve", "list"])
    assert [v["id"] for v in out["result"]["variants"]] == [0, 1, 2] and out["result"]["live"] == 0
    assert sum(v["parent_chance"] for v in out["result"]["variants"]) == pytest.approx(1, abs=0.001)
    code, out = main.run(["evolve", "show", "--id", "1"])
    assert code == 0 and {t["split"] for t in out["result"]["tasks"]} == {"search", "select"}
    code, out = main.run(["evolve", "adopt"])
    assert code == 1 and "--id" in out["error"]
    code, out = main.run(["evolve", "editor-test", "--a", "0", "--b", "1", "--parents", "1", "--children", "2",
                          "--editor", "random"])
    assert code == 0 and out["result"]["pairs"] == 2, out
    json.dumps(out, default=str)
    assert main.run(["evolve", "stop"])[1]["result"]["running"] is False


def test_policies_that_cannot_start_and_refused_proposals_reach_the_editor(archive, home, tmp_path):
    steps = Script(policy_text(0, "    NOSTART = 1\n"), policy_text(0, "    GREEDY = ONLYBAD = 1\n"),
                   "import os\n" + policy_text(), policy_text(0.1, "    GREEDY = 1\n"))
    out = loop.run(archive, steps, 4, home / "bench")
    assert out["stopped"] == "all generations done"
    assert [e["status"] for e in archive.list()[1:]] == [arc.FAILED_SMOKE, arc.FAILED_SMOKE, arc.FAILED_SCREEN, "ok"]
    assert "process ended" in archive.get(1)["reason"] and "needs a rule decision" in archive.get(2)["reason"]
    assert any("needs a rule decision" in text for text in archive.get(4)["refused"])
    text = (write_feedback(archive, 4, tmp_path / "feedback") / "failures.md").read_text(encoding="utf-8")
    assert "Proposals of variant 4 itself that were refused" in text
    assert "nothing run yet: needs a rule decision" in text
    assert "line 1: import of 'os' not allowed" in text and "name 'x' is not defined" in text


@pytest.mark.parametrize("action", ["adopt", "rollback"])
def test_headless_agents_cannot_change_the_live_policy(archive, fakes, home, monkeypatch, action):
    loop.run(archive, Script(policy_text(0.1)), 1, home / "bench")
    loop.adopt(archive, 1, home / "bench")
    before = snapshot_tree(archive.root)
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    code, out = main.run(["evolve", action, "--id", "1"])
    assert code == 1 and "reserved for the human" in out["error"] and snapshot_tree(archive.root) == before
    # The research sessions' own allow-list refuses it too, before main.py is even started.
    monkeypatch.setattr("shutil.which", lambda name: "claude")
    monkeypatch.setattr("agents.claude_research.build_brief", lambda ws: "brief")
    ws = Workspace("some-competition")
    denied = claude_command(ws, research_settings({}))
    denied = denied[denied.index("--disallowedTools") + 1:]
    assert any(d.endswith("main.py evolve*)") for d in denied)


def test_headless_agents_cannot_evolve(home, monkeypatch):
    assert "evolve" in DENIED_SUBCOMMANDS
    monkeypatch.setenv("KAGGLE_AGENT_ROLE", "agent")
    for action in ("init", "run", "adopt", "rollback", "stop", "list"):
        code, out = main.run(["evolve", action, "--id", "1"])
        assert code == 1 and "reserved for the human" in out["error"]
