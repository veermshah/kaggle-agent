"""Who writes the next variant: a headless Claude Code session, or random changes to the constants (the baseline).

An editor gets a copy of the parent's three files and a feedback directory, and changes the copy in place. Nothing it
returns is trusted: the loop screens, tests and scores the result.
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Protocol

from agents.base import ResearchContext
from core.proc import kill_tree
from core.settings import PROJECT_ROOT, load_settings
from evolution.archive import FILES
from experiments.sandbox import SECRET_ENV

# What a policy builds on. The session gets copies, so it needs no access to the repository itself.
SOURCES = ("agents/heuristic.py", "agents/base.py", "experiments/features.py", "experiments/spec.py",
           "models/tabular.py")
TOOLS = ("Read", "Grep", "Glob", "Edit", "Write")
DENIED_TOOLS = ("Bash", "PowerShell", "WebFetch", "WebSearch", "Agent", "Task", "NotebookEdit", "mcp__*")
LOGIN_ENV = re.compile(r"^(ANTHROPIC_|CLAUDE)", re.I)       # how the claude CLI logs in
CLOUD_ENV = {"CLAUDE_CODE_USE_BEDROCK": "AWS_", "CLAUDE_CODE_USE_VERTEX": "GOOGLE_",
             "CLAUDE_CODE_USE_FOUNDRY": "AZURE_"}

FRAME = """You improve the research strategy of an autonomous Kaggle agent. The current directory holds one
version of it:

- `policy.py`: `class Policy(HeuristicAgent)`. `propose(ctx, n)` looks at the competition and at all results so far and
  returns the next n experiments as `Proposal(spec, hypothesis, arm)`.
- `improve.md`: the procedure for writing the next version. It is included below, and you may rewrite it: it guides the
  next editor. Change it when the procedure, not the policy, is what holds progress back.
- `memory.md`: what this line of versions has learned.

Your job: write the next version by editing these files in place.

How it is scored: on small tabular competitions with a hidden test set the policy gets a time budget. Experiments run
one after the other and use it up. The model with the best cross-validation score is scored at 25%, 50% and 100% of the
budget (0 = default LightGBM, 1 = a strong reference), and the task score is the mean of the three. So good early
choices count as much as the final result, and slow experiments cost real score. Real competitions are the final goal.

Read:
- `{feedback}`: results. Start with its README.md.
- `{sources}`: copies of the code a policy builds on (heuristic.py, base.py, features.py, spec.py, tabular.py).

Limits:
- Only policy.py, improve.md and memory.md in the current directory count. Any other file is thrown away.
- You cannot run anything. Every version goes through a static screen and a smoke test first, and one that fails is
  lost. policy.py must define `class Policy(HeuristicAgent)` and be deterministic. No files, network, processes,
  environment or dynamic code. {imports}
- Specs are checked by `normalize_spec`. Not available to a policy: `custom:` features, `outside` predictions and
  anything with `requires`.
- Do not write rules for single benchmark tasks. Hidden tasks decide what is kept.

Generations left in this run, this one included: {left}

The procedure to follow (improve.md of the parent):

<improve_md>
{improve}
</improve_md>

Finish with two or three lines: the hypothesis, the change, and which numbers should move."""


def allowed_imports() -> str:
    """The screen's own list, so the prompt cannot promise something the screen refuses."""
    try:
        table = importlib.import_module("evolution.policy_screen").IMPORTABLE
    except (ImportError, AttributeError):
        return "Import only what heuristic.py imports, or plain standard-library maths and containers."
    lines = [f"  {module}: {' '.join(sorted(names))}" for module, names in table.items()]
    return "Imports belong at the top, and only these names may be used:\n" + "\n".join(lines)


class EditorError(RuntimeError):
    """The editor itself did not work (no login, no CLI, limit reached), which says nothing about the parent."""

    def __init__(self, message: str, info: dict[str, Any] | None = None):
        super().__init__(message)
        self.info = info or {}


class Editor(Protocol):
    name: str

    def edit(self, child_dir: Path, feedback_dir: Path, generations_left: int) -> dict[str, Any]: ...


def snapshot(child_dir: Path, files: tuple[str, ...] = FILES) -> dict[str, bytes]:
    return {name: (child_dir / name).read_bytes() for name in files}


def settle(child_dir: Path, before: dict[str, bytes]) -> dict[str, list[str]]:
    """Throw away everything but the files of `before`, and put back one that was deleted or replaced by something else."""
    discarded = []
    for path in sorted(child_dir.iterdir()):
        link = path.is_symlink()
        if path.name in before and path.is_file() and not link:
            continue
        discarded.append(path.name)
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() and not link else path.unlink()
    for name, content in before.items():
        if not (child_dir / name).exists():
            (child_dir / name).write_bytes(content)
    changed = [name for name, content in before.items() if (child_dir / name).read_bytes() != content]
    return {"changed": changed, "discarded": discarded}


# Claude

def session_env() -> dict[str, str]:
    """This process's environment without credentials, except those the claude CLI logs in with."""
    keep = tuple(prefix for flag, prefix in CLOUD_ENV.items() if os.environ.get(flag))
    env = {k: v for k, v in os.environ.items()
           if LOGIN_ENV.search(k) or (keep and k.upper().startswith(keep))
           or not (SECRET_ENV.search(k) or k.upper().startswith("KAGGLE_USERNAME"))}
    return {**env, "KAGGLE_AGENT_ROLE": "agent", "KAGGLE_AGENT_NO_DOTENV": "1"}


class ClaudeEditor:
    """A headless `claude -p` session per variant.

    It can read its working directories (the child and the feedback directory, which also gets the source copies) and
    write the three files. --restricted removes the tools that run code or fetch pages, keeps file tools inside those
    directories and ignores settings files; --safe-mode leaves out CLAUDE.md, hooks, plugins and skills, which would
    otherwise change what an editor does from one machine to the next. Edit rules cover the Write tool too."""
    name = "claude"
    files, sources = FILES, SOURCES

    def __init__(self, model: str | None = None, timeout: float = 1800, session_cost: float = 5.0,
                 command: list[str] | None = None):
        self.model, self.timeout, self.command = model, timeout, command
        self.session_cost = session_cost            # USD, as reported by the CLI
        self.cost_left: float | None = None         # set by the loop when the run has a cost limit

    def cost_cap(self) -> float:
        return self.session_cost if self.cost_left is None else max(0.01, min(self.session_cost, self.cost_left))

    def argv(self, feedback_dir: Path) -> list[str]:
        exe = shutil.which("claude")
        if not exe:
            raise EditorError("The `claude` CLI was not found on PATH. Install Claude Code first.")
        cmd = [exe, "-p", "--permission-mode", "dontAsk", "--restricted", "--safe-mode", "--strict-mcp-config",
               "--no-session-persistence", "--output-format", "json", "--max-budget-usd", f"{self.cost_cap():.2f}",
               "--tools", ",".join(TOOLS), "--allowedTools", *(f"Edit(./{name})" for name in self.files),
               "--disallowedTools", *DENIED_TOOLS, "--add-dir", str(feedback_dir.resolve())]
        return cmd + (["--model", self.model] if self.model else [])

    def prompt(self, child_dir: Path, feedback_dir: Path, generations_left: int) -> str:
        feedback = feedback_dir.resolve()
        return FRAME.format(feedback=feedback.as_posix(), sources=(feedback / "source").as_posix(),
                            left=generations_left, imports=allowed_imports(),
                            improve=(child_dir / "improve.md").read_text(encoding="utf-8"))

    def edit(self, child_dir: Path, feedback_dir: Path, generations_left: int) -> dict[str, Any]:
        for source in self.sources:
            target = feedback_dir / "source" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(PROJECT_ROOT / source, target)
        before = snapshot(child_dir, self.files)
        cmd = list(self.command) if self.command else self.argv(feedback_dir)
        # The prompt goes through stdin: improve.md can outgrow the length limit of a Windows command line.
        status, stdout, stderr = self._session(cmd, child_dir, self.prompt(child_dir, feedback_dir, generations_left))
        info: dict[str, Any] = {"summary": stdout[-2000:], "cost": None, "tokens": None}
        try:
            reply = json.loads(stdout)
            usage = reply.get("usage") or {}
            tokens = {k: v for k, v in usage.items() if k.endswith("_tokens") and isinstance(v, int)}
            info = {"summary": str(reply.get("result") or "")[-2000:], "cost": reply.get("total_cost_usd"),
                    "tokens": tokens or None}
            if status == "ok" and reply.get("is_error"):
                status = f"error: {reply.get('subtype') or 'unknown'}"
        except (ValueError, AttributeError):
            pass
        if info["cost"] is None:
            info["cost_bound"] = self.cost_cap()    # unknown, so a cost limit has to assume the worst
        info.update(settle(child_dir, before), status=status)
        if status != "ok" and not info["changed"]:
            raise EditorError(f"claude session: {status}. {(stderr or info['summary'])[-500:].strip()}", info)
        return info

    def _session(self, cmd: list[str], cwd: Path, prompt: str) -> tuple[str, str, str]:
        proc = subprocess.Popen(cmd, cwd=cwd, env=session_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        try:
            stdout, stderr = proc.communicate(prompt, timeout=self.timeout)
            return "ok" if proc.returncode == 0 else f"exit {proc.returncode}", stdout, stderr
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            stdout, stderr = proc.communicate()
            return "timeout", stdout or "", stderr or ""
        except BaseException:                       # Ctrl+C must not leave a session running
            kill_tree(proc.pid)
            raise


# Random

MARK = "# Random changes to the constants, written by RandomEditor. The next one replaces everything below."
ORDER = ("_neighbour", "_subset", "_retune", "_bigger_bag")


def _exp(i: int, model: str, cv: float, arm: str, kind: str = "train", **extra: Any) -> dict[str, Any]:
    return {"id": i, "kind": kind, "model": model, "status": "succeeded", "fingerprint": f"probe{i}", "arm": arm,
            "parent_id": None, "hypothesis": "h", "features": [], "feature_params": {}, "target_transform": "none",
            "seed": 42, "spec_params": {},
            "params": {"learning_rate": 0.05, "num_leaves": 31} if model == "lgbm" else {},
            "members": None, "method": None, "calibrate": None, "n_seeds": 1, "use_original": False, "cv_score": cv,
            "cv_std": 0.01, "train_seconds": 20.0 + 10 * i, "improved": False, "best_before": None,
            "proposed_by": "probe", "error": None, "top_features": ["num_0", "num_1", "cat_a"],
            "finished_at": f"2026-01-01T00:{i:02d}:00",
            **extra}


def probe_contexts() -> dict[str, ResearchContext]:
    """Hand-made situations every policy must handle: nothing run yet, baselines done, failures, and a run that is
    well under way with some approaches going nowhere. For the smoke test and for telling two policies apart."""
    loop = dict(load_settings()["loop"])

    def context(experiments: list[dict[str, Any]], **fields: Any) -> ResearchContext:
        minimize = fields.get("direction") == "minimize"
        done = sorted((e for e in experiments if e["status"] == "succeeded"), key=lambda e: e["cv_score"],
                      reverse=not minimize)
        by_family: dict[str, dict[str, Any]] = {}
        for e in done:
            if e["kind"] != "ensemble":
                by_family.setdefault(e["model"], e)
        return ResearchContext(**{**dict(
            competition="probe", task_type="binary", metric="roc_auc", direction="maximize", n_train_rows=4000,
            n_features=8, column_types={"numeric": 5, "categorical": 3}, has_datetime=False, has_text=False,
            target_stats={},
            validation={"strategy": "stratified", "n_splits": 5, "holdout_fraction": 0.0, "version": 1},
            experiments=experiments, best=done[0] if done else None, best_by_family=by_family, queued=0, running=0,
            loop=loop, cardinality={"num_0": 700, "num_1": 40, "cat_a": 5, "cat_b": 12}), **fields})

    baselines = [_exp(i, m, cv, f"baseline:{m}", improved=i == 1) for i, (m, cv) in enumerate(
        [("lgbm", 0.86), ("xgb", 0.855), ("catboost", 0.862), ("linear", 0.80), ("extratrees", 0.84),
         ("rf", 0.845)], 1)]
    failed = _exp(7, "catboost", 0.0, "tune:catboost", "tune", status="failed", cv_score=None, error="out of memory")
    later = [*baselines, failed, _exp(8, "catboost", 0.864, "tune:catboost", "tune", improved=True),
             _exp(9, "catboost", 0.863, "features:catboost:row_stats", features=["row_stats"]),
             _exp(10, "catboost", 0.861, "te:catboost:pairs", features=["te_pairs"]),
             _exp(11, "catboost", 0.860, "te:catboost:exact", feature_params={"te_columns": ["num_0"]}),
             _exp(12, "ensemble", 0.868, "ensemble:hill_climb_signed", "ensemble", improved=True)]
    errors = [{**e, "cv_score": round(1 - e["cv_score"], 6)} for e in baselines]
    return {"nothing run yet": context([]), "baselines done": context(baselines), "well under way": context(later),
            "regression": context(errors, task_type="regression", metric="rmse", direction="minimize",
                                  target_stats={"non_negative": True, "skew": 2.1})}


def _behaviour(tweaks: dict[str, Any], contexts: dict[str, ResearchContext]) -> list[Any]:
    from agents.heuristic import HeuristicAgent
    agent = type("Probe", (HeuristicAgent,), _attributes(tweaks))(["num_0", "num_1"])
    return [[(p.arm, p.spec) for p in agent.propose(ctx, 6)] for ctx in contexts.values()]


def _attributes(tweaks: dict[str, Any]) -> dict[str, Any]:
    from agents.heuristic import HeuristicAgent
    return {**tweaks, "PRIORS": {**HeuristicAgent.PRIORS, **tweaks.get("PRIORS", {})}}


class RandomEditor:
    """Small random changes to the strategy's constants and no thinking at all. An LLM editor that does not beat this
    is not worth its cost. It leaves improve.md alone."""
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed, self.calls = seed, 0

    def edit(self, child_dir: Path, feedback_dir: Path, generations_left: int) -> dict[str, Any]:
        self.calls += 1
        table = feedback_dir / "archive.md"     # part of the seed, so a resumed run does not repeat its first changes
        rng = random.Random(f"{self.seed}/{self.calls}/{table.read_text(encoding='utf-8') if table.exists() else ''}")
        path = child_dir / "policy.py"
        code, old = self._split(path.read_text(encoding="utf-8"))
        contexts = probe_contexts()
        now = _behaviour(old, contexts)
        for _ in range(50):
            tweaks, notes = self._change(old, rng)
            if _behaviour(tweaks, contexts) != now:
                break
        path.write_text(f"{code.rstrip()}\n\n\n{MARK}\nTWEAKS = {tweaks!r}\n\n\n{self._subclass(tweaks)}",
                        encoding="utf-8", newline="\n")
        with open(child_dir / "memory.md", "a", encoding="utf-8", newline="\n") as f:
            f.write(f"\n- Random change: {'; '.join(notes)}\n")
        return {"status": "ok", "summary": "; ".join(notes), "cost": 0.0, "tokens": None}

    @staticmethod
    def _split(text: str) -> tuple[str, dict[str, Any]]:
        code, _, block = text.partition(MARK)
        found = re.search(r"^TWEAKS = (.*)$", block, re.M)
        try:
            return code, ast.literal_eval(found.group(1)) if found else {}
        except (ValueError, SyntaxError):       # someone rewrote the block: keep it as code and add a new one
            return text.replace(MARK, "# Earlier random changes"), {}

    @staticmethod
    def _subclass(tweaks: dict[str, Any]) -> str:
        lines = ["class Policy(Policy):"]
        for name in tweaks:
            value = f'{{**Policy.PRIORS, **TWEAKS["{name}"]}}' if name == "PRIORS" else f'TWEAKS["{name}"]'
            lines.append(f"    {name} = {value}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _change(old: dict[str, Any], rng: random.Random) -> tuple[dict[str, Any], list[str]]:
        from agents.heuristic import HeuristicAgent
        new, notes = {**old, "PRIORS": dict(old.get("PRIORS", {}))}, []
        loop = load_settings()["loop"]

        def scaled(value: float) -> float:
            return float(f"{max(value, 0.01) * rng.choice((0.4, 0.6, 1.6, 2.5)):.3g}")

        for knob in rng.sample(("PRIORS", "EXPLORATION_WEIGHT", "COST_WEIGHT", "ARM_PATIENCE", "REFINEMENTS"),
                               rng.choice((1, 1, 2, 3))):
            if knob == "PRIORS":
                for arm in rng.sample(sorted(HeuristicAgent.PRIORS), 2):
                    before = new["PRIORS"].get(arm, HeuristicAgent.PRIORS[arm])
                    step = rng.choice((-1, 1)) * rng.uniform(0.15, 0.6)
                    new["PRIORS"][arm] = round(min(2.0, max(0.0, before + step)), 2)
                    notes.append(f"PRIORS[{arm}] {before} -> {new['PRIORS'][arm]}")
                continue
            before = old.get(knob, getattr(HeuristicAgent, knob))
            if knob == "EXPLORATION_WEIGHT":
                before = float(loop["exploration_weight"]) if before is None else before
                new[knob] = scaled(before)
            elif knob == "COST_WEIGHT":
                new[knob] = scaled(before)
            elif knob == "ARM_PATIENCE":
                before = int(loop["arm_patience"]) if before is None else before
                new[knob] = rng.choice([p for p in (before - 1, before + 1, before + 2) if 1 <= p <= 8])
            else:
                order = list(before)
                order[rng.randrange(len(order))] = rng.choice(ORDER)
                rng.shuffle(order)
                new[knob] = tuple(order)
            notes.append(f"{knob} {before} -> {new[knob]}")
        if not new["PRIORS"]:
            del new["PRIORS"]
        return new, notes
