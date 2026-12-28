"""The outer loop: pick a parent, let an editor write a child, screen and score it, add it to the archive.

Everything that decides what counts as better lives here or in the benchmark, outside the files an editor can change.
See docs/self-improvement.md.
"""
from __future__ import annotations

import ast
import importlib
import json
import logging
import math
import random
import shutil
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest import mock

from core.proc import PidLock, pid_alive
from evolution.archive import (FAILED_EVALUATION, FAILED_SCREEN, FAILED_SMOKE, FILES, OK, STOPPED, UNCHANGED,
                               Archive, ArchiveError, copy_files, file_hashes, mean, parent_weights)
from evolution.editor import Editor, EditorError, probe_contexts, settle, snapshot
from evolution.feedback import write_feedback
from tracking.db import utcnow

log = logging.getLogger("kaggle_agent.evolution")

SCREENING_TASKS = 2
# A child is dropped after the screening tasks only when it is this far behind its parent on every one of them. On this
# scale 1 is the whole distance from a default LightGBM to a strong solution. A child that stayed 0.3 behind would get
# under 5% of the parent's selection weight if the parent is at the top, so little is lost; anything closer is kept.
CLEARLY_WORSE = 0.3
MAX_FILE_BYTES = 64 * 1024
SMOKE_SECONDS = 60
MAX_REFUSED = 10
MAX_EDITOR_FAILURES = 3     # in a row: no login or no quota left, so more tries would not help
MIN_PAIRS = 6               # six pairs that all point the same way happen by luck 3% of the time
MIN_TEST_TASKS = 6          # the same, for adoption: a bootstrap over fewer tasks gives intervals that are too narrow
TEST_SEEDS = (0, 1, 2)      # versions of every test task, so that luck with one draw of the data counts for less
DAILY_COST = 10.0           # USD in any 24 hours that a continuous run spends on the claude editor unless told otherwise
WAIT_SECONDS = (900, 1800, 3600)    # a continuous run waits out a used-up plan or a lost login instead of ending
POLL_SECONDS = 5.0
TEST_TASK_GENERATIONS = 5   # what an editor is told in an editor test, where there is no real countdown


class LoopError(RuntimeError):
    pass


def _module(name: str) -> Any:
    """evolution.{tasks,bench,policy}, imported when first needed: listing the archive must not load the benchmark."""
    return importlib.import_module(f"evolution.{name}")


def _tasks() -> tuple[list[Any], list[Any]]:
    tasks = _module("tasks").tasks
    return tasks("search"), tasks("select")


def _key(replay: dict[str, Any]) -> tuple[str, int]:
    return replay["task"], replay.get("seed", 0)


def _dicts(replays: list[Any]) -> list[dict[str, Any]]:
    return [asdict(r) for r in replays]


# State shared by all commands

@contextmanager
def _exclusive(archive: Archive) -> Iterator[None]:
    """One evaluation at a time: two would distort each other's budgets and add variants side by side."""
    lock = PidLock(archive.root / "loop.lock")
    if not lock.acquire():
        raise LoopError(f"Another evolve command is running (PID {lock.owner()}). Stop it with `evolve stop`.")
    try:
        archive.clean()
        yield
    finally:
        shutil.rmtree(archive.root / "work", ignore_errors=True)
        lock.release()


def _append(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    record = {"at": utcnow(), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record


def _read_log(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        try:
            out.append(json.loads(line))
        except ValueError:      # the last line of a process that was killed while writing
            continue
    return out


def _check_benchmark(archive: Archive) -> None:
    """Scores are only comparable on the same tasks, so an archive belongs to the benchmark it was started with."""
    bench, (search, select) = _module("bench"), _tasks()
    current = {"tasks": [[t.name, t.split, t.seed, t.budget_seconds] for t in (*search, *select)],
               "version": bench.BENCH_VERSION, "scale": bench.scale()}
    path = archive.root / "benchmark.json"
    if not path.exists():
        path.write_text(json.dumps(current, indent=1), encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != current:
        raise LoopError(f"The benchmark changed since this archive was started, so its scores cannot be compared any "
                        f"more. Move {archive.root / 'variants'} and {path} away to start a new one.")


class _Budget:
    def __init__(self, max_hours: float | None, max_cost: float | None):
        self.started, self.max_hours, self.max_cost, self.cost = time.monotonic(), max_hours, max_cost, 0.0

    def spend(self, info: dict[str, Any]) -> None:
        """A session that died without reporting its cost counts as the most it was allowed to spend."""
        cost = info.get("cost")
        self.cost += float(cost if cost is not None else info.get("cost_bound") or 0.0)

    def reached(self) -> str | None:
        if self.max_hours is not None and time.monotonic() - self.started >= self.max_hours * 3600:
            return "time limit"
        return "cost limit" if self.max_cost is not None and self.cost >= self.max_cost else None

    def tell(self, editor: Any) -> None:
        if hasattr(editor, "cost_left"):
            editor.cost_left = None if self.max_cost is None else self.max_cost - self.cost


# Judging one child

def _same_code(a: Path, b: Path) -> bool:
    """Equal apart from comments and layout, so certain to behave the same. Policies that merely happen to propose the
    same are scored again, which costs little because the benchmark caches every experiment."""
    if a.read_bytes() == b.read_bytes():
        return True
    try:
        trees = [ast.parse(p.read_text(encoding="utf-8")) for p in (a, b)]
    except (SyntaxError, ValueError):
        return False
    for tree in trees:
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
                node.body = body[1:]
    return ast.dump(trees[0]) == ast.dump(trees[1])


def _file_problems(folder: Path) -> list[str]:
    problems = []
    for name in FILES:
        data = (folder / name).read_bytes()
        if len(data) > MAX_FILE_BYTES:
            problems.append(f"{name} has {len(data)} bytes, the limit is {MAX_FILE_BYTES}")
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(f"{name} is not UTF-8 text")
    return problems


def smoke_test(folder: Path) -> tuple[str | None, list[str]]:
    """Ask the policy for experiments in a few hand-made situations. Returns the problem (None when it works) and why
    single proposals were refused. A policy that cannot even be started is a variant that does not work."""
    from agents import heuristic
    from experiments.spec import normalize_spec
    policy_module, situation, refused = _module("policy"), "start", []
    try:
        # As in the benchmark: without neural nets, so the verdict is the same on every machine and nobody's GPU is probed.
        with mock.patch.object(heuristic, "neural_available", lambda: False), \
                policy_module.PolicyProcess(folder, timeout=SMOKE_SECONDS) as policy:
            for situation, ctx in probe_contexts().items():
                proposals = policy.propose(ctx, 4)
                dropped = list(getattr(policy, "dropped", []))
                refused += [f"{situation}: {text}" for text in dropped]
                if not proposals:
                    why = f": {'; '.join(dropped)}" if dropped else ""
                    return f"no usable proposal in the situation '{situation}'{why}"[:1500], refused
                for p in proposals:
                    normalize_spec(p.spec, ctx.task_type)
    except Exception as exc:
        return f"{type(exc).__name__} in the situation '{situation}': {exc}"[:1500], refused
    return None, list(dict.fromkeys(refused))[:MAX_REFUSED]


def _clearly_worse(child: list[dict[str, Any]], parent: list[dict[str, Any]]) -> str | None:
    scores = {_key(r): r["score"] for r in parent}
    if any(_key(r) not in scores or r["score"] > scores[_key(r)] - CLEARLY_WORSE for r in child):
        return None
    return "; ".join(f"{r['task']} {scores[_key(r)]:.3f} -> {r['score']:.3f}" for r in child)


def _judge(child: Path, parent: Path, parent_replays: list[dict[str, Any]], home: Path, workers: int,
           early_stop: bool = True) -> dict[str, Any]:
    """Screen, smoke test and score. Returns status, reason and replays for the archive."""
    if problems := _file_problems(child):
        return {"status": FAILED_SCREEN, "reason": "; ".join(problems)}
    if file_hashes(child) == file_hashes(parent):
        return {"status": UNCHANGED, "reason": "The editor changed nothing."}
    if _same_code(child / "policy.py", parent / "policy.py"):
        # A new improve.md or memory.md is a real variant: it changes what the next editor does.
        return {"status": OK, "replays": parent_replays,
                "reason": "Same policy as the parent, so its scores were copied."}
    if problems := _module("policy").screen_policy(child / "policy.py"):
        return {"status": FAILED_SCREEN, "reason": "; ".join(map(str, problems))[:1500]}
    problem, refused = smoke_test(child)
    if problem:
        return {"status": FAILED_SMOKE, "reason": problem}

    evaluate, (search, select) = _module("bench").evaluate, _tasks()
    hashes, first = file_hashes(child), search[:SCREENING_TASKS] if early_stop else []
    replays = _dicts(evaluate(child, first, home, workers)) if first else []
    if first and (worse := _clearly_worse(replays, parent_replays)):
        return {"status": STOPPED, "replays": replays, "reason":
                f"At least {CLEARLY_WORSE} behind its parent on each of the first {len(first)} search tasks: {worse}"}
    replays += _dicts(evaluate(child, [*search[len(first):], *select], home, workers))
    if file_hashes(child) != hashes:
        raise LoopError("The variant's files changed while it was being scored")
    if not all(math.isfinite(r["score"]) for r in replays):
        return {"status": FAILED_EVALUATION, "reason": "The benchmark returned a score that is not a number."}
    errors = sum(bool(r.get("error")) for r in replays)
    return {"status": OK, "replays": replays, "refused": refused,
            "reason": f"{errors} of {len(replays)} tasks ended with an error." if errors else ""}


def _score(replays: list[dict[str, Any]], split: str | None = None) -> float | None:
    return mean(r["score"] for r in replays if split in (None, r["split"]))


def _ensure_start(archive: Archive, home: Path, workers: int) -> None:
    archive.init()
    _check_benchmark(archive)
    if not archive.replays(0):
        log.info("scoring the starting policy")
        search, select = _tasks()
        archive.record_start(_dicts(_module("bench").evaluate(archive.path(0), [*search, *select], home, workers)))


def init(archive: Archive, home: Path, workers: int = 2) -> dict[str, Any]:
    """Create variant 0 and score it. `run` does this too when it is missing."""
    with _exclusive(archive):
        _ensure_start(archive, home, workers)
    return archive.get(0)


# The loop

def _new_child(source: Path, work: Path) -> tuple[Path, Path]:
    shutil.rmtree(work, ignore_errors=True)
    copy_files(source, work / "child")
    return work / "child", work / "feedback"


def _edit(editor: Editor, child: Path, feedback: Path, left: int, budget: _Budget) -> dict[str, Any]:
    budget.tell(editor)
    before = snapshot(child)
    try:
        info = editor.edit(child, feedback, left) or {}
    except EditorError as exc:
        budget.spend(exc.info)
        raise
    budget.spend(info)
    settle(child, before)       # whatever the editor claims, only the three files go on
    return info


def _generation(archive: Archive, editor: Editor, left: int, home: Path, workers: int, seed: int,
                budget: _Budget) -> dict[str, Any]:
    entries, started = archive.list(), time.time()
    weights = parent_weights(entries)
    if not any(weights):
        raise LoopError("No variant in the archive has a score to start from")
    # Seeded by the archive's size, so a resumed run goes on as if it had never stopped.
    parent = random.Random(f"{seed}/{len(entries)}").choices(entries, weights)[0]
    child, feedback = _new_child(archive.path(parent["id"]), archive.root / "work")
    write_feedback(archive, parent["id"], feedback)
    record: dict[str, Any] = {"parent": parent["id"], "editor": editor.name}
    try:
        info = _edit(editor, child, feedback, left, budget)
    except EditorError as exc:
        return {**record, "id": None, "status": "editor failed", "reason": str(exc), "cost": exc.info.get("cost"),
                "cost_bound": exc.info.get("cost_bound"),
                "seconds": round(time.time() - started, 1)}
    result = _judge(child, archive.path(parent["id"]), archive.replays(parent["id"]), home, workers)
    seconds = round(time.time() - started, 1)
    replays = result.get("replays") or []
    outcome = {"status": result["status"], "reason": result["reason"], "seconds": seconds, "cost": info.get("cost")}
    bound = {"cost_bound": info["cost_bound"]} if info.get("cost_bound") is not None else {}
    new_id = archive.add(child, parent=parent["id"], editor=editor.name, replays=replays or None,
                         tokens=info.get("tokens"), refused=result.get("refused", ()), **outcome)
    return {**record, "id": new_id, **outcome, **bound, "score": archive.get(new_id)["score"], "parent_score": parent["score"],
            "search": _score(replays, "search"), "select": _score(replays, "select"),
            "summary": str(info.get("summary") or "")[:500]}


def _spent_today(archive: Archive) -> float:
    """What the last 24 hours cost, read from the log so that a restart does not start a new allowance. A session that
    died without reporting its cost counts as the most it was allowed to spend."""
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    return sum(float(r["cost"] if r.get("cost") is not None else r.get("cost_bound") or 0.0)
               for r in _read_log(archive.root / "log.jsonl") if datetime.fromisoformat(r["at"]) >= since)


def _pause(stop: Path, budget: _Budget, done: Callable[[], bool]) -> None:
    """Wait until `done`, or until the run has to end anyway."""
    while not (stop.exists() or budget.reached() or done()):
        time.sleep(POLL_SECONDS)


def run(archive: Archive, editor: Editor, generations: int | None, home: Path, workers: int = 2, seed: int = 0, *,
        max_hours: float | None = None, max_cost: float | None = None, daily_cost: float = DAILY_COST) -> dict[str, Any]:
    """Add up to `generations` variants, or go on until stopped when that is None. Limits and the STOP file are checked
    between generations, because the edit has been paid for by then. Run it again to continue: the archive is the only
    state. A continuous run pauses at `daily_cost` and after editor failures; it never adopts anything itself."""
    continuous = generations is None
    done: list[dict[str, Any]] = []
    stop, failures, reason = archive.root / "STOP", 0, "all generations done"
    with _exclusive(archive):
        stop.unlink(missing_ok=True)
        budget = _Budget(max_hours, max_cost)
        try:
            _ensure_start(archive, home, workers)
            while continuous or len(done) < generations:
                if continuous and _spent_today(archive) >= daily_cost:
                    log.info("%.2f USD used in the last 24 hours: waiting", _spent_today(archive))
                    _pause(stop, budget, lambda: _spent_today(archive) < daily_cost)
                if stop.exists() or budget.reached():
                    reason = budget.reached() or "STOP file"
                    break
                left = TEST_TASK_GENERATIONS if continuous else generations - len(done)
                record = _generation(archive, editor, left, home, workers, seed, budget)
                done.append(_append(archive.root / "log.jsonl", record))
                log.info("variant %s from %s: %s %s", record["id"], record["parent"], record["status"],
                         "" if record.get("score") is None else
                         f"{record['score']:.4f} (parent {record['parent_score']:.4f})")
                failures = failures + 1 if record["id"] is None else 0
                if continuous and failures:
                    resume = time.monotonic() + WAIT_SECONDS[min(failures, len(WAIT_SECONDS)) - 1]
                    log.warning("the editor failed: %s. Trying again later", record["reason"])
                    _pause(stop, budget, lambda: time.monotonic() >= resume)
                elif failures >= MAX_EDITOR_FAILURES:
                    reason = f"the editor failed {failures} times in a row: {record['reason']}"
                    break
        except KeyboardInterrupt:
            reason = "interrupted"
        finally:
            stop.unlink(missing_ok=True)
    entries = [e for e in archive.list() if e["score"] is not None]
    best = max(entries, key=lambda e: e["score"], default=None)
    return {"stopped": reason, "generations": done, "cost": round(budget.cost, 4),
            "hours": round((time.monotonic() - budget.started) / 3600, 3), "variants": len(archive.ids()),
            "best": {k: best[k] for k in ("id", "score", "scores", "generation")} if best else None}


def stop(archive: Archive) -> dict[str, Any]:
    running = PidLock(archive.root / "loop.lock").owner()
    if not pid_alive(running):
        return {"running": False, "note": "No evolve command is running."}
    (archive.root / "STOP").write_text(utcnow())
    return {"running": True, "pid": running, "note": "The run stops after the current generation."}


# Is one improvement procedure better than another?

def pick_parents(archive: Archive, count: int) -> list[int]:
    """Spread over the score range: an editor that only helps weak variants, or only strong ones, should show."""
    scored = sorted((e for e in archive.list() if e["score"] is not None), key=lambda e: e["score"])
    if count < 1 or not scored:
        raise LoopError("An editor test needs at least one scored parent")
    last = len(scored) - 1
    places = [round(i * last / (count - 1)) for i in range(count)] if count > 1 else [last]
    return [scored[i]["id"] for i in dict.fromkeys(places)]


def editor_test(archive: Archive, a: int, b: int, parents: int | list[int], home: Path, workers: int = 2, *,
                editor: Editor, children: int = 3, max_hours: float | None = None,
                max_cost: float | None = None) -> dict[str, Any]:
    """Give variant a's and b's improve.md the same parents and compare what the same editor makes of them.

    The unit of comparison is one child (its mean over all search and select tasks), paired by parent. Tasks of one
    child are not independent, so counting them as separate samples would make the interval too narrow. A child that
    fails the screen or the smoke test counts as its parent: the archive would simply go on without it. The children
    are kept out of the archive, where they would change what the loop does next."""
    if a == b:
        raise LoopError("--a and --b must be different variants")
    Replay, pairs, stopped, budget = _module("bench").Replay, [], None, _Budget(max_hours, max_cost)
    with _exclusive(archive):
        _check_benchmark(archive)
        chosen = pick_parents(archive, parents) if isinstance(parents, int) else list(parents)
        base = {p: archive.get(p) for p in chosen}
        if missing := [p for p, e in base.items() if e["score"] is None]:
            raise LoopError(f"Variants {missing} have no score and cannot be parents")
        guides = {side: (archive.path(v) / "improve.md").read_bytes() for side, v in (("a", a), ("b", b))}
        out = archive.root / "editor_tests" / f"{a}-vs-{b}-{time.strftime('%Y%m%d-%H%M%S')}"
        for n in range(children):               # every parent once before any parent twice, so a stop leaves balance
            for parent in chosen:
                if stopped := budget.reached():
                    break
                pair: dict[str, Any] = {"parent": parent, "child": n, "parent_score": base[parent]["score"]}
                # Alternate who goes first, so a limit or a change over the day does not favour one side.
                try:
                    for side in ("a", "b") if (n + len(pairs)) % 2 == 0 else ("b", "a"):
                        pair[side] = _test_child(archive, parent, guides[side], editor, budget, home, workers,
                                                 out / f"parent{parent}-child{n}-{side}")
                except EditorError as exc:      # its quota ran out, say: report the pairs that are complete
                    stopped = f"the editor failed: {exc}"
                    break
                pairs.append(_append(out / "pairs.jsonl", pair))
            if stopped:
                break
    if not pairs:
        raise LoopError(f"No pair was finished ({stopped})")
    sides = {side: [Replay(f"parent{p['parent']}-child{p['child']}", "editor-test", p[side]["score"], {}, [], None)
                    for p in pairs] for side in ("a", "b")}
    result = _module("bench").compare(sides["a"], sides["b"])
    low, high = result["low"], result["high"]
    verdict = "no clear difference"
    if len(pairs) < MIN_PAIRS:      # the bootstrap interval of one pair is a single point, which excludes 0 for free
        verdict += f": {len(pairs)} pairs are too few, at least {MIN_PAIRS} are needed"
    elif low > 0 or high < 0:
        verdict = f"{a if low > 0 else b} is the better editor"

    def side_summary(side: str) -> dict[str, Any]:
        return {"mean_child": mean(p[side]["score"] for p in pairs),
                "mean_gain": mean(p[side]["score"] - p["parent_score"] for p in pairs),
                "failed": sum(p[side]["status"] != OK for p in pairs)}
    report = {"a": a, "b": b, "editor": editor.name, "parents": chosen, "pairs": len(pairs), "difference": result,
              "verdict": verdict, "side_a": side_summary("a"), "side_b": side_summary("b"), "stopped": stopped,
              "cost": round(budget.cost, 4), "folder": str(out)}
    return _append(archive.root / "editor_tests.jsonl", report)


def _test_child(archive: Archive, parent: int, guide: bytes, editor: Editor, budget: _Budget, home: Path, workers: int,
                keep: Path) -> dict[str, Any]:
    child, feedback = _new_child(archive.path(parent), archive.root / "work")
    (child / "improve.md").write_bytes(guide)
    write_feedback(archive, parent, feedback)
    info = _edit(editor, child, feedback, TEST_TASK_GENERATIONS, budget)
    copy_files(child, keep)
    result = _judge(child, archive.path(parent), archive.replays(parent), home, workers, early_stop=False)
    score = _score(result["replays"]) if result["status"] == OK else archive.get(parent)["score"]
    return {"status": result["status"], "reason": result["reason"], "score": score, "cost": info.get("cost")}


# Adoption: the only place the test split is used

def _adoption_log(archive: Archive) -> Path:
    return archive.root / "adoptions.jsonl"


def test_uses(archive: Archive) -> int:
    return sum(r["event"] == "test split used" for r in _read_log(_adoption_log(archive)))


def _live(archive: Archive) -> tuple[int | None, Path]:
    """The policy that competitions with `agent: {type: evolved}` get now: id and files. Variant 0, which is the
    built-in strategy, when none was adopted or the live files were changed, because that is what they fall back to."""
    policy = _module("policy")
    live = policy.live_dir()
    try:
        pin = json.loads((live / "live.json").read_text(encoding="utf-8"))
        if policy.digest(live) == pin["sha256"]:
            return pin.get("id"), live
    except (OSError, ValueError, KeyError):
        pass
    return 0, archive.path(0)


def adopt(archive: Archive, variant_id: int, home: Path, workers: int = 2) -> dict[str, Any]:
    """Put a variant into use if it beats the current policy on tasks nothing else has ever looked at."""
    tasks = _module("tasks").tasks("test", TEST_SEEDS)
    names = {t.name for t in tasks}
    if len(names) < MIN_TEST_TASKS:
        raise LoopError(f"Adoption needs at least {MIN_TEST_TASKS} different test tasks and the benchmark has "
                        f"{len(names)}. A win on so few could easily be luck")
    with _exclusive(archive):
        entry, (current, current_dir) = archive.get(variant_id), _live(archive)
        if entry["score"] is None:
            raise LoopError(f"Variant {variant_id} cannot be adopted: {entry['status']} {entry['reason']}".strip())
        if _same_code(archive.path(variant_id) / "policy.py", current_dir / "policy.py"):
            raise LoopError(f"Variant {variant_id} has the same policy as the current one (variant {current})")
        # Counted before the scores exist: a look that was interrupted is still a look.
        _append(_adoption_log(archive), {"event": "test split used", "id": variant_id, "against": current})
        bench = _module("bench")
        new = bench.evaluate(archive.path(variant_id), tasks, home, workers)
        old = bench.evaluate(current_dir, tasks, home, workers)
        result = bench.compare(new, old)
        better = result["low"] > 0          # also False when the interval is not a number
        uses = test_uses(archive)
        if better:
            policy = _module("policy")
            try:
                if not policy.live_dir().exists():      # so that a rollback of the first adoption has somewhere to go
                    policy.install(archive.path(0), {"id": 0})
                policy.install(archive.path(variant_id), {"id": variant_id})
            except Exception as exc:
                _append(_adoption_log(archive), {"event": "install failed", "id": variant_id, "error": str(exc)[:500],
                                                 "difference": result})
                raise
        report = {"event": "adopted" if better else "refused", "id": variant_id, "against": current,
                  "difference": result,
                  "mean_new": mean(r.score for r in new), "mean_current": mean(r.score for r in old),
                  "test_split_uses": uses}
        _append(_adoption_log(archive), report)
    note = (f"The test split has now been used {uses} time{'s' if uses != 1 else ''}. "
            "Every look makes it less of a test, so treat a narrow win after many looks as luck.")
    reason = "the 95% interval of the difference is above zero" if better else \
        "the 95% interval of the difference is not above zero, so the current policy stays"
    return {**report, "adopted": better, "reason": reason, "note": note}


def rollback(archive: Archive) -> dict[str, Any]:
    """Undo the last adoption. Doing it twice undoes the rollback."""
    before = _live(archive)[0]
    pin = _module("policy").rollback()
    return _append(_adoption_log(archive), {"event": "rolled back", "id": before, "to": pin.get("id")})


# For people: everything, select tasks included

def overview(archive: Archive) -> dict[str, Any]:
    fields = ("id", "parent", "generation", "editor", "status", "score", "scores", "seconds", "cost", "reason")
    entries, running = archive.list(), PidLock(archive.root / "loop.lock").owner()
    weights = parent_weights(entries)
    total = sum(weights) or 1.0
    return {"variants": [{**{k: e[k] for k in fields}, "parent_chance": round(w / total, 4)}
                         for e, w in zip(entries, weights)],
            "live": _live(archive)[0] if entries else None, "test_split_uses": test_uses(archive),
            "running_pid": running if pid_alive(running) else None}


def show(archive: Archive, variant_id: int) -> dict[str, Any]:
    entry, before = archive.get(variant_id), {}
    if entry["parent"] is not None:
        before = {_key(r): r["score"] for r in archive.replays(entry["parent"])}
    tasks = [{"task": r["task"], "split": r["split"], "seed": r.get("seed", 0), "score": r["score"],
              "parent_score": before.get(_key(r)), "error": r.get("error")} for r in archive.replays(variant_id)]
    return {**entry, "tasks": tasks, "path": str(archive.path(variant_id)),
            "decisions": [r for r in _read_log(_adoption_log(archive)) if r.get("id") == variant_id]}
