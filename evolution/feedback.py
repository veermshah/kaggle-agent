"""What an editor gets to read before it writes the next variant.

The rule that keeps the benchmark honest: search tasks in full, select tasks only as one mean per variant, test tasks
not at all. Everything an editor sees is written here, so this file is the only place that rule can break.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

from evolution.archive import FAILED_EVALUATION, FAILED_SCREEN, FAILED_SMOKE, FILES, STOPPED, UNCHANGED, Archive

MAX_DIFF_LINES = 150
RECENT_FAILURES = 12
README = """# Feedback for the next variant

- `archive.md`: every variant so far, with its mean score on the search tasks and on the hidden select tasks.
- `history.md`: how the parent came to be: what each step changed and what it did to each search task.
- `experiments/<task>.jsonl`: what the parent did on each search task. The first line has the task's score, the score at
  25%, 50% and 100% of the time budget (0 = default LightGBM, 1 = a strong reference) and any error. Every further line
  is one experiment, in the order they ran.
- `failures.md`: recent variants that did not make it, and why; also what went wrong in the parent itself.

Select tasks decide which variants live on. You only ever see their mean, so a rule that fits single search tasks loses.
"""


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "/")[:200]


def _search(archive: Archive, variant_id: int) -> dict[str, dict[str, Any]]:
    """Replays of the search tasks by name; a task drawn with several seeds gets one name per seed."""
    return {r["task"] + (f"-seed{r['seed']}" if r.get("seed") else ""): r
            for r in archive.replays(variant_id) if r["split"] == "search"}


def _diff(archive: Archive, old: int, new: int) -> str:
    parts = []
    for name in FILES:
        a, b = ((archive.variants / str(i) / name).read_text(encoding="utf-8", errors="replace").splitlines()
                for i in (old, new))
        lines = list(difflib.unified_diff(a, b, f"{old}/{name}", f"{new}/{name}", lineterm="", n=2))
        if len(lines) > MAX_DIFF_LINES:
            lines = lines[:MAX_DIFF_LINES] + [f"... {len(lines) - MAX_DIFF_LINES} more lines"]
        parts += lines
    return "````diff\n" + "\n".join(parts) + "\n````" if parts else "No file changed."


def _archive_table(archive: Archive) -> str:
    rows = ["# All variants", "", "| id | parent | generation | editor | status | search mean | select mean |",
            "|---|---|---|---|---|---|---|"]
    for e in archive.list():
        parent = "-" if e["parent"] is None else e["parent"]
        rows.append(f"| {e['id']} | {parent} | {e['generation']} | {e['editor']} | {e['status']} | "
                    f"{_num(e['scores'].get('search'))} | {_num(e['scores'].get('select'))} |")
    return "\n".join(rows) + "\n\nThe search mean of a variant that was stopped early covers its first tasks only.\n"


def _history(archive: Archive, parent_id: int) -> str:
    lineage = archive.lineage(parent_id)
    out = [f"# How variant {parent_id} came to be", "",
           f"Lineage: {' -> '.join(str(e['id']) for e in lineage)}. Variant 0 is the built-in strategy."]
    for before, after in zip(lineage, lineage[1:]):
        old, new = _search(archive, before["id"]), _search(archive, after["id"])
        out += ["", f"## {before['id']} -> {after['id']} ({after['editor']})", "",
                f"Search mean {_num(before['scores'].get('search'))} -> {_num(after['scores'].get('search'))}, "
                f"select mean {_num(before['scores'].get('select'))} -> {_num(after['scores'].get('select'))}", "",
                "| search task | before | after | change |", "|---|---|---|---|"]
        for task in new:
            a, b = old[task]["score"] if task in old else None, new[task]["score"]
            out.append(f"| {task} | {_num(a)} | {_num(b)} | {'-' if a is None else f'{b - a:+.4f}'} |")
        out += ["", _diff(archive, before["id"], after["id"])]
    return "\n".join(out) + "\n"


def _failures(archive: Archive, parent_id: int) -> str:
    failed = [e for e in archive.list()
              if e["status"] in (FAILED_SCREEN, FAILED_SMOKE, FAILED_EVALUATION, STOPPED, UNCHANGED)]
    # Children of this parent first: they are the ideas most likely to be tried again.
    failed.sort(key=lambda e: (e["parent"] == parent_id, e["id"]), reverse=True)
    out = ["# Recent failures", ""]
    for e in failed[:RECENT_FAILURES]:
        out += [f"## Variant {e['id']} (from {e['parent']}, {e['editor']}): {e['status']}", "", e["reason"] or "-", "",
                _diff(archive, e["parent"], e["id"]), ""]
    if refused := archive.get(parent_id).get("refused"):
        out += [f"## Proposals of variant {parent_id} itself that were refused", "",
                "They cost a slot each time, so fix or drop them.", "", *(f"- {_cell(text)}" for text in refused), ""]
    errors = [f"- `{task}`: {_cell(r['error'])}" for task, r in _search(archive, parent_id).items() if r.get("error")]
    if errors:
        out += [f"## Errors of variant {parent_id} itself on search tasks", "", *errors, ""]
    return "\n".join(out if len(out) > 2 else [*out, "None so far."]) + "\n"


def write_feedback(archive: Archive, parent_id: int, out: Path) -> Path:
    (out / "experiments").mkdir(parents=True)
    texts = {"README.md": README, "archive.md": _archive_table(archive), "history.md": _history(archive, parent_id),
             "failures.md": _failures(archive, parent_id)}
    for task, r in _search(archive, parent_id).items():
        head = {k: r.get(k) for k in ("task", "score", "checkpoints", "error")}
        head |= {k: v for k, v in (r.get("info") or {}).items() if k in ("metric", "direction", "budget", "seconds")}
        name = "".join(c if c.isalnum() or c in "-_." else "_" for c in task)
        lines = [json.dumps(x, default=str) for x in (head, *r["experiments"])]
        texts[f"experiments/{name}.jsonl"] = "\n".join(lines) + "\n"
    for name, text in texts.items():
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    return out
