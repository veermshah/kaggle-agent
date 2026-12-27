"""Append-only store of policy variants, and the rule that picks which one is improved next.

    <root>/variants/<id>/{policy.py, improve.md, memory.md, meta.json, replays.json}

A variant is built in a temporary directory and renamed into place, so a crash never leaves half of one. After that
nothing in it changes. Scores are not stored twice: they are always computed from replays.json.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

from tracking.db import utcnow

FILES = ("policy.py", "improve.md", "memory.md")    # the same as evolution.policy.FILES, which is imported late
START = Path(__file__).parent / "start"
OK, STOPPED, UNCHANGED = "ok", "stopped early", "unchanged"
FAILED_SCREEN, FAILED_SMOKE, FAILED_EVALUATION = "failed screen", "failed smoke test", "failed evaluation"
DAMAGED = "damaged"                 # never stored: the files no longer match their sha256
STATUSES = (OK, STOPPED, UNCHANGED, FAILED_SCREEN, FAILED_SMOKE, FAILED_EVALUATION)
WORKING = (OK, STOPPED)             # it ran, so it counts as a child of its parent
SHARPNESS, FRONTIER = 10.0, 3       # parent selection: slope of the sigmoid, how many top variants set its midpoint


class ArchiveError(RuntimeError):
    pass


def write_start(folder: Path) -> Path:
    """The starting variant: the built-in strategy, a first improvement procedure and an empty memory."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("improve.md", "memory.md"):
        shutil.copyfile(START / name, folder / name)
    text = importlib.import_module("evolution.policy").START_POLICY
    (folder / "policy.py").write_text(text, encoding="utf-8", newline="\n")
    return folder


def file_hashes(folder: Path) -> dict[str, str]:
    return {name: hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() for name in FILES}


def copy_files(source: Path, target: Path) -> None:
    """Only the three variant files, and never through a link that leads out of the source directory."""
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = Path(source) / name
        if path.is_symlink() or not path.is_file():
            raise ArchiveError(f"{path} is not a regular file")
        shutil.copyfile(path, target / name)


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def _write(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, indent=1, default=str))
        f.flush()
        os.fsync(f.fileno())


def _rename(source: Path, target: Path) -> None:
    """Virus scanners and indexers on Windows hold new files open for a moment."""
    for attempt in range(6):
        try:
            return os.rename(source, target)
        except PermissionError:
            if attempt == 5 or target.exists():
                raise
            time.sleep(0.1 * 2 ** attempt)


class Archive:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.variants = self.root / "variants"

    # Writing
    def init(self) -> int:
        """Variant 0, the starting policy and improvement procedure. Safe to repeat. The loop scores it."""
        if not (self.variants / "0").exists():
            with tempfile.TemporaryDirectory() as folder:
                self.add(write_start(Path(folder) / "start"), parent=None, editor="start")
        return 0

    def add(self, source: Path, *, parent: int | None, editor: str, status: str = OK, reason: str = "",
            replays: Iterable[dict[str, Any]] | None = None, seconds: float | None = None,
            tokens: dict[str, int] | None = None, cost: float | None = None,
            refused: Iterable[str] = ()) -> int:
        """`refused`: why single proposals of a policy that works were turned down, for the next editor."""
        if status not in STATUSES:
            raise ArchiveError(f"status must be one of {STATUSES}")
        generation = 0 if parent is None else self.get(parent)["generation"] + 1
        self.variants.mkdir(parents=True, exist_ok=True)
        temp = self.variants / f".tmp-{uuid.uuid4().hex[:12]}"
        try:
            copy_files(source, temp)
            new_id = max(self.ids(), default=-1) + 1
            _write(temp / "meta.json", {
                "id": new_id, "parent": parent, "generation": generation, "editor": editor, "status": status,
                "reason": reason, "seconds": seconds, "tokens": tokens, "cost": cost,
                "refused": list(refused), "created_at": utcnow(),
                "sha256": file_hashes(temp)})
            if replays is not None:
                _write(temp / "replays.json", list(replays))
            _rename(temp, self.variants / str(new_id))
        finally:
            shutil.rmtree(temp, ignore_errors=True)
        return new_id

    def record_start(self, replays: Iterable[dict[str, Any]]) -> None:
        """The scores of variant 0, written once. Every other variant is scored before it is added."""
        target = self.variants / "0" / "replays.json"
        if target.exists():
            raise ArchiveError("Variant 0 already has its scores")
        temp = self.variants / f".tmp-{uuid.uuid4().hex[:12]}"
        _write(temp, list(replays))
        _rename(temp, target)

    def clean(self) -> None:
        """Remove what a killed process left half built. Call it only while holding the loop's lock."""
        for path in self.variants.glob(".tmp-*"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()

    # Reading
    def ids(self) -> list[int]:
        if not self.variants.exists():
            return []
        return sorted(int(p.name) for p in self.variants.iterdir() if p.name.isdigit())

    def _entry(self, variant_id: int) -> dict[str, Any]:
        folder = self.variants / str(variant_id)
        try:
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ArchiveError(f"There is no variant {variant_id}") from None
        by_split: dict[str, list[float]] = {}
        for r in self.replays(variant_id):
            by_split.setdefault(r["split"], []).append(r["score"])
        scored = meta["status"] == OK and by_split
        return {**meta, "scores": {split: mean(v) for split, v in by_split.items()},
                "score": mean(s for v in by_split.values() for s in v) if scored else None}

    def _damage(self, entry: dict[str, Any]) -> str | None:
        try:
            actual = file_hashes(self.variants / str(entry["id"]))
        except OSError as exc:
            return f"unreadable: {exc}"
        changed = [name for name in FILES if actual[name] != entry["sha256"].get(name)]
        return f"{', '.join(changed)} changed after variant {entry['id']} was added" if changed else None

    def get(self, variant_id: int) -> dict[str, Any]:
        entry = self._entry(variant_id)
        if problem := self._damage(entry):
            raise ArchiveError(problem)
        return entry

    def list(self) -> list[dict[str, Any]]:
        """All variants, oldest first. A damaged one is listed without a score, so one bad file stops nothing."""
        out = []
        for i in self.ids():
            entry = self._entry(i)
            if problem := self._damage(entry):
                entry.update(status=DAMAGED, reason=problem, score=None)
            out.append(entry)
        return out

    def path(self, variant_id: int) -> Path:
        self.get(variant_id)
        return self.variants / str(variant_id)

    def replays(self, variant_id: int) -> list[dict[str, Any]]:
        path = self.variants / str(variant_id) / "replays.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def lineage(self, variant_id: int) -> list[dict[str, Any]]:
        """From variant 0 down to this one."""
        out, current = [], variant_id
        while current is not None:
            out.append(self._entry(current))
            current = out[-1]["parent"]
        return out[::-1]


def parent_weights(entries: list[dict[str, Any]]) -> list[float]:
    """Unnormalised chance of each entry to be the next parent: DGM-Hyperagents, appendix A.2.

    sigmoid(10 * (score - mean of the top 3)) / (1 + working children), 0 for a variant without a full score, and
    uniform over the scored ones when every weight is 0. Good variants are preferred, but one that already has many
    children gives way to others, so lineages that are behind stay alive as stepping stones."""
    scores = [e["score"] if e["status"] == OK else None for e in entries]
    top = sorted((s for s in scores if s is not None), reverse=True)[:FRONTIER]
    if not top:
        return [0.0] * len(entries)
    middle = sum(top) / len(top)
    weights = []
    for entry, score in zip(entries, scores):
        if score is None:
            weights.append(0.0)
            continue
        children = sum(c["parent"] == entry["id"] and c["status"] in WORKING for c in entries)
        exponent = SHARPNESS * (middle - score)
        weights.append(1 / (1 + math.exp(exponent)) / (1 + children) if exponent < 700 else 0.0)
    return weights if any(weights) else [float(s is not None) for s in scores]
