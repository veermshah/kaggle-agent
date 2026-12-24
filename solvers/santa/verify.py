"""Exact score of a submission for Kaggle's "Santa 2026 - The Elf Calculator": the total number of instructions.

Written from the competition's rules, separately from the Rust solver, so that a mistake in one shows up in the
other. Standard library only.

    python solvers/santa/verify.py submission.csv        # puzzles.csv from $KAGGLE_AGENT_DATA_DIR
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

MAX_INSTRUCTIONS = 4096
MAX_CELL_BYTES = 131_072


class InvalidSubmission(ValueError):
    pass


def run_program(starts: list[int], targets: list[int], limit: int, registers: int, program: object) -> int:
    """Replays one program and returns its length; raises InvalidSubmission if it breaks a rule."""
    if not isinstance(program, list):
        raise InvalidSubmission("the program is not a JSON array")
    if len(program) > MAX_INSTRUCTIONS:
        raise InvalidSubmission(f"{len(program)} instructions, at most {MAX_INSTRUCTIONS} are allowed")
    register: list[int | None] = [None] * registers
    register[:len(starts)] = starts
    if len(register) != registers:
        raise InvalidSubmission("more starting values than registers")
    missing = set(targets) - set(starts)
    for step, instruction in enumerate(program):
        if not isinstance(instruction, list) or len(instruction) != 4:
            raise InvalidSubmission(f"step {step}: not [op, i, j, d]")
        op, *where = instruction
        if any(type(r) is not int or not 0 <= r < registers for r in where):
            raise InvalidSubmission(f"step {step}: bad register in {instruction}")
        a, b = register[where[0]], register[where[1]]
        if a is None or b is None:
            raise InvalidSubmission(f"step {step}: reads an empty register")
        if op == "+":
            value = a + b
        elif op == "-":
            value = a - b
        elif op == "*":
            value = a * b
        elif op == "/":
            value, rest = divmod(a, b)
            if rest:
                raise InvalidSubmission(f"step {step}: {a} / {b} is not exact")
        else:
            raise InvalidSubmission(f"step {step}: unknown operator {op!r}")
        if not 1 <= value <= limit:
            raise InvalidSubmission(f"step {step}: {value} is outside 1..{limit}")
        register[where[2]] = value
        missing.discard(value)
    if missing:
        raise InvalidSubmission(f"{len(missing)} targets are never produced, e.g. {min(missing)}")
    return len(program)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    csv.field_size_limit(10_000_000)
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise InvalidSubmission(f"{Path(path).name}: a row does not match the header")
    return rows


def verify(path: str, puzzles: str | Path | None = None) -> float:
    if puzzles is None:
        puzzles = Path(os.environ["KAGGLE_AGENT_DATA_DIR"]) / "puzzles.csv"
    wanted = {row["id"]: row for row in read_rows(puzzles)}
    rows = read_rows(path)
    if not rows or set(rows[0]) != {"id", "program"}:
        raise InvalidSubmission("the columns must be id and program")
    ids = Counter(row["id"] for row in rows)
    if set(ids) != set(wanted) or max(ids.values()) > 1:
        raise InvalidSubmission(f"ids do not match: {len(set(wanted) - set(ids))} missing, "
                                f"{len(set(ids) - set(wanted))} unknown, {len(rows) - len(ids)} repeated")
    total = 0
    for row in rows:
        puzzle, cell = wanted[row["id"]], row["program"]
        try:
            if len(cell.encode()) > MAX_CELL_BYTES:
                raise InvalidSubmission(f"the cell is larger than {MAX_CELL_BYTES} bytes")
            total += run_program(json.loads(puzzle["starting_values"]), json.loads(puzzle["targets"]),
                                 int(puzzle["value_limit"]), int(puzzle["registers"]), json.loads(cell))
        except (InvalidSubmission, json.JSONDecodeError, RecursionError) as e:
            raise InvalidSubmission(f"{row['id']}: {e}") from e
    return float(total)


if __name__ == "__main__":
    print(json.dumps({"score": verify(sys.argv[1])}))
