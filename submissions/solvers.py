"""Results of external solvers (solvers/<name>/) for competitions whose score can be computed exactly.

A solver only has to write a submission file. The competition's verifier, chosen by the user in
`start --kind exact --verifier ...`, decides whether the file is valid and what it scores. Two forms:

* `solvers.NAME.verify:verify`: a Python function `verify(path: str) -> float` that returns the exact
  competition score of the file, or raises on anything invalid.
* a command containing `{file}`, e.g. `python solvers/NAME/verify.py {file}`: exit code 0 and, as the last line on
  stdout, `{"score": 123.4}`. Anything else means invalid. A leading `python` stands for this interpreter.

Both run in their own process from the repository root, without credentials in the environment.
KAGGLE_AGENT_DATA_DIR (and `{data}` in a command) is the folder with the competition's files
(the one its sample submission is in).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

FUNCTION = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
DEFAULT_TIMEOUT = 900.0


def verifier_command(verifier: str) -> list[str]:
    """The verifier as an argument list that still contains {file} and {data}."""
    if FUNCTION.fullmatch(verifier):
        return [sys.executable, "-m", "submissions.solvers", verifier, "{file}"]
    parts = shlex.split(verifier)
    if not any("{file}" in p for p in parts):
        raise ValueError("The verifier must be MODULE:FUNCTION or a command containing {file}")
    return [sys.executable if parts[0] in ("python", "python3") else parts[0], *parts[1:]]


def _score(stdout: str) -> float | None:
    lines = [line for line in stdout.splitlines() if line.strip()]
    try:
        value = json.loads(lines[-1])["score"]
        return float(value) if type(value) in (int, float) and math.isfinite(value) else None
    except (IndexError, ValueError, KeyError, TypeError, OverflowError):
        return None


def run_verifier(ws, path: Path) -> float:
    """The exact score of a submission file. Raises SubmissionError when it is invalid; a verifier that hangs or
    cannot start raises something else, because that says nothing about the file."""
    from core.settings import PROJECT_ROOT
    from experiments.sandbox import sanitized_env
    from submissions.builder import SubmissionError
    config = ws.load_config()
    external = config.get("external") or {}
    if external.get("kind") != "exact" or not external.get("verifier"):
        raise SubmissionError(f"{ws.slug} has no verifier; see `start --kind exact`")
    data = (ws.data_dir / (config["data"].get("sample_submission_file") or "x")).resolve().parent
    values = {"{file}": str(Path(path).resolve()), "{data}": str(data)}
    cmd = verifier_command(external["verifier"])
    for key, value in values.items():
        cmd = [part.replace(key, value) for part in cmd]
    env = {**sanitized_env(), "KAGGLE_AGENT_DATA_DIR": values["{data}"], "PYTHONUTF8": "1"}
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", stdin=subprocess.DEVNULL,
                          timeout=float(external.get("timeout") or DEFAULT_TIMEOUT))
    score = _score(proc.stdout) if proc.returncode == 0 else None
    if score is None:
        detail = (proc.stderr.strip() or proc.stdout.strip() or "no output")[-500:]
        raise SubmissionError(f"The verifier rejected {Path(path).name} (exit code {proc.returncode}): {detail}")
    return score


def register_result(ws, tracker, path: Path, solver: str, note: str = "") -> dict[str, Any]:
    """Score a solver's file and record it as a finished experiment, which is what the submission queue and
    autosubmit choose from. The verified copy is what gets submitted; the original may change afterwards."""
    from submissions.builder import SubmissionError
    from tracking.db import utcnow
    path = Path(path)
    if not path.is_file():
        raise SubmissionError(f"No such file: {path}")
    incoming = ws.submissions_dir / f"incoming_{os.getpid()}{path.suffix}"
    ws.submissions_dir.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(path, incoming)
        sha = hashlib.sha256(incoming.read_bytes()).hexdigest()
        score = run_verifier(ws, incoming)
        version = ws.load_validation()["version"]
        known = tracker.find_by_fingerprint(ws.slug, sha, version)
        if known and math.isclose(score, known["cv_score"], rel_tol=1e-9, abs_tol=1e-9):
            return {"experiment_id": known["id"], "score": known["cv_score"], "duplicate": True}
        if known:       # the verifier was corrected, so the old score is void
            tracker.update_experiment(known["id"], status="cancelled", error="The verifier now gives another score")
        name = f"submission{path.suffix}"
        spec = {"kind": "solver", "model": "solver", "solver": solver, "file": name, "sha256": sha}
        exp_id = tracker.create_experiment(ws.slug, spec, fingerprint=sha, validation_version=version,
                                           hypothesis=note or f"Result of the {solver} solver", status="cancelled",
                                           arm=f"solver:{solver}", proposed_by="solver")
        exp_dir = ws.experiment_dir(exp_id)
        exp_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(incoming, exp_dir / name)
        tracker.update_experiment(exp_id, status="succeeded", cv_score=score, finished_at=utcnow(),
                                  artifact_dir=str(exp_dir))       # a candidate only once its file is in place
    finally:
        incoming.unlink(missing_ok=True)
    tracker.log_event(ws.slug, "solver_result", f"exp {exp_id}: exact score {score}")
    return {"experiment_id": exp_id, "score": score, "duplicate": False,
            "next_step": f"python main.py submit prepare --exp-id {exp_id}  (or let autosubmit take it)"}


def _call_function(target: str, path: str) -> None:
    import importlib
    module, name = target.split(":")
    score = float(getattr(importlib.import_module(module), name)(path))
    print("\n" + json.dumps({"score": score}))


if __name__ == "__main__":
    _call_function(*sys.argv[1:3])
