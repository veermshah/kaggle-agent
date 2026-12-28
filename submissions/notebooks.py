"""Notebooks for code competitions: build -> push -> run on Kaggle -> check the output -> an experiment that
`submit prepare` can queue like any other (submissions/manager.py submits it and holds every submission gate).

Pushing uploads the user's code, so it needs the same authorisation as submitting, and a notebook is always
private and offline: that is written into its metadata, checked again before the upload, and read back from
Kaggle before its output or its version is used. Each notebook lives in workspaces/<slug>/notebooks/<name>/:
kernel/ (what is uploaded), output/ and state.json.

States: built -> pushing -> running -> complete | failed; uncertain = the upload may or may not have arrived.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from competitions.kaggle_client import KaggleClient, NotSubmittedError
from competitions.profiler import read_table
from core.compliance import PERMISSIONS, spec_violations, submission_violations
from core.proc import PidLock
from core.workspace import Workspace
from submissions.builder import SubmissionError, load_sample
from tracking.db import EXTERNAL_KINDS, Tracker, utcnow

METADATA = "kernel-metadata.json"
NAME = re.compile(r"(?=.{5,50}$)[a-z0-9]+(-[a-z0-9]+)*")         # a title that Kaggle turns into the same slug
SOURCE = {"dataset": re.compile(r"[\w-]+/[\w-]+(/\d+)?"), "kernel": re.compile(r"[\w-]+/[\w-]+"),
          "model": re.compile(r"[\w-]+/[\w.-]+/[\w.-]+/[\w.-]+/\d+")}
MACHINE = re.compile(r"[A-Za-z0-9]+")                                # e.g. NvidiaTeslaT4, two T4s; Kaggle has no list
IMAGE = re.compile(r"gcr\.io/kaggle-[\w-]+/python@sha256:[0-9a-f]{64}")  # Kaggle's own images, by exact content
WAITING = ("queued", "running", "new_script")                       # any other state than "complete" is a failure


def _dir(ws: Workspace, name: str) -> Path:
    if not NAME.fullmatch(name or ""):
        raise SubmissionError("A notebook name is 5 to 50 lowercase letters and digits, words joined by single dashes")
    return ws.root / "notebooks" / name


def _load(ws: Workspace, name: str) -> dict[str, Any]:
    path = _dir(ws, name) / "state.json"
    if not path.exists():
        raise SubmissionError(f"No notebook {name!r}; build it first")
    return json.loads(path.read_text(encoding="utf-8"))


def _save(ws: Workspace, state: dict[str, Any], **changes: Any) -> dict[str, Any]:
    state.update(changes, updated_at=utcnow())
    path = _dir(ws, state["name"]) / "state.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)
    return state


def _lock(ws: Workspace, name: str) -> PidLock:
    lock = PidLock(_dir(ws, name) / "lock")
    if not lock.acquire():
        raise SubmissionError(f"Another process is working on notebook {name!r}")
    return lock


def _digest(folder: Path) -> str:
    """Identifies code plus settings; every file of the folder counts, so an edit after `build` shows."""
    out = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        out.update(path.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return out.hexdigest()


def _work(folder: Path) -> str:
    """The same code with the same settings is the same work under any name."""
    meta = json.loads((folder / METADATA).read_text(encoding="utf-8"))
    code = (folder / meta["code_file"]).read_bytes()
    settings = json.dumps({k: v for k, v in meta.items() if k not in ("id", "title")}, sort_keys=True)
    return hashlib.sha256(settings.encode() + b"\0" + code).hexdigest()


def list_notebooks(ws: Workspace) -> list[dict[str, Any]]:
    states = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ws.root / "notebooks").glob("*/state.json"))]
    return [{k: s.get(k) for k in ("name", "status", "version", "cv_score", "experiment_id", "error", "url",
                                   "updated_at")} for s in states]


# Build

def _local_cv(ws: Workspace, tracker: Tracker, exp_id: int | None, cv_score: float | None) -> float | None:
    if exp_id is None:
        if cv_score is not None and not math.isfinite(cv_score):
            raise SubmissionError("The CV score must be a finite number")
        return cv_score
    if cv_score is not None:
        raise SubmissionError("Give either an experiment or a CV score, not both")
    exp = tracker.get_experiment(exp_id)
    if not exp or exp["competition_id"] != ws.slug or exp["status"] != "succeeded" or exp["kind"] in EXTERNAL_KINDS \
            or exp["validation_version"] != ws.load_validation()["version"]:
        raise SubmissionError(f"Experiment {exp_id} is not a succeeded experiment on the current validation folds")
    return exp["cv_score"]


def build(ws: Workspace, tracker: Tracker, client: KaggleClient, name: str, script: Path, *, output: str | None = None,
          gpu: bool = False, machine: str | None = None, image: str | None = None,
          datasets: list[str] = (), models: list[str] = (), kernels: list[str] = (),
          requires: list[str] = (), exp_id: int | None = None, cv_score: float | None = None,
          note: str = "") -> dict[str, Any]:
    """Write the folder that `push` uploads. Local only, apart from asking Kaggle for the user's name."""
    folder, script, config = _dir(ws, name), Path(script), ws.load_config()
    if config["rules"].get("code_competition") is not True:
        raise SubmissionError(f"{ws.slug} is not a code competition; submit a file instead")
    if script.suffix not in (".py", ".ipynb") or not script.is_file():
        raise SubmissionError(f"{script} is not an existing .py or .ipynb file")
    for kind, sources in (("dataset", datasets), ("model", models), ("kernel", kernels)):
        for source in sources:
            if not SOURCE[kind].fullmatch(source):
                raise SubmissionError(f"{source!r} is not a Kaggle {kind} reference")
    if machine is not None and not MACHINE.fullmatch(machine):
        raise SubmissionError(f"{machine!r} is not a Kaggle machine name such as NvidiaTeslaT4")
    if image is not None and not IMAGE.fullmatch(image):
        raise SubmissionError("The image must be one of Kaggle's own, given as gcr.io/kaggle-.../python@sha256:...")
    unknown = set(requires) - set(PERMISSIONS)
    if unknown:
        raise SubmissionError(f"Unknown requirement {sorted(unknown)}; known: {PERMISSIONS}")
    suffix = Path(config["data"].get("sample_submission_file") or "").suffix
    output = output or f"submission{suffix}"
    if not re.fullmatch(r"[\w-]+\.(csv|parquet)", output) or Path(output).suffix != suffix:
        raise SubmissionError(f"The output {output!r} must be a plain file name of the sample submission's type "
                              f"({suffix or 'none found'})")
    cv = _local_cv(ws, tracker, exp_id, cv_score)

    user = client.username()
    # Whether somebody else's dataset holds data or model weights cannot be seen here, so it needs both decisions.
    borrowed = {kind: any(s.split("/")[0].lower() != user.lower() for s in sources)
                for kind, sources in (("data", [*datasets, *kernels]), ("model", models))}
    needs = set(requires) | ({"external_data", "pretrained_models"} if borrowed["data"] else set()) \
        | ({"pretrained_models"} if borrowed["model"] else set())

    folder.mkdir(parents=True, exist_ok=True)
    lock = _lock(ws, name)
    try:
        old = _load(ws, name) if (folder / "state.json").exists() else {}
        if old.get("status") == "running":
            raise SubmissionError(f"Notebook {name!r} is still running; `notebook wait` for it first")
        kernel = folder / "kernel"
        shutil.rmtree(kernel, ignore_errors=True)
        kernel.mkdir()
        code_file = f"main{script.suffix}"
        shutil.copyfile(script, kernel / code_file)
        (kernel / METADATA).write_text(json.dumps({
            "id": f"{user}/{name}", "title": name, "code_file": code_file, "language": "python",
            "kernel_type": "notebook" if script.suffix == ".ipynb" else "script",
            "is_private": True, "enable_internet": False, "enable_gpu": bool(gpu or machine), "enable_tpu": False,
            "competition_sources": [ws.slug], "dataset_sources": list(datasets), "model_sources": list(models),
            "kernel_sources": list(kernels), **({"machine_shape": machine} if machine else {}),
            **({"docker_image": image} if image else {})}, indent=2), encoding="utf-8")
        state = _save(ws, {"name": name, "attempted": bool(old.get("attempted"))}, status="built",
                      kernel=f"{user}/{name}", output=output, digest=_digest(kernel), work=_work(kernel), requires=sorted(needs),
                      cv_score=cv, cv_source=f"experiment {exp_id}" if exp_id is not None else "reported", note=note)
    finally:
        lock.release()
    return {**state, "folder": str(kernel), "blocked_by": spec_violations(state, config)}


# Push

def _violations(ws: Workspace, state: dict[str, Any], autonomous: bool) -> list[str]:
    config = ws.load_config()
    return submission_violations(config, autonomous, notebook=True) + spec_violations(state, config)


def push(ws: Workspace, tracker: Tracker, client: KaggleClient, name: str, *, approver: str = "user",
         autonomous: bool = False) -> dict[str, Any]:
    """Upload the notebook, which also starts its run. The caller has the user's approval, or passes
    `autonomous`, which is held to everything an autonomous submission is."""
    lock = _lock(ws, _load(ws, name)["name"])
    try:
        state = _load(ws, name)
        problems = _violations(ws, state, autonomous)
        if problems:
            raise SubmissionError("Push not allowed: " + "; ".join(problems))
        if state["status"] in ("running", "complete"):
            raise SubmissionError(f"Notebook {name!r} is already {state['status']} as version {state['version']}")
        folder = _dir(ws, name) / "kernel"
        if _digest(folder) != state["digest"]:
            raise SubmissionError("The notebook folder changed after it was built; build it again")
        existing = client.notebook_info(state["kernel"])
        if existing and not state["attempted"]:
            raise SubmissionError(f"You already have a notebook {state['kernel']} on Kaggle; choose another name")
        if existing and existing["private"] is not True:
            raise SubmissionError(f"{state['kernel']} is not private on Kaggle")
        _save(ws, state, status="pushing", attempted=True, error=None, version=None)
        try:
            reply = client.push_notebook(folder)
        except NotSubmittedError as exc:
            _save(ws, state, status="failed", error=str(exc))
            raise SubmissionError(f"Kaggle refused the notebook: {exc}") from exc
        except Exception as exc:
            _save(ws, state, status="uncertain", error=str(exc))
            raise SubmissionError(f"The upload failed and may or may not have reached Kaggle: {exc}. "
                                  "Push again to get a version that can be used.") from exc
        _save(ws, state, status="running", version=reply["version"], url=reply.get("url"))
        tracker.log_event(ws.slug, "notebook_pushed", f"{name} version {reply['version']} by {approver}")
        if reply.get("invalid_sources"):
            _save(ws, state, status="failed", error=f"Kaggle could not attach {reply['invalid_sources']}")
        return state
    finally:
        lock.release()


# Collect

def validate_output(ws: Workspace, config: dict[str, Any], path: Path) -> list[str]:
    """Compare what the notebook wrote for the visible test rows with the sample submission."""
    sample = load_sample(ws, config)
    try:
        df = read_table(path)
    except Exception as exc:        # whatever the parser makes of a broken file
        return [f"Could not read {path.name}: {exc}"]
    if list(df.columns) != list(sample.columns):
        return [f"Columns {list(df.columns)} differ from sample {list(sample.columns)}"]
    if len(df) != len(sample):
        return [f"Row count {len(df)} != sample {len(sample)}"]
    errors, id_col = [], sample.columns[0]
    if sorted(df[id_col].astype(str)) != sorted(sample[id_col].astype(str)):
        errors.append("The ids differ from the sample submission")
    for col in sample.columns[1:]:
        if df[col].isna().any():
            errors.append(f"{col} has missing values")
        elif pd.api.types.is_numeric_dtype(sample[col]) and not pd.api.types.is_bool_dtype(sample[col]):
            if not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"{col} should contain numbers")
            elif not np.isfinite(df[col].to_numpy(dtype=float)).all():
                errors.append(f"{col} has values that are not finite")
    return errors


def privacy_problem(client: KaggleClient, kernel: str) -> str | None:
    info = client.notebook_info(kernel)
    return None if info and info["private"] is True else f"{kernel} is not confirmed as private on Kaggle"


def check(ws: Workspace, tracker: Tracker, client: KaggleClient, name: str) -> dict[str, Any]:
    """Look at a running notebook once. When its run is complete and the output fits, record it as an experiment."""
    lock = _lock(ws, _load(ws, name)["name"])
    try:
        state = _load(ws, name)
        if state["status"] != "running":
            return state
        run = client.notebook_status(state["kernel"])
        if run["status"] in WAITING:
            return {**state, "kaggle_status": run["status"]}
        config, error, path = ws.load_config(), None, None
        if run["status"] != "complete":
            error = f"The run ended as {run['status']}: {run.get('message') or 'no message'}"
        else:
            dest = _dir(ws, name) / "output"
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir()
            path = client.notebook_output(state["kernel"], dest, state["output"])
            # Status and output are those of the latest version, so ask last whether that is still ours.
            info = client.notebook_info(state["kernel"]) or {}
            if info.get("private") is not True:
                error = "The notebook is not confirmed as private on Kaggle"
            elif info.get("version") != state["version"]:
                error = f"Kaggle now has version {info.get('version')}, not {state['version']}: this may be another run"
            elif path is None:
                error = f"The run did not write {state['output']}"
            else:
                error = "; ".join(validate_output(ws, config, path)) or None
        if error:
            tracker.log_event(ws.slug, "notebook_failed", f"{name} version {state['version']}: {error}")
            return _save(ws, state, status="failed", error=error)
        exp_id = _record(ws, tracker, state, path)
        return _save(ws, state, status="complete", experiment_id=exp_id)
    finally:
        lock.release()


def _record(ws: Workspace, tracker: Tracker, state: dict[str, Any], path: Path) -> int:
    spec = {"kind": "notebook", "model": "notebook", "file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "kernel": state["kernel"],
            "kernel_version": state["version"], "work": state["work"], "requires": state["requires"],
            "cv_source": state["cv_source"]}
    exp_id = tracker.create_experiment(ws.slug, spec, fingerprint=f"{state['work']}:{state['version']}",
                                       hypothesis=state["note"] or f"Notebook {state['name']}", status="cancelled",
                                       validation_version=ws.load_validation()["version"], arm="notebook",
                                       proposed_by="notebook")
    exp_dir = ws.experiment_dir(exp_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, exp_dir / path.name)
    tracker.update_experiment(exp_id, status="succeeded", cv_score=state["cv_score"], finished_at=utcnow(),
                              artifact_dir=str(exp_dir))            # a candidate only once its file is in place
    return exp_id
