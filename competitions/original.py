"""The 'original' dataset behind a Playground competition.

Kaggle's Playground data is synthesized from a public dataset. Top solutions train on the competition data
plus that original data (appended to each training fold only) and look up per-value target statistics in it.
This module registers that dataset in the workspace (outside data/, so the profiler never mistakes it for
competition files) with its columns renamed to the competition's names.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from competitions.profiler import TABULAR_EXT, read_table
from competitions.tabular import _key, original_path
from core.workspace import Workspace


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _download(ws: Workspace, dataset: str, dataset_file: str | None) -> Path:
    from competitions.kaggle_client import KaggleApiClient, safe_extract
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", dataset):
        raise ValueError("--dataset must look like OWNER/NAME")
    dest = ws.root / "original" / "download"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    client = KaggleApiClient()
    client._call(client.api.dataset_download_files, dataset, path=str(dest), quiet=True, unzip=False)
    for archive in dest.glob("*.zip"):
        safe_extract(archive, dest)
        archive.unlink()
    tables = [p for p in dest.rglob("*") if p.is_file() and p.suffix.lower() in TABULAR_EXT]
    if dataset_file:
        tables = [p for p in tables if p.name == dataset_file]
    if not tables:
        raise ValueError(f"No table {'named ' + dataset_file if dataset_file else ''} in dataset {dataset}")
    return max(tables, key=lambda p: p.stat().st_size)


def register_original(ws: Workspace, *, file: str | None = None, dataset: str | None = None,
                      dataset_file: str | None = None, mapping: dict[str, str] | None = None) -> dict[str, Any]:
    config = ws.load_config()
    if config.get("rules", {}).get("external_data") == "forbidden":
        raise ValueError("This competition's rules forbid external data (rules show)")
    src = _download(ws, dataset, dataset_file) if dataset else Path(file).expanduser()
    if not src.exists():
        raise FileNotFoundError(src)
    df = read_table(src)
    df = df.rename(columns=mapping or {})

    ctypes = config["features"]
    wanted = [c for kind in ("numeric", "categorical", "datetime", "text") for c in ctypes.get(kind, [])
              if c not in ctypes.get("drop", [])] + [config["target"]]
    # Auto-match names that differ only in case, spaces or punctuation.
    by_norm = {_norm(c): c for c in df.columns}
    renames = {by_norm[_norm(w)]: w for w in wanted if w not in df.columns and _norm(w) in by_norm}
    df = df.rename(columns=renames)
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise ValueError(f"Original data lacks competition columns {missing}. Its columns: {list(df.columns)}. "
                         "Map names with --map ORIGINAL=COMPETITION")
    df = df[wanted]
    notes = []
    if config["task_type"] in ("binary", "multiclass"):
        classes = {_key(c) for c in config["classes"]}
        keys = df[config["target"]].map(_key)
        unknown = sorted(set(keys) - classes)[:10]
        if unknown:
            notes.append(f"{int((~keys.isin(classes)).sum())} rows have target values outside the competition's "
                         f"classes {sorted(classes)} (e.g. {unknown}) and will be ignored; map labels before "
                         "registering if they are just spelled differently")
    dest_dir = ws.root / "original"
    dest_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest_dir / "original.csv", index=False)
    if (dest_dir / "download").exists():
        shutil.rmtree(dest_dir / "download")
    config["original"] = {"file": "original.csv", "source": dataset or "local file", "rows": int(len(df)),
                          "renamed": {**(mapping or {}), **renames}}
    ws.save_config(config)
    out = {"registered": config["original"], "notes": notes}
    if config.get("rules", {}).get("external_data") != "allowed":
        out["next_step"] = ("Experiments that use it need the user's decision on the rules: "
                            "python main.py rules set --external-data allowed")
    return out


def show_original(ws: Workspace) -> dict[str, Any]:
    config = ws.load_config()
    path = original_path(ws, config)
    if path is None or not path.exists():
        return {"registered": None}
    return {"registered": config["original"], "path": str(path),
            "external_data_rule": config.get("rules", {}).get("external_data", "unknown")}
