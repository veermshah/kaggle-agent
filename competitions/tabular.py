"""Tabular dataset loading with a parquet cache keyed by dataset version."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from competitions.profiler import read_table
from core.workspace import Workspace


@dataclass
class TabularData:
    train: pd.DataFrame          # raw feature columns (target and id removed)
    test: pd.DataFrame
    y: np.ndarray                # encoded: class index for classification, float for regression
    test_ids: pd.Series | None
    classes: list[Any] | None
    task_type: str
    column_types: dict[str, list[str]]
    train_ids: pd.Series | None = None
    id_column: str | None = None
    original: pd.DataFrame | None = None     # optional external "original" dataset (same feature columns)
    y_original: np.ndarray | None = None

    @property
    def n_classes(self) -> int:
        return len(self.classes) if self.classes else 0


def _cached(ws: Workspace, name: str, source: str, version: str) -> pd.DataFrame:
    cache = ws.data_dir / "cache" / f"{name}-{version}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = read_table(ws.data_dir / source)
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(cache, index=False)
    except Exception:
        pass  # mixed-type object columns can fail to serialize; just skip caching
    return df


def load_tabular(ws: Workspace, config: dict[str, Any]) -> TabularData:
    data_cfg = config["data"]
    version = config.get("dataset_version", "v0")
    train = _cached(ws, "train", data_cfg["train_file"], version)
    test = _cached(ws, "test", data_cfg["test_file"], version)
    target, id_col = config["target"], config.get("id_column")
    task = config["task_type"]
    raw_y = train[target]
    classes = config.get("classes")
    if task in ("binary", "multiclass"):
        lookup = {_key(c): i for i, c in enumerate(classes)}
        try:
            y = np.array([lookup[_key(v)] for v in raw_y], dtype=int)
        except KeyError as exc:
            raise ValueError(f"Target value {exc} not among configured classes {classes}") from None
    else:
        y = raw_y.to_numpy(dtype=float)
    ctypes = config["features"]
    keep = [c for kind in ("numeric", "categorical", "datetime", "text") for c in ctypes.get(kind, [])
            if c not in ctypes.get("drop", [])]
    original, y_original = load_original(ws, config, keep, classes)
    return TabularData(
        train=train[keep].reset_index(drop=True),
        test=test[keep].reset_index(drop=True),
        y=y,
        test_ids=test[id_col].reset_index(drop=True) if id_col and id_col in test.columns else None,
        classes=classes,
        task_type=task,
        column_types=ctypes,
        train_ids=train[id_col].reset_index(drop=True) if id_col and id_col in train.columns else None,
        id_column=id_col,
        original=original,
        y_original=y_original,
    )


def original_path(ws: Workspace, config: dict[str, Any]) -> Any:
    name = (config.get("original") or {}).get("file")
    return ws.root / "original" / name if name else None


def load_original(ws: Workspace, config: dict[str, Any], keep: list[str], classes: list[Any] | None
                  ) -> tuple[pd.DataFrame | None, np.ndarray | None]:
    """The competition's 'original' dataset (Playground data is synthesized from one), registered with
    `original add`. Columns are already renamed to the competition's names when it was registered."""
    path = original_path(ws, config)
    if path is None or not path.exists():
        return None, None
    df = read_table(path)
    target = config["target"]
    missing = [c for c in keep + [target] if c not in df.columns]
    if missing:
        raise ValueError(f"Original dataset lacks columns {missing}; re-register it with `original add --map`")
    df = df[df[target].notna()].reset_index(drop=True)
    if config["task_type"] in ("binary", "multiclass"):
        lookup = {_key(c): i for i, c in enumerate(classes)}
        keys = df[target].map(_key)
        df = df[keys.isin(lookup)].reset_index(drop=True)
        y = np.array([lookup[k] for k in df[target].map(_key)], dtype=int)
    else:
        y = df[target].to_numpy(dtype=float)
    return df[keep].reset_index(drop=True), y


def _key(v: Any) -> str:
    """Normalize labels so YAML round-trips (e.g. 1 vs 1.0 vs '1', True vs 'True') still match."""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)
