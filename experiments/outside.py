"""Other people's published predictions, used as extra columns of a linear stack.

Many Kagglers publish out-of-fold (OOF) and test predictions of their models. A set of them is registered once:
each member is checked, near-copies are dropped, and the rest is stored as logits with its source and licence. An
ensemble spec then names the set (`"outside": "NAME"`), which makes it an `external_data` experiment.

What cannot be checked from the files alone is whether a member really predicts each row with a model that never saw
it. Read how a set was made before registering it: a member that saw its rows' labels raises the CV of every stack
it joins and lowers the real score.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.compliance import check_spec
from core.workspace import Workspace
from experiments.blending import to_space
from experiments.spec import OUTSIDE_NAME

MAX_CORR = 0.9995          # two members closer than this say the same thing twice
MAX_SHIFT = 0.5            # logits; OOF and test come from the same model, so they must be on the same scale
SD_RATIO = (0.7, 1.4)
SCORE_TOLERANCE = 1e-4     # a stated score that does not come out again means other rows or another order


@dataclass
class OutsideSet:
    manifest: dict[str, Any]
    oof: np.ndarray        # rows x members, float32 logits, memory-mapped
    test: np.ndarray

    @property
    def names(self) -> list[str]:
        return [m["name"] for m in self.manifest["members"]]


def _dir(ws: Workspace, name: str) -> Path:
    if not OUTSIDE_NAME.match(name):
        raise ValueError(f"Bad name {name!r}: use lowercase letters, digits, - and _")
    return ws.root / "outside" / "sets" / name


def _logits(oof: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities become logits; scores already outside [0, 1] are logits."""
    if min(oof.min(), test.min()) >= 0 and max(oof.max(), test.max()) <= 1:
        oof, test = to_space("binary", "logit", oof), to_space("binary", "logit", test)
    return oof.astype(np.float32), test.astype(np.float32)


def _read(root: Path, member: dict[str, Any], n_train: int, n_test: int) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for key, n in (("oof", n_train), ("test", n_test)):
        a = np.load(root / member[key], allow_pickle=False)       # downloaded files: never unpickle them
        if a.shape != (n,):
            raise ValueError(f"{key} has shape {a.shape}, expected ({n},)")
        if not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
            raise ValueError(f"{key} has missing or non-numeric values")
        out.append(a.astype(float))
    oof, test = _logits(*out)
    if oof.std() < 1e-6 or test.std() < 1e-6:
        raise ValueError("constant predictions")
    shift, ratio = abs(float(oof.mean() - test.mean())), float(test.std() / oof.std())
    if shift > MAX_SHIFT or not SD_RATIO[0] <= ratio <= SD_RATIO[1]:
        raise ValueError(f"OOF and test are on different scales (shift {shift:.2f}, spread ratio {ratio:.2f})")
    return oof, test


def register(ws: Workspace, name: str, members_file: Path, max_corr: float = MAX_CORR) -> dict[str, Any]:
    """members_file: a JSON list of {name, oof, test, source, licence, score?}; paths are relative to the file and
    arrays are .npy in the row order of train.csv and test.csv."""
    from experiments.trainer import load_context
    dest = _dir(ws, name)
    if dest.exists():
        raise ValueError(f"Outside set {name!r} is already registered. Sets never change, because experiments "
                         "refer to them by name; pick a new name")
    check_spec({"requires": ["external_data"]}, ws.load_config())
    ctx = load_context(ws)
    if ctx.task != "binary":
        raise ValueError("Outside predictions are only supported for binary targets")
    listed = json.loads(Path(members_file).read_text(encoding="utf-8"))
    for m in listed:
        if not all(str(m.get(k) or "").strip() for k in ("name", "oof", "test", "source", "licence")):
            raise ValueError(f"Member {m.get('name')!r} needs name, oof, test, source and licence")
    if len({m["name"] for m in listed}) != len(listed):
        raise ValueError("Member names must be unique")

    y, seen = ctx.data.y, ctx.folds >= 0                          # scores here leave the holdout out
    good, dropped = [], []
    for m in listed:
        try:
            oof, test = _read(Path(members_file).parent, m, len(y), len(ctx.data.test))
            if m.get("score") is not None:
                again = float(ctx.score(y, oof))
                if abs(again - float(m["score"])) > SCORE_TOLERANCE:
                    raise ValueError(f"scores {again:.5f} here but {float(m['score']):.5f} was stated")
        except (ValueError, OSError) as exc:
            dropped.append({"name": m["name"], "why": str(exc)})
            continue
        good.append((float(ctx.score(y[seen], oof[seen])), m, oof, test))

    good.sort(key=lambda g: g[0], reverse=ctx.metric.greater_is_better)
    kept, columns = [], []
    for score, m, oof, test in good:                              # best first, so the better twin stays
        z = oof[seen]
        z = (z - z.mean()) / z.std()
        if columns:
            corr = np.array([float(z @ c) / len(z) for c in columns])
            if corr.max() > max_corr:
                dropped.append({"name": m["name"], "why": f"near-copy of {kept[int(corr.argmax())][1]['name']}"})
                continue
        kept.append((score, m, oof, test))
        columns.append(z)
    if not kept:
        raise ValueError(f"No usable member: {dropped[:5]}")

    manifest = {"name": name, "dropped": dropped, "members": [
        {"name": m["name"], "source": m["source"], "licence": m["licence"], "author": m.get("author"),
         "cv_score": round(score, 6)} for score, m, _, _ in kept]}
    dest.mkdir(parents=True)
    np.save(dest / "oof.npy", np.column_stack([k[2] for k in kept]))
    np.save(dest / "test.npy", np.column_stack([k[3] for k in kept]))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")   # last: marks it complete
    return {"name": name, "kept": len(kept), "best": manifest["members"][:5], "dropped": dropped}


def load(ws: Workspace, name: str) -> OutsideSet:
    path = _dir(ws, name)
    if not (path / "manifest.json").exists():
        raise ValueError(f"No outside set {name!r}; see `outside list`")
    return OutsideSet(json.loads((path / "manifest.json").read_text(encoding="utf-8")),
                      np.load(path / "oof.npy", mmap_mode="r"), np.load(path / "test.npy", mmap_mode="r"))


def use(ws: Workspace, name: str | None) -> dict[str, Any]:
    """Let the research loop add this set to its own stacks, or stop that with None. A choice of its own, because a
    set may be registered only to test it, and one that saw its labels would win every comparison on CV."""
    config = ws.load_config()
    loop = {k: v for k, v in (config.get("loop") or {}).items() if k != "outside"}
    if name:
        load(ws, name)
        check_spec({"requires": ["external_data"]}, config)
        loop["outside"] = name
    config.pop("loop", None)
    ws.save_config({**config, "loop": loop} if loop else config)
    return {"outside": name}


def in_use(ws: Workspace, config: dict[str, Any]) -> str | None:
    """The set chosen for the loop, if it is still there and the rules decision still allows it."""
    name = (config.get("loop") or {}).get("outside")
    allowed = (config.get("rules") or {}).get("external_data") == "allowed"
    return name if name and allowed and (_dir(ws, name) / "manifest.json").exists() else None


def list_sets(ws: Workspace) -> list[dict[str, Any]]:
    out, used = [], in_use(ws, ws.load_config())
    for path in sorted((ws.root / "outside" / "sets").glob("*/manifest.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        out.append({"name": m["name"], "in_use": m["name"] == used, "members": len(m["members"]),
                    "dropped": len(m["dropped"]),
                    "sources": sorted({x["source"] for x in m["members"]}), "best": m["members"][:3]})
    return out
