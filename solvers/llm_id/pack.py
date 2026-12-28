"""Collect in one local folder the files of ours that the offline Kaggle notebook reads. Uploads nothing.

  python -m solvers.llm_id.pack --out DIR --oof OOF.npz --pool POOL.parquet --wheels WHEEL_DIR \
      --reader "NAME=ADAPTER_DIR;BASE_KEY;OOF_NPZ" [--reader ...]

BASE_KEY is a folder name inside Kaggle's copy of the base weights that tells the variations apart, such as 8b-base.
The pool is cut to the passages the n-gram member really uses, and competition files are never copied: Kaggle mounts those.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .pool import pool_size

HERE = Path(__file__).parent


def pack(out, oof, pool, per_model, readers, wheels=None):
    """readers: (name, adapter folder, base key, out-of-fold npz). OUT must be new, so nothing old slips into an upload."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    code = out / "code" / "solvers" / "llm_id"
    code.mkdir(parents=True)
    (code.parent / "__init__.py").write_text("")
    for f in HERE.glob("*.py"):
        shutil.copy(f, code)
    z = np.load(oof)
    per_model = pool_size(z, per_model)
    np.savez_compressed(out / "oof.npz", **{**{k: z[k] for k in z.files}, "pool_per_model": per_model})
    # the same shuffle and cut as pool.load, so the notebook trains on the passages behind the out-of-fold scores
    p = pd.read_parquet(pool, columns=["text", "model"]).sample(frac=1, random_state=0)
    p.groupby("model").head(per_model).to_parquet(out / "pool.parquet", index=False)
    listed = []
    for name, adapter, base, reader_oof in readers:
        folder = out / "readers" / name
        folder.mkdir(parents=True)
        for f in ("adapter.safetensors", "meta.json"):
            shutil.copy(Path(adapter) / f, folder)
        shutil.copy(reader_oof, folder / f"{name}.npz")
        listed.append({"name": name, "base": base})
    if wheels:
        (out / "wheels").mkdir()
        for f in Path(wheels).glob("*.whl"):
            shutil.copy(f, out / "wheels")
    (out / "llm_id_assets.json").write_text(json.dumps({"readers": listed}, indent=1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--oof", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--pool-per-model", type=int, default=0, help="only for an oof.npz that does not record it")
    p.add_argument("--wheels")
    p.add_argument("--reader", action="append", default=[], metavar="NAME=ADAPTER;BASE_KEY;OOF")
    a = p.parse_args(argv)
    readers = [(s.split("=", 1)[0], *s.split("=", 1)[1].split(";")) for s in a.reader]
    out = pack(a.out, a.oof, a.pool, a.pool_per_model, readers, a.wheels)
    for f in sorted(out.rglob("*")):
        if f.is_file():
            print(f"{f.stat().st_size / 1e6:9.2f} MB  {f.relative_to(out).as_posix()}")


if __name__ == "__main__":
    main()
