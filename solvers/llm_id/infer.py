"""Offline inference for the Kaggle notebook (no internet, 9 hours, two T4 cards).

  python -m solvers.llm_id.infer --train train.csv --test test.csv --oof DIR/oof.npz \
      --reader "NAME=ADAPTER_DIR;BASE_DIR;OOF_NPZ" [--reader ...] --out submission.parquet --hours 8

A valid submission is on disk at every moment: first a constant one, then the stylometric blend, then a better one after
each reader. The blend is refitted from the saved out-of-fold scores for exactly the members that finished, so a reader that
fails or runs out of time costs its own gain and nothing else. Each reader runs in its own process, which frees the cards.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import members
from .labels import LABELS, encode
from .pool import load, pool_size
from .stack import Blend


def write_submission(ids, labels, out):
    """Validate, write to a temporary file, then swap it in, so a crash cannot leave half a file."""
    sub = pd.DataFrame({"id": np.asarray(ids).astype(str), "model": np.asarray(labels).astype(str)})
    assert sub["id"].is_unique and set(sub["model"]) <= set(LABELS) and len(sub) == len(ids)
    tmp = Path(str(out) + ".tmp")
    sub.to_parquet(tmp, index=False)
    tmp.replace(out)


def blend(oof, y, test_scores, l2=0.003):
    """Log-probabilities for the test rows from every member that has both OOF and test scores."""
    names = [n for n in test_scores if n in oof]
    return Blend(l2).fit({n: oof[n] for n in names}, y).predict({n: test_scores[n] for n in names})


def read_one(adapter, base, test_csv, out, dtype="float16", alone=False):
    """Run one reader over the test set (own process); alone: every passage by itself. Large 4-bit models are spread over both cards."""
    import torch

    from . import bicluster, reader
    from .grouping import group_passages

    t = pd.read_csv(test_csv)
    texts = t.text.fillna("")
    cuda = torch.cuda.is_available()
    ours = "config" in json.loads((Path(adapter) / "meta.json").read_text())        # else a published bi-cluster reader
    conf = json.loads((Path(base) / "config.json").read_text()) if base else {}
    layers = (conf.get("text_config") or conf).get("num_hidden_layers", 0)
    # 16 GB cards: 4 bits; models of 14B and more are spread over both when there are two
    model, tokens, cfg = (bicluster.load_ours if ours else bicluster.load)(
        adapter, texts, "cuda" if cuda else "cpu", base, quant="nf4" if cuda else "none", dtype=getattr(torch, dtype) if cuda else None,
        device_map="auto" if cuda and layers >= 40 and torch.cuda.device_count() > 1 else None, pack_tokens=1536)
    groups = group_passages(texts, max_size=cfg.max_group) if cfg.mode == "joint" and not alone else [[i] for i in range(len(t))]
    np.save(out, reader.combine(*reader.predict(model, tokens, groups, cfg), cfg.centred_weight))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train")
    p.add_argument("--test", required=True)
    p.add_argument("--oof")
    p.add_argument("--pool", help="pool parquet, when oof.npz has a pool_ngram member")
    p.add_argument("--pool-per-model", type=int, default=0, help="only for an oof.npz that does not record it")
    p.add_argument("--reader", action="append", default=[], metavar="NAME=ADAPTER;BASE;OOF")
    p.add_argument("--out", default="submission.parquet")
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--alone", action="store_true", help="never compare test passages with each other, should the host rule it out")
    p.add_argument("--read-one", nargs=3, metavar=("ADAPTER", "BASE", "OUT"), help="internal: run a single reader")
    a = p.parse_args(argv)
    if a.read_one:
        read_one(a.read_one[0], a.read_one[1], a.test, a.read_one[2], alone=a.alone)
        return
    t0 = time.time()
    test = pd.read_csv(a.test)
    texts = test.text.fillna("").to_numpy(object)
    write_submission(test.id, [LABELS[0]] * len(test), a.out)
    d = pd.read_csv(a.train)
    y = encode(d.model)
    z = np.load(a.oof)
    assert (z["ids"].astype(str) == d.id.to_numpy(str)).all(), "OOF scores belong to another train.csv"
    oof = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
    per_model = pool_size(z, a.pool_per_model) if a.pool and "pool_ngram" in oof else 0
    scores = members.fit_predict(d.text.to_numpy(object), y, texts, a.threads)
    write_submission(test.id, np.array(LABELS)[blend(oof, y, scores).argmax(1)], a.out)
    if a.pool and "pool_ngram" in oof:
        scores["pool_ngram"] = members.pool_ngram(d.text.to_numpy(object), y, texts, *load(a.pool, per_model))
        write_submission(test.id, np.array(LABELS)[blend(oof, y, scores).argmax(1)], a.out)
    print(f"stylometry done at {time.time() - t0:.0f} s", flush=True)
    for spec in a.reader:
        name, rest = spec.split("=", 1)
        adapter, base, oof_file = rest.split(";")
        left = a.hours * 3600 - (time.time() - t0)
        if left < 600:
            print(f"{name}: skipped, {left:.0f} s left")
            continue
        out = Path(a.out).resolve().parent / f"_{name}.npy"
        try:
            subprocess.run([sys.executable, "-m", "solvers.llm_id.infer", "--test", a.test, "--read-one", adapter, base, str(out), *["--alone"] * a.alone],
                           check=True, timeout=left)
            from .baseline import load_extra
            oof[name], scores[name] = load_extra(oof_file, d.id.to_numpy(str)), np.load(out)
            write_submission(test.id, np.array(LABELS)[blend(oof, y, scores).argmax(1)], a.out)
            print(f"{name}: added at {time.time() - t0:.0f} s", flush=True)
        except (subprocess.SubprocessError, OSError, ValueError, SystemExit) as e:
            oof.pop(name, None)
            scores.pop(name, None)
            print(f"{name}: failed and left out ({type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    main()
