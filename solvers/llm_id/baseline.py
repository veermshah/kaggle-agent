"""Stylometric baseline with prompt-grouped CV.

  python -m solvers.llm_id.baseline cv --train train.csv --out DIR            # OOF, nested blend, confusion report
  python -m solvers.llm_id.baseline cv --train train.csv --out DIR --nested   # also refit members inside every fold
  python -m solvers.llm_id.baseline cv ... --pool pool.parquet                # adds an n-gram member trained on a pool
  python -m solvers.llm_id.baseline cv ... --extra reader_oof.npz [...]       # adds OOF scores of other members (readers)

DIR gets oof.npz (scores, ids, folds) and report.json. Keep DIR outside the repo: predictions are never committed.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import members
from .cv import balanced_accuracy, bootstrap_ci, prompt_folds, report
from .features import stylometry
from .labels import K, encode
from .pool import load
from .stack import Blend, log_softmax, mix_experiment, tune_bias


def member_oof(texts, y, prompts, folds, threads=3, pool=None, log=print):
    S = stylometry(texts)[0]
    oof = {}
    for f in np.unique(folds):
        t0, tr, te = time.time(), np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        assert not set(prompts[tr]) & set(prompts[te]), "a prompt is on both sides of the split"
        scores = members.fit_predict(texts[tr], y[tr], texts[te], threads, style=(S[tr], S[te]))
        if pool is not None:
            scores["pool_ngram"] = members.pool_ngram(texts[tr], y[tr], texts[te], *pool)
        for name, z in scores.items():
            oof.setdefault(name, np.zeros((len(y), K)))[te] = z
        log(f"fold {f}: {time.time() - t0:.0f} s")
    return oof


def blend_oof(oof, y, folds, l2=0.003):
    """Each fold is blended with weights fitted on the other folds. Returns log-probs, tuned-bias log-probs, mean weights."""
    plain, tuned, weights = np.zeros((len(y), K)), np.zeros((len(y), K)), []
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        b = Blend(l2).fit({k: v[tr] for k, v in oof.items()}, y[tr])
        plain[te] = b.predict({k: v[te] for k, v in oof.items()})
        tuned[te] = plain[te] + tune_bias(b.predict({k: v[tr] for k, v in oof.items()}), y[tr])
        weights.append(b.weights)
    return plain, tuned, dict(zip(b.names, np.mean(weights, 0).round(3).tolist()))


def nested(texts, y, prompts, folds, threads=3, log=print):
    """Fully nested: blend weights for fold f never saw a member trained on fold f."""
    out = np.zeros((len(y), K))
    for f in np.unique(folds):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        inner = member_oof(texts[tr], y[tr], prompts[tr], prompt_folds(prompts[tr], 4, seed=100 + int(f)), threads, log=lambda *_: None)
        out[te] = Blend().fit(inner, y[tr]).predict(members.fit_predict(texts[tr], y[tr], texts[te], threads))
        log(f"nested fold {f}: {balanced_accuracy(y[te], out[te].argmax(1)):.4f}")
    return out


def load_extra(path, ids):
    """A member saved by another script: npz with ids (n,) and logp (n, 18) in the order of labels.LABELS."""
    z = np.load(path, allow_pickle=False)
    pos = {i: k for k, i in enumerate(z["ids"].astype(str))}
    missing = [i for i in ids if i not in pos]
    if missing:
        raise SystemExit(f"{path} has no prediction for {len(missing)} passages")
    return z["logp"][[pos[i] for i in ids]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["cv"])
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pool", help="parquet from solvers.llm_id.pool")
    p.add_argument("--pool-per-model", type=int, default=1000)
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--reuse", action="store_true", help="reuse DIR/oof.npz member scores")
    p.add_argument("--nested", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.train)
    texts, y, prompts, ids = d.text.to_numpy(object), encode(d.model), d.prompt_id.to_numpy(str), d.id.to_numpy(str)
    folds = prompt_folds(prompts, a.folds, a.seed)
    if a.reuse:
        z = np.load(out / "oof.npz")
        assert (z["folds"] == folds).all() and (z["ids"] == ids).all(), "saved OOF uses other folds"
        oof = {k[2:]: z[k] for k in z.files if k.startswith("m_")}
    else:
        oof = member_oof(texts, y, prompts, folds, a.threads, load(a.pool, a.pool_per_model) if a.pool else None)
        np.savez_compressed(out / "oof.npz", ids=ids, folds=folds, y=y, pool_per_model=a.pool_per_model if a.pool else 0,
                            **{"m_" + k: v.astype(np.float32) for k, v in oof.items()})
    for path in a.extra:
        oof[Path(path).stem] = load_extra(path, ids)
    res = {"members": {k: round(balanced_accuracy(y, v.argmax(1)), 4) for k, v in oof.items()}}
    plain, tuned, w = blend_oof(oof, y, folds)
    pred = plain.argmax(1)
    res.update(weights=w, blend=round(balanced_accuracy(y, pred), 4), blend_ci95=[round(v, 4) for v in bootstrap_ci(y, pred, prompts)],
               blend_by_fold=[round(balanced_accuracy(y[folds == f], pred[folds == f]), 4) for f in np.unique(folds)],
               blend_tuned_bias=round(balanced_accuracy(y, tuned.argmax(1)), 4),
               log_loss=round(float(-plain[np.arange(len(y)), y].mean()), 4),
               balancing_under_uneven_mix=mix_experiment(plain, y), report=report(y, pred))
    if a.nested:
        n = nested(texts, y, prompts, folds, a.threads)
        res["fully_nested_blend"] = round(balanced_accuracy(y, n.argmax(1)), 4)
    np.savez_compressed(out / "blend_oof.npz", ids=ids, logp=log_softmax(plain).astype(np.float32), folds=folds)
    (out / "report.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
