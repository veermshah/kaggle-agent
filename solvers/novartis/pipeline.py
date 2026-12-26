"""Train the blend on the registry patients, rank the test patients inside each study, write submission.csv.

Only the order inside a STUDYTYPE is scored, so every member is turned into normal scores of its ranks within each
study before the weighted average is taken.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from solvers.novartis.features import (COMPACT, EVENT, ID, INTERVAL, MEASURED, STUDY, TIME, build_features,
                                       find_data_root, load_split, model_columns)
from solvers.novartis.models import ClinicalScore, HorizonTrees, Ridge, StudentAFT, XGBSurvival, rank_score

# name: (model, columns). "wide" = every column that is not about how often something was recorded.
MEMBERS = {
    "cat_compact": (lambda: HorizonTrees(seeds=(0, 1, 2)), "compact"),
    "aft_compact": (lambda: XGBSurvival("aft", seeds=(0, 1, 2, 3)), "compact"),
    "pair_linear": (lambda: Ridge("pair", 0.6), "compact+measured+interval"),
    "student_linear": (lambda: StudentAFT(0.6), "compact+measured+interval"),
    "student_kernel": (lambda: StudentAFT(0.015, "poly2"), "compact+interval"),
    "clinical": (ClinicalScore, "wide"),
}
# Chosen on registry folds: near-equal votes, twice for the best single model. Finer tuning moved C by less than its
# noise. The trial has no labels, so it gets the same blend plus one vote for the score that needs no training.
WEIGHTS = {
    2: {"cat_compact": 2, "aft_compact": 1, "pair_linear": 1, "student_linear": 1, "student_kernel": 1},
    1: {"cat_compact": 2, "aft_compact": 1, "pair_linear": 1, "student_linear": 1, "student_kernel": 1, "clinical": 1},
}


def column_set(kind: str, X: pd.DataFrame, groups: dict) -> list:
    if kind == "wide":
        return model_columns(X, groups)
    extra = {"compact": [], "measured": MEASURED, "interval": INTERVAL}
    wanted = COMPACT + [c for part in kind.split("+") for c in extra[part]]
    return [c for c in wanted if X[c].nunique() > 1]


def blend(scores: dict, weights: dict) -> np.ndarray:
    """Weighted mean of normal scores over the members that are present."""
    used = {k: w for k, w in weights.items() if k in scores}
    return sum(w * rank_score(scores[k]) for k, w in used.items()) / sum(used.values())


def fit_predict(train, train_tables, test, test_tables, members=None, weights=None, log=print) -> pd.DataFrame:
    members, weights = members or MEMBERS, weights or WEIGHTS
    if test[ID].duplicated().any():
        raise ValueError("test.csv has repeated patients")
    X, groups = build_features(train, train_tables)
    Z, _ = build_features(test, test_tables)
    t, e = train[TIME].to_numpy(float), train[EVENT].to_numpy(int)
    study = pd.to_numeric(test[STUDY], errors="coerce").fillna(2).astype(int).to_numpy()
    raw = {}
    for name, (make, kind) in members.items():
        start, cols = time.time(), column_set(kind, X, groups)
        try:
            risk = np.asarray(make().fit(X[cols], t, e).predict(Z[cols]), float)
            if not np.isfinite(risk).all():
                raise ValueError("non-finite predictions")
            raw[name] = risk
            log(f"{name}: {len(cols)} columns, {time.time() - start:.0f}s")
        except Exception as err:                 # one broken member must not cost the whole submission; say so loudly
            log(f"WARNING: {name} left out of the blend: {type(err).__name__}: {err}")
    out = np.zeros(len(test))
    for s in np.unique(study):
        at = study == s
        parts = {k: v[at] for k, v in raw.items()}
        risk = blend(parts, weights.get(s, weights[2]))
        out[at] = pd.Series(risk).rank().to_numpy() / at.sum()
        log(f"STUDYTYPE {s}: {at.sum()} patients")
    return pd.DataFrame({ID: test[ID].to_numpy(), "prediction": out})


def make_submission(root=None, out="submission.csv", members=None, log=print) -> pd.DataFrame:
    root = find_data_root(root)
    log(f"data: {root}")
    pred = fit_predict(*load_split(root, "train"), *load_split(root, "test"), members=members, log=log)
    sample = pd.read_csv(root / "sample_submission.csv", dtype={ID: str}) \
        if (root / "sample_submission.csv").exists() else pred
    sub = sample[[ID]].merge(pred, on=ID, how="left", validate="one_to_one")
    if len(sub) != len(pred) or not np.isfinite(sub["prediction"]).all():
        raise ValueError("submission does not match test.csv")
    sub.to_csv(out, index=False)
    log(f"wrote {out}: {len(sub)} rows")
    return sub


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", help="folder with train.csv and test.csv (found by itself on Kaggle)")
    p.add_argument("--out", default="submission.csv")
    args, _ = p.parse_known_args(argv)           # a notebook passes arguments of its own
    make_submission(args.data, args.out)


if __name__ == "__main__":
    main()
