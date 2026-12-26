"""Honest validation: repeated event-stratified folds, paired comparisons, and a stress test for the trial patients."""
from __future__ import annotations

import numpy as np

from solvers.novartis.models import comparable


def folds(t, e, k=5, repeats=3, seed=0):
    """[(train index, validation index)], stratified on event and follow-up quartile, ``repeats`` new shuffles."""
    t, e = np.asarray(t, float), np.asarray(e).astype(int)
    strata = e * 4 + np.searchsorted(np.quantile(t, [0.25, 0.5, 0.75]), t)
    out = []
    for r in range(repeats):
        rng = np.random.default_rng([seed, r])
        fold = np.empty(len(t), int)
        for s in np.unique(strata):
            at = rng.permutation(np.flatnonzero(strata == s))
            fold[at] = (np.arange(len(at)) + rng.integers(k)) % k
        out += [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]
    return out


class Pairs:
    """Comparable pairs inside each validation fold, so many models can be scored, and patients resampled, quickly."""

    def __init__(self, t, e, splits):
        self.n, self.splits, self.i, self.j, self.f = len(t), splits, [], [], []
        t, e = np.asarray(t), np.asarray(e)
        for f, (_, va) in enumerate(splits):
            a, b = np.nonzero(comparable(t[va], e[va]))
            self.i.append(va[a]), self.j.append(va[b]), self.f.append(np.full(len(a), f))
        self.i, self.j, self.f = map(np.concatenate, (self.i, self.j, self.f))

    def credit(self, oof):
        """oof[f] holds the predictions of split f for its validation rows, in a full-length array."""
        d = oof[self.f, self.i] - oof[self.f, self.j]
        return (d > 0) + 0.5 * (d == 0)

    def by_fold(self, oof, only=None):
        c, w = self.credit(oof), np.ones(len(self.i)) if only is None else (only[self.i] & only[self.j]).astype(float)
        k = len(self.splits)
        return np.bincount(self.f, c * w, k) / np.maximum(np.bincount(self.f, w, k), 1)

    def bootstrap(self, oofs, n=300, seed=0, only=None):
        """Resample patients (the same draw for every model). Returns draws x models of the pooled within-fold C."""
        rng, C = np.random.default_rng(seed), [self.credit(o) for o in oofs]
        out = np.empty((n, len(C)))
        for b in range(n):
            w = np.bincount(rng.integers(0, self.n, self.n), minlength=self.n).astype(float)
            if only is not None:
                w *= only
            pw = w[self.i] * w[self.j]
            out[b] = [c @ pw / pw.sum() for c in C]
        return out


def cross_predict(make, X, t, e, splits, change=None):
    """Predictions of every split, shape (splits, patients). ``change(X, rng)`` alters validation features only."""
    t, e = np.asarray(t), np.asarray(e)
    out = np.full((len(splits), len(X)), np.nan)
    for f, (tr, va) in enumerate(splits):
        Xv = X.iloc[va] if change is None else change(X.iloc[va].copy(), np.random.default_rng(f))
        out[f, va] = make().fit(X.iloc[tr], t[tr], e[tr]).predict(Xv)
    return out


def compare(pairs, a, b, n=300, only=None) -> dict:
    """Is model b better than model a on the same patients? Difference, bootstrap interval, and folds won."""
    fa, fb = pairs.by_fold(a, only), pairs.by_fold(b, only)
    boot = pairs.bootstrap([a, b], n, only=only)
    d = boot[:, 1] - boot[:, 0]
    return {"a": fa.mean(), "b": fb.mean(), "diff": (fb - fa).mean(), "se": d.std(), "lo": np.quantile(d, 0.025),
            "hi": np.quantile(d, 0.975), "wins": int((fb > fa).sum()), "folds": len(fa)}


# ---------------------------------------------------------------- stress test: what if the trial records differently?
# No trial patient has a label, so none of this measures trial performance. It only shows which models lean on
# something a trial changes. Each change alters validation features; the models stay fitted on normal registry rows.
def trial_like(X) -> np.ndarray:
    """Registry patients who would pass usual entry rules and were followed closely: ECOG 0-1, seen after day 56."""
    return ((X["ecog_max"] <= 1) & (X["ecog_lastday"] >= 56) & (X["vs_lastday"] >= 56)).to_numpy()


def one_regimen(X, rng):
    """Everybody gets the same partner drug, so the therapy columns carry nothing."""
    return X.assign(therapy1=0.0, therapy2=1.0, therapy3=0.0, fulvestrant_after_med=0.0)


def fuller_records(X, rng):
    """A protocol asks about every complaint: event flags light up for many more patients, whatever their risk."""
    X = X.copy()
    for c in ("any_sae", "any_ctc3", "dose_action1", "dose_action2"):
        X[c] = np.maximum(X[c], rng.random(len(X)) < 0.4)
    return X


def missing_tables(X, rng, groups, share=0.5, which=("ecog", "vitals", "ecg", "qol")):
    """Each measurement table is empty for ``share`` of the patients."""
    X = X.copy()
    for name in which:
        X.loc[rng.random(len(X)) < share, [c for c in X if groups[c] == name]] = np.nan
    return X


def coarse_history(X, rng):
    """Stop reasons and best responses of earlier drugs not collected."""
    return X.assign(med_progressed=0.0, med_pd=0.0, clock_progressed=0.0, progressed_1y=0.0,
                    pretreated=X["med_other_setting"])


def stress_changes(groups) -> dict:
    return {"one regimen": one_regimen, "fuller records": fuller_records, "coarse history": coarse_history,
            "half the visits missing": lambda X, rng: missing_tables(X, rng, groups),
            "all together": lambda X, rng: missing_tables(coarse_history(fuller_records(one_regimen(X, rng), rng), rng),
                                                          rng, groups, 0.3)}


def scenario_predict(members, columns, X, t, e, splits, changes, log=print) -> dict:
    """{scenario: {member: predictions}}, fitting each member once per split and scoring every changed copy of the
    validation rows. ``columns[name]`` lists the member's features."""
    out = {s: {m: np.full((len(splits), len(X)), np.nan) for m in members} for s in ["as recorded", *changes]}
    for f, (tr, va) in enumerate(splits):
        views = {s: change(X.iloc[va].copy(), np.random.default_rng([f, 1])) for s, change in changes.items()}
        views["as recorded"] = X.iloc[va]
        for m, make in members.items():
            model = make().fit(X.iloc[tr][columns[m]], t[tr], e[tr])
            for s, V in views.items():
                out[s][m][f, va] = model.predict(V[columns[m]])
        log(f"split {f + 1}/{len(splits)} done")
    return out


def blend_oof(parts, weights, splits) -> np.ndarray:
    """Blend member predictions the way the submission does: normal scores of ranks inside each validation fold."""
    from solvers.novartis.pipeline import blend
    out = np.full_like(next(iter(parts.values())), np.nan)
    for f, (_, va) in enumerate(splits):
        out[f, va] = blend({m: p[f, va] for m, p in parts.items()}, weights)
    return out


def main(argv=None):
    import argparse
    import time

    from solvers.novartis import pipeline
    from solvers.novartis.features import EVENT, TIME, build_features, find_data_root, load_split
    p = argparse.ArgumentParser(description="Cross-validate the submission blend on the registry and stress-test it.")
    p.add_argument("--data")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=31337)
    p.add_argument("--max-seconds", type=float, default=1800, help="stop adding repeats after this long")
    p.add_argument("--save", help="write the out-of-fold predictions here (.npz; contains no features or labels)")
    args = p.parse_args(argv)
    base, tables = load_split(find_data_root(args.data), "train")
    X, groups = build_features(base, tables)
    t, e = base[TIME].to_numpy(float), base[EVENT].to_numpy(int)
    members = {k: make for k, (make, _) in pipeline.MEMBERS.items()}
    columns = {k: pipeline.column_set(kind, X, groups) for k, (_, kind) in pipeline.MEMBERS.items()}
    every, done, start = folds(t, e, 5, args.repeats, args.seed), [], time.time()
    for r in range(args.repeats):
        if r and (time.time() - start) * (r + 1) / r > args.max_seconds:
            break
        done.append(scenario_predict(members, columns, X, t, e, every[5 * r:5 * r + 5], stress_changes(groups),
                                     lambda line: None))
        print(f"repeat {r + 1}: {time.time() - start:.0f}s", flush=True)
    splits = every[:5 * len(done)]
    parts = {s: {m: np.concatenate([d[s][m] for d in done]) for m in members} for s in done[0]}
    pairs, plain = Pairs(t, e, splits), parts["as recorded"]
    ours = {f"blend for study {s}": blend_oof(plain, w, splits) for s, w in pipeline.WEIGHTS.items()}
    print(f"\n{'model':22}{'C':>8}{'fold sd':>9}{'trial-like':>12}")
    for name, oof in {**plain, **ours}.items():
        f = pairs.by_fold(oof)
        print(f"{name:22}{f.mean():8.4f}{f.std():9.4f}{pairs.by_fold(oof, trial_like(X)).mean():12.4f}")
    print("\nchange in C when the validation rows are recorded differently")
    for s in parts:
        if s != "as recorded":
            print(f"{s:24}" + "  ".join(f"{m} {(pairs.by_fold(parts[s][m]) - pairs.by_fold(plain[m])).mean():+.4f}"
                                        for m in members)
                  + "  | " + "  ".join(f"blend {k} {(pairs.by_fold(blend_oof(parts[s], w, splits)) - pairs.by_fold(ours[f'blend for study {k}'])).mean():+.4f}"
                                       for k, w in pipeline.WEIGHTS.items()))
    if args.save:
        np.savez(args.save, **{f"{s}|{m}": o for s, d in parts.items() for m, o in d.items()})


if __name__ == "__main__":
    main()
