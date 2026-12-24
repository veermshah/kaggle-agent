"""Validation for unseen prompts: folds grouped by prompt_id, prompt bootstrap, and a sparse-prompt check.

Two traps this module exists for:
  * a random split puts answers to one prompt on both sides, which the hidden test never does;
  * train.csv has all 18 answers to each prompt, but the hidden test seems to have only a few per prompt (public teams'
    one-answer-per-model assignment gained 0.10 or more in CV and lost on the leaderboard). Any step that compares passages
    must be scored with `sparse_subsets`, not on full prompts.
"""
import numpy as np

from .labels import K, LABELS, PROVIDER_NAMES, PROVIDER_OF


def prompt_folds(prompt_ids, n_folds=5, seed=0):
    """Fold number per row. Depends only on the prompt ids and the seed, so every machine gets the same folds."""
    prompts = np.array(sorted(set(prompt_ids)))
    order = np.random.RandomState(seed).permutation(len(prompts))
    fold_of = {p: int(o) % n_folds for p, o in zip(prompts, order)}
    return np.array([fold_of[p] for p in prompt_ids])


def recalls(y, pred, k=K):
    """Recall per class; NaN for a class with no rows."""
    y, pred = np.asarray(y), np.asarray(pred)
    n = np.bincount(y, minlength=k).astype(float)
    hit = np.bincount(y[y == pred], minlength=k)
    return np.divide(hit, n, out=np.full(k, np.nan), where=n > 0)


def balanced_accuracy(y, pred):
    return float(np.nanmean(recalls(y, pred)))


def bootstrap_ci(y, pred, prompt_ids, n=500, seed=0, other=None):
    """95% interval over resampled prompts; with `other`, of the difference pred - other."""
    y, pred = np.asarray(y), np.asarray(pred)
    _, g = np.unique(prompt_ids, return_inverse=True)
    rows = [np.flatnonzero(g == i) for i in range(g.max() + 1)]
    rng, out = np.random.RandomState(seed), []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.randint(0, len(rows), len(rows))])
        s = balanced_accuracy(y[idx], pred[idx])
        out.append(s - balanced_accuracy(y[idx], np.asarray(other)[idx]) if other is not None else s)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def sparse_subsets(prompt_ids, per_prompt=2, n=10, seed=0):
    """Row subsets that keep `per_prompt` random answers of each prompt, like the hidden test's layout."""
    _, g = np.unique(prompt_ids, return_inverse=True)
    rng = np.random.RandomState(seed)
    for _ in range(n):
        yield np.sort(np.concatenate([rng.permutation(np.flatnonzero(g == i))[:per_prompt] for i in range(g.max() + 1)]))


def confusion(y, pred):
    m = np.zeros((K, K), int)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def report(y, pred, top=12):
    """Where the errors are: provider level, siblings inside a provider, and the most confused pairs."""
    y, pred = np.asarray(y), np.asarray(pred)
    m, r = confusion(y, pred), recalls(y, pred)
    py, pp = PROVIDER_OF[y], PROVIDER_OF[pred]
    out = {"balanced_accuracy": round(balanced_accuracy(y, pred), 4), "provider_accuracy": round(float((py == pp).mean()), 4),
           "error_share_inside_provider": round(float(((py == pp) & (y != pred)).sum() / max((y != pred).sum(), 1)), 3),
           "providers": {}, "recall": {LABELS[i]: round(float(r[i]), 3) for i in range(K) if r[i] == r[i]}}
    for p, name in enumerate(PROVIDER_NAMES):
        a = py == p
        if not a.any():
            continue
        found = a & (pp == p)
        out["providers"][name] = {
            "models": int((PROVIDER_OF == p).sum()), "provider_recall": round(float((pp[a] == p).mean()), 3),
            "right_model_given_provider": round(float((y[found] == pred[found]).mean()), 3) if found.any() else None,
            "mean_recall": round(float(np.nanmean(r[PROVIDER_OF == p])), 3),
            "goes_to": {PROVIDER_NAMES[q]: round(float((pp[a] == q).mean()), 3) for q in range(len(PROVIDER_NAMES)) if q != p}}
    off = m + m.T
    pairs = [(int(off[i, j]), LABELS[i], LABELS[j]) for i in range(K) for j in range(i)]
    out["most_confused_pairs"] = [f"{a} / {b}: {n}" for n, a, b in sorted(pairs, reverse=True)[:top]]
    return out
