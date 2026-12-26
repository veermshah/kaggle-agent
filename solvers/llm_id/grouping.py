"""Guess which test passages answer the same prompt. test.csv has no prompt_id, so joint readers need this.

Answers to one prompt share rare content words. Passages are linked by TF-IDF similarity and merged by average linkage, so
one chance word in common cannot chain two prompts together. Only the text of the passages is used.

Measured with 3 answers to each of the 150 training prompts hidden among 2,924 pool passages on 1,300 other prompts: 98% of
the pairs made from training passages are right and 81% of the true pairs are found (threshold 0.13; 0.16 finds 75%).
"""
import numpy as np


def group_passages(texts, threshold=0.13, max_size=4, neighbours=12):
    """List of groups (lists of row numbers), each with at most max_size rows; every row is in exactly one group."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [str(t) for t in texts]
    n = len(texts)
    if n < 2:
        return [[i] for i in range(n)]
    try:
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1, max_df=max(2, int(0.05 * n) + 1) if n > 40 else 1.0,
                            dtype=np.float32).fit_transform(texts)
    except ValueError:                      # no usable words at all
        return [[i] for i in range(n)]
    S = (X @ X.T).tocsr()
    pairs = []
    for i in range(n):
        a, b = S.indptr[i], S.indptr[i + 1]
        row, val = S.indices[a:b], S.data[a:b]
        for k in np.argsort(-val)[:neighbours]:
            if row[k] != i and val[k] >= threshold:
                pairs.append((-float(val[k]), min(i, int(row[k])), max(i, int(row[k]))))
    group = {i: [i] for i in range(n)}
    of = list(range(n))
    for _, i, j in sorted(set(pairs)):
        a, b = of[i], of[j]
        if a == b or len(group[a]) + len(group[b]) > max_size:
            continue
        if S[group[a]][:, group[b]].toarray().mean() >= threshold:
            group[a] += group.pop(b)
            for r in group[a]:
                of[r] = a
    return [sorted(g) for g in group.values()]


def pair_quality(groups, prompts):
    """Precision and recall of 'these two passages answer the same prompt', and the share of passages in a clean group."""
    prompts = np.asarray(prompts)
    hit = made = clean = 0
    for g in groups:
        same = prompts[g][:, None] == prompts[g][None]
        made += len(g) * (len(g) - 1) // 2
        hit += (int(same.sum()) - len(g)) // 2
        clean += len(g) if same.all() else 0
    size = np.unique(prompts, return_counts=True)[1]
    return {"precision": round(hit / max(made, 1), 4), "recall": round(hit / max(int((size * (size - 1) // 2).sum()), 1), 4),
            "clean_share": round(clean / len(prompts), 4), "grouped_share": round(sum(len(g) for g in groups if len(g) > 1) / len(prompts), 4)}


def virtual_tests(prompts, rows, rng, per_prompt=3):
    """Split rows into sets with at most per_prompt answers per prompt: stand-ins for the sparse hidden test."""
    prompts, seen, sets = np.asarray(prompts), {}, {}
    for r in rng.permutation(np.asarray(rows)):
        k = seen.get(prompts[r], 0)
        seen[prompts[r]] = k + 1
        sets.setdefault(k // per_prompt, []).append(int(r))
    return list(sets.values())
