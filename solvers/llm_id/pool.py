"""Build a stage-1 training pool from public passage datasets.

  python -m solvers.llm_id.pool build --pool ntl_open_pool.parquet [--extra claude_generations.parquet] \
      --train train.csv --out pool.parquet [--holdout ntl_kgen_all.csv --holdout-out holdout.parquet]

Source: "Name That LLM Open Pool" by crtproduction (CC BY-SA 4.0, 87 public datasets, provenance per row) and
"NTL Claude API Generations" by kaanefekeles (CC0). The host allows training on public community datasets (discussion 752084).

A row is kept only if
  * its licence allows redistribution and commercial use (CC0, CC BY, CC BY-SA, MIT, Apache), because winners must open their work;
  * the model that served the request is recorded and is the label (a wrong label is worse than a missing row);
  * it was not made through the Benchmarks proxy after the host's ruling, nor is a Gemini 3.7 row that may have been served by 3.8;
  * it looks like the competition's passages: one paragraph, 30 to 280 words, no markdown;
  * it does not answer a training prompt, by the source's flags and by our own check, so grouped CV stays honest.
"""
import argparse
import re

import numpy as np
import pandas as pd

from .labels import INDEX, LABELS, encode

OPEN_LICENCE = re.compile(r"cc0|public domain|cc[ -]by|attribution(?!.*noncommercial)|\bmit\b|apache", re.I)
CLOSED_LICENCE = re.compile(r"\bnc\b|-nc|non-?commercial|\bnd\b|-nd|no-?deriv", re.I)
MARKDOWN = re.compile(r"(?:^|\n)\s*(?:#|[-*•]\s|\d+[.)]\s|```|\|)|\*\*|__|```")
COLUMNS = ["text", "model", "prompt_group", "source_dataset", "source_license", "n_words", "flag_kb_proxy", "flag_gemini37_routing_risk",
           "flag_near_train_prompt", "flag_train_prompt_regen", "flag_kb_proxy_after_ruling", "gen_served_model", "gen_route",
           "gen_reasoning"]


def served_name(name):
    """'anthropic/claude-opus-4.6@default' -> 'claude-opus-4-6'; '' when it is none of the 18 labels.

    Only a date or a default marker may follow the label: 'qwen3.8-max-prime' is another model, not 'qwen3.8-max'.
    """
    s = str(name or "").lower().rsplit("/", 1)[-1].split("@")[0]
    s = re.sub(r"-(default|20\d{6}|20\d\d-\d\d-\d\d|0\d[0-3]\d|1[0-2][0-3]\d)$", "", s).replace("claude-opus-4.", "claude-opus-4-")
    return s if s in INDEX else ""


def licence_ok(text):
    return bool(OPEN_LICENCE.search(str(text))) and not CLOSED_LICENCE.search(str(text))


def clean_text_mask(texts):
    words = texts.str.split().str.len()
    return (words.between(30, 280) & ~texts.str.contains(MARKDOWN, regex=True) & ~texts.str.contains("\n", regex=False)
            & texts.str.strip().str[-1:].isin(list(".!?\"”’')")))


def norm(text):
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def train_overlap(texts, train, threshold=0.27, chunk=5000):
    """Similarity to the nearest training prompt: content-word TF-IDF against the mean of each prompt's 18 answers.

    Answers to one prompt share their topic words, so a passage on a training prompt lands far closer to that prompt's mean
    than any other passage does. Returns (max similarity, is_overlap). `calibrate_overlap` shows why 0.27: on train.csv 95% of
    answers score at least 0.29 with their own prompt, and 95% score at most 0.23 with the nearest other prompt.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, dtype=np.float32)
    X = vec.fit_transform(train["text"])
    codes, _ = pd.factorize(train["prompt_id"])
    from scipy.sparse import csr_matrix
    G = csr_matrix((np.ones(len(codes), np.float32), (codes, np.arange(len(codes)))))
    centre = normalize(G @ X)
    texts = list(texts)
    best = np.concatenate([np.asarray((vec.transform(texts[i:i + chunk]) @ centre.T).max(1).todense()).ravel()
                           for i in range(0, len(texts), chunk)] or [np.zeros(0)])
    return best, best >= threshold


def calibrate_overlap(train, seed=0):
    """Similarity of a training passage to its own prompt's other answers, and to the nearest other prompt."""
    rng = np.random.RandomState(seed)
    held = train.groupby("prompt_id").sample(1, random_state=rng)
    rest = train.drop(held.index)
    same, _ = train_overlap(held["text"], rest)
    other = [train_overlap([t], rest[rest.prompt_id != p])[0][0] for t, p in list(zip(held.text, held.prompt_id))[:40]]
    return {"same_prompt_p5": round(float(np.percentile(same, 5)), 3), "same_prompt_median": round(float(np.median(same)), 3),
            "other_prompt_median": round(float(np.median(other)), 3), "other_prompt_p95": round(float(np.percentile(other, 95)), 3)}


def select(df, train, log=print):
    """Apply every rule in the module docstring; logs the rows left after each."""
    def step(name, mask):
        nonlocal df
        df = df[np.asarray(mask, bool)]
        log(f"{name:34s} {len(df):7d}")

    log(f"{'rows':34s} {len(df):7d}")
    step("known label", df["model"].isin(LABELS))
    step("open licence", [licence_ok(v) for v in df["source_license"]])
    step("served model is the label", [served_name(s) == m for s, m in zip(df["gen_served_model"], df["model"])])
    for flag in ("flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen"):
        step("not " + flag[5:], ~df[flag].fillna(False).astype(bool))
    step("one clean paragraph", clean_text_mask(df["text"]))
    key = df["text"].map(norm)
    step("not a duplicate or a train passage", ~key.duplicated() & ~key.isin(set(train["text"].map(norm))))
    step("not on a training prompt", ~train_overlap(df["text"], train)[1])
    return df


def load(path, per_model, seed=0):
    """(texts, labels) with at most per_model random passages of each model."""
    p = pd.read_parquet(path, columns=["text", "model"]).sample(frac=1, random_state=seed)
    p = p.groupby("model").head(per_model)
    return p["text"].tolist(), encode(p["model"])


def pool_size(saved, given=0):
    """Pool passages per model behind the out-of-fold scores in `saved` (an open oof.npz).

    The notebook must train the n-gram member on the same number. With another one it still runs, but the blend weights no
    longer fit the member: 1,000 instead of 4,000 cost 3 points on fold 0 without any error."""
    known = int(saved["pool_per_model"]) if "pool_per_model" in saved.files else 0
    if known and given and known != given:
        raise SystemExit(f"the out-of-fold scores used {known} pool passages per model, not {given}")
    if not (known or given):
        raise SystemExit("this oof.npz does not say how many pool passages per model it used: pass --pool-per-model")
    return known or given


def from_claude_api(path):
    """kaanefekeles/ntl-claude-api-generations in the Open Pool's columns."""
    d = pd.read_parquet(path, columns=["model", "text", "prompt_id", "stage", "api_model", "stop_reason"])
    d = d[d.stop_reason == "end_turn"]
    return pd.DataFrame({"text": d.text, "model": d.model, "prompt_group": "kaan:" + d.prompt_id, "source_dataset": "kaanefekeles/ntl-claude-api-generations",
                         "source_license": "CC0-1.0", "gen_served_model": d.api_model, "gen_route": "anthropic", "gen_reasoning": ""}
                        ).reindex(columns=COLUMNS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build"])
    p.add_argument("--pool", required=True)
    p.add_argument("--extra")
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--holdout", help="kirderf/ntl-proxy-gens csv: made after most of the pool, kept out of training")
    p.add_argument("--holdout-out")
    p.add_argument("--per-model", type=int, default=0, help="random cap per model (0: keep all)")
    a = p.parse_args(argv)
    train = pd.read_csv(a.train)
    print("overlap calibration", calibrate_overlap(train))
    import pyarrow.parquet as pq

    # Row group by row group, dropping rows without a matching served model early: the text column is large.
    parts = []
    for b in pq.ParquetFile(a.pool).iter_batches(batch_size=50_000, columns=COLUMNS):
        t = b.to_pandas()
        parts.append(t[[served_name(s) == m for s, m in zip(t["gen_served_model"], t["model"])]])
    df = pd.concat(parts, ignore_index=True)
    if a.extra:
        df = pd.concat([df, from_claude_api(a.extra)], ignore_index=True)
    if a.holdout:
        h = pd.read_csv(a.holdout, low_memory=False)
        print("holdout columns", list(h.columns))
        hold_text = h["text"] = h["text"].fillna("").astype(str)
        df = df[~df["source_dataset"].str.startswith("kirderf/") & ~df["text"].map(norm).isin(set(hold_text.map(norm)))]
        h = h[h["model"].isin(LABELS) & clean_text_mask(hold_text) & ~train_overlap(hold_text, train)[1]].drop_duplicates("text")
        h.to_parquet(a.holdout_out or a.out + ".holdout.parquet", index=False)
        print("holdout rows", len(h), h["model"].value_counts().to_dict())
    df = select(df, train)
    if a.per_model:
        df = df.groupby("model", group_keys=False).apply(lambda g: g.sample(min(len(g), a.per_model), random_state=0), include_groups=True)
    df = df.reset_index(drop=True)
    df.to_parquet(a.out, index=False)
    print(df["model"].value_counts().to_string())
    print("prompts", df["prompt_group"].nunique(), "routes", df["gen_route"].value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
