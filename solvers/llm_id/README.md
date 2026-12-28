# Name That LLM: which of 18 models wrote this passage?

Kaggle competition `name-that-llm`. Train: 2,699 passages, 150 prompts x 18 models. Hidden test: about 4,000 passages on unseen
prompts, no prompt ids. Metric: balanced accuracy. Offline notebook, 9 hours. Ends January 14, 2027.

## Parts

| File | What it does |
|---|---|
| `features.py`, `members.py` | 269 stylometric features; TF-IDF views (char, word, function words, shape, punctuation); LDA, SVM, ridge, GBDT; an n-gram SVM trained on a public pool |
| `cv.py` | folds grouped by prompt, bootstrap over prompts, provider and sibling confusion |
| `stack.py` | one weight per member plus a small class offset, cross-fitted |
| `pool.py` | filters public passage datasets into a training pool |
| `grouping.py` | guesses which passages answer the same prompt |
| `reader.py` | fine-tunes an open-weights model: public pool first, then the competition folds |
| `bicluster.py` | loads the published bi-cluster readers, checks the forward pass, trains them further |
| `baseline.py`, `infer.py` | cross-validation report; offline submission |
| `run_queue.py` | runs every reader on the DGX Spark, unattended and resumable |

## Commands

```sh
python -m solvers.llm_id.pool build --pool ntl_open_pool.parquet --extra claude_generations.parquet --train train.csv --out pool.parquet
python -m solvers.llm_id.baseline cv --train train.csv --out DIR --pool pool.parquet      # DIR stays outside the repo
python -m solvers.llm_id.reader bench --preset spark-qwen14b                              # measure first
python -m solvers.llm_id.reader run --preset spark-qwen14b --train train.csv --pool pool.parquet --out RUN
python -m solvers.llm_id.baseline cv --train train.csv --out DIR --reuse --extra RUN/qwen14b_joint.npz
```

Published readers (`stupidxie/ntl-v24-assets`, CC0) and training in their layout:

```sh
python -m solvers.llm_id.bicluster check --reader DIR --base DIR --train train.csv            # is the forward pass right?
python -m solvers.llm_id.bicluster read --reader DIR --base DIR --texts fresh.parquet --out scores.npz
python -m solvers.llm_id.bicluster continue --reader DIR --base DIR --pool pool.parquet --train train.csv --out DIR
python -m solvers.llm_id.bicluster soup --reader RUN/fold0 RUN/fold1 RUN/final --out DIR             # average our own adapters
python -m solvers.llm_id.reader run --preset spark-cluster-qwen14b --train train.csv --pool pool.parquet --out RUN
```

DGX Spark, everything in one go (about 30 hours by estimate): `python llm/code/solvers/llm_id/run_queue.py`, see its docstring.

On an RTX 5070 Ti (16 GB) use `--preset 5070ti` (Qwen3-14B in 4 bits; needs `bitsandbytes`) or `5070ti-8b`. A run stopped by
`--max-seconds` or SIGTERM exits with code 3 and continues with the same command.

## Results (5 folds grouped by prompt, balanced accuracy on 2,699 passages)

| | |
|---|---|
| Best single stylometric member (kernel mix SVM) | 0.376 |
| Stylometric blend, train.csv only | 0.391 (95% interval over prompts 0.374 to 0.408; fully nested 0.390) |
| N-gram SVM with 1,000 pool passages per model | 0.435 |
| Blend with that member | **0.466** |

Readers, fine-tuned on the DGX Spark (pool first, then the folds; learning rates 1e-4 for LoRA and 3e-4 for the heads):

| | |
|---|---|
| Blend on the Spark without a reader | 0.503 |
| Qwen3-8B alone (4.0 h) | 0.595 (95% interval 0.577 to 0.613) |
| Qwen3-14B alone (6.5 h) | 0.639 (0.622 to 0.659) |
| Phi-4 alone (6.0 h) | 0.600 (0.581 to 0.620) |
| Blend with one / two / three readers | 0.622 / 0.648 / **0.650** (0.633 to 0.668) |
| Fold 0 in 4 bits and fp16 against the saved scores | 8B 0.589 / 0.591, 14B 0.624 / 0.628, Phi-4 0.609 / 0.606 |

Our blend with published out-of-fold scores (`stupidxie/ntl-e11b-audit-oofs`, CC0), stacked on the same folds:

| | |
|---|---|
| + Qwen3-Embedding-8B reader (`native_q8`) | 0.693 |
| + GLM likelihood features (PB115) | 0.737 |
| + X257 likelihood fusion instead of PB115 | 0.755 |
| Their full pipeline (public score 0.771), in four test layouts | 0.816 / 0.809 / 0.814 / 0.802 |
| Our blend added to their full pipeline | no gain (95% interval about -0.005 to +0.004) |

A run with 1e-3 for the heads became unstable after warmup and was stopped.

Blend weights are fitted on the other folds. Hyperparameters were picked on the same folds, so expect slightly less on new data.

The blend without the pool finds the provider 73% of the time, and 55% of its errors stay inside the right provider: Gemini
3.6/3.7/3.8 Flash, GPT-5.6 Sol/Terra/Luna, GLM-5.3 and its Flash. GLM is also taken for Claude (46% of GLM passages). Weakest
recalls: Claude Fable 5 (0.13), GLM-5.3 Flash (0.21), GLM-5.3 (0.22).

What did not help: centring features by prompt, a provider-then-sibling hierarchy, RBF on the lexical kernel, tuned class
offsets (+0.0015, noise).

**Decision rule.** The label is the plain argmax. Balanced accuracy is highest when each passage goes to the model with the
highest p(text | model), whatever the test mix. Forcing equal label counts gained nothing on an even mix and lost 2 points in
a simulated strongly uneven one, and the organisers say the mix is uneven and differs between public and private.

**Traps.** (1) Train has all 18 answers to each prompt and the test does not; public one-model-per-prompt assignment tricks
gained in CV and lost on the leaderboard. Readers are therefore scored on sparse groups found by `grouping.py`. (2) Pool rows on training
prompts inflate CV, so `pool.py` removes them with its own check besides the source's flags.

## Published readers against ours

Their final weights saw all of train.csv, so they are scored on passages dated after their upload (December 4): 6,569 by
kirderf (707 prompts, December 5 to 21) and 1,076 by coltondowning (90 prompts), both CC0, 12 classes each and 16 together. Fable 5 and
Qwen3.8-Max are missing. At most 3 answers per prompt, grouped by `grouping.py`, plain argmax over all 18 models. Nothing in these
sets is in train.csv or our pool. Their pool is not public: the dates rule out the passages, not similar topics.

| Balanced accuracy (95% interval over prompts) | kirderf | coltondowning |
|---|---|---|
| Phi-4: theirs / ours | 0.757 / 0.627 | 0.517 / 0.412 |
| Qwen3-14B: theirs / ours | 0.761 / 0.646 | 0.507 / 0.444 |
| Mistral-24B in 4 bits: theirs | 0.758 | 0.538 |
| Gemma-4 31B / OLMo-3.1 32B in 4 bits: theirs | 0.759 / 0.747 | 0.515 / 0.510 |
| Three of theirs / three of ours | **0.783** (0.773 to 0.793) / 0.662 | **0.553** (0.523 to 0.587) / 0.428 |
| Their three, with Gemma / with OLMo / with both | 0.785 / 0.784 / **0.789** | 0.552 / 0.559 / 0.558 |
| OLMo on top of the other four, difference | +0.004 (+0.001 to +0.008) | +0.006 (-0.002 to +0.014) |
| Theirs with 10% of ours, difference | -0.001 (-0.004 to +0.001) | -0.010 (-0.019 to -0.002) |

**Is the forward pass right?** 632 training passages, which the readers know; every wrong reading has to lose:

| Accuracy | Phi-4 | Qwen3-14B | Mistral-24B |
|---|---|---|---|
| proper | 0.835 | 0.908 | 0.918 |
| causal mask left on | 0.666 | 0.679 | 0.617 |
| passages do not see each other | 0.779 | 0.856 | 0.861 |
| positions restart at each passage | 0.146 | 0.166 | 0.187 |
| eos and mean blocks interleaved | 0.796 | 0.886 | 0.907 |
| last token instead of `<eos>` | 0.812 | 0.911 | 0.894 |

The last row barely differs in accuracy for Qwen, but its loss is worse for all three. For Gemma it is a near tie (loss 0.515 against
0.528 for the proper reading), so `check` lets that one mistake tie and still fails if it wins by more than two standard errors.

**Why theirs are better.** Known from their `meta.json`: all layers instead of our first two thirds; dropout 0.25 to 0.3 on the heads'
input and none in the LoRA; stage 2 at 1e-5 to 2e-5 (ours 5e-5) with, it seems, three groupings of every passage per epoch; 5% groups with
a passage of another prompt; two or three runs averaged in weight space. The gap is as wide for passages read alone (Phi-4: 0.667
against 0.564), so grouping is not the reason. Which of the differences matters is not measured. Not known: their pool and their
first stage.

### Our own reader in their layout, and their Qwen reader trained further (December 26)

`spark-cluster-qwen14b`: 142,503 pool passages once (13 h), then train.csv. Out of fold 0.678 (0.660 to 0.695) against 0.639 for our first
14B reader. `continue`: their Qwen3-14B on 54,000 of the same passages plus two copies of train.csv (5.4 h).

These sets lack 6 of the 18 models each, so naming an absent one is always wrong and anything that steers away from them looks like a gain
(aryanawasthiteykik's public "fake gain" notebook). Hence two columns: the choice among all 18, and among the models that are present.

| Balanced accuracy | kirderf, all / present | coltondowning, all / present |
|---|---|---|
| Qwen3-14B: theirs | 0.761 / 0.810 | 0.507 / 0.549 |
| Qwen3-14B: ours from scratch in their layout | 0.699 / 0.757 | 0.432 / 0.494 |
| the same before train.csv | 0.683 / 0.754 | 0.449 / 0.491 |
| Qwen3-14B: theirs, continued by us | 0.761 / 0.821 | 0.531 / 0.563 |
| All five of theirs, published weights / equal weights, all 18 | 0.789 / 0.792 | 0.558 / 0.553 |

| Difference to the five with equal weights, present models only | kirderf | coltondowning |
|---|---|---|
| continued Qwen in place of theirs | +0.004 (+0.001 to +0.008) | +0.014 (+0.003 to +0.026) |
| continued Qwen as a sixth reader | +0.003 (0.000 to +0.007) | +0.018 (+0.008 to +0.028) |
| our scratch reader as a sixth | -0.002 (-0.005 to +0.002) | +0.007 (-0.006 to +0.021) |
| any one of the five left out, all 18 | -0.001 to -0.005 | -0.006 to +0.005 |

With the published weights the swap is worth only +0.000 and +0.003, and among all 18 the kirderf gain is +0.0015 (-0.003 to +0.005). These are
several looks at the same passages, so read the small gains as hints.

**Why our scratch reader stays 0.05 to 0.07 behind.** Layout, base model and forward pass are the same, and the gap is as wide on
coltondowning as on kirderf, so it is not about kirderf's style. What was checked:

- Where: Claude (right sibling 0.80 against 0.87) and GPT (0.69 against 0.75), not Gemini (0.69 against 0.68). For GPT-5.6 Luna, Sol and
  Terra 98 to 100% of our pool comes from one source (adisak); for Claude 58 to 66%.
- Amount of training: accuracy on pool passages the reader had not seen yet kept rising to the last step (0.65 at half of stage 1, 0.70 to
  0.74 at the end), so one pass over 142,503 passages did not exhaust it. Part of that rise is the falling learning rate.
- Averaging: their file is the mean of two runs. The mean of our five fold readers and the final one (`soup`) scores 0.704 / 0.760 on
  kirderf and 0.428 / 0.495 on coltondowning: +0.005 (+0.001 to +0.009) and -0.005 (-0.015 to +0.005) among all 18, so at most a tenth of the gap.
  Averaging separate stage 1 runs, as their file names suggest, was not tried.
- Unknown: the size of their pool and their first stage. No published `meta.json` says; `stage1_per_model: 59398` is from our own continued
  run, where the field holds the number of passages.

**What a further reader can add.** Five readers of about 0.76 make 0.79, and each is worth 0.001 to 0.005 on kirderf. So even a scratch reader as
good as theirs would add little. Training theirs further is cheaper and did more: accuracy on each new batch, measured before learning from
it, rose from 0.717 to 0.752 (first to last fifth of the run, train.csv copies included) and had not levelled off.

**New data they cannot have used in full:** `adisak/name-that-llm-generated-passages-18-models` (CC BY 4.0, December 3): 111,480
passages, 8,900 prompts with 12 models each on average, served model recorded per row. Our first pool lost all of it because the
Open Pool copy has no served model. The same pipeline version is listed in their other dataset (`ntl-v20-models`) two days earlier.

## What moved the public leaderboard

TF-IDF 0.32; LoRA reader 0.54 to 0.56; two-stage training on a public pool 0.59; larger pools 0.65; GLM likelihood features
0.69 to 0.73; Qwen3.8-27B reader 0.754; joint readers of several answers (Phi-4, Qwen3-14B) 0.764; plus Mistral-24B 0.769.
Gemma-4 31B as well 0.773; groups of up to six answers 0.775 to 0.776 (alone +0.001 to +0.002; groups of eight +0.001); four readers with equal
weights 0.780, against 0.769 for the same team's run with the published weights, though they also changed the time limits (nomechka). Two other
reweightings that take from Mistral report 0.778 and 0.779. Titles with 0.795 to 0.814 are version names, not scores we could confirm. Prizes start around 0.835. Public notes put the rest of the gap in sibling confusions, which depend on training passages
made with the same settings as the organisers', and on stronger joint readers.

## Rules on data

The host (discussion 752084) allows training on public community datasets and on passages you generate yourself at reasonable
cost; spending more on tokens than a prize is worth ($5,000) "would be considered unreasonable". Not answered by the host:
whether using similarity between hidden test passages (`grouping.py`) is acceptable. Reading passages one by one is the
fallback: set `mode=single`.

Pool: "Name That LLM Open Pool" by crtproduction (CC BY-SA 4.0) and "NTL Claude API Generations" by kaanefekeles (CC0).
Kept 138,884 of 482,593 rows plus the CC0 set: open licence, recorded serving model equal to the label, no Benchmarks-proxy
rows from after the host's ruling, no Gemini 3.7 rows that 3.8 may have answered, no training prompts. Scarcest: Qwen3.8-Max (1,745).

**Cost of generating more** (nothing was generated). Costs logged in the public kirderf dataset average $0.142 for one answer
from each of 12 of the models. The other six have no logged cost; at an assumed $0.015 each a full set of 18 is about $0.23, so 1,000 prompts
(18,000 passages) cost about $230 and 5,000 about $1,200. Only Qwen, GLM, Gemini 3.7 and Fable rows at 2,000 each: roughly $150
at that assumed price. These need the owner's approval.

## Offline notebook (9 hours, two T4)

`infer.py` keeps a valid `submission.parquet` on disk from the first second, improves it after every member, and refits the
blend for the members that finished.

| Step | Time on T4 (estimate) |
|---|---|
| stylometry and pool n-grams, CPU | 2 min (measured on a desktop) |
| 8B reader / 14B reader / 24B reader, NF4, first two thirds of the layers | 13 / 24 / 39 min, plus 5 to 15 min each to load |
| all four queued readers | about 2.5 h, leaving room for a 27B reader and GLM likelihood features |

`reader verify` repeats fold 0 with 4 bits and fp16 and compares it with the saved scores; the queue does this for every reader.

Plan with the public parts. Times marked * are from public notebooks, the others are estimates:

| Part | Time | Everybody has it? |
|---|---|---|
| public 0.773 notebook: lean base, four published readers, GLM and Kimi likelihoods, reviews | up to 5.3 h* | yes |
| fifth published reader (OLMo-3.1 32B, 4 bits) | about 0.8 h | weights yes, not in the public notebooks scored so far |
| our continued readers, each in place of the published one | 0 h extra (14B: 16 min* each) | no |
| our reader from scratch in their layout | about 0.4 h | no |

That is about 6.5 h. Run times on Kaggle vary by hours, so keep the rest free. If grouping by prompt is ruled out, start
`infer.py` with `--alone`: every passage is then read by itself. The blend weights were fitted on grouped scores.

`pack.py` collects our side of it in one local folder (code, adapters, out-of-fold scores, the pool cut to the passages used, the
`bitsandbytes` wheel) and uploads nothing. `kaggle_notebook.py` is the script for `notebook build`: it finds that folder, the
competition files and Kaggle's own copy of the base weights (`qwen-lm/qwen-3/Transformers/8b-base/1`, `14b-base/1`) by content,
installs the wheel and starts `infer.py`. T4 has no bf16, so the notebook uses fp16.

**Trap found in a rehearsal on fold 0:** the pool n-gram member must train on as many pool passages per model as its
out-of-fold scores did (4,000). `infer.py` used 1,000: no error, 0.467 instead of 0.500 without a reader. The number now travels inside `oof.npz`.

## Models

Published readers: `stupidxie/ntl-v24-assets` version 1 (CC0). Only its safetensors, npz and json files are used, never its binaries.
The layout was worked out by omerfarukmerey in public notebooks; `bicluster.py` is our own code.

| Repo | Revision | Size | Licence | Layers used |
|---|---|---|---|---|
| Qwen/Qwen3-8B-Base | 49e3418f | 16.4 GB | Apache-2.0 | 24 of 36 |
| Qwen/Qwen3-14B-Base | 0b0bd373 | 29.6 GB | Apache-2.0 | 27 of 40 |
| microsoft/phi-4 | 2db69c1c | 29.3 GB | MIT | 27 of 40 |
| mistralai/Mistral-Small-24B-Base-2501 | b0a2e4ed | 47 GB | Apache-2.0 | 28 of 40 |
| google/gemma-4-31B | 5bbc2fb1 | 62 GB | Apache-2.0 | published reader only, all 60 |
| allenai/Olmo-3.1-32B-Instruct | ac0587e4 | 64 GB | Apache-2.0 | published reader only, all 64 |

Later candidate: Qwen/Qwen3.8-27B (Apache-2.0; recurrent layers, so one passage at a time).
transformers 5 loads third-party layer kernels from the Hub by default; `reader.py` turns that off.
