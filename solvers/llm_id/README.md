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
| Blend with Qwen3-8B | **0.622** (0.604 to 0.638) |
| Qwen3-8B fold 0 in 4 bits and fp16, as on a T4 | 0.589, saved scores 0.591 |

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

## What moved the public leaderboard

TF-IDF 0.32; LoRA reader 0.54 to 0.56; two-stage training on a public pool 0.59; larger pools 0.65; GLM likelihood features
0.69 to 0.73; Qwen3.8-27B reader 0.754; joint readers of several answers (Phi-4, Qwen3-14B) 0.764; plus Mistral-24B 0.769.
Prizes start around 0.835. Public notes put the rest of the gap in sibling confusions, which depend on training passages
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

`pack.py` collects our side of it in one local folder (code, adapters, out-of-fold scores, the pool cut to the passages used, the
`bitsandbytes` wheel) and uploads nothing. `kaggle_notebook.py` is the script for `notebook build`: it finds that folder, the
competition files and Kaggle's own copy of the base weights (`qwen-lm/qwen-3/Transformers/8b-base/1`, `14b-base/1`) by content,
installs the wheel and starts `infer.py`. T4 has no bf16, so the notebook uses fp16.

**Trap found in a rehearsal on fold 0:** the pool n-gram member must train on as many pool passages per model as its
out-of-fold scores did (4,000). `infer.py` used 1,000: no error, 0.467 instead of 0.500 without a reader. The number now travels inside `oof.npz`.

## Models

| Repo | Revision | Size | Licence | Layers used |
|---|---|---|---|---|
| Qwen/Qwen3-8B-Base | 49e3418f | 16.4 GB | Apache-2.0 | 24 of 36 |
| Qwen/Qwen3-14B-Base | 0b0bd373 | 29.6 GB | Apache-2.0 | 27 of 40 |
| microsoft/phi-4 | 2db69c1c | 29.3 GB | MIT | 27 of 40 |
| mistralai/Mistral-Small-24B-Base-2501 | b0a2e4ed | 47 GB | Apache-2.0 | 28 of 40 |

Later candidates: Qwen/Qwen3.8-27B (Apache-2.0; recurrent layers, so one passage at a time) and google/gemma-4-31B (Apache-2.0).
transformers 5 loads third-party layer kernels from the Hub by default; `reader.py` turns that off.
