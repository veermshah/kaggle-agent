# kaggle-agent

[![tests](https://github.com/veermshah/kaggle-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/veermshah/kaggle-agent/actions/workflows/tests.yml)

An autonomous, reusable agent for Kaggle competitions. Point it at a competition slug and it downloads the
data, profiles it, freezes a validation scheme, trains baselines, then keeps proposing, running and
evaluating experiments (hyperparameter search, feature engineering, model selection, ensembling) for as long
as you let it. It tracks everything in SQLite and only submits to Kaggle with your approval.

Tabular classification and regression are production-ready. Image classification has a working GPU
training adapter; NLP is a planned adapter.

```
                 ┌─────────────── research agents ───────────────┐
                 │ heuristic (default) · any LLM CLI · Claude API │
                 └───────────────────────┬───────────────────────┘
                              proposals (validated JSON specs)
 CLI / HTTP API / dashboard ──► SQLite queue ◄── scheduler daemon ──► worker subprocesses (1 GPU + N CPU)
   (Claude Code, Devin, you)        │                                    │ fixed folds, fold checkpoints
                                    ▼                                    ▼
                         experiments · submissions · events      oof / test / holdout predictions
```

## Setup

Python 3.12+ on Windows, macOS or Linux. Tabular training runs on CPU everywhere; XGBoost and CatBoost
also use an NVIDIA GPU when one is present (Windows or Linux with CUDA). The test suite needs no
credentials and no GPU.

### Windows (PowerShell)

```powershell
cd C:\Users\<you>\cs\kaggle-agent
py -3.13 -m venv .venv --system-site-packages   # reuses an existing CUDA torch install
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py gpu        # hardware, CUDA, and which libraries can really train on your GPU
python -m pytest tests    # ~3 minutes, no credentials needed
```

`--system-site-packages` lets the venv reuse an already-installed CUDA build of PyTorch. If you have none,
install one that matches your driver (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu128`
for RTX 50-series). PyTorch is needed for
the neural tabular families (`realmlp`, `tabm`, `gentf`, `gpt2row`) and the vision adapter; everything else runs
without it. `gpt2row` also needs `pip install tokenizers safetensors`.

### macOS and Linux

```sh
cd ~/kaggle-agent
brew install libomp                      # macOS only: OpenMP runtime for LightGBM and XGBoost
python3 -m venv .venv                    # Linux with a CUDA PyTorch install: add --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt
python main.py gpu                       # reports which libraries can use a GPU (none on macOS)
python -m pytest tests                   # ~8 minutes on an Apple M5 Pro, no credentials needed
```

On Linux, `libgomp` (usually already installed with GCC) covers OpenMP. Apple Silicon has no CUDA, so
`main.py gpu` reports no GPU capabilities and every family trains on CPU; the vision adapter is CUDA-only.
The commands in the rest of this README are written for PowerShell; on macOS and Linux use `/` in paths
(e.g. `data/mock-binary`).

**Kaggle credentials** (never committed): run `kaggle auth login`, or click **Generate New Token** under
"API Tokens (Recommended)" at https://www.kaggle.com/settings/api (not the legacy kaggle.json key) and either set `KAGGLE_API_TOKEN` (in a git-ignored `.env`; see
`.env.example`) or save it to `%USERPROFILE%\.kaggle\access_token` (`~/.kaggle/access_token` on macOS and Linux). You must join each competition and
accept its rules on kaggle.com yourself. The agent never automates the website.

## Cloud sessions (Claude Code on claude.ai/code)

The agent can run inside a Claude Code cloud session, with Claude itself as the research agent. `CLAUDE.md` is
the runbook Claude follows; `.claude/settings.json` runs `scripts/cloud-setup.sh` at session start (CPU venv at
`~/.venvs/kaggle-agent` from `requirements-cloud.txt`, cloud-sized `config/local.yaml`) and makes Claude Code
ask you before any submission, autosubmit, rule decision, code approval, validation reset or cleanup.

One-time setup, in the cloud environment's settings on claude.ai/code:

1. **Network access: Custom**, with these allowed domains, and tick *Also include default list of common
   package managers* (the setup script needs PyPI):
   ```
   kaggle.com
   *.kaggle.com
   storage.googleapis.com
   ```
   `storage.googleapis.com` serves the competition file downloads.
2. **Environment variables**: `KAGGLE_API_TOKEN=<token from kaggle.com/settings/api>`. Anyone who can use the
   environment can read its variables, so keep the environment personal. `KAGGLE_USERNAME` + `KAGGLE_KEY`
   (legacy kaggle.json values) also work.
3. Optional, for faster session starts: set the environment's **setup script** to the line below. The
   environment snapshot then keeps the venv, and the SessionStart hook finds it already built.
   ```sh
   python3 -m venv ~/.venvs/kaggle-agent && ~/.venvs/kaggle-agent/bin/pip install -q numpy pandas scipy scikit-learn pyarrow pyyaml joblib psutil lightgbm xgboost catboost optuna kaggle pytest
   ```

Then open a session on this repo and ask, for example: *"Run the kaggle agent on playground-series-s5e10 for
3 hours."* Join the competition and accept its rules on kaggle.com first. Claude onboards it, runs baselines,
keeps the experiment queue full while the daemon trains, prepares the best submission and asks you before it
submits. With no credentials, ask for a mock run instead.

Limits: about 4 vCPUs, 16 GB RAM and 30 GB disk, no GPU, so it suits tabular competitions. The VM pauses when
Claude is idle and is wiped after the session, so a run lasts as long as Claude's turn, and Claude pushes the
report and research notes to a `runs/<slug>` branch at the end. It never commits competition data.

## Quick start

Offline, with a synthetic competition (simulated submissions scored against a hidden answer key):

```powershell
python main.py mock create --kind binary --out data\mock-binary
python main.py start --competition mock-binary --data-dir data\mock-binary
python main.py baseline --run                 # every suitable model family
python main.py loop --max-experiments 20      # autonomous research
python main.py report --print                 # what worked, what failed, what is next
python main.py dashboard                      # http://127.0.0.1:8501
```

A real competition:

```powershell
python main.py start --competition playground-series-s5e10
python main.py rules set --external-data forbidden --pretrained-models allowed   # after reading the rules
python main.py loop --max-hours 48
python main.py exp leaderboard
python main.py promote --id 42                # reveals the holdout score for that model
python main.py submit prepare --exp-id 42     # validated CSV, queued for approval
python main.py submit approve --id 1          # human-only: needs an interactive terminal
python main.py submit refresh                 # pulls the public LB score
```

Every command prints one JSON object (`{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`) and
exits non-zero on failure. Logs go to stderr. `-c SLUG` targets a competition; otherwise the last started
one is used.

## What happens on `start`

1. Metadata comes from the Kaggle API: title, metric name, deadline, daily submission limit, whether it is a
   code competition, and whether you have joined.
2. Files are downloaded and zip archives are extracted safely (path traversal refused). Nothing downloaded is executed.
3. The profiler identifies train/test/sample files, id and target columns, the task (binary / multiclass /
   regression), submission format (probability / label / per-class probabilities / value), class order, and
   column types (numeric, categorical, datetime, text, dropped id-like/constant).
4. Integrity checks run: single-column target leakage, duplicate rows, train/test row overlap (contamination),
   adversarial validation for distribution shift, group columns disjoint from test, test-after-train time ordering.
5. The metric is mapped from Kaggle's metric name (falls back to a task default with a warning; override with `--metric`).
6. The validation scheme is chosen and frozen (see below).
7. `workspaces/<slug>/competition.yaml` is written. Edit it to override anything, then re-run `start`.
   Your rule decisions, validation overrides and autosubmit settings survive re-onboarding.

## Validation integrity

- **Strategy** is chosen from the data: time-series when test is later than train, group K-fold when a
  group-like column is disjoint between train and test, stratified K-fold for classification, K-fold for regression.
  It can be overridden in `competition.yaml` (`validation: {strategy, n_splits, group_column, time_column, holdout_fraction}`).
- **Folds are frozen** in `folds.csv` and hashed. Every experiment records the hash; scores are only
  compared within one validation version, and a tampered `folds.csv` stops training. Changing folds is a
  deliberate `validation reset --yes` that creates a new version.
- **Final holdout** (default 10% when train has ≥2000 rows) is never used for selection. Each experiment
  computes a holdout score, but it is hidden from listings, the research context and agents. It is shown
  only when you `promote` a model, with a warning if it falls well short of CV.
- Early stopping uses the validation fold (standard practice). Target encoding is fit out-of-fold inside
  each training fold. Ensemble weights and calibration are fit with nested CV, so ensemble scores are honest.
- Out-of-fold predictions are kept for every experiment, and ensembles blend them.
- The public leaderboard is recorded for reference only. Selection always uses local CV.

## The research loop

`python main.py loop` runs a daemon that:

1. recovers interrupted experiments (dead workers are re-queued and resume from per-fold checkpoints),
2. asks the research agent for proposals when the queue is low; every proposal has a stated hypothesis,
3. dispatches each experiment to its own subprocess (one GPU-heavy job at a time, CPU jobs alongside),
4. kills experiments that exceed `max_experiment_seconds`, retries crashed ones up to `max_attempts`, re-queues GPU OOMs on CPU,
5. checks periodically whether a better model is waiting to be submitted (only if you enabled autosubmit) and
   polls for pending scores,
6. stops on its budget (`--max-hours`, `--max-experiments`), when nothing improves for `stop_after_no_improvement`
   experiments of this run, when the agent has nothing new, on `python main.py stop`, or when free disk falls below `min_free_disk_gb`.

The LLM does not need to stay connected: all state is in SQLite, so you can kill the daemon or reboot and
run `python main.py resume`.

**Default heuristic strategy** (`agents/heuristic.py`). Candidate experiments fall into arms:

| arm | what it does |
|---|---|
| `baseline:<family>` | default LightGBM, XGBoost, CatBoost, linear, ExtraTrees, RF (chosen by data size), GLMBoost (binary / regression, 5,000+ rows), plus RealMLP and TabM when PyTorch sees a CUDA GPU; on binary tasks with 20,000+ rows then GenTF, a generative transformer (~45 min for 700k rows x 27 features) |
| `tune:<family>` | Optuna TPE + median pruning on the two strongest families and the best neural one, which gets fewer, longer trials (study persisted, resumable, warm-started) |
| `features:<family>:<recipe>` | adds one feature recipe to the best model (count/target encoding, missing flags, datetime parts, row stats, interactions, log transforms, text lengths) |
| `robust:linear` | regression, up to 50,000 rows: a lasso that takes logs of long-tailed columns and refits without extreme training rows (`l1`, `log_skewed`, `trim`) |
| `target:` | log1p target for skewed non-negative regression targets |
| `revisit:<family>` | carries a winning feature set to the other families |
| `te:<family>` | target encodings of exact high-cardinality values, their crosses with key columns, in-fold selected pairs, several smoothing levels |
| `ensemble`, `stack`, `calibrate` | hill-climbing blends in logit space (signed) and rank space, regularized stacking; Platt calibration for log loss |
| `seed:` | seed-bagged copies of the best model for ensemble diversity |
| `retry:` | re-runs GPU failures on CPU |
| `refine:` | fills rounds when the arms above run dry: longer re-tuning, nearby parameters, feature subsets, bigger seed bags |

Candidates are scored by arm prior + observed improvement rate + UCB exploration bonus − expected compute.
An arm that fails to improve `arm_patience` times in a row is parked, and it's unparked when the global
best moves (new evidence). Ensembles are cheap and never parked; each variant re-runs after `ensemble_every` new
models. A run counts as improved when its gain exceeds the noise of the per-fold differences to the previous best
(`min_improvement: auto`), or a fixed amount if you set a number under `loop:`. Identical specs are never run twice (fingerprints). Failures are remembered and
not retried unless you `exp requeue` them. Exploratory arms are capped at `exploration_budget`.

## Agent control interface (Claude Code, Devin, MCP)

Everything an agent needs is a CLI command with JSON output:

| need | command |
|---|---|
| competition info | `status`, `info --profile`, `rules show`, `validation show` |
| history / metrics | `exp list`, `exp leaderboard`, `exp show --id N`, `exp compare --ids 3 7`, `events` |
| logs / failures | `exp logs --id N`, `exp failures` |
| what to try next | `exp suggest` (heuristic agent's ranked ideas) |
| propose | `exp propose --spec '{"model":"xgb","params":{"max_depth":4},"features":["count_encoding"]}' --hypothesis "..."` |
| run | `exp run --id N`, `loop`, `resume`, `stop` |
| select / submit | `promote --id N`, `submit prepare --exp-id N` (approval stays with a human) |
| solver results | `solver register --name NAME --file FILE` |
| code competitions | `notebook build`, `push`, `wait`, `list` (refused for headless research agents) |

Specs are declarative and validated: known model families, feature recipes and scalar parameters only.
For new feature ideas, an agent can write `workspaces/<slug>/custom_features/<name>.py` defining
`transform(df) -> DataFrame` and reference it as `"features": ["custom:<name>"]`. It runs only after a
human reviews it and runs `features approve --name <name>`; any edit revokes the approval. A module can
declare `REQUIRES = ["external_data"]`, and the rule gates apply to it too.

**Remote control without a local GPU:** run `python main.py serve` on the GPU machine with
`KAGGLE_AGENT_API_TOKEN` set (≥16 chars). The HTTP API (see `agents/api_server.py`) mirrors the CLI
(`GET /status`, `POST /experiments`, `POST /loop/start`, ...). It binds to 127.0.0.1 by default; reach it
over an SSH tunnel or similar, and never expose it directly to the internet. It has no submission-approval route.

**Plugging in an LLM as the research agent** (per competition, in `competition.yaml`):

```yaml
agent:
  type: command                 # any program: gets the research context JSON on stdin,
  command: ["claude", "-p"]     # prints {"proposals": [{"spec": ..., "hypothesis": ..., "arm": ...}]}
  timeout: 600
# or
agent:
  type: anthropic               # direct Claude API (pip install anthropic; ANTHROPIC_API_KEY)
  model: claude-opus-5-5
  effort: high
```

**Free, local alternative** (Ollama or any OpenAI-compatible server such as LM Studio or llama.cpp):

```yaml
agent:
  type: local
  model: qwen3:8b          # `ollama pull qwen3:8b`
  think: true
```

The model is unloaded after each call (`keep_alive: 0`) and is never loaded while a GPU experiment runs
(`defer_while_gpu_busy`), so it does not compete with training for VRAM. Those rounds fall back to the
heuristic. A small context is sent so 8B-class models stay accurate. Measured on this machine:
qwen3:8b with thinking gave 4/4 valid, novel proposals in ~12 s; llama3.1:8b gave 3/4.

LLM proposals are validated like any others, and the heuristic agent fills any gap or covers a failure.
The `anthropic` agent enables Claude API server-side refusal fallbacks (`fallbacks: "default"`). Calls are
billed to your Anthropic account.

## Autonomous Claude Code research loop

```powershell
python main.py research -c <slug> --with-daemon      # runs for days; Ctrl+C or create workspaces/<slug>/STOP_RESEARCH
python main.py research -c <slug> --once             # a single session now
```

The daemon keeps the GPU busy without any LLM. About every 45 minutes, once at least 3 new results exist
(set `research: {every_minutes, min_new_results, session_timeout, max_sessions, model}` in competition.yaml),
a fresh headless `claude -p` session starts. It reads the report and its own `research_notes.md`, studies the
data (`main.py data --column X`), writes feature modules into `custom_features/`, queues experiments with
hypotheses, and updates the notes for the next session. Fresh context each session, with memory in SQLite plus
the notes file, so it can run for days. It uses your Claude Code plan; each session's transcript summary and
reported cost are saved in `workspaces/<slug>/logs/research/`.

Sandbox: `--permission-mode dontAsk` with an allow-list (main.py commands, read-only tools, and writes only to
`custom_features/` and the notes file). With `KAGGLE_AGENT_ROLE=agent`, main.py refuses approvals, rule and
validation changes, autosubmit, and cleanup. New feature code is screened statically (pandas/numpy-style
imports only; no file, network, process or `eval`/`exec` access) and runs only after approval:

```powershell
python main.py features list -c <slug>                       # shows approval state + screen findings
python main.py features approve --name cabin_group -c <slug> # after reading the file
python main.py features auto-approve --state on -c <slug>    # opt-in: approve code that passes the screen
```

With auto-approve on, nothing waits for you, but agent-written code then runs on your machine after only a
static screen (inside a time-limited worker process). It's your call per competition. To make it the default
everywhere, set `custom_code: {auto_approve: true}` in the git-ignored `config/local.yaml`.

**Running Python safely.** Sessions cannot run arbitrary Python: that would expose your `.env` tokens, your
files and the network, and competition data is untrusted text that could steer an agent (prompt injection).
Instead they get two sandboxed commands. Both screen the code, run it in a separate process with a timeout,
and strip secret-looking environment variables (and skip `.env`):

- `features test --name X` runs a feature module on the real data and reports new columns, null/constant
  columns, likely-leakage flags and a quick one-fold score delta versus the base features.
- `analyze --name X` runs `analysis/X.py` defining `analyze(train, test)` (train includes the target) and
  returns its JSON-serialisable result, for exploration.

For fully unrestricted Python, run the whole system inside a container or WSL distro that has no
credentials mounted.

## Self-improvement

The agent can evolve its own research strategy on a local benchmark (no Kaggle data, no submissions). An archive keeps
every version; each generation picks a parent, lets an editor write a child, and scores it.

```powershell
python main.py evolve init                                          # score the built-in strategy
python main.py evolve run --editor random --generations 20          # baseline: random changes, no LLM
python main.py evolve run --editor claude --generations 10 --max-cost 20 --max-hours 8
python main.py evolve run --editor claude --continuous --daily-cost 10   # nonstop until `evolve stop`
python main.py evolve list                                          # also: show --id N, stop
python main.py evolve editor-test --a 7 --b 0 --editor claude       # did it get better at improving itself?
python main.py evolve adopt --id 7                                  # only with a clear win on unseen tasks; rollback undoes it
```

It can also write whole models itself, one file at a time, and keep what scores better on the frozen folds:
`python main.py autoresearch run -c SLUG` ([docs/autoresearch.md](docs/autoresearch.md)).

A version never goes live by itself, and headless sessions cannot run these commands. The Claude editor has no shell and
no network, and can write only the three files of the new version. A run continues where the last one stopped. Design,
limits and what stays fixed: [docs/self-improvement.md](docs/self-improvement.md).

## Live status for the public site

`python main.py publish` keeps a public website up to date with what the agent is doing: scores, models tried,
submissions, leaderboard rank, GPU/CPU load. It works alongside the daemon, only reads the database, and covers every
real competition at once (simulated ones are left out).

```powershell
python main.py publish --dry-run     # print exactly what would be sent; no network, nothing written
python main.py publish --once        # send one snapshot
python main.py publish               # keep sending: on every change, at least every 30 s; Ctrl+C stops
```

Set the site address in the git-ignored `config/local.yaml` (`publish: {url: https://...}`) and save the site's token
to `config/site_token.txt` (also git-ignored), or use `KAGGLE_AGENT_PUBLISH_URL` and `KAGGLE_AGENT_PUBLISH_TOKEN`.

Two optional lists in the same `publish:` block add more to the page. `machines: [{name: DGX Spark, ssh: user@host}]` shows
another computer's load, read over SSH once a minute (only the name and the readings are published). `judged: [{slug: ...,
title: ..., deadline: ..., joined: ...}]` shows competitions that people judge, which have no leaderboard to follow.

The snapshot is an allow-list ([docs/live-snapshot.md](docs/live-snapshot.md)): no data, column names, feature code,
hyperparameters, errors, paths or holdout scores. A hypothesis is shown only after the competition's deadline, and only
when nothing in it looks like a path, token, name, column, code identifier or model setting.

## Submissions

- Files are built from test predictions in the exact sample-submission layout: column names and order,
  id order, row count, labels mapped back to original values (e.g. `True`/`False`), class probabilities
  normalized. They are validated before queueing.
- Submissions that repeat an earlier one are refused unless you pass `--force`: correlation ≥ 0.99999 or the same
  ranking for probabilities, ≥ 0.9995 for values and label agreement. Strong models and their blends correlate far
  above 0.9995 while their AUC still differs, so probabilities need the tighter limit.
- Daily usage is counted per UTC day from both the local records and Kaggle's own list, so manual website
  submissions also count. Limit = min(Kaggle limit, optional `submission_budget`).
- **Approval**: `submit approve` needs an interactive terminal (or the dashboard button), so automated agents cannot approve. In a Claude Code cloud session you approve in the chat instead (see "Cloud sessions").
- **Autonomous mode** is per competition and opt-in:
  `rules set --automated-submissions allowed` then `autosubmit enable --max-daily 2 --i-authorize`.
  The daemon then checks every `check_minutes` for the best model not submitted yet and sends it if its CV beats
  the best submitted CV by `min_improvement` (0.00001), within that budget. It keeps `min_gap_minutes` (120) between
  submissions and one slot free until 18:00 UTC, and relaxes both as midnight or the deadline approaches. Models that
  find the budget spent go out the next day. Models you rejected or have pending are never sent. Override any
  `autosubmit:` default from `config/defaults.yaml` in the competition's `competition.yaml`.
- Disabled submissions or not having joined the competition block API submission. A code competition accepts only
  notebooks, any other competition only files (next two sections).
  Simulated submissions (local data source) are labelled as simulated and never touch Kaggle.

### Code competitions (notebook-only)

For these, Kaggle reruns your notebook on the hidden test set. The agent handles them with private, offline notebooks:

```sh
python main.py start -c SLUG --kind notebook --metric roc_auc   # or a normal `start` if the models train here
python main.py notebook build --name my-model --script infer.py --gpu --dataset ME/my-weights --cv-score 0.81
python main.py notebook push --name my-model                    # human-only, or --autonomous (see below)
python main.py notebook wait --name my-model --minutes 60       # checks the run's output, prints the experiment id
python main.py submit prepare --exp-id N                        # then the usual approval or autosubmit
```

- `build` only writes `workspaces/<slug>/notebooks/<name>/kernel/` (the script and `kernel-metadata.json`: private,
  internet off). There is no option to change either. `--machine NvidiaTeslaT4` asks for two T4s, `--image` pins one of Kaggle's own images. Datasets and models must already be on Kaggle; nothing is uploaded for you.
- `push` uploads your code, so it needs what a submission needs: your confirmation in a terminal, or `--autonomous`
  with `autosubmit` enabled and `automated_submissions` allowed. It refuses a folder edited after `build` and a name you
  already use on Kaggle.
- Other people's datasets and notebooks need `external_data` and `pretrained_models` allowed (which of the two they
  hold cannot be seen), their models `pretrained_models`. Declare what your own datasets contain with `--requires`.
- `wait` accepts a run only if Kaggle confirms that the notebook is private and still at the pushed version, and its
  output has the sample submission's columns, ids and types. The submission names that exact version. If
  the upload's outcome is unknown the notebook is `uncertain` and has to be pushed again.
- Local CV comes from `--exp-id` (a model trained here) or `--cv-score` (your own measurement, taken as you give it).
  Without one, autosubmit leaves the notebook to you. Duplicates are judged by code and settings, because the
  output covers only the few visible test rows.

### Exactly scored competitions (solvers)

In optimization competitions a program in `solvers/<name>/` searches for a solution, and its score can be computed
locally without error. The agent does not run the solver; it takes the file it wrote:

```sh
python main.py start -c SLUG --kind exact --direction minimize --verifier solvers.NAME.verify:verify
python main.py solver register --name NAME --file path/to/submission.csv
python main.py submit prepare --exp-id N                        # or let autosubmit take it
python main.py loop --no-propose --keep-alive                   # runs the authorized autosubmit checks
```

The interface a solver plugs into is one function, `verify(path: str) -> float`: return the exact competition score of
the file, or raise if anything is invalid. A command works too: `--verifier "python solvers/NAME/verify.py {file}"`
must exit with 0 and print `{"score": 123.4}` as its last line. It runs from the repository root in its own process, without
credentials, for at most 900 s (`external.timeout` in `competition.yaml`); `KAGGLE_AGENT_DATA_DIR`, or `{data}` in a
command, is the folder with the competition's files.

The verified copy becomes an experiment with its score, visible in `status` and `exp leaderboard`. It is verified again
before it is queued. Autosubmit sends it only if it beats every score submitted so far, by hand included; any
real improvement counts unless you set `--min-improvement`. If Kaggle's score of the latest submission differs from
the verifier's, autosubmit stops until you have looked at it.

## Competition rules and safety

The Kaggle API does not expose rule text, so external data, pretrained models and automated submissions
start as `unknown`, and anything that needs them is **blocked** until you record a decision with `rules set`.
Checks run when an experiment is queued, again in the worker before training, and before every submission.
Other safeguards: no credentials in code or git; no execution of downloaded files; subprocess timeouts;
human confirmation for `validation reset`, `cleanup` and code approval; detailed logs (`train.log`,
`worker.log`, `events`).

## Resources (tuned for an RTX 5070 Ti, 16 GB)

`python main.py gpu` probes real GPU support once and caches it. On this machine, XGBoost (CUDA) and CatBoost
(GPU) train on the GPU. The LightGBM pip wheel is CPU-only. RealMLP, TabM, GenTF and gpt2row always use the
GPU when PyTorch has CUDA; without it they only run on up to 20,000 rows (gpt2row: 1,000) and are not proposed automatically. GPU is used automatically for GPU-capable families
when train has ≥ `gpu_min_rows` rows (smaller data is faster on CPU). Workers record peak RSS and GPU memory,
heartbeat to the DB, and release VRAM by exiting. The vision adapter uses bf16 autocast and channels-last.
`cleanup --yes` deletes model binaries outside the top N (predictions are kept). Disk headroom is checked
before each dispatch.

### Borrowing a second machine

`scripts/spark_guard.py` runs a long job on a Linux machine that is also used for other things (a DGX Spark, say) and
gives way to them. The job has the lowest CPU priority, pauses while another program computes on the GPU, and is asked
to end if memory runs short, so it must be able to continue from a checkpoint. Copy the file over and start it with:

```sh
nohup setsid python3 spark_guard.py --log run.log -- python train.py > /dev/null 2>&1 &    # add --cpu-only for solvers
```

## Defaults (config/defaults.yaml; override in config/local.yaml or competition.yaml `loop:`)

| setting | default | why |
|---|---|---|
| folds / seed | 5 / 42 | standard bias–variance trade-off |
| holdout | 10% if ≥2000 rows | detects selection overfitting without starving small datasets |
| GPU / CPU slots | 1 / 1 | one GPU-heavy job at a time; boosting libraries already use all cores |
| max experiment duration | 2 h | tune experiments get their Optuna timeout × 1.5; `gentf` gets 4 h and `gpt2row` 8 h per seed (`resources.max_seconds_by_model`) |
| loop budget | 24 h / 200 experiments | |
| improvement threshold | auto: 1 standard error of the paired fold differences, at least 0.001% of the score | follows the data's noise |
| arm patience | 3 | |
| stop after no improvement | 60 experiments of this run | |
| Optuna | 40 trials / 30 min per tune | |
| submissions | approval required; duplicate corr 0.9995 (probabilities 0.99999) | |

## Project layout

```
main.py                CLI (JSON in/out)
config/                defaults.yaml (+ optional local.yaml)
core/                  settings, workspace, compliance gates, resources/GPU, process control, versioning
competitions/          Kaggle client (real + local/simulated), onboarding, profiler, tabular loader, mock data, adapters
evaluation/            metrics registry, validation schemes
models/                tabular families (LightGBM/XGBoost/CatBoost/GLMBoost/sklearn), neural nets (RealMLP/TabM/GenTF/GPT-2), vision (PyTorch)
experiments/           specs, features, target encoding, trainer, tuning, ensembling, blending math, service, scheduler daemon, custom code gate
agents/                research context, heuristic strategist, command/Claude agents, HTTP API
submissions/           builder/validator, manager (approval, budget, dedupe, scoring), autosubmit pacing policy,
                       notebooks for code competitions, verified solver results
tracking/              SQLite store, Markdown report
evolution/             self-improvement of the strategy: benchmark, archive, editors, loop (docs/self-improvement.md)
publishing/            live snapshot for the public site (docs/live-snapshot.md) and the loop that posts it
dashboard/             Streamlit app
tests/                 pytest suite (mock data + mocked Kaggle API; no credentials)
workspaces/<slug>/     data, folds, experiments/<id>/{oof,test,holdout}.npy, logs, submissions (git-ignored)
```

## Playground playbook (original data, value encodings, seed bagging, stacking)

- `original add --dataset OWNER/NAME` (or `--file`) registers the dataset a Playground competition was
  synthesized from, renamed to the competition's columns, under `workspaces/<slug>/original/`. It is external
  data: specs that use it require `external_data` and stay blocked until `rules set --external-data allowed`.
- `"use_original": true` appends those rows to each training fold only; validation, holdout and the frozen
  folds never change, so CV stays comparable.
- Feature recipes: `original_target_stats` (per-value target mean and count from the original data; out of
  fold for the original rows themselves), `numeric_target_encoding` (in-fold target mean of exact numeric
  values), `categorical_combos` (pairwise combinations of low-cardinality columns).
- `"n_seeds": N` trains N seeds per fold and averages them. The heuristic agent refits its best three
  configurations this way once an ensemble exists.
- `feature_params` for target encodings (binary and regression, out-of-fold; `te_columns` cells above 5,000 rows share one in-fold value):

  | key | default | meaning |
  |---|---|---|
  | `te_columns` | none | exact values of any raw column, or combinations: `["Age", "Age+City", "A+B+C"]` |
  | `te_smoothing` | 20 | one strength, or up to four (one feature each) |
  | `te_stats` | mean | add `"count"` for value frequencies |
  | `te_n_pairs`, `te_pair_columns` | 12, all columns | for the `te_pairs` recipe, which picks interacting pairs inside each training fold |

  Wherever a column name goes, a digit key of a numeric column works too: `floor(A)`, `digit(A)` (first decimal),
  `bin20(A)` (quantile bins), `lead2(A)` and `last1(A)` (first / last digits), e.g. `["floor(A)+floor(B)", "digit(A)"]`.

- The `glmboost` family suits near-additive synthetic data: a logistic (or ridge) regression on nested encodings
  of every value, integer part, digit and the best coarse pairs, then 4-leaf trees that start from its margin. It makes
  all encodings itself, so it needs no features. Params: LightGBM's, plus `booster` (`lgbm`, or `xgb` for the GPU),
  `n_pairs`, `te_smoothing`, `glm_c` / `glm_alpha`, `pairs_to_trees`, `n_inner`, and `early_stopping: false` for a
  fixed `n_estimators`. When interactions dominate, raise `num_leaves` or stay with a normal GBDT.

- The `gpt2row` family (binary targets) fine-tunes GPT-2 small to read a row as text, label first, and scores
  log P(row | 1) - log P(row | 0). It uses pretrained weights, so the rules must allow `pretrained_models`; the first run
  downloads them (550 MB) to `~/.cache/kaggle-agent` (or `KAGGLE_AGENT_MODEL_CACHE`). With `use_original` it first trains
  on the registered original dataset; that stage is cached there too and shared by all folds and seeds. The seed also
  sets the order in which columns are read, so seeds are worth averaging or stacking. It takes about 50 minutes per
  500k-row fold with 27 columns on an RTX 5070 Ti shared with another job, and needs 4 GB of GPU memory. The heuristic agent
  never starts it by itself. Finished folds survive an interruption, a fold in progress starts over with all its seeds,
  so queue one experiment per seed instead of a large `n_seeds`.
- Ensemble spec fields: `members` (used exactly as listed) or `top_k` for an automatic, family-diverse pick;
  `max_corr` (0.9999, automatic picks only); `method` `hill_climb`, `mean`, `rank_mean` or `stack`; `space` `prob`,
  `logit` or `rank`; `allow_negative` for small negative hill-climbing weights in logit space. `stack` is a logistic
  (or ridge) model on members' logits, shrunk towards their average, with the strength chosen inside the nested CV.
  CLI: `ensemble --method hill_climb --space logit --allow-negative --top-k 40`.
- Outside predictions: `outside register --name NAME --members FILE.json` stores other people's published OOF and test
  predictions (binary targets) after checking length, scale, the stated score and near-copies, with source and licence.
  `ensemble --method stack --outside NAME` adds them to a stack. This is external data, so the rules decision must allow
  it. The checks cannot see whether a member was trained on the rows it predicts, so read how a set was made first.
  `outside use --name NAME` lets the loop add that set to its own stacks (`--name none` stops it).

## Limitations and next steps

- Multi-target / multi-label competitions are detected but not supported yet.
- The vision adapter (image classification) trains and checkpoints on GPU, but onboarding does not
  auto-detect image competitions and the heuristic agent does not propose vision experiments yet.
  NLP has only the adapter interface.
- Kaggle rule text cannot be read through the API, so rule decisions are yours to record.
- Code competitions: datasets and models a notebook needs must be uploaded by you, and a running notebook is only
  followed while `notebook wait` runs.
