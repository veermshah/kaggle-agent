# Self-improvement (`main.py evolve`)

The agent can improve its own research strategy. The design follows DGM-Hyperagents
([Zhang et al. 2026](https://arxiv.org/abs/2603.19461)): the part that solves the task and the part that writes the
next version are one editable unit, and an archive keeps every working version as a possible starting point. No code
is taken from their repository, whose licence is non-commercial.

[Surina et al. 2026](https://arxiv.org/abs/2612.06167) found that evolved editors do not consistently beat the
editor they started from. So whether ours got better at improving is measured (`evolve editor-test`), not assumed.

## What a variant is

`workspaces/evolution/variants/<id>/` holds:

| File | Role | Who writes it |
|---|---|---|
| `policy.py` | Task agent: `class Policy(HeuristicAgent)`, decides which experiments to run | editor |
| `improve.md` | Meta agent: the procedure the editor follows to write the next variant | editor |
| `memory.md` | What the lineage learned: results, causes, failed ideas | editor |
| `meta.json` | id, parent, generation, editor, sha256 of the three files | the loop only |

The editor may change all three, `improve.md` included. That is the metacognitive part.

## What stays fixed

The evaluator, benchmark tasks, parent selection, budgets, adoption, frozen folds, submissions, rules, credentials
and permissions are outside a variant and cannot be edited by one. A policy only returns declarative specs, which
`normalize_spec` validates. It cannot propose `custom:` features, `outside` predictions, or anything that `requires`
a rule decision. It runs in a child process without secrets, with a time limit, after a static screen.

A variant never goes live by itself. `evolve adopt` is refused for headless agents.

## Benchmark

Each task is a small competition with a hidden test set, built locally: synthetic data from several different
structures, plus real datasets bundled with scikit-learn. No Kaggle data and no network. Tasks have three splits:

| Split | Used for | What the editor sees |
|---|---|---|
| `search` | feedback | every experiment and score |
| `select` | parent selection and ranking | the mean only |
| `test` | the adoption decision | nothing |

A replay gives a policy a simulated time budget. Each round it proposes experiments, they run, and the clock advances
by their cost. The model with the best CV is scored on the hidden test set at 25%, 50% and 100% of the
budget. Scores are scaled so 0 is a default LightGBM and 1 is a frozen strong reference; the task score is the mean of
the three. Results are cached by content, so a repeated experiment costs nothing and has the same duration for every
variant. That makes comparisons paired.

Cost is a formula, not a measurement (`evolution/cost.py`): trees grown, their size and rows read, times coefficients
fitted once to real CPU times. A measured time would make an idea look slower when the machine is busy. `search` and
`select` have 4 tasks each and `test` has 8, because the adoption check resamples tasks. After a change to a generator
or an expert list, run `python -m evolution.bench references --home DIR --seeds 0 1 2`: it rewrites
`evolution/references.json`, and a task whose data no longer fits its reference is refused.
`python -m evolution.bench measure --home DIR` scores the built-in heuristic.

## Loop

    archive = [variant 0: Policy unchanged, starting improve.md]
    repeat for the given number of generations:
        parent = sample(archive)           # sigmoid(10 * (score - mean of top 3)) / (1 + children)
        child  = editor(parent)            # follows parent's improve.md, may rewrite it
        skip if the screen or a smoke test fails (the reason is kept for the next editor)
        score on 2 search tasks; stop if clearly worse than the parent
        score on search + select; add to the archive

Editors: `claude` (a headless Claude Code session that can read the variant and its search results and write only
those three files) and `random` (small random changes to the policy's constants, no LLM). `random` is the baseline an
LLM editor has to beat.

`evolve editor-test --a ID --b ID` gives both variants' `improve.md` the same parents and compares the children.

## Adoption

`evolve adopt --id N` runs the `test` split, three versions of each task, and compares with the current policy, paired by task and seed. It refuses
unless the bootstrap 95% interval of the difference is above zero, and refuses outright with fewer than 6 different test
tasks, because a bootstrap over so few gives intervals that are too narrow. It pins the sha256; a changed file falls back to
the built-in heuristic. A competition uses the adopted policy with `agent: {type: evolved}` in its settings.

## Interfaces

    # evolution/tasks.py
    @dataclass(frozen=True) class Task: name: str; split: str; seed: int; budget_seconds: float
    def tasks(split: str | None = None, seeds: tuple[int, ...] = (0,)) -> list[Task]
    def prepare(task: Task, home: Path) -> Workspace           # idempotent

    # evolution/bench.py
    @dataclass class Replay: task: str; split: str; score: float; checkpoints: dict[str, float]; experiments: list[dict]; error: str | None; seed: int; info: dict
    def replay(propose: Callable[[ResearchContext, int], list[Proposal]], task: Task, home: Path) -> Replay
    def evaluate(variant_dir: Path, tasks: list[Task], home: Path, workers: int = 2) -> list[Replay]
    def compare(a: list[Replay], b: list[Replay], seed: int = 0) -> dict   # {"mean", "low", "high", "n"}: a - b, paired

    # evolution/policy.py
    FILES = ("policy.py", "improve.md", "memory.md")
    def screen_policy(path: Path) -> list[str]                 # problems, empty when clean
    class PolicyProcess: __init__(variant_dir, timeout=60); propose(ctx, n) -> list[Proposal]; close()   # context manager
    class EvolvedAgent: name = "evolved"; propose(ctx, n)      # the adopted variant, raises if the sha differs
    def digest(variant_dir: Path) -> str

    # evolution/archive.py
    class Archive: __init__(root: Path); init() -> int; add(...) -> int; get(id) -> dict; list() -> list[dict]; path(id) -> Path
    def parent_weights(entries: list[dict]) -> list[float]

    # evolution/editor.py
    class Editor(Protocol): name: str; def edit(self, child_dir: Path, feedback_dir: Path, generations_left: int) -> dict
    class RandomEditor, class ClaudeEditor

    # evolution/loop.py
    def run(archive, editor, generations, home, workers, seed) -> dict
    def editor_test(archive, a, b, parents, home, workers) -> dict
    def adopt(archive, variant_id, home, workers) -> dict

State lives in `workspaces/evolution/` (git-ignored). Benchmark competitions use their own `KAGGLE_AGENT_HOME` below
it, so they never touch the real tracker.

## Interface changes made while building

- `PolicyProcess(variant_dir, timeout=60, *, numeric_columns=None, has_categorical=True, expected=None)`. The context
  holds no column lists, so callers pass them from the workspace config; without them a replayed policy differs from the
  live one. The child starts in the constructor, so `PolicyError` can come from there. `.dropped` says why proposals from
  the last call were refused, and the editor sees it.
- `install(variant_dir, info=None)` returns the pin and stores `info` in `live.json`. The previous variant stays in
  `live.previous/`; a second `rollback()` undoes the first. It does not check the caller: the commands refuse headless
  agents.
- `START_POLICY` in `evolution/policy.py` is variant 0's `policy.py`.
- A policy never sees published predictions (`ctx.outside` is None for it). Only the fallback heuristic proposes those.
- The screen and the child process are defence in depth, not a sandbox: a bug in CPython, numpy or pandas could get past
  them. Adoption therefore stays a person's decision, after reading the diff.
- `loop.run(..., *, max_hours, max_cost)` and `loop.editor_test(..., *, editor, children=3, max_hours, max_cost)`. The
  limits are checked between generations, so a run can go over `max_hours` by one generation.
- New loop functions behind the commands: `init`, `stop`, `rollback`, `overview` and `show`. `evolution/feedback.py`
  writes what an editor may read.
- The archive also has `replays`, `record_start`, `lineage` and `clean`. It is tied to the task list,
  `bench.BENCH_VERSION` and `bench.scale()` (the task, cost and reference files): after a benchmark change, old scores cannot be compared, so a new archive is needed.

## Running nonstop

`evolve run --continuous` keeps adding variants until `evolve stop`. It pauses when the last 24 hours cost `--daily-cost`
(default 10 USD as the claude CLI reports it; read from the log, so a restart gets no new allowance), and it waits 15
to 60 minutes after an editor failure such as a used-up plan. It never adopts a variant: `adopt` needs the run to be
stopped first, and stays a person's decision.
