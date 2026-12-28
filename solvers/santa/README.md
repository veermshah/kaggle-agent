# Santa 2026 solver

Finds short programs for Kaggle's [Santa 2026](https://www.kaggle.com/competitions/santa-2026): from a few starting
values, produce every target with as few `+ - * /` instructions as possible, in 48 registers.

## How it works

A program is treated as the *set* of values it computes; its length is the size of that set. Order and registers are
worked out separately.

| step | file | what it does |
|---|---|---|
| start | `construct.rs` | adds targets one at a time, cheapest first, with the shortest construction it can find |
| search | `anneal.rs`, `state.rs`, `pairs.rs` | slow cooling with a varying number of spare values: any value with two relations to the set may join, any value the set can do without may leave |
| rebuild | `rebuild.rs` | replaces a value and the helpers only it needs by an accidental construction, including near misses `x = a*b + r` |
| registers | `schedule.rs`, `line.rs` | anneals a lazy order, then the order itself, until 48 registers are enough |
| check | `verify.rs`, `verify.py` | exact replay in Rust before anything is saved, and an independent one in Python |

The ideas of annealing over value sets and of slow cooling with spares come from public notebooks (triwalk, and
fleongg's slow cooling engine, Apache-2.0); the code here is written from scratch.

## Use

```sh
cargo build --release          # Windows or Linux, x86 or ARM; no dependencies
santa solve  --puzzles puzzles.csv --state own --max-seconds 86400 --threads 10
santa stats  --puzzles puzzles.csv --state own --against other.csv
santa merge  --puzzles puzzles.csv --state merged --from own        # a state directory or an id,program CSV
santa export --puzzles puzzles.csv --state merged --out submission.csv
```

A state directory holds the best program per puzzle (`best/`), unfinished runs (`running/`) and a log (`runs.csv`).
Everything is replaced by renaming, so `solve` can be killed at any time and picks up where it was, at most half a
minute earlier. Only one `solve` may use a state directory at a time.

Each round gives a puzzle more time than the last: `--base` seconds for a program of 120 instructions, more for longer
ones, doubled every second round up to `--longest`. Rounds alternate between fresh starts and reheating the best
program. With `--others A.csv,DIR` half of the rounds instead *cross* the best program with a distant one for the same
puzzle: they cool from the union of both value sets. `--at-least 80` leaves out the short programs.

Fresh starts seldom work for the long 50 and 60 bit puzzles: after 5 to 8 minutes the value set usually still needs
more than 48 registers, and only the plain fallback program is kept.
`--ids`, `--sample`, `--rounds` and the annealing parameters (run `santa` without arguments) are for experiments.

Keep programs found by others in a separate state (`merged`), so that it stays clear what this solver found itself.
Solutions and submission files are never committed.

## Checking a submission

```sh
KAGGLE_AGENT_DATA_DIR=path/to/data python -c "from solvers.santa.verify import verify; print(verify('submission.csv'))"
```
