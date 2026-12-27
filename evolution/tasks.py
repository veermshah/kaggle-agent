"""Benchmark tasks: small competitions with a hidden test set, built locally.

Each task needs a different strategy to win, so a policy cannot score well with one fixed list of experiments. A seed
draws a new competition of the same kind (new effects and new rows). Column names are neutral and a replay gives every
task the same competition name, so a policy cannot look a task up by name and replay a memorised answer. The true test
targets are never written to disk: `hidden_target` generates them again when a replay is scored.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from competitions.kaggle_client import LocalDirectoryClient
from competitions.onboarding import onboard
from competitions.tabular import _key, load_tabular
from core.settings import PROJECT_ROOT, reset_settings_cache
from core.workspace import Workspace
from tracking.db import Tracker

SPLITS = ("search", "select", "test")
THREADS = 1             # per replay: small data gains nothing from more, and one thread makes LightGBM repeatable
N_TEST = 20_000         # hidden rows of a synthetic task; train stays small, so only the scoring gets more exact
TARGET = "target"
# Folders whose code decides what an experiment scores. agents/ is left out on purpose: that is what evolves.
RESULT_CODE = ("experiments", "models", "evaluation", "competitions")


@dataclass(frozen=True)
class Task:
    name: str
    split: str
    seed: int = 0
    budget_seconds: float = 75.0


# Generators: rng, rows -> features and target. All rows of a task come from one call, train first.

Data = tuple[pd.DataFrame, np.ndarray]


def _frame(num: np.ndarray | None = None, cats: list[np.ndarray] | None = None) -> pd.DataFrame:
    df = pd.DataFrame({f"num_{i}": c for i, c in enumerate(np.round(num, 4).T)} if num is not None else {})
    for i, codes in enumerate(cats or []):
        df[f"cat_{i}"] = [f"v{c}" for c in codes]
    return df


def _coin(rng: np.random.Generator, margin: np.ndarray) -> np.ndarray:
    return (rng.random(len(margin)) < 1 / (1 + np.exp(-margin))).astype(int)


def _levels(rng: np.random.Generator, n: int, k: int, skew: float = 0.7) -> np.ndarray:
    """A categorical column with a few common and many rare levels."""
    p = np.arange(1, k + 1) ** -skew
    return rng.choice(k, size=n, p=p / p.sum())


def _high_cardinality(rng: np.random.Generator, n: int) -> Data:
    """Most of the signal is one effect per level of columns with a hundred or more levels: target encoding wins."""
    x, sizes = rng.normal(size=(n, 4)), (240, 120)
    cats = [_levels(rng, n, k) for k in sizes]
    margin = 0.5 * x[:, 0] - 0.4 * np.abs(x[:, 1]) + sum(rng.normal(0, s, k)[c]
                                                         for s, k, c in zip((1.2, 0.8), sizes, cats))
    return _frame(x, cats), _coin(rng, margin - margin.mean())


def _sparse_linear(rng: np.random.Generator, n: int) -> Data:
    """Eight of 24 correlated columns matter linearly and two in a curve, under heavy noise: a regularised line beats
    trees, and both together beat either."""
    base = rng.normal(size=(n, 24))
    x = 0.8 * base + 0.6 * np.roll(base, 1, axis=1)
    coef = np.zeros(24)
    coef[rng.choice(24, 8, replace=False)] = rng.choice([-1, 1], 8) * rng.uniform(0.5, 1.5, 8)
    group = _levels(rng, n, 5, 0.2)
    curve = 2.0 * np.abs(x[:, 0]) + 2.0 * np.sin(2 * x[:, 1])
    return _frame(x, [group]), np.round(x @ coef + curve + rng.normal(0, 0.8, 5)[group] + rng.normal(0, 4.0, n), 4)


def _ratios(rng: np.random.Generator, n: int) -> Data:
    """The target follows ratios and products of columns, which trees only approximate in many small steps."""
    x = np.exp(rng.normal(0, 0.6, size=(n, 6)))
    a, b, c, d = rng.permutation(6)[:4]
    y = 2.0 * np.log(x[:, a] / x[:, b]) + 1.5 * np.sin(x[:, c] * x[:, d]) + 0.3 * x[:, a] + rng.normal(0, 0.4, n)
    return _frame(x), np.round(y, 4)


def _pair_effects(rng: np.random.Generator, n: int) -> Data:
    """Pairs of categories have effects that no single column shows: combined keys win."""
    sizes = (12, 10, 14, 9)
    cats = [_levels(rng, n, k, 0.3) for k in sizes]
    x, margin = rng.normal(size=(n, 3)), 0.0
    order = rng.permutation(4)
    for i, j in (order[:2], order[2:4]):
        table = rng.normal(0, 1.3, (sizes[i], sizes[j]))
        table -= table.mean(axis=0) + table.mean(axis=1, keepdims=True) - table.mean()
        margin = margin + table[cats[i], cats[j]]
    return _frame(x, cats), _coin(rng, margin + 0.4 * x[:, 0])


def _skewed(rng: np.random.Generator, n: int) -> Data:
    """Multiplicative effects and a long right tail, judged by absolute error: fitting the log wins."""
    x, cat = rng.normal(size=(n, 8)), _levels(rng, n, 15)
    signal = x[:, :4] @ rng.uniform(0.2, 0.5, 4) + 0.3 * np.abs(x[:, 4]) + rng.normal(0, 0.4, 15)[cat]
    return _frame(x, [cat]), np.round(np.exp(3 + signal + rng.normal(0, 0.8, n)), 2)


def _irrelevant(rng: np.random.Generator, n: int) -> Data:
    """Six of 30 columns matter, not linearly, and there are few rows: strong regularisation wins."""
    x = rng.normal(size=(n, 30))
    c = x[:, rng.choice(30, 6, replace=False)]
    margin = 1.2 * c[:, 0] + 1.5 * (np.abs(c[:, 1]) - 0.8) + c[:, 2] * c[:, 3] + 1.2 * np.sin(2 * c[:, 4]) + c[:, 5]
    return _frame(x), _coin(rng, margin)


def _centres(rng: np.random.Generator, n: int) -> Data:
    """The target depends on the distance to a few hidden points: smooth in several columns at once, which suits
    models that average many different trees."""
    x, centres = rng.normal(size=(n, 9)), rng.normal(0, 1, (8, 5))
    near = np.exp(-((x[:, None, :5] - centres[None]) ** 2).sum(axis=2) / 4)
    return _frame(x), np.round(near @ rng.choice([-1, 1], 8) * 12 + x[:, 5] + rng.normal(0, 0.7, n), 4)


def _exact_values(rng: np.random.Generator, n: int) -> Data:
    """Whole-number columns where every value has its own rate, unrelated to its neighbours'."""
    sizes = (150, 90, 60, 300)
    codes = np.column_stack([rng.integers(0, k, n) for k in sizes])
    x = rng.normal(size=(n, 3))
    margin = sum(rng.normal(0, 0.7, k)[codes[:, i]] for i, k in enumerate(sizes)) + 0.5 * x[:, 0]
    df = _frame(x)
    for i in range(len(sizes)):
        df[f"num_{i + 3}"] = 10 + codes[:, i]
    return df, _coin(rng, margin)


def _missing(rng: np.random.Generator, n: int) -> Data:
    """Values are missing because of what they would have been, and the number of gaps in a row matters too."""
    hidden = rng.normal(size=(n, 3))
    x = hidden @ rng.normal(0, 1, (3, 10)) + rng.normal(0, 1.2, (n, 10))
    gone = rng.random((n, 10)) < 1 / (1 + np.exp(-(1.6 * x / x.std(axis=0) - 1.5)))
    margin = hidden @ np.array([1.0, -0.8, 0.6]) + 1.6 * np.cos(1.3 * gone.sum(axis=1))
    return _frame(np.where(gone, np.nan, x)), _coin(rng, margin)


def _segments(rng: np.random.Generator, n: int) -> Data:
    """Three classes from linear scores with a different slope in every segment."""
    x, segment = rng.normal(size=(n, 7)), _levels(rng, n, 4, 0.2)
    scores = x @ rng.normal(0, 0.7, (7, 3))
    for s in range(4):
        rows = segment == s
        scores[rows] += x[rows, :5] @ rng.normal(0, 0.7, (5, 3)) + rng.normal(0, 0.6, 3)
    y = np.argmax(scores + rng.gumbel(size=scores.shape), axis=1)
    return _frame(x, [segment]), np.array([f"c{k}" for k in y])


def _row_aggregates(rng: np.random.Generator, n: int) -> Data:
    """Only the spread and the maximum of a row matter, no column in particular: row statistics win."""
    x = rng.normal(size=(n, 14)) * np.exp(rng.normal(0, 0.35, (n, 1))) + rng.normal(0, 0.5, (n, 1))
    spread, top = x.std(axis=1), x.max(axis=1)
    margin = 1.5 * (spread - spread.mean()) / spread.std() + 0.8 * np.sin(2 * top) + 0.3 * x[:, 0]
    return _frame(x), _coin(rng, margin)


def _additive_waves(rng: np.random.Generator, n: int) -> Data:
    """A sum of one wiggly curve per column and no interactions: many small trees win."""
    x = rng.uniform(0, 1, size=(n, 10))
    waves = np.sin(2 * np.pi * (x[:, :6] * rng.uniform(1.0, 3.0, 6) + rng.uniform(0, 1, 6)))
    return _frame(x), np.round(waves @ rng.uniform(0.5, 1.5, 6) + 2 * x[:, 6] + rng.normal(0, 1.0, n), 4)


def _outliers(rng: np.random.Generator, n: int) -> Data:
    """A line with two curved columns through data where one target in twelve is badly wrong: robust fits and blends."""
    x, group = rng.normal(size=(n, 12)), _levels(rng, n, 4, 0.2)
    y = x[:, :8] @ (rng.choice([-1, 1], 8) * rng.uniform(0.4, 1.2, 8)) + rng.normal(0, 0.8, 4)[group]
    y += 1.5 * np.abs(x[:, 8]) + 1.2 * np.sin(2 * x[:, 9])
    wrong = rng.random(n) < 1 / 12
    return _frame(x, [group]), np.round(y + rng.normal(0, 1.0, n) + wrong * rng.normal(0, 15, n), 4)


def _value_frequency(rng: np.random.Generator, n: int) -> Data:
    """How common a value is matters, not which one it is: counts win."""
    x, margin, cats = rng.normal(size=(n, 4)), 0.0, []
    for k in (220, 160):
        names = rng.permutation(k)
        share = rng.dirichlet(np.full(k, 1.2))
        codes = rng.choice(k, size=n, p=share)
        rarity = -np.log(share[codes])
        margin = margin + 1.3 * np.sin(2.5 * (rarity - rarity.mean()))
        cats.append(names[codes])
    return _frame(x, cats), _coin(rng, margin + 0.6 * x[:, 0] * x[:, 1])


def _digits(rng: np.random.Generator, n: int) -> Data:
    """Real data: is a handwritten digit odd? All ten classes would make every boosting run ten times as slow."""
    from sklearn.datasets import load_digits
    x, y = load_digits(return_X_y=True)
    order = rng.permutation(len(y))[:n]
    return _frame(x[order]), y[order] % 2


def _photo(rng: np.random.Generator, n: int) -> Data:
    """Real data: the green value of a pixel in a photograph, from its position and the colours a few pixels away. The
    other small tables in scikit-learn have too few rows for a hidden test set that can tell two good models apart."""
    from sklearn.datasets import load_sample_image
    image, away = load_sample_image("china.jpg").astype(float), 9
    height, width = image.shape[0] - 2 * away, image.shape[1] - 2 * away
    r, c = np.divmod(rng.choice(height * width, n, replace=False), width)
    r, c = r + away, c + away
    near = [image[r + dr, c + dc] for dr, dc in ((-away, 0), (away, 0), (0, -away), (0, away))]
    return _frame(np.column_stack([r, c, *near])), image[r, c, 1]


@dataclass(frozen=True)
class Recipe:
    split: str
    metric: str
    n_train: int
    make: Callable[[np.random.Generator, int], Data]
    n_test: int = N_TEST
    budget: float = 75.0


RECIPES: dict[str, Recipe] = {
    "high-cardinality": Recipe("search", "roc_auc", 3000, _high_cardinality),
    "sparse-linear": Recipe("search", "rmse", 1500, _sparse_linear),
    "ratios": Recipe("search", "rmse", 2500, _ratios),
    "digits": Recipe("search", "logloss", 500, _digits, 1297),
    "pair-effects": Recipe("select", "logloss", 4000, _pair_effects),
    "skewed-target": Recipe("select", "mae", 2500, _skewed),
    "irrelevant-columns": Recipe("select", "roc_auc", 1500, _irrelevant),
    "centres": Recipe("select", "rmse", 2500, _centres),
    "exact-values": Recipe("test", "roc_auc", 6000, _exact_values),
    "missing-values": Recipe("test", "logloss", 3000, _missing),
    "segments": Recipe("test", "logloss", 3000, _segments),
    "photo": Recipe("test", "mae", 2500, _photo),
    "row-aggregates": Recipe("test", "roc_auc", 2500, _row_aggregates),
    "additive-waves": Recipe("test", "rmse", 2000, _additive_waves),
    "outliers": Recipe("test", "mae", 1500, _outliers),
    "value-frequency": Recipe("test", "logloss", 4000, _value_frequency),
}


def tasks(split: str | None = None, seeds: tuple[int, ...] = (0,)) -> list[Task]:
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return [Task(name, r.split, seed, r.budget) for seed in seeds for name, r in RECIPES.items()
            if split in (None, r.split)]


@lru_cache(maxsize=4)
def generate(name: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and test rows, targets included."""
    recipe = RECIPES[name]
    df, y = recipe.make(np.random.default_rng([zlib.crc32(name.encode()), seed]), recipe.n_train + recipe.n_test)
    df.insert(0, "id", np.arange(len(df)))
    df[TARGET] = y
    return df.iloc[:recipe.n_train], df.iloc[recipe.n_train:]


def hash_files(paths: Iterable[Path]) -> str:
    """Of names and contents; line endings do not count, since git may change them."""
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.relative_to(PROJECT_ROOT).as_posix().encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


@lru_cache(maxsize=1)
def code_hash() -> str:
    """Changes whenever the code that decides an experiment's result does, so no stale result is ever reused."""
    return hash_files(p for d in RESULT_CODE for p in (PROJECT_ROOT / d).rglob("*.py"))


def summary(task: Task) -> list[float]:
    """A few numbers that move when a generator changes. Compared with a tolerance, since other platforms may differ
    in the last digit, which would change a hash."""
    train, test = generate(task.name, task.seed)
    codes = [f[TARGET] if f[TARGET].dtype.kind in "if" else pd.factorize(f[TARGET], sort=True)[0]
             for f in (train, test)]
    return [float(v) for v in (len(train), len(test), *(np.mean(c) for c in codes), *(np.std(c) for c in codes),
                               train.drop(columns="id").select_dtypes("number").std().sum())]


@contextmanager
def isolated(home: Path) -> Iterator[Path]:
    """Workspaces and database below `home`, default settings, no GPU, few threads. Restores everything on exit."""
    values = {"KAGGLE_AGENT_HOME": str(home), "KAGGLE_AGENT_IGNORE_LOCAL_CONFIG": "1",
              "KAGGLE_AGENT_THREADS": str(THREADS)}
    before = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    reset_settings_cache()
    try:
        root = Path(home) / "workspaces"
        root.mkdir(parents=True, exist_ok=True)
        caps = root / ".gpu_capabilities.json"
        if not caps.exists():       # with this file nothing probes the GPU, and no neural family is offered
            caps.write_text(json.dumps({"xgboost": False, "catboost": False, "lightgbm": False, "torch": False}))
        yield root
    finally:
        for k, v in before.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        reset_settings_cache()


def prepare(task: Task, home: Path) -> Workspace:
    """The onboarded competition, built once. Replays work on a copy, so this one never holds an experiment."""
    root = Path(home) / "prepared" / f"{code_hash()}-{hash_files([Path(__file__).resolve()])}"
    ws = Workspace(f"{task.name}-{task.seed}", root=root)
    if ws.exists():
        return ws
    root.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix=".build-", dir=root))
    try:
        train, test = generate(task.name, task.seed)
        source = build / "source"
        source.mkdir()
        train.to_csv(source / "train.csv", index=False, lineterminator="\n")
        test.drop(columns=TARGET).to_csv(source / "test.csv", index=False, lineterminator="\n")
        y = train[TARGET]
        columns = [TARGET] if y.dtype.kind in "if" else [f"{TARGET}_{c}" for c in sorted(set(y))]
        sample = pd.DataFrame({"id": test["id"], **dict.fromkeys(columns, 0.5)})
        sample.to_csv(source / "sample_submission.csv", index=False)
        with isolated(build):
            onboard(ws.slug, LocalDirectoryClient(source), Tracker(), data_dir=str(source),
                    metric=RECIPES[task.name].metric)
            built = Workspace(ws.slug)
            load_tabular(built, built.load_config())        # fills the parquet cache every replay then copies
        try:
            os.rename(built.root, ws.root)
        except OSError:
            if not ws.exists():     # otherwise another process finished the same task first
                raise
    finally:
        shutil.rmtree(build, ignore_errors=True)
    return ws


def hidden_target(task: Task, config: dict) -> np.ndarray:
    """True targets of the test rows, encoded like the models' predictions."""
    y = generate(task.name, task.seed)[1][TARGET]
    if config["task_type"] == "regression":
        return y.to_numpy(dtype=float)
    lookup = {_key(c): i for i, c in enumerate(config["classes"])}
    return np.array([lookup[_key(v)] for v in y], dtype=int)
