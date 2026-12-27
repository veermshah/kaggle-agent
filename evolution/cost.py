"""What an experiment costs in simulated seconds: a formula for the work done, not a measurement.

Measured times depend on what else the machine is doing, so a new idea tried on a busy afternoon would look slower than
an old one from the cache. Here every fit is charged for the trees it grew, their size and the rows it read. The
coefficients were fitted once to the user CPU time of about 3,500 single-thread fits on the benchmark's own tasks: the
median fit is charged what it took, and four in five between 0.7 and 1.8 times that. The same experiment costs the same
on every machine, at any load.
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pandas as pd

from models.tabular import EARLY_STOP, FAMILIES

ONE_HOT = 255
MAX_BINS = 254
# Seconds per unit of work: a fit, a tree, 1e6 cells scanned, 1000 leaves, 1000 leaves x columns weighted by how full
# their histograms are, 1e6 rows sent through all trees.
RATES: dict[str, dict[str, float]] = {
    "lgbm": {"fit": 0.0354, "cells": 0.00191, "bins": 0.00076, "pred": 0.019},
    "xgb": {"fit": 0.101, "cells": 0.00872, "pred": 0.00402},
    "catboost": {"fit": 0.118, "cells": 0.0045, "bins": 0.00412, "pred": 0.00238},
    "linear": {"fit": 0.0565, "cells": 0.397},
    "extratrees": {"fit": 0.11, "tree": 0.000155, "cells": 0.0126, "leaves": 0.000684, "pred": 0.00255},
    "rf": {"fit": 0.153, "tree": 0.000384, "cells": 0.0143, "leaves": 0.000105, "pred": 0.0122},
    "glmboost": {"fit": 0.079, "cells": 0.0289, "bins": 0.00911, "pred": 0.00555},
}
PER_EXPERIMENT, PER_RECIPE, PER_MEMBER = 0.3, 0.1, 0.02     # reading data, building features, blending


def fullness(X: Any) -> float:
    """Share of the histogram bins that hold any rows. Columns with few different values are much cheaper to split."""
    X = pd.DataFrame(X)
    return float(X.nunique().clip(upper=MAX_BINS).mean()) / min(MAX_BINS, len(X))


def work(name: str, params: dict[str, Any], rows: int, cols: int, best: int | None, classes: int,
         full: float = 1.0) -> dict[str, float]:
    """The units one fit is charged for, and `pred`: units per million predicted rows."""
    if name in ("rf", "extratrees"):
        share = params.get("max_features") or 1.0
        share = cols ** -0.5 if isinstance(share, str) else share if share <= 1 else share / cols
        trees, leaves = params["n_estimators"], rows / max(1, params.get("min_samples_leaf", 1))
        depth = math.log2(leaves + 2)
        return {"fit": 1, "tree": trees, "cells": trees * rows * cols * share * depth / 1e6,
                "leaves": trees * leaves / 1e3, "pred": trees * depth}
    if name == "linear":
        return {"fit": 1, "cells": rows * cols / 1e6, "pred": 0}
    used, k = (best or 0) + 1, classes if classes > 2 else 1        # boosting grows one tree per class
    trees = min(used + EARLY_STOP, params.get("n_estimators") or params.get("iterations") or 10_000) * k
    share = params.get("colsample_bytree") or 1.0
    if name == "catboost":
        depth, leaves = params["depth"], 2 ** params["depth"]
    elif name == "xgb":
        depth = min(params.get("max_depth") or 6, math.log2(rows))
        leaves = 2 ** min(depth, 8)
    else:
        leaves = min(params["num_leaves"], max(2.0, rows / max(1, params.get("min_child_samples", 20))))
        depth = math.log2(leaves) / 2       # a sibling's histogram is a subtraction: half the rows are read per level
    return {"fit": 1, "tree": trees, "cells": trees * rows * cols * share * depth / 1e6, "leaves": trees * leaves / 1e3,
            "bins": trees * leaves * cols * share * full / 1e3, "pred": used * k * math.log2(leaves)}


class Meter:
    seconds = 0.0


class OverBudget(Exception):
    """The experiment already costs more than any replay allows, so finishing it would only waste real time."""


@contextmanager
def metered(limit: float = math.inf) -> Iterator[Meter]:
    """Charge every fit and prediction made inside the block. The model families are the one place all training goes
    through, search trials included.

    Also makes CatBoost split categories one-hot: its category statistics allocate and free large buffers at every
    tree level, about 0.2 s of kernel time per tree however small the data is, where the rest of the tree takes 0.005 s.
    Every categorical column of the benchmark has fewer than ONE_HOT values."""
    meter, before = Meter(), {}

    def wrap(name: str, rates: dict[str, float]) -> None:
        family, last = FAMILIES[name], {}
        fit, predict, defaults = before[name] = family.fit, family.predict, family.defaults

        def charged_fit(X_tr, y_tr, X_va, y_va, params, task, n_classes, *rest):
            result = fit(X_tr, y_tr, X_va, y_va, params, task, n_classes, *rest)
            full = fullness(X_tr) if "bins" in rates else 1.0
            last.update(work(name, params, len(X_tr), X_tr.shape[1], result.best_iteration, n_classes, full))
            meter.seconds += sum(rates.get(unit, 0.0) * amount for unit, amount in last.items() if unit != "pred")
            if meter.seconds > limit:
                raise OverBudget(f"charged {meter.seconds:.0f} s so far")
            return result

        def charged_predict(model, X, task):
            meter.seconds += rates.get("pred", 0.0) * last["pred"] * len(X) / 1e6
            return predict(model, X, task)

        family.fit, family.predict = charged_fit, charged_predict
        if name == "catboost":
            family.defaults = lambda task: {**defaults(task), "one_hot_max_size": ONE_HOT}

    try:
        for name, rates in RATES.items():
            wrap(name, rates)
        yield meter
    finally:
        for name, (fit, predict, defaults) in before.items():
            FAMILIES[name].fit, FAMILIES[name].predict, FAMILIES[name].defaults = fit, predict, defaults


def overhead(spec: dict[str, Any]) -> float:
    return PER_EXPERIMENT + PER_RECIPE * len(spec.get("features") or []) + PER_MEMBER * len(spec.get("members") or [])
