"""Runtime guards in the child for what the static screen cannot see: names and paths passed as strings.

`df.agg("to_csv")` reads an attribute by name, and `CatBoostRegressor(train_dir=...)` or `fit(xgb_model=...)` open files in
C++, past the audit hook. Both are ordinary calls to the screen.
"""
from __future__ import annotations

import functools
import inspect
import re
import sys
from typing import Any

BY_NAME = ("agg", "aggregate", "apply", "transform")
FUNCTIONS = frozenset("""sum mean std var min max median count size nunique first last prod sem skew kurt kurtosis quantile rank
    cumsum cumprod cummax cummin cumcount ngroup diff shift pct_change ffill bfill fillna any all idxmin idxmax mode abs round
    isna isnull notna notnull unique head tail nth corr cov log log1p log2 log10 exp expm1 sqrt square ptp argmin argmax""".split())
METHODS = ("__init__", "set_params", "fit", "predict", "predict_proba", "predict_log_proba", "score", "apply",
           "get_feature_importance", "evals_result")
FILE_ARGUMENTS = frozenset("""train_dir snapshot_file save_snapshot snapshot_interval xgb_model init_model input_model output_model
    output_result convert_model input_borders output_borders save_borders machines machine_list_filename
    forcedbins_filename forcedsplits_filename monotone_constraints_file cache_file data_names_file""".split())
COLUMNS = frozenset("""cat_features text_features embedding_features categorical_feature categorical_features feature_name
    feature_names ignored_features class_names""".split())      # lists of column names, which may contain a slash
PATH = re.compile(r"[/\\]|^\s*[A-Za-z]:|_filename\s*=")


def _wrap(cls: type, name: str, check: Any) -> None:
    original = vars(cls)[name]

    @functools.wraps(original)
    def guarded(self, *args, **kwargs):
        check(self, args, kwargs)
        return original(self, *args, **kwargs)
    setattr(cls, name, guarded)


def _check_names(self: Any, args: tuple, kwargs: dict) -> None:
    def visit(func: Any) -> None:
        if isinstance(func, str):
            if func not in FUNCTIONS:
                raise PermissionError(f"a pipeline may not call {func!r} by name; pass a function")
        elif isinstance(func, dict):
            for f in func.values():
                visit(f)
        elif isinstance(func, (list, set)) or (isinstance(func, tuple) and not hasattr(func, "aggfunc")):
            for f in func:
                visit(f)
    func = args[0] if args else kwargs.get("func")
    if func is not None:
        return visit(func)
    for value in kwargs.values():               # named aggregation: new=("column", "mean")
        visit(value[1] if isinstance(value, tuple) and len(value) == 2 else value)


def _check_paths(self: Any, args: tuple, kwargs: dict) -> None:
    def visit(value: Any) -> None:
        if isinstance(value, bytes):
            value = value.decode("latin-1")
        if isinstance(value, str) and PATH.search(value):
            raise PermissionError(f"a pipeline may not pass a path to a model: {value[:60]!r}")
        if isinstance(value, dict):
            named(value)
        elif isinstance(value, (list, tuple, set)):
            for v in value:
                visit(v)

    def named(values: dict) -> None:
        for key, value in values.items():
            if key in FILE_ARGUMENTS and value is not None and value is not False or str(key).endswith("_filename"):
                raise PermissionError(f"a pipeline may not use the model option {key!r}")
            if key not in COLUMNS:
                visit(value)
    visit(args)
    named(kwargs)
    # Options can also have been set as attributes after the model was made.
    named({k: v for k, v in getattr(self, "__dict__", {}).items() if isinstance(v, (str, bytes, dict, bool))
           and (not k.startswith("_") or k in ("_other_params", "_init_params"))})


def limit_gpu(gb: float) -> None:
    """For a GPU that uses the machine's memory. PyTorch then fails above the limit; CatBoost, which takes nearly all the
    free memory at once, takes less."""
    import torch
    share = min(1.0, gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.set_per_process_memory_fraction(share)

    def limit(self: Any, args: tuple, kwargs: dict) -> None:
        self.set_params(gpu_ram_part=min(share, self.get_params().get("gpu_ram_part") or share))
    if "catboost" in sys.modules:
        _wrap(sys.modules["catboost"].CatBoost, "_fit", limit)


def install() -> None:
    """Wrap what is imported by now. Runs before the pipeline's code does."""
    pandas = sys.modules["pandas"]
    import pandas.core.base
    import pandas.core.groupby.generic
    import pandas.core.groupby.groupby
    import pandas.core.resample
    import pandas.core.window.ewm
    import pandas.core.window.expanding
    import pandas.core.window.rolling
    core = pandas.core
    homes = [core.base, core.groupby.generic, core.groupby.groupby, core.resample, core.window.ewm, core.window.expanding,
             core.window.rolling]
    classes = {c for m in homes for c in vars(m).values() if inspect.isclass(c)
               and getattr(sys.modules.get(c.__module__), "__name__", "").startswith("pandas")}
    for cls in classes | {pandas.Series, pandas.DataFrame}:
        for name in BY_NAME:
            if name in vars(cls):
                _wrap(cls, name, _check_names)
    models = [getattr(sys.modules.get(module), name, None) for module, names in (
        ("lightgbm", ("LGBMModel", "LGBMClassifier", "LGBMRegressor", "LGBMRanker")),
        ("xgboost", ("XGBModel", "XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor")),
        ("catboost", ("CatBoost", "CatBoostClassifier", "CatBoostRegressor"))) for name in names]
    for cls in filter(None, models):
        for name in METHODS:
            if inspect.isfunction(vars(cls).get(name)):
                _wrap(cls, name, _check_paths)
