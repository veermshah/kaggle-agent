"""Experiment specifications: validated, declarative descriptions of what to run.

Specs are data, not code. Anything an agent proposes goes through `normalize_spec`, which rejects unknown
model families, recipes, kinds and parameter names, so a proposal can never smuggle in executable content.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from experiments.blending import SPACES
from experiments.encoding import check_params
from experiments.features import ORIGINAL_RECIPES, validate_recipes
from models import neural
from models.gpt2_files import missing_packages
from models.tabular import FAMILIES, get_family

KINDS = ("train", "tune", "ensemble")
ENSEMBLE_METHODS = ("hill_climb", "mean", "rank_mean", "stack")
ENSEMBLE_OPTIONS = ("space", "max_corr", "allow_negative", "auto_members", "outside")
FINGERPRINT_EXCLUDE = {"device", "max_seconds", "n_trials", "timeout", "requires"}
PRETRAINED_FAMILIES = {"gpt2row"}          # start from published weights, so the rules must allow those
PARAM_TYPES = (int, float, str, bool, type(None))
OUTSIDE_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PARAM_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")


class SpecError(ValueError):
    pass


def _check_params(params: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise SpecError("params must be an object")
    for k, v in params.items():
        if not isinstance(k, str) or not PARAM_NAME.match(k):
            raise SpecError(f"Invalid parameter name {k!r}")
        if not isinstance(v, PARAM_TYPES):
            raise SpecError(f"Parameter {k} must be a scalar, got {type(v).__name__}")
    return params


def _check_ensemble_options(spec: dict[str, Any]) -> None:
    """Optional ensemble fields. Defaults are dropped, so older ensemble specs keep their fingerprints."""
    space = spec.get("space")
    if space is not None:
        if space not in SPACES:
            raise SpecError(f"space must be one of {SPACES}")
        if spec["method"] in ("stack", "rank_mean"):
            raise SpecError(f"method {spec['method']} has a fixed space; drop 'space'")
    if space in (None, "prob"):
        spec.pop("space", None)
    if spec.get("max_corr") is not None:
        spec["max_corr"] = float(spec["max_corr"])
        if not 0.5 <= spec["max_corr"] <= 1.0:
            raise SpecError("max_corr must be between 0.5 and 1")
    else:
        spec.pop("max_corr", None)
    if spec.get("allow_negative") and spec["method"] != "hill_climb":
        raise SpecError("allow_negative only applies to method hill_climb")
    if spec.get("outside"):
        if spec["method"] != "stack":
            raise SpecError("outside predictions only work with method stack")
        if not isinstance(spec["outside"], str) or not OUTSIDE_NAME.match(spec["outside"]):
            raise SpecError("outside must be the name of a registered set")
        spec["requires"] = sorted(set(spec["requires"]) | {"external_data"})
    else:
        spec.pop("outside", None)
    for flag in ("allow_negative", "auto_members"):
        if spec.get(flag):
            spec[flag] = True
        else:
            spec.pop(flag, None)


def normalize_spec(raw: dict[str, Any], task_type: str | None = None) -> dict[str, Any]:
    spec = dict(raw)
    kind = spec.setdefault("kind", "train")
    if kind not in KINDS:
        raise SpecError(f"kind must be one of {KINDS}")
    allowed = {"kind", "model", "params", "features", "feature_params", "target_transform", "seed", "device",
               "requires", "max_seconds", "n_trials", "timeout", "members", "method", "calibrate", "top_k",
               "notes", "n_seeds", "use_original", *ENSEMBLE_OPTIONS}
    unknown = set(spec) - allowed
    if unknown:
        raise SpecError(f"Unknown spec fields: {sorted(unknown)}")
    spec["seed"] = int(spec.get("seed", 42))
    spec["device"] = spec.get("device", "auto")
    if spec["device"] not in ("auto", "cpu", "gpu"):
        raise SpecError("device must be auto, cpu or gpu")
    spec["requires"] = sorted(set(spec.get("requires", [])))

    if kind in ("train", "tune"):
        if "model" not in spec:
            raise SpecError("train/tune specs need a 'model'")
        get_family(spec["model"])
        if spec["model"] in neural.GENERATIVE_FAMILIES and task_type not in (None, "binary"):
            raise SpecError(f"{spec['model']} only supports binary targets")
        if spec["model"] == "glmboost" and task_type == "multiclass":
            raise SpecError("glmboost supports binary and regression targets only")
        spec["params"] = _check_params(spec.get("params", {}))
        spec["features"] = validate_recipes(spec.get("features", []))
        spec["feature_params"] = spec.get("feature_params", {})
        if not isinstance(spec["feature_params"], dict):
            raise SpecError("feature_params must be an object")
        try:
            spec["feature_params"] = check_params(spec["feature_params"])
        except (TypeError, ValueError) as exc:
            raise SpecError(str(exc)) from None
        spec["target_transform"] = spec.get("target_transform", "none")
        if spec["target_transform"] not in ("none", "log1p"):
            raise SpecError("target_transform must be none or log1p")
        if spec["target_transform"] == "log1p" and task_type and task_type != "regression":
            raise SpecError("log1p target transform only applies to regression")
        spec["n_seeds"] = int(spec.get("n_seeds", 1))
        if not 1 <= spec["n_seeds"] <= 10:
            raise SpecError("n_seeds must be between 1 and 10")
        spec["use_original"] = bool(spec.get("use_original", False))
        if spec["use_original"] or ORIGINAL_RECIPES & set(spec["features"]):
            spec["requires"] = sorted(set(spec["requires"]) | {"external_data"})
        if spec["model"] in PRETRAINED_FAMILIES:
            spec["requires"] = sorted(set(spec["requires"]) | {"pretrained_models"})
        if spec["n_seeds"] == 1:
            del spec["n_seeds"]          # keep fingerprints of older single-seed specs unchanged
        if not spec["use_original"]:
            del spec["use_original"]
        if kind == "tune":
            spec["n_trials"] = int(spec.get("n_trials", 40))
            spec["timeout"] = int(spec.get("timeout", 1800))
        for key in ("members", "method", "calibrate", "top_k", *ENSEMBLE_OPTIONS):
            if key in spec:
                raise SpecError(f"'{key}' is only valid for ensemble specs")
    else:
        for key in ("n_seeds", "use_original"):
            if key in spec:
                raise SpecError(f"'{key}' is only valid for train/tune specs")
        spec["method"] = spec.get("method", "hill_climb")
        if spec["method"] not in ENSEMBLE_METHODS:
            raise SpecError(f"method must be one of {ENSEMBLE_METHODS}")
        spec["members"] = sorted(int(m) for m in spec.get("members", []))
        spec["top_k"] = int(spec.get("top_k", 8))
        spec["calibrate"] = bool(spec.get("calibrate", False))
        _check_ensemble_options(spec)
        spec["features"] = []
        spec["model"] = "ensemble"
    return spec


def fingerprint(spec: dict[str, Any]) -> str:
    canonical = {k: v for k, v in spec.items() if k not in FINGERPRINT_EXCLUDE and k != "notes"}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _resolve_neural(spec: dict[str, Any], n_rows: int, gpu_caps: dict[str, bool], settings: dict) -> str:
    """Neural nets use the GPU at any size; the CPU is only a fallback for small data."""
    if not neural.torch_installed():
        raise SpecError(f"{spec['model']} needs PyTorch, which is not installed (see requirements.txt)")
    if spec["model"] == "gpt2row" and missing_packages():
        raise SpecError(f"gpt2row needs {' and '.join(missing_packages())}, not installed (see requirements.txt)")
    enabled = str(settings["resources"].get("use_gpu", "auto")).lower() not in ("false", "0", "no")
    if spec["device"] != "cpu" and gpu_caps.get("torch", False) and (enabled or spec["device"] == "gpu"):
        return "gpu"
    if neural.cpu_too_slow(n_rows, spec["model"]):
        raise SpecError(f"{spec['model']} on {n_rows} rows needs a CUDA GPU; on the CPU it is limited to "
                        f"{neural.cpu_limit(spec['model'])} rows. Run `python main.py gpu --refresh` if CUDA should work here")
    return "cpu"


def resolve_resource(spec: dict[str, Any], n_rows: int, gpu_caps: dict[str, bool], settings: dict) -> str:
    """'gpu' only when the family has working GPU kernels here and the data is big enough to benefit."""
    if spec["kind"] == "ensemble":
        return "cpu"
    family = FAMILIES[spec["model"]]
    if spec["model"] in neural.TORCH_FAMILIES:
        return _resolve_neural(spec, n_rows, gpu_caps, settings)
    if spec["device"] == "cpu" or not family.gpu_capable:
        return "cpu"
    booster = spec["params"].get("booster") if spec["model"] == "glmboost" else spec["model"]
    lib = {"xgb": "xgboost", "catboost": "catboost"}.get(booster)
    if not gpu_caps.get(lib, False):
        return "cpu"
    if spec["device"] == "gpu":
        return "gpu"
    res = settings["resources"]
    if str(res.get("use_gpu", "auto")).lower() in ("false", "0", "no"):
        return "cpu"
    return "gpu" if n_rows >= int(res.get("gpu_min_rows", 50000)) else "cpu"
