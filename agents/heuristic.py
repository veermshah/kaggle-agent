"""Rule-based research strategist.

Candidate experiments are grouped into arms (baseline, tune, features, target, revisit, ensemble, seed,
te, retry). Each candidate is scored with a UCB-style value: a prior for the arm type, the arm type's observed
improvement rate, an exploration bonus for rarely tried types, and a penalty for expected compute. An arm
is parked after `arm_patience` consecutive non-improving runs and unparked when the global best moves
(new evidence). Identical specs are never proposed twice. When the arms have too few ideas left, `refinements`
fills the round with variations of the leaders (longer re-tuning, neighbouring parameters, other feature subsets,
bigger seed bags), so the loop ends on its budget or patience and not because the list of recipes ran out.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

import numpy as np

from agents.base import Proposal, ResearchContext
from experiments.features import RECIPES
from experiments.spec import fingerprint, normalize_spec
from experiments.tuning import fit_to_space
from models.neural import GENERATIVE_FAMILIES, NEURAL_FAMILIES, TORCH_FAMILIES, cpu_too_slow, neural_available
from models.tabular import baseline_families, get_family

PRIORS = {"baseline": 1.0, "retry": 0.8, "original": 0.8, "ensemble": 0.7, "te": 0.7, "tune": 0.6, "target": 0.6,
          "features": 0.5, "stack": 0.5, "calibrate": 0.4, "revisit": 0.3, "seed": 0.3}
EXPLORATORY = {"baseline", "revisit", "retry"}
# Ensembles take a minute and get better with every new member, so they are never parked.
NEVER_PARKED = {"ensemble", "stack", "calibrate", "refine"}
MAX_BINS = 255          # boosting libraries merge a column's values into this many bins
MIN_ROWS_PER_VALUE = 5  # rarer values carry no usable target statistics
NEURAL_SECONDS = 600.0      # assumed cost of a neural experiment before one has run
SMALL_DATA_ROWS = 50_000    # below this: robust linear models and unweighted blends are proposed too
# GenTF: measured on an RTX 5070 Ti with 5 folds, holdout and test scoring included. Too slow to tune or vary
# automatically, so it only gets a baseline and a seed bag.
GENTF_MIN_ROWS = 20_000
GENTF_SECONDS_PER_CELL = 1.5e-4
GENTF_MAX_SECONDS = 7200.0  # not proposed above this estimate
# Early-stopping metric for neural nets when the competition metric is not their default (AUC / log loss / RMSE).
NEURAL_ES_METRIC = {("binary", "logloss"): "logloss", ("binary", "accuracy"): "accuracy",
                    ("multiclass", "accuracy"): "accuracy", ("regression", "mae"): "mae"}
CARRY_EXCLUDE = {"random_state", "random_seed", "n_jobs", "verbose"}


def _arm_type(arm: str | None) -> str:
    return (arm or "manual").split(":")[0]


def _park_key(arm: str | None) -> str:
    parts = (arm or "manual").split(":")
    return ":".join(parts[:2])


class HeuristicAgent:
    name = "heuristic"
    # What a subclass (evolution/) can change without copying a method.
    PRIORS = PRIORS
    EXPLORATORY = EXPLORATORY
    NEVER_PARKED = NEVER_PARKED
    COST_WEIGHT = 0.1                           # penalty per log-minute of expected compute
    EXPLORATION_WEIGHT: float | None = None     # None: the competition's loop settings decide
    ARM_PATIENCE: int | None = None
    REFINEMENTS = ("_neighbour", "_subset", "_retune", "_neighbour", "_bigger_bag")     # methods, taken in turn

    def __init__(self, numeric_columns: list[str] | None = None, has_categorical: bool = True):
        self.numeric_columns = numeric_columns or []
        self.has_categorical = has_categorical

    # Bookkeeping
    def _stats(self, ctx: ResearchContext) -> dict[str, dict[str, float]]:
        stats: dict[str, dict[str, float]] = defaultdict(lambda: {"runs": 0, "improved": 0, "seconds": 0.0})
        for e in ctx.experiments:
            if e["status"] in ("succeeded", "failed", "timeout"):
                s = stats[_arm_type(e["arm"])]
                s["runs"] += 1
                s["improved"] += bool(e["improved"])
                s["seconds"] += e["train_seconds"] or 0.0
        return stats

    def _parked(self, ctx: ResearchContext, patience: int) -> set[str]:
        by_key: dict[str, list[dict]] = defaultdict(list)
        for e in ctx.experiments:
            if e["status"] in ("succeeded", "failed", "timeout"):
                by_key[_park_key(e["arm"])].append(e)
        last_best_change = max((e["finished_at"] or "" for e in ctx.experiments if e["improved"]), default="")
        parked = set()
        for key, runs in by_key.items():
            trailing = 0
            for e in reversed(runs):
                if e["improved"]:
                    break
                trailing += 1
            if key.split(":")[0] in self.NEVER_PARKED:
                continue
            if trailing >= patience and (runs[-1]["finished_at"] or "") >= last_best_change:
                parked.add(key)
        return parked

    def _family_seconds(self, ctx: ResearchContext) -> dict[str, float]:
        acc: dict[str, list[float]] = defaultdict(list)
        for e in ctx.succeeded():
            if e["kind"] == "train" and e["train_seconds"]:
                acc[e["model"]].append(e["train_seconds"])
        return {k: sum(v) / len(v) for k, v in acc.items()}

    @staticmethod
    def _carry(params: dict[str, Any] | None) -> dict[str, Any]:
        return {k: v for k, v in (params or {}).items() if k not in CARRY_EXCLUDE}

    @staticmethod
    def _data_key(e: dict[str, Any]) -> tuple:
        """What the model sees: recipes, target encodings and the original rows (not its hyperparameters)."""
        te = {k: v for k, v in (e.get("feature_params") or {}).items() if k.startswith("te_")}
        return tuple(sorted(e["features"])), json.dumps(te, sort_keys=True), bool(e.get("use_original"))

    @staticmethod
    def _base(e: dict[str, Any]) -> dict[str, Any]:
        """Spec fields that should follow a configuration when it is varied (data choices, not the model)."""
        out: dict[str, Any] = {}
        if e.get("use_original"):
            out["use_original"] = True
        return out

    # Candidate generation
    def candidates(self, ctx: ResearchContext) -> list[tuple[Proposal, float]]:
        """Returns (proposal, estimated_seconds) pairs before scoring."""
        out: list[tuple[Proposal, float]] = []
        secs = self._family_seconds(ctx)
        default_secs = 60.0
        tried_families = {e["model"] for e in ctx.experiments if _arm_type(e["arm"]) == "baseline"
                          or (e["kind"] == "train" and e["status"] != "cancelled")}
        log_target = ctx.metric in ("rmsle",) and ctx.target_stats.get("non_negative")

        use_neural = neural_available()
        es_metric = NEURAL_ES_METRIC.get((ctx.task_type, ctx.metric))
        neural_params = {"es_metric": es_metric} if es_metric else {}
        for fam in NEURAL_FAMILIES:
            secs.setdefault(fam, NEURAL_SECONDS)
        secs.setdefault("gentf", max(120.0, GENTF_SECONDS_PER_CELL * ctx.n_train_rows * ctx.n_features))

        for fam in baseline_families(ctx.n_train_rows, ctx.n_features, neural=use_neural, task=ctx.task_type):
            if fam in tried_families:
                continue
            spec = {"kind": "train", "model": fam, "features": []}
            if fam in NEURAL_FAMILIES and neural_params:
                spec["params"] = dict(neural_params)
            if log_target:
                spec["target_transform"] = "log1p"
            out.append((Proposal(spec, f"Default {fam} on base features gives a reference score for this model "
                                       "family and shows whether it suits this data.", f"baseline:{fam}"),
                        secs.get(fam, default_secs)))

        if use_neural and ctx.task_type == "binary" and ctx.n_train_rows >= GENTF_MIN_ROWS \
                and secs["gentf"] <= GENTF_MAX_SECONDS and tried_families >= set(NEURAL_FAMILIES) \
                and "gentf" not in tried_families:
            out.append((Proposal({"kind": "train", "model": "gentf", "features": []},
                                 "A generative transformer compares how likely each row is under both labels. It never "
                                 "trains on the label as a target, so its errors differ from the other models and help "
                                 "a blend.", "baseline:gentf"), secs["gentf"]))

        # Retry GPU failures on CPU once.
        for e in ctx.experiments:
            if e["model"] in TORCH_FAMILIES and cpu_too_slow(ctx.n_train_rows, e["model"]):
                continue
            if e["status"] == "failed" and e["error"] and any(s in e["error"].lower() for s in ("cuda", "gpu")):
                spec = {"kind": e["kind"], "model": e["model"], "features": e["features"],
                        "feature_params": e["feature_params"], "params": e["spec_params"],
                        "target_transform": e["target_transform"], "device": "cpu", "seed": e["seed"] + 1000}
                out.append((Proposal(spec, f"Experiment {e['id']} failed on the GPU; the same "
                                           "configuration on CPU should run.", f"retry:{e['model']}",
                                     parent_id=e["id"]), secs.get(e["model"], default_secs) * 3))

        fams = {name: e for name, e in ctx.best_by_family.items() if name not in GENERATIVE_FAMILIES}
        if len(fams) < 2:
            return out
        ranked = sorted(fams.values(), key=lambda e: e["cv_score"], reverse=ctx.metric_obj.greater_is_better)
        top = ranked[0]
        best_single = max([top, *ctx.best_by_family.values()],
                          key=lambda e: e["cv_score"] if ctx.metric_obj.greater_is_better else -e["cv_score"])

        # Optuna tuning for the two strongest families on their best feature set, plus the best neural family
        # (fewer, longer trials): a tuned net adds more to a blend than a third tuned GBDT.
        tuned = {(e["model"], self._data_key(e)) for e in ctx.experiments if e["kind"] == "tune"
                 and e["status"] != "cancelled"}
        to_tune = ranked[:2]
        if use_neural and not any(e["model"] in NEURAL_FAMILIES for e in to_tune):
            to_tune = to_tune + [e for e in ranked if e["model"] in NEURAL_FAMILIES][:1]
        for fam_best in to_tune:
            key = (fam_best["model"], self._data_key(fam_best))
            if key in tuned:
                continue
            trials, seconds = ctx.loop["tune_trials"], ctx.loop["tune_seconds"]
            if fam_best["model"] in NEURAL_FAMILIES:
                trials = min(trials, int(ctx.loop.get("neural_tune_trials", 12)))
                seconds = int(ctx.loop.get("neural_tune_seconds", 7200))
            spec = {"kind": "tune", "model": fam_best["model"], "features": fam_best["features"],
                    "feature_params": fam_best["feature_params"], "target_transform": fam_best["target_transform"],
                    "n_trials": trials, "timeout": seconds, **self._base(fam_best)}
            if fam_best["model"] in NEURAL_FAMILIES and neural_params:
                spec["params"] = dict(neural_params)
            out.append((Proposal(spec, f"Optuna search over {fam_best['model']} hyperparameters on features "
                                       f"{fam_best['features'] or ['base']} beats the current "
                                       f"{fam_best['cv_score']:.6f} from exp {fam_best['id']}.",
                                 f"tune:{fam_best['model']}", parent_id=fam_best["id"]),
                        min(seconds, secs.get(fam_best["model"], default_secs) * trials)))

        # Feature recipes on top of the leading single model.
        for recipe in self._applicable_recipes(ctx, top["model"]):
            if recipe in top["features"]:
                continue
            feats = sorted(set(top["features"]) | {recipe})
            fparams = dict(top["feature_params"])
            if recipe == "numeric_interactions":
                fparams["interaction_columns"] = [c for c in (top.get("top_features") or [])
                                                  if c in self.numeric_columns][:6] or self.numeric_columns[:6]
            spec = {"kind": "train", "model": top["model"], "params": self._carry(top["params"]), "features": feats,
                    "feature_params": fparams, "target_transform": top["target_transform"], "seed": top["seed"],
                    **self._base(top)}
            out.append((Proposal(spec, f"Adding {recipe} ({RECIPES[recipe]}) to the best {top['model']} "
                                       f"configuration (exp {top['id']}, {top['cv_score']:.6f}) adds signal the "
                                       "model cannot build from raw columns.",
                                 f"features:{top['model']}:{recipe}", parent_id=top["id"]),
                        secs.get(top["model"], default_secs)))

        out += [(p, secs.get(top["model"], default_secs) * 1.2) for p in self._te_proposals(ctx, top)]

        # Playground: add the original dataset to every training fold (top solutions almost always do).
        if ctx.has_original:
            for fam_best in ranked[:3]:
                if fam_best.get("use_original"):
                    continue
                spec = {"kind": "train", "model": fam_best["model"], "params": self._carry(fam_best["params"]),
                        "features": fam_best["features"], "feature_params": fam_best["feature_params"],
                        "target_transform": fam_best["target_transform"], "seed": fam_best["seed"],
                        "use_original": True}
                out.append((Proposal(spec, f"Appending the original dataset's rows to each training fold gives "
                                           f"{fam_best['model']} (exp {fam_best['id']}, {fam_best['cv_score']:.6f}) "
                                           "cleaner examples of the patterns the synthetic data was drawn from.",
                                     f"original:{fam_best['model']}", parent_id=fam_best["id"]),
                            secs.get(fam_best["model"], default_secs) * 1.3))

        # A robust lasso on small regression data: a few odd rows ruin plain least squares, and without them a
        # linear model makes different mistakes from trees, which is what a blend needs.
        linear = ctx.best_by_family.get("linear")
        if ctx.task_type == "regression" and linear and ctx.n_train_rows <= SMALL_DATA_ROWS \
                and not any(e["model"] == "linear" and (e["params"] or {}).get("l1") for e in ctx.experiments):
            spec = {"kind": "train", "model": "linear", "features": top["features"],
                    "params": {"alpha": 0.005, "l1": True, "trim": 3.5, "log_skewed": True},
                    "feature_params": top["feature_params"], "target_transform": top["target_transform"],
                    "seed": linear["seed"], **self._base(top)}
            out.append((Proposal(spec, f"Leaving extreme rows out of the fit and dropping weak columns should improve on "
                                       f"the plain linear model ({linear['cv_score']:.6f}) and add variety to a blend.",
                                 "robust:linear", parent_id=linear["id"]), secs.get("linear", default_secs)))

        # Regression target transform.
        if ctx.task_type == "regression" and ctx.target_stats.get("non_negative") \
                and abs(ctx.target_stats.get("skew", 0)) > 1 and top["target_transform"] == "none":
            spec = {"kind": "train", "model": top["model"], "params": self._carry(top["params"]),
                    "features": top["features"], "feature_params": top["feature_params"], "target_transform": "log1p",
                    "seed": top["seed"]}
            out.append((Proposal(spec, f"Target skew is {ctx.target_stats['skew']:.2f}; fitting log1p(target) "
                                       "stabilises the loss on large values.", f"target:{top['model']}:log1p",
                                 parent_id=top["id"]), secs.get(top["model"], default_secs)))

        # Carry the winning feature set to other families.
        if self._data_key(top) != ((), "{}", False):
            for fam_best in ranked[1:4]:
                if self._data_key(fam_best) == self._data_key(top):
                    continue
                spec = {"kind": "train", "model": fam_best["model"], "params": self._carry(fam_best["params"]),
                        "features": top["features"], "feature_params": top["feature_params"],
                        "target_transform": top["target_transform"], "seed": fam_best["seed"], **self._base(top)}
                out.append((Proposal(spec, f"The features of exp {top['id']} {top['features']} suit {top['model']}; they may "
                                           f"lift {fam_best['model']} ({fam_best['cv_score']:.6f}) and diversify the "
                                           "ensemble.", f"revisit:{fam_best['model']}", parent_id=fam_best["id"]),
                            secs.get(fam_best["model"], default_secs)))

        # Ensembling once there are enough successes, again whenever enough new members have arrived.
        singles = [e for e in ctx.succeeded() if e["kind"] != "ensemble"]
        ensembles = ctx.succeeded("ensemble")
        if len(singles) >= 3:
            for prop in self._ensemble_proposals(ctx, best_single, len(ensembles)):
                same = [e for e in ctx.experiments if e["arm"] == prop.arm]
                last = max((e["id"] for e in same), default=0)
                if any(e["status"] in ("queued", "running") for e in same) or \
                        (last and sum(e["id"] > last for e in singles) < ctx.loop["ensemble_every"]):
                    continue
                out.append((prop, 60.0))

        # Seed bagging: refit the strongest single configurations with several seeds per fold. Steadier
        # predictions, usually a small CV gain, and better ensemble members.
        if ensembles or len(singles) >= 6:
            bagged = {(e["model"], self._data_key(e))
                      for e in ctx.experiments if (e.get("n_seeds") or 1) > 1 and e["status"] != "cancelled"}
            # gpt2row takes hours per seed, so more of it is the user's decision.
            singles_ranked = sorted([e for e in singles if (e.get("n_seeds") or 1) == 1 and e["model"] != "gpt2row"],
                                    key=lambda e: e["cv_score"], reverse=ctx.metric_obj.greater_is_better)
            for e in singles_ranked[:3]:
                key = (e["model"], self._data_key(e))
                if key in bagged:
                    continue
                bagged.add(key)
                n_seeds = int(ctx.loop.get("bag_seeds", 3))
                spec = {"kind": "train", "model": e["model"], "params": self._carry(e["params"]),
                        "features": e["features"], "feature_params": e["feature_params"],
                        "target_transform": e["target_transform"], "seed": e["seed"], "n_seeds": n_seeds,
                        **self._base(e)}
                out.append((Proposal(spec, f"Averaging {n_seeds} seeds per fold of exp {e['id']} "
                                           f"({e['model']}, {e['cv_score']:.6f}) reduces variance and gives a "
                                           "steadier ensemble member.", f"seed:{e['model']}", parent_id=e["id"]),
                            secs.get(e["model"], default_secs) * n_seeds))
        return out

    @staticmethod
    def _ensemble_proposals(ctx: ResearchContext, best: dict[str, Any], seed: int) -> list[Proposal]:
        rank_metric = ctx.metric == "roc_auc" and ctx.task_type == "binary"
        base = {"kind": "ensemble", "seed": seed}
        # With many rows a stack can weigh more members: 120 beat 60 in every fold of playground-series-s6e12
        # (+0.000067 AUC). On two small competitions one got better and one worse.
        stack = {**base, "method": "stack", "top_k": 60 if ctx.n_train_rows <= SMALL_DATA_ROWS else 120}
        climb = {**base, "method": "hill_climb", "allow_negative": True, "top_k": 40}
        if ctx.task_type != "regression":
            climb["space"] = "logit"
        out = [Proposal(climb, f"A hill-climbed blend of diverse models, small negative weights allowed, beats the "
                               f"best single model ({best['cv_score']:.6f}) because their errors differ.",
                        "ensemble:hill_climb_signed"),
               Proposal(stack,
                        "A regularized linear meta-model on the members' logits (fit in nested CV) uses many "
                        "correlated members at once and beats a sparse blend.", "stack:linear")]
        if ctx.outside and ctx.task_type == "binary":
            out.append(Proposal({**stack, "outside": ctx.outside},
                                f"Other people's published predictions (set {ctx.outside}) make errors our own models "
                                "do not, so a stack of both beats a stack of ours.", "stack:outside"))
        if rank_metric:
            out.append(Proposal({**base, "method": "hill_climb", "space": "rank", "top_k": 20},
                                "AUC only depends on ranks, so blending ranks removes calibration differences "
                                "between model families.", "ensemble:hill_climb_rank"))
        # On small data fitted weights chase a few rows; a plain average of the best model per family has nothing
        # to fit. Families far behind the best would only drag it down.
        best_each = sorted(ctx.best_by_family.values(), key=lambda e: e["cv_score"],
                           reverse=ctx.metric_obj.greater_is_better)
        close = [e for e in best_each if abs(e["cv_score"] - best["cv_score"]) <= 0.05 * abs(best["cv_score"])][:4]
        if ctx.n_train_rows <= SMALL_DATA_ROWS and len(close) >= 2:
            mean = {**base, "method": "mean", "members": [e["id"] for e in close]}
            if ctx.task_type != "regression":
                mean["space"] = "logit"
            out.append(Proposal(mean, "On little data, a plain average of the best model of each family is steadier than "
                                      "a blend with fitted weights.", "ensemble:mean"))
        if ctx.task_type == "binary" and ctx.metric == "logloss":
            out.append(Proposal({**climb, "calibrate": True},
                                "Platt-calibrating the blend (fit in nested CV) lowers log loss.", "calibrate:ensemble"))
        return out

    def _te_proposals(self, ctx: ResearchContext, top: dict[str, Any]) -> list[Proposal]:
        """Target encodings beyond the recipes. Columns are chosen by cardinality and model importance, never by
        looking at the target here: the encodings themselves are computed out-of-fold in the trainer."""
        if ctx.task_type not in ("binary", "regression"):
            return []
        rank = {c: i for i, c in enumerate(top.get("top_features") or [])}
        columns = sorted(ctx.cardinality, key=lambda c: rank.get(c, len(rank)))
        # More distinct values than bins: trees only ever see these merged with their neighbours.
        binned = [c for c in columns if ctx.cardinality[c] > MAX_BINS
                  and ctx.n_train_rows / ctx.cardinality[c] >= MIN_ROWS_PER_VALUE][:4]
        coarse = [c for c in columns if 2 <= ctx.cardinality[c] <= 64][:4]
        params, have = top["feature_params"], set(top["feature_params"].get("te_columns", []))

        def variant(name: str, hypothesis: str, recipes: tuple[str, ...] = (), **te: Any) -> Proposal:
            spec = {"kind": "train", "model": top["model"], "params": self._carry(top["params"]),
                    "features": sorted({*top["features"], *recipes}), "feature_params": {**params, **te},
                    "target_transform": top["target_transform"], "seed": top["seed"], **self._base(top)}
            return Proposal(spec, hypothesis, f"te:{top['model']}:{name}", parent_id=top["id"])

        out = []
        if set(binned) - have and "numeric_target_encoding" not in top["features"]:
            out.append(variant("exact", f"Exact values of {', '.join(binned)} have their own target rate, which "
                                        "histogram bins hide from the trees.", te_columns=sorted(have | set(binned))))
        crossed = {f"{a}+{b}" for a in binned[:2] for b in coarse}
        if crossed - have:
            out.append(variant("crossed", f"The target rate of exact {', '.join(binned[:2])} values shifts with "
                                          f"{', '.join(coarse)}.", te_columns=sorted(have | set(binned) | crossed)))
        if "te_pairs" not in top["features"] and len(ctx.cardinality) >= 3:
            out.append(variant("pairs", "Target rates of the strongest column pairs (picked inside each fold) hand "
                                        "the trees interactions they need many splits to find.", ("te_pairs",)))
        encoded = have or {"te_pairs", "target_encoding", "numeric_target_encoding"} & set(top["features"])
        if encoded and "te_smoothing" not in params:
            out.append(variant("smoothing", "Light and heavy smoothing plus the value counts let the trees decide how "
                                            "far to trust rare values.", te_smoothing=[5.0, 20.0, 100.0],
                               te_stats=["count"]))
        return out

    # Refinements: an endless, deterministic supply of variations of the leaders
    def refinements(self, ctx: ResearchContext, n: int, taken: set[str | None]) -> list[Proposal]:
        singles = [e for e in ctx.succeeded() if e["kind"] != "ensemble"]
        if n <= 0 or len({e["model"] for e in singles}) < 2:
            return []
        leaders = sorted((e for e in ctx.best_by_family.values() if e["model"] not in GENERATIVE_FAMILIES),
                         key=lambda e: e["cv_score"], reverse=ctx.metric_obj.greater_is_better)[:3]
        done = sum(_arm_type(e["arm"]) == "refine" for e in ctx.experiments)
        makers = [getattr(self, name) for name in self.REFINEMENTS]
        out: list[Proposal] = []
        for i in range(done, done + 10 * n):
            # Two turns for the best family, one for each of the others.
            leader = leaders[(0, 0, *range(1, len(leaders)))[i % (len(leaders) + 1)]]
            prop = makers[i % len(makers)](ctx, leader, i)
            try:
                fp = fingerprint(normalize_spec(prop.spec, ctx.task_type)) if prop else None
            except ValueError:
                continue
            if fp is None or fp in taken:
                continue
            taken = taken | {fp}
            prop.priority, prop.parent_id = round(-0.01 * len(out), 4), leader["id"]
            out.append(prop)
            if len(out) == n:
                break
        return out

    def _spec_of(self, e: dict[str, Any], **changes: Any) -> dict[str, Any]:
        return {"kind": "train", "model": e["model"], "params": self._carry(e["params"]), "features": e["features"],
                "feature_params": e["feature_params"], "target_transform": e["target_transform"], "seed": e["seed"],
                **self._base(e), **changes}

    @staticmethod
    def _tried(ctx: ResearchContext, e: dict[str, Any], arm: str) -> bool:
        """Whether this refinement already ran on this very experiment. Had it helped, there would be a new leader.
        On playground-series-s6e12 a first long search or bigger seed bag beat its leader 13 times out of 23, a
        repeat never did in 20 runs and 29 hours. The cheap refinements repeat freely: they feed the ensembles."""
        return any(x["arm"] == arm and x.get("parent_id") == e["id"] and x["status"] != "cancelled"
                   for x in ctx.experiments)

    def _retune(self, ctx: ResearchContext, e: dict[str, Any], i: int) -> Proposal | None:
        if self._tried(ctx, e, "refine:retune"):
            return None
        times = 2 + sum(x["kind"] == "tune" and x["model"] == e["model"] for x in ctx.experiments)
        factor = min(times, 4)
        spec = self._spec_of(e, kind="tune", params={}, seed=1000 + i, n_trials=ctx.loop["tune_trials"] * factor,
                             timeout=ctx.loop["tune_seconds"] * factor)
        return Proposal(spec, f"A search {factor}x longer, started from the parameters of exp {e['id']}, finds a "
                              f"better {e['model']} than {e['cv_score']:.6f}.", "refine:retune")

    def _neighbour(self, ctx: ResearchContext, e: dict[str, Any], i: int) -> Proposal | None:
        """Move the searched parameters a little (about 25%), staying inside the family's search space."""
        family, rng, params = get_family(e["model"]), np.random.default_rng(i), self._carry(e["params"])
        moved = {k: v * float(np.exp(rng.normal(0, 0.25))) for k, v in params.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)}
        changed = {k: float(f"{v:.4g}") if isinstance(v, float) else v
                   for k, v in fit_to_space({**params, **moved}, family, ctx.task_type).items()}
        if not changed:
            return None
        return Proposal(self._spec_of(e, params={**params, **changed}, seed=e["seed"] + 1 + i),
                        f"Parameters near exp {e['id']} ({e['cv_score']:.6f}) score about the same with different "
                        "errors, which gives the ensemble a useful member.", "refine:neighbour")

    def _subset(self, ctx: ResearchContext, e: dict[str, Any], i: int) -> Proposal | None:
        """Drop one ingredient of the leader's features, or add an unused recipe when there is nothing to drop."""
        rng, te = np.random.default_rng(i), list(e["feature_params"].get("te_columns", []))
        droppable = [("recipe", r) for r in e["features"]] + ([("te", c) for c in te] if len(te) > 1 else [])
        unused = [("add", r) for r in self._applicable_recipes(ctx, e["model"]) if r not in e["features"]]
        options = droppable + unused
        if not options:
            return None
        what, name = options[int(rng.integers(len(options)))]
        features, params = list(e["features"]), dict(e["feature_params"])
        if what == "add":
            features = sorted({*features, name})
        elif what == "recipe":
            features.remove(name)
        else:
            params["te_columns"] = [c for c in te if c != name]
        return Proposal(self._spec_of(e, features=features, feature_params=params, seed=e["seed"] + 1 + i),
                        f"{e['model']} from exp {e['id']} {'with' if what == 'add' else 'without'} {name} makes "
                        "different errors at a similar score, which helps the ensemble.", "refine:subset")

    def _bigger_bag(self, ctx: ResearchContext, e: dict[str, Any], i: int) -> Proposal | None:
        if self._tried(ctx, e, "refine:bag"):
            return None
        n_seeds = min(10, max(int(e.get("n_seeds") or 1), int(ctx.loop.get("bag_seeds", 3))) + 2)
        return Proposal(self._spec_of(e, n_seeds=n_seeds, seed=e["seed"] + 1 + i),
                        f"{n_seeds} fresh seeds per fold of exp {e['id']} average out more variance than "
                        f"{e.get('n_seeds') or 1}.", "refine:bag")

    def _applicable_recipes(self, ctx: ResearchContext, family: str) -> list[str]:
        ct = ctx.column_types
        out = ["count_encoding", "missing_indicators"]
        if ct.get("numeric", 0) >= 3:
            out.append("row_stats")
        if ct.get("numeric", 0) >= 2:
            out.append("numeric_interactions")
        if ctx.has_datetime:
            out.append("datetime_parts")
        if ctx.has_text:
            out.append("text_basic")
        if ctx.task_type in ("binary", "regression") and ct.get("categorical", 0):
            out.append("target_encoding")
        if ctx.task_type in ("binary", "regression") and ct.get("numeric", 0):
            out.append("numeric_target_encoding")
        if ct.get("categorical", 0) + ct.get("numeric", 0) >= 2:
            out.append("categorical_combos")
        if ctx.has_original:
            out.append("original_target_stats")
        if family == "linear":
            out.append("log_numeric")
        return out

    # Scoring
    def propose(self, ctx: ResearchContext, n: int) -> list[Proposal]:
        patience = int(ctx.loop["arm_patience"] if self.ARM_PATIENCE is None else self.ARM_PATIENCE)
        c = float(ctx.loop["exploration_weight"] if self.EXPLORATION_WEIGHT is None else self.EXPLORATION_WEIGHT)
        stats = self._stats(ctx)
        parked = self._parked(ctx, patience)
        existing = {e.get("fingerprint") for e in ctx.experiments if e["status"] != "cancelled"}
        total_runs = sum(s["runs"] for s in stats.values())
        explore_cap = float(ctx.loop.get("exploration_budget", 0.35)) * float(ctx.loop["max_experiments"])
        explored = sum(stats[t]["runs"] for t in self.EXPLORATORY if t != "baseline")

        scored = []
        seen = set()
        for prop, est_seconds in self.candidates(ctx):
            atype = _arm_type(prop.arm)
            if _park_key(prop.arm) in parked:
                continue
            if atype in self.EXPLORATORY - {"baseline"} and explored >= explore_cap:
                continue
            try:
                spec = normalize_spec(prop.spec, ctx.task_type)
            except ValueError:
                continue
            fp = fingerprint(spec) if spec["kind"] != "ensemble" else f"ens-{prop.arm}-{len(ctx.experiments)}"
            if fp in existing or fp in seen:
                continue
            seen.add(fp)
            s = stats.get(atype, {"runs": 0, "improved": 0})
            success = (s["improved"] + 1) / (s["runs"] + 2)
            bonus = c * math.sqrt(math.log(total_runs + 2) / (s["runs"] + 1))
            cost = self.COST_WEIGHT * math.log1p(est_seconds / 60.0)
            prop.priority = round(self.PRIORS.get(atype, 0.3) + success + bonus - cost, 4)
            scored.append(prop)
        scored.sort(key=lambda p: -p.priority)
        if len(scored) < n:
            scored += self.refinements(ctx, n - len(scored), existing | seen)
        return scored[:n]
