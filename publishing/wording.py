"""Plain-English wording for the public site. Everything a visitor reads is built from these templates, so
no log line, hypothesis or error message can reach the site by accident."""
from __future__ import annotations

import re

FAMILY_LABELS = {
    "lgbm": "LightGBM", "xgb": "XGBoost", "catboost": "CatBoost", "linear": "Linear model", "rf": "Random forest",
    "extratrees": "Extra trees", "ensemble": "Ensemble", "realmlp": "RealMLP neural net", "tabm": "TabM neural net",
    "gentf": "GenTF generative transformer", "gpt2row": "GPT-2 row reader",
    "glmboost": "GLMBoost", "tabicl": "TabICL", "tabpfn": "TabPFN",
    "solver": "Solver", "notebook": "Kaggle notebook", "pipeline": "Self-written model",
}

# name -> (label, explanation)
METRIC_WORDS = {
    "roc_auc": ("ROC AUC", "How often the model ranks a true case above a false one. 0.5 is guessing, 1.0 is perfect."),
    "logloss": ("Log loss", "How far the predicted probabilities are from what happened. Confident mistakes cost the "
                            "most. Lower is better, 0 is perfect."),
    "accuracy": ("Accuracy", "The share of predictions that are right. 1.0 means every one was correct."),
    "balanced_accuracy": ("Balanced accuracy", "Accuracy measured for each class and then averaged, so rare classes "
                                               "count as much as common ones. 1.0 is perfect."),
    "f1": ("F1 score", "Balances finding every positive case against raising false alarms. 1.0 is perfect."),
    "f1_macro": ("Macro F1", "The F1 score of each class, averaged so that rare classes count as much as common "
                             "ones. 1.0 is perfect."),
    "f1_micro": ("Micro F1", "The F1 score over all predictions pooled together. 1.0 is perfect."),
    "mcc": ("Matthews correlation", "How well predictions agree with the truth, counting every kind of mistake. "
                                    "0 is guessing, 1.0 is perfect."),
    "qwk": ("Quadratic weighted kappa", "Agreement between predicted and true ratings, where bigger misses cost much "
                                        "more. 0 is guessing, 1.0 is perfect."),
    "rmse": ("RMSE", "The typical size of a prediction error, with big misses counting extra. Lower is better."),
    "mse": ("Mean squared error", "The average squared prediction error, so big misses count far more. Lower is better."),
    "mae": ("Mean absolute error", "How far off a prediction is on average. Lower is better."),
    "rmsle": ("RMSLE", "The typical error in relative terms, so being 10% off costs about the same for small and "
                       "large values. Lower is better."),
    "mape": ("Mean absolute percentage error", "How far off a prediction is on average, as a fraction of the true "
                                               "value. Lower is better."),
    "r2": ("R squared", "The share of the variation in the answer that the model explains. 0 is no better than always "
                        "guessing the average, 1.0 is perfect."),
    "medae": ("Median absolute error", "Half of the predictions are closer than this to the truth. Lower is better."),
}

# slug -> (metric label, metric explanation, what the competition asks for), for the ones a metric name cannot explain
COMPETITION_WORDS = {
    "google-verifiable-quantum-circuit-compilation": (
        "Improvement over the reference circuits",
        "How many times cheaper the agent's circuits are than the ones Google started from, averaged over the three "
        "tasks. 1.0 means no cheaper.",
        "Shrink three quantum circuits, for fusion energy, chemistry and optimisation, so that a real quantum computer "
        "could run them sooner."),
    "petfinder-ai-fur-good": (
        "Judges' score", "People from PetFinder.my and Kaggle grade every finished project out of 100.",
        "Build a working website or app that raises money online for animal shelters, with real data science behind it."),
    "squares-in-squares": (
        "Wasted space", "How much longer the side of each big square is than a perfect fit, added up over 1,000 puzzles.",
        "Pack equal small squares into the smallest big square that will hold them, for every count from 1 to 1,000."),
    "santa-2026": (
        "Total steps", "The number of arithmetic steps used, added up over 1,000 puzzles.",
        "Reach very large target numbers from tiny starting ones by adding, subtracting, multiplying and dividing, in as "
        "few steps as possible."),
    "novartis-breastcancer": (
        "Concordance index", "How often the model picks which of two patients gets worse sooner. 0.5 is guessing, 1.0 is "
                             "perfect.",
        "Predict how soon advanced breast cancer will get worse, from the first 99 days of treatment."),
    "name-that-llm": (None, None, "Read a piece of writing and name the AI model that wrote it."),
}

_SIMPLE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,23}$")


def model_key(family: str | None, kind: str = "train") -> str:
    """Identifier safe to publish; anything that does not look like a family name collapses to 'other'."""
    if kind == "ensemble":
        return "ensemble"
    family = (family or "").lower()
    return family if _SIMPLE_NAME.match(family) else "other"


def model_label(key: str) -> str:
    if key in FAMILY_LABELS:
        return FAMILY_LABELS[key]
    return "Other model" if key == "other" else key.replace("_", " ").capitalize()


def in_sentence(key: str) -> str:
    """'LightGBM', 'a linear model', 'an ensemble': the label as it reads mid-sentence."""
    label = model_label(key)
    if key == "notebook":
        return "a Kaggle notebook"
    if key in ("linear", "rf", "ensemble", "solver", "pipeline", "other"):
        label = label.lower()
        return ("an " if label[0] in "aeiou" else "a ") + label
    return "an extra trees model" if key == "extratrees" else label


def _bare(key: str) -> str:
    """The mid-sentence name without its article: 'linear model', 'CatBoost'."""
    return in_sentence(key).removeprefix("an ").removeprefix("a ")


def with_article(key: str) -> str:
    """'a CatBoost model', 'an XGBoost model', 'a linear model'."""
    if key in ("linear", "rf", "extratrees", "ensemble", "solver", "notebook", "pipeline", "other"):
        return in_sentence(key)
    if key in ("realmlp", "tabm", "gentf", "gpt2row"):
        return f"a {model_label(key)}"
    label = in_sentence(key)
    return f"{'an' if key == 'xgb' or label[0].lower() in 'aeiou' else 'a'} {label} model"


def metric_words(name: str) -> tuple[str, str]:
    return METRIC_WORDS.get(name, (name.replace("_", " ").capitalize(), "The score this competition is judged on."))


def competition_words(slug: str, metric: str) -> tuple[str, str, str | None]:
    """(metric label, metric explanation, what the competition asks for). The last is None when nobody wrote it."""
    label, explain = metric_words(metric)
    own_label, own_explain, about = COMPETITION_WORDS.get(slug, (None, None, None))
    return own_label or label, own_explain or explain, about


def fmt_score(value: float) -> str:
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    return f"{value:.2f}" if size >= 100 else f"{value:.3f}" if size >= 10 else f"{value:.5f}"


def describe(kind: str, key: str, status: str, *, n_features: int = 0, bagged: bool = False,
             folds: int | None = None, outside: bool = False) -> str:
    """One sentence about an experiment."""
    name = in_sentence(key)
    if kind == "ensemble" and outside:
        return {
            "queued": "Next up: blending our models with public ones that other Kagglers shared.",
            "running": "Blending our models with public ones that other Kagglers shared.",
            "succeeded": "Blended our models with public ones that other Kagglers shared.",
            "timeout": "Stopped blending our models with public ones because it was taking too long.",
        }.get(status, "Tried to blend our models with public ones, but the run did not finish.")
    if kind == "ensemble":
        return {
            "queued": "Next up: blending several models into one.",
            "running": "Blending several models into one, so their mistakes cancel out.",
            "succeeded": "Blended several models into one.",
            "timeout": "Stopped blending models because it was taking too long.",
        }.get(status, "Tried to blend several models into one, but the run did not finish.")
    if kind == "solver":
        return "Found a solution and worked out its exact score."
    if kind == "notebook":
        return "Ran a private notebook on Kaggle and checked what it wrote."
    extras = f" with {n_features} extra feature set{'s' if n_features != 1 else ''}" if n_features else ""
    if kind == "tune":
        what = f"better {_bare(key)} settings{extras}"
        return {
            "queued": f"Next up: searching for {what}.",
            "running": f"Searching for {what} by trying many combinations.",
            "succeeded": f"Searched for {what}.",
            "timeout": f"Stopped searching for {what} because it was taking too long.",
        }.get(status, f"Tried searching for {what}, but the run did not finish.")
    seeds = ", averaging several random starts" if bagged else ""
    if status == "running":
        slices = f" on {folds} different slices of the data" if folds and folds > 1 else ""
        return f"Training {name}{slices}{extras} to see how well it generalises."
    return {
        "queued": f"Next up: training {name}{extras}{seeds}.",
        "succeeded": f"Trained {name}{extras}{seeds}.",
        "timeout": f"Stopped training {name}{extras} because it was taking too long.",
    }.get(status, f"Tried training {name}{extras}, but the run did not finish.")
