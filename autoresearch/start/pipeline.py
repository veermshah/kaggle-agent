"""A plain LightGBM. Everything in this file may change, except that fit_predict(data) returns one prediction per row of
data.X_new: the probability of class 1 (binary), one column per class (multiclass) or a value (regression)."""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from sklearn.model_selection import train_test_split


def prepare(X, X_new, categorical):
    X, X_new = X.copy(), X_new.copy()
    for c in categorical:
        known = X[c].dropna().astype(str)
        values = {v: i for i, v in enumerate(sorted(known.unique()))}     # new and missing values become missing
        X[c] = X[c].astype(str).map(values).astype("category")
        X_new[c] = X_new[c].astype(str).map(values).astype(X[c].dtype)
    return X, X_new


def fit_predict(data):
    X, X_new = prepare(data.X, data.X_new, data.categorical)
    X = X.drop(columns=[c for c in X.columns if c not in data.numeric + data.categorical])
    X_new = X_new[X.columns]
    classes = data.y if data.task != "regression" and np.bincount(data.y).min() > 1 else None
    fit, stop = train_test_split(np.arange(len(X)), test_size=0.1, random_state=data.seed, stratify=classes)
    model = (LGBMRegressor if data.task == "regression" else LGBMClassifier)(
        n_estimators=5000, learning_rate=0.05, num_leaves=31, n_jobs=data.threads, random_state=data.seed, verbose=-1)
    model.fit(X.iloc[fit], data.y[fit], eval_set=[(X.iloc[stop], data.y[stop])],
              callbacks=[early_stopping(100, verbose=False)])
    if data.task == "regression":
        return model.predict(X_new)
    p = model.predict_proba(X_new)
    return p if data.task == "multiclass" else p[:, 1]
