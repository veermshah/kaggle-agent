"""Stylometric members: each scores the 18 models for unseen passages. No pretrained weights.

With about 2,000 training rows everything linear is cheapest as a precomputed kernel: a view's TF-IDF matrix is used once
to build an (n, n) kernel, and any mix of views is a weighted sum of kernels.
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import VIEWS, stylometry
from .labels import K

MIX = {"word": 0.35, "char": 0.20, "function": 0.25, "shape": 0.10, "punct": 0.10}  # lexical kernel weights
STYLE_IN_MIX = 0.30


def vectorizer(view, **kw):
    fn, analyzer, ngrams, lower = VIEWS[view]
    opts = dict(analyzer=analyzer, ngram_range=ngrams, lowercase=lower, sublinear_tf=True, min_df=2, dtype=np.float32)
    if analyzer == "word":
        opts["token_pattern"] = r"\S+" if fn else r"\w+|[^\w\s]"
    opts.update(kw)
    return (fn or (lambda t: t)), TfidfVectorizer(**opts)


def view_kernel(view, train, test):
    fn, vec = vectorizer(view)
    A = vec.fit_transform([fn(t) for t in train])
    B = vec.transform([fn(t) for t in test])
    return (A @ A.T).toarray(), (B @ A.T).toarray()


def _svc(k_train, k_test, y, C):
    return SVC(C=C, kernel="precomputed", class_weight="balanced").fit(k_train, y).decision_function(k_test)


def _ridge(k_train, k_test, y, lam):
    Y = np.eye(K)[y] - 1.0 / K
    return k_test @ np.linalg.solve(k_train.astype(float) + lam * np.eye(len(y)), Y)


def fit_predict(train, y, test, threads=3, seed=0, gbm_rounds=250, style=None):
    """{member: (len(test), 18) scores}. `style` may pass (train, test) stylometry to avoid recomputing it."""
    import lightgbm as lgb

    y = np.asarray(y)
    assert len(np.unique(y)) == K, "every fold must contain all 18 models"
    S, T = style if style is not None else (stylometry(train)[0], stylometry(test)[0])
    sc = StandardScaler().fit(S)
    A, B = np.clip(sc.transform(S), -4, 4), np.clip(sc.transform(T), -4, 4)
    out = {"style_lda": LinearDiscriminantAnalysis(solver="lsqr", shrinkage=0.7).fit(A, y).predict_log_proba(B),
           "style_rbf": SVC(C=3, gamma=1.0 / (3 * A.shape[1]), class_weight="balanced").fit(A, y).decision_function(B)}
    gbm = lgb.LGBMClassifier(n_estimators=gbm_rounds, learning_rate=0.04, num_leaves=12, min_child_samples=15, colsample_bytree=0.25,
                             subsample=0.7, subsample_freq=1, reg_lambda=5, n_jobs=threads, verbose=-1, random_state=seed)
    out["style_gbm"] = np.log(gbm.fit(S, y).predict_proba(T) + 1e-9)
    mix = [STYLE_IN_MIX * M @ A.T / A.shape[1] for M in (A, B)]
    for view, w in MIX.items():
        kernels = view_kernel(view, train, test)
        if view == "word":
            out["word_svc"] = _svc(*kernels, y, 1.0)
        if view == "char":
            out["char_ridge"] = _ridge(*kernels, y, 1.0)
        mix = [m + w * k for m, k in zip(mix, kernels)]
    out["mix_svc"] = _svc(*mix, y, 2.0)
    return out


def pool_ngram(train, y, test, pool_texts, pool_y, pool_weight=0.3, max_features=300_000, C=0.5):
    """Linear SVM on char and word n-grams of the training passages plus a public pool (rows down-weighted)."""
    from scipy.sparse import hstack
    from sklearn.svm import LinearSVC

    texts = list(train) + list(pool_texts)
    A, B = [], []
    for view, scale, mf in (("char", 1.0, max_features), ("word", 0.8, max_features // 2), ("function", 0.7, max_features // 4)):
        fn, vec = vectorizer(view, max_features=mf, min_df=3, **({"ngram_range": (3, 5)} if view == "char" else {}))
        A.append(scale * vec.fit_transform([fn(t) for t in texts]))
        B.append(scale * vec.transform([fn(t) for t in test]))
    yy = np.r_[np.asarray(y), np.asarray(pool_y)]
    w = np.r_[np.ones(len(train)), np.full(len(pool_texts), pool_weight)]
    w = w / np.bincount(yy, w, minlength=K)[yy] * w.sum() / K        # every model weighs the same
    model = LinearSVC(C=C, max_iter=3000, random_state=0).fit(hstack(A, format="csr"), yy, sample_weight=w)
    return model.decision_function(hstack(B, format="csr"))
