"""Static screen for self-written model code: the policy screen with machine learning libraries on its lists.

Same idea as evolution/policy_screen.py: named things are allowed instead of known-bad ones forbidden. Left out on
purpose is what reads or writes files by name (`numpy.load`, `torch.save`, `lightgbm.Dataset`, `catboost.Pool`, ...).
"""
from __future__ import annotations

import ast

from evolution import policy_screen
from evolution.policy_screen import DENIED_ATTRS, FROM_ONLY, MODULES, _names, screen_source

ENTRY = "fit_predict"

ML_MODULES: dict[str, frozenset[str]] = {
    **MODULES,
    "numpy": MODULES["numpy"] | _names("""broadcast_to cbrt choose complex64 count_nonzero cross einsum expand_dims fft
        float16 fmax fmin histogram identity indices inner int8 int16 isneginf isposinf kron logaddexp matmul meshgrid
        mod moveaxis nancumsum ndarray ndim negative pad partition argpartition put_along_axis remainder roll rint
        setdiff1d intersect1d union1d shape size split squeeze swapaxes take take_along_axis transpose tril triu trunc
        uint8 uint16 uint32 uint64 vander array_split append delete insert apply_along_axis isreal hypot arctan
        arctan2 sinh cosh tan degrees radians nanargmin"""),
    "numpy.fft": _names("fft ifft rfft irfft"),
    "pandas": MODULES["pandas"] | _names("""Categorical CategoricalDtype Index Interval NA Timedelta Timestamp crosstab
        cut date_range factorize get_dummies isnull melt notnull to_datetime to_timedelta wide_to_long"""),
    "torch": _names("""Tensor abs amax amin arange argmax argmin argsort as_tensor bernoulli bfloat16 bmm bool bucketize
        cat clamp concat cos cumsum device diff einsum empty empty_like erf exp expand_copy eye flatten flip float
        float16 float32 float64 from_numpy full full_like gather gelu inference_mode int32 int64 isfinite isnan linspace log
        log1p logical_and logical_not logical_or logit logsumexp long manual_seed masked_fill matmul max maximum mean
        median min minimum multinomial no_grad norm ones ones_like outer pow quantile rand rand_like randint randn
        randn_like randperm relu repeat_interleave round searchsorted sigmoid sign sin softmax sort split sqrt square
        squeeze stack std sum tanh tensor tile topk transpose tril triu unique unsqueeze var where zeros zeros_like"""),
    "torch.nn": _names("""AdaptiveAvgPool1d BCELoss BCEWithLogitsLoss BatchNorm1d Conv1d CrossEntropyLoss Dropout ELU
        Embedding EmbeddingBag Flatten GELU GLU GRU GroupNorm HuberLoss Identity KLDivLoss L1Loss LSTM LayerNorm
        LeakyReLU Linear LogSoftmax MSELoss MaxPool1d Mish Module ModuleDict ModuleList MultiheadAttention NLLLoss PReLU
        Parameter ParameterDict ParameterList RMSNorm ReLU SELU Sequential SiLU Sigmoid SmoothL1Loss Softmax Softplus Tanh
        TransformerEncoder TransformerEncoderLayer"""),
    "torch.nn.functional": _names("""binary_cross_entropy binary_cross_entropy_with_logits cosine_similarity
        cross_entropy dropout elu embedding gelu glu huber_loss kl_div l1_loss layer_norm leaky_relu linear log_softmax
        mish mse_loss nll_loss normalize one_hot pad relu scaled_dot_product_attention selu sigmoid silu smooth_l1_loss
        softmax softplus tanh"""),
    "torch.nn.init": _names("""constant_ kaiming_normal_ kaiming_uniform_ normal_ ones_ orthogonal_ trunc_normal_
        uniform_ xavier_normal_ xavier_uniform_ zeros_"""),
    "torch.nn.utils": _names("clip_grad_norm_ clip_grad_value_"),
    "torch.optim": _names("Adam AdamW Muon NAdam RAdam RMSprop SGD"),
    "torch.optim.lr_scheduler": _names("""CosineAnnealingLR CosineAnnealingWarmRestarts ExponentialLR LambdaLR LinearLR
        MultiStepLR OneCycleLR ReduceLROnPlateau SequentialLR StepLR"""),
    "torch.optim.swa_utils": _names("AveragedModel"),
    "torch.cuda": _names("empty_cache is_available manual_seed_all"),
    "torch.amp": _names("GradScaler autocast"),
}
ML_FROM: dict[str, frozenset[str]] = {
    **{m: FROM_ONLY[m] for m in ("__future__", "typing", "collections.abc")},
    "torch": ML_MODULES["torch"] | _names("nn"),
    "torch.nn": ML_MODULES["torch.nn"],
    **{m: ML_MODULES[m] for m in ML_MODULES if m.startswith(("torch.nn.", "torch.optim", "torch.amp"))},
    "scipy.special": _names("digamma erf erfinv expit gammaln log_softmax logit logsumexp ndtr ndtri softmax xlogy"),
    "scipy.stats": _names("beta entropy kendalltau kurtosis norm pearsonr rankdata skew spearmanr"),
    "scipy.optimize": _names("minimize minimize_scalar nnls lsq_linear"),
    "scipy.sparse": _names("coo_matrix csc_matrix csr_matrix diags hstack vstack"),
    "scipy.spatial": _names("cKDTree"),
    "lightgbm": _names("LGBMClassifier LGBMRegressor LGBMRanker early_stopping log_evaluation"),
    "xgboost": _names("XGBClassifier XGBRegressor XGBRFClassifier XGBRFRegressor"),
    "catboost": _names("CatBoostClassifier CatBoostRegressor"),
    "sklearn.base": _names("BaseEstimator ClassifierMixin RegressorMixin TransformerMixin clone"),
    "sklearn.calibration": _names("CalibratedClassifierCV"),
    "sklearn.cluster": _names("KMeans MiniBatchKMeans"),
    "sklearn.compose": _names("ColumnTransformer TransformedTargetRegressor"),
    "sklearn.decomposition": _names("FastICA NMF PCA TruncatedSVD"),
    "sklearn.discriminant_analysis": _names("LinearDiscriminantAnalysis QuadraticDiscriminantAnalysis"),
    "sklearn.ensemble": _names("""AdaBoostClassifier AdaBoostRegressor BaggingClassifier BaggingRegressor
        ExtraTreesClassifier ExtraTreesRegressor GradientBoostingClassifier GradientBoostingRegressor
        HistGradientBoostingClassifier HistGradientBoostingRegressor RandomForestClassifier RandomForestRegressor
        RandomTreesEmbedding StackingClassifier StackingRegressor VotingClassifier VotingRegressor"""),
    "sklearn.feature_extraction.text": _names("CountVectorizer HashingVectorizer TfidfVectorizer"),
    "sklearn.feature_selection": _names("""SelectFromModel SelectKBest f_classif f_regression mutual_info_classif
        mutual_info_regression"""),
    "sklearn.gaussian_process": _names("GaussianProcessClassifier GaussianProcessRegressor"),
    "sklearn.gaussian_process.kernels": _names("ConstantKernel DotProduct Matern RBF RationalQuadratic WhiteKernel"),
    "sklearn.impute": _names("KNNImputer SimpleImputer"),
    "sklearn.isotonic": _names("IsotonicRegression"),
    "sklearn.kernel_approximation": _names("Nystroem RBFSampler"),
    "sklearn.kernel_ridge": _names("KernelRidge"),
    "sklearn.linear_model": _names("""BayesianRidge ElasticNet ElasticNetCV HuberRegressor Lasso LassoCV
        LinearRegression LogisticRegression LogisticRegressionCV PoissonRegressor QuantileRegressor Ridge
        RidgeClassifier RidgeCV SGDClassifier SGDRegressor TweedieRegressor"""),
    "sklearn.metrics": _names("""accuracy_score average_precision_score balanced_accuracy_score cohen_kappa_score f1_score
        log_loss matthews_corrcoef mean_absolute_error mean_squared_error r2_score roc_auc_score
        root_mean_squared_error"""),
    "sklearn.model_selection": _names("GroupKFold KFold StratifiedKFold train_test_split"),
    "sklearn.naive_bayes": _names("BernoulliNB CategoricalNB ComplementNB GaussianNB MultinomialNB"),
    "sklearn.neighbors": _names("KNeighborsClassifier KNeighborsRegressor NearestNeighbors"),
    "sklearn.neural_network": _names("MLPClassifier MLPRegressor"),
    "sklearn.pipeline": _names("FeatureUnion Pipeline make_pipeline make_union"),
    "sklearn.preprocessing": _names("""Binarizer KBinsDiscretizer LabelEncoder MinMaxScaler Normalizer OneHotEncoder
        OrdinalEncoder PolynomialFeatures PowerTransformer QuantileTransformer RobustScaler SplineTransformer
        StandardScaler TargetEncoder"""),
    "sklearn.svm": _names("LinearSVC LinearSVR SVC SVR"),
    "sklearn.tree": _names("DecisionTreeClassifier DecisionTreeRegressor ExtraTreeClassifier ExtraTreeRegressor"),
}
# Ordinary in model code, unlike in a policy. What writes or reads files stays refused, for models as well.
ML_DENIED = (DENIED_ATTRS - _names("agg aggregate apply applymap transform fit predict")) | _names("""
    save_model load_model dump_model save_binary save_raw to_file get_booster booster_ export compile_model
    untyped_storage typed_storage storage from_file share_memory_ save_borders select_features grid_search randomized_search
    get_object_importance calc_feature_statistics staged_predict staged_predict_proba eval_metrics compare""")


class ModelScreen(policy_screen._Screen):
    modules, from_only, denied, what = ML_MODULES, ML_FROM, ML_DENIED, "one of this file's classes"

    def __init__(self, tree: ast.Module):
        super().__init__(tree)
        # `import torch` and `from torch import nn` are both everyday style, so torch is on both lists.
        plain = {m: names for m, names in self.modules.items() if "." not in m}
        self.importable = {**self.from_only, **{m: names | self.from_only.get(m, frozenset())
                                                for m, names in plain.items()}}

    def _base(self) -> None:
        pass

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        """`from torch import nn` and `import torch.nn as nn` bind a module, which is then checked name by name."""
        if isinstance(node, ast.Import):
            for a in [a for a in node.names if "." in a.name and a.name in self.modules and a.asname]:
                self.aliases.setdefault(a.asname, set()).add(a.name)
            rest = [a for a in node.names if not ("." in a.name and a.name in self.modules and a.asname)]
            if len(rest) == len(node.names):
                return super()._import(node)
            if self.parent.get(node) is not self.tree:
                self.say(node, "imports belong at the top of the file")
            if rest:
                self.say(node, "import one module per line")
            return
        inner = [a for a in node.names if f"{node.module}.{a.name}" in self.modules and not node.level]
        for a in inner:
            self.aliases.setdefault(a.asname or a.name, set()).add(f"{node.module}.{a.name}")
        names = ast.copy_location(ast.ImportFrom(node.module, [a for a in node.names if a not in inner], node.level), node)
        self.parent[names] = self.parent.get(node)
        super()._import(names)

    def _entry(self) -> None:
        if not any(isinstance(n, ast.FunctionDef) and n.name == ENTRY for n in self.tree.body):
            self.found.append((0, f"no top-level {ENTRY}(data) function"))


def screen_model(data: bytes) -> tuple[ast.Module | None, list[str]]:
    return screen_source(data, ModelScreen)


def import_help() -> str:
    """The lists themselves, for the prompt."""
    lines = [f"  import {m}: {' '.join(sorted(n))}" for m, n in ML_MODULES.items() if m.startswith("torch")]
    lines += [f"  from {m} import {' '.join(sorted(n))}" for m, n in ML_FROM.items() if m != "torch"]
    return "\n".join(lines)
