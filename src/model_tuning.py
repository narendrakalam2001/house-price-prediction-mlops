# ============================================================
# MODEL TUNING — House Price Prediction
# ============================================================
# Regression equivalent of the classification model_tuning.py.
#
# Key differences from classification version:
#   - All estimators are regressors (not classifiers)
#   - No SMOTENC (no class imbalance in regression)
#   - Pipeline step name: "regressor" (not "classifier")
#   - SelectKBest uses mutual_info_regression
#   - CV: KFold (not StratifiedKFold — no classes to stratify)
#   - scoring: "neg_root_mean_squared_error" (not "f1")
#   - No class_weight / scale_pos_weight / is_unbalance params
#   - MLP uses MLPRegressor with regression-appropriate config
#
# Same structural patterns kept:
#   - scaled_models / unscaled_models dict split
#   - _compute_n_iter() budget helper
#   - tune_models() with RandomizedSearchCV
#   - train_mlp_pipeline() trained separately outside CV
#   - try/except optional imports (lightgbm, catboost)
# ============================================================

import numpy as np
import logging

from typing import Dict, List, Tuple

from sklearn.base              import BaseEstimator
from sklearn.compose           import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.model_selection   import RandomizedSearchCV, KFold
from sklearn.pipeline          import Pipeline

from sklearn.linear_model import (Ridge, Lasso, ElasticNet,
                                   SGDRegressor, HuberRegressor)
from sklearn.neighbors    import KNeighborsRegressor
from sklearn.tree         import DecisionTreeRegressor
from sklearn.ensemble     import (RandomForestRegressor,
                                   GradientBoostingRegressor,
                                   ExtraTreesRegressor,
                                   AdaBoostRegressor)
from xgboost import XGBRegressor

try:
    from lightgbm import LGBMRegressor
    LGBM_AVAILABLE = True
except Exception:
    LGBMRegressor  = None
    LGBM_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CatBoostRegressor  = None
    CATBOOST_AVAILABLE = False

from src.config        import (RANDOM_STATE, N_JOBS, CV_FOLDS,
                                RANDOM_SEARCH_ITERS, SELECT_K)
from src.preprocessing import safe_k

logger = logging.getLogger(__name__)


# ============================================================
# HELPER — safe n_iter for RandomizedSearchCV
# ============================================================

def _compute_n_iter(param_dist: dict, budget: int) -> int:
    """
    Returns min(budget, total param grid combinations).
    Prevents RandomizedSearchCV requesting more iters than
    the grid actually has.
    """
    if not param_dist:
        return 1
    prod = 1
    for v in param_dist.values():
        try:
            prod *= len(v)
        except TypeError:
            prod *= budget
    return min(budget, max(1, prod))


# ============================================================
# SCALED MODEL GRIDS
# (distance / linear models — need StandardScaler input)
# ============================================================

scaled_models: Dict[str, Tuple[BaseEstimator, dict]] = {

    # Ridge — L2 regularisation, best linear baseline for housing
    "Ridge": (
        Ridge(random_state=RANDOM_STATE),
        {
            "regressor__alpha":         [0.1, 1.0, 10.0, 50.0, 100.0, 500.0],
            "regressor__fit_intercept": [True, False],
        }
    ),

    # Lasso — L1 regularisation, implicit feature selection
    "Lasso": (
        Lasso(random_state=RANDOM_STATE, max_iter=5000),
        {
            "regressor__alpha":     [0.001, 0.01, 0.1, 1.0, 10.0],
            "regressor__selection": ["cyclic", "random"],
        }
    ),

    # ElasticNet — L1 + L2 combo, robust when features correlate
    # Ames has many correlated quality/size features → good fit
    "ElasticNet": (
        ElasticNet(random_state=RANDOM_STATE, max_iter=5000),
        {
            "regressor__alpha":    [0.001, 0.01, 0.1, 1.0],
            "regressor__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        }
    ),

    # HuberRegressor — robust to price outliers (epsilon-insensitive loss)
    "HuberRegressor": (
        HuberRegressor(max_iter=500),
        {
            "regressor__epsilon": [1.1, 1.35, 1.5, 2.0],
            "regressor__alpha":   [0.0001, 0.001, 0.01],
        }
    ),

    # SGDRegressor — stochastic gradient descent, fast linear baseline
    "SGDRegressor": (
        SGDRegressor(random_state=RANDOM_STATE, max_iter=2000, tol=1e-4),
        {
            "regressor__loss":    ["squared_error", "huber"],
            "regressor__penalty": ["l2", "elasticnet"],
            "regressor__alpha":   [1e-5, 1e-4, 1e-3],
        }
    ),

    # KNN — captures local neighbourhood price patterns
    "KNN": (
        KNeighborsRegressor(n_jobs=N_JOBS),
        {
            "regressor__n_neighbors": [5, 7, 9, 15],
            "regressor__weights":     ["uniform", "distance"],
            "regressor__metric":      ["euclidean", "manhattan"],
        }
    ),
}


# ============================================================
# UNSCALED MODEL GRIDS
# (tree-based models — work on raw / clipped input)
# ============================================================

unscaled_models: Dict[str, Tuple[BaseEstimator, dict]] = {

    # Decision Tree — fast interpretable baseline
    "DecisionTree": (
        DecisionTreeRegressor(random_state=RANDOM_STATE),
        {
            "regressor__max_depth":         [5, 10, 20, None],
            "regressor__min_samples_leaf":  [1, 2, 5, 10],
            "regressor__min_samples_split": [2, 5, 10],
        }
    ),

    # Random Forest — strong ensemble baseline for tabular real estate
    "RandomForest": (
        RandomForestRegressor(n_jobs=N_JOBS, random_state=RANDOM_STATE),
        {
            "regressor__n_estimators":    [100, 200, 300],
            "regressor__max_depth":       [None, 15, 25],
            "regressor__min_samples_leaf":[1, 2, 4],
            "regressor__max_features":    ["sqrt", "log2", 0.5],
        }
    ),

    # ExtraTrees — faster than RF, comparable accuracy on Ames
    "ExtraTrees": (
        ExtraTreesRegressor(n_jobs=N_JOBS, random_state=RANDOM_STATE),
        {
            "regressor__n_estimators": [100, 200, 300],
            "regressor__max_depth":    [None, 15, 25],
            "regressor__max_features": ["sqrt", "log2", 0.5],
        }
    ),

    # GradientBoosting — sklearn GBRT, consistently strong on Ames
    "GradientBoosting": (
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        {
            "regressor__n_estimators":      [100, 200, 300],
            "regressor__learning_rate":     [0.03, 0.05, 0.1],
            "regressor__max_depth":         [3, 4, 5],
            "regressor__subsample":         [0.7, 0.8, 1.0],
            "regressor__min_samples_leaf":  [1, 3, 5],
        }
    ),

    # AdaBoost — boosted stumps, useful diversity contribution
    "AdaBoost": (
        AdaBoostRegressor(random_state=RANDOM_STATE),
        {
            "regressor__n_estimators":  [50, 100, 200],
            "regressor__learning_rate": [0.01, 0.1, 0.5, 1.0],
            "regressor__loss":          ["linear", "square", "exponential"],
        }
    ),

    # XGBoost — regularised boosting, top performer on Ames benchmarks
    "XGBoost": (
        XGBRegressor(
            objective    = "reg:squarederror",
            random_state = RANDOM_STATE,
            verbosity    = 0,
            n_jobs       = N_JOBS,
        ),
        {
            "regressor__n_estimators":    [200, 300, 500],
            "regressor__learning_rate":   [0.03, 0.05, 0.1],
            "regressor__max_depth":       [3, 4, 5, 6],
            "regressor__subsample":       [0.7, 0.8, 1.0],
            "regressor__colsample_bytree":[0.6, 0.8, 1.0],
            "regressor__reg_alpha":       [0, 0.1, 1.0],
            "regressor__reg_lambda":      [1.0, 2.0, 5.0],
        }
    ),
}

# ── LightGBM — fastest boosting, excellent on Ames ───────────
if LGBM_AVAILABLE:
    unscaled_models["LightGBM"] = (
        LGBMRegressor(
            random_state = RANDOM_STATE,
            verbose      = -1,
            n_jobs       = N_JOBS,
        ),
        {
            "regressor__n_estimators":    [200, 300, 500],
            "regressor__learning_rate":   [0.03, 0.05, 0.1],
            "regressor__max_depth":       [-1, 6, 10],
            "regressor__num_leaves":      [31, 63, 127],
            "regressor__subsample":       [0.7, 0.8, 1.0],
            "regressor__colsample_bytree":[0.6, 0.8, 1.0],
            "regressor__reg_alpha":       [0, 0.1, 1.0],
            "regressor__min_child_samples":[5, 10, 20],
        }
    )

# ── CatBoost — handles categorical features natively ─────────
if CATBOOST_AVAILABLE:
    unscaled_models["CatBoost"] = (
        CatBoostRegressor(
            verbose      = 0,
            random_state = RANDOM_STATE,
        ),
        {
            "regressor__iterations":    [200, 300, 500],
            "regressor__learning_rate": [0.03, 0.05, 0.1],
            "regressor__depth":         [4, 6, 8],
            "regressor__l2_leaf_reg":   [1, 3, 5, 10],
        }
    )


# ============================================================
# TUNE MODELS
# ============================================================

def tune_models(
    models:       Dict[str, Tuple[BaseEstimator, dict]],
    preprocessor: ColumnTransformer,
    X_train:      "pd.DataFrame",
    y_train:      "pd.Series",
    selector_k:   int = SELECT_K,
) -> Dict[str, Pipeline]:
    """
    For each model:
        preprocessor → SelectKBest(mutual_info_regression) → regressor

    Tuned with RandomizedSearchCV:
        scoring = "neg_root_mean_squared_error"
        cv      = KFold  (not StratifiedKFold — regression has no classes)

    No SMOTE step: regression targets are continuous, no class imbalance.

    Returns
    -------
    dict of {model_name: best_fitted_pipeline}
    """
    final_pipelines: Dict[str, Pipeline] = {}

    k_safe = safe_k(selector_k, preprocessor, X_train)
    logger.info("Selector k: requested=%d  using=%d", selector_k, k_safe)

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for name, (reg, param_dist) in models.items():

        logger.info("Tuning: %s", name)

        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("selector",     SelectKBest(mutual_info_regression, k=k_safe)),
            ("regressor",    reg),
        ])

        n_iter = _compute_n_iter(param_dist, RANDOM_SEARCH_ITERS)

        search = RandomizedSearchCV(
            pipe,
            param_distributions = param_dist,
            n_iter              = n_iter,
            scoring             = "neg_root_mean_squared_error",
            cv                  = cv,
            n_jobs              = N_JOBS,
            random_state        = RANDOM_STATE,
            verbose             = 0,
            refit               = True,
        )

        search.fit(X_train, y_train)

        best_rmse = -search.best_score_
        logger.info(
            "%s  |  best_cv_rmse=%.4f  |  params=%s",
            name, best_rmse, search.best_params_
        )

        final_pipelines[name] = search.best_estimator_

    return final_pipelines


# ============================================================
# NEURAL NETWORK — trained separately (no CV search)
# ============================================================

def train_mlp_pipeline(
    X_train:      "pd.DataFrame",
    y_train:      "pd.Series",
    preprocessor: ColumnTransformer,
) -> Pipeline:
    """
    MLPRegressor trained outside RandomizedSearchCV.

    Reason: MLP training time makes large-grid CV search
    impractical. Trained with fixed sensible defaults instead.

    Architecture:
        128 → 64 → 32 neurons, relu activation, adam optimiser,
        early stopping on 10% val split (max 200 epochs, patience=10).

    No SMOTE step — this is a regression pipeline.
    """
    from sklearn.neural_network import MLPRegressor

    logger.info("Training NeuralNet (MLPRegressor) ...")

    k_safe = safe_k(SELECT_K, preprocessor, X_train)

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("selector",     SelectKBest(mutual_info_regression, k=k_safe)),
        ("regressor",    MLPRegressor(
            hidden_layer_sizes  = (128, 64, 32),
            activation          = "relu",
            solver              = "adam",
            alpha               = 0.001,
            batch_size          = 256,
            learning_rate       = "adaptive",
            max_iter            = 200,
            early_stopping      = True,
            validation_fraction = 0.1,
            n_iter_no_change    = 10,
            random_state        = RANDOM_STATE,
            tol                 = 1e-4,
        )),
    ])

    pipe.fit(X_train, y_train)

    logger.info("MLPRegressor training done")

    return pipe
