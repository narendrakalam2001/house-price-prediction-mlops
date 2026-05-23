# ============================================================
# PREPROCESSING — House Price Prediction
# ============================================================
# Ames Housing has ~80 features, heavy skew (GrLivArea, LotArea,
# SalePrice), and a mix of ordinal quality strings + continuous
# sqft/age values + binary flags.
#
# Key differences from classification:
#   - No SMOTENC (regression target, no class imbalance)
#   - categorical_indices returned as empty list (no SMOTE needed)
#   - SelectKBest uses mutual_info_regression (not classif)
#   - Same dual ColumnTransformer pattern:
#       pre_scaled   → Ridge, ElasticNet, SVR, KNN
#       pre_unscaled → RF, XGB, LGBM, CatBoost, GBM
#   - Same Clipper (IQR-based, fitted on train only)
#   - Same clone() guard for shared fitted state
# ============================================================

import numpy as np
import pandas as pd
import logging

from typing import List, Tuple

from sklearn.base          import BaseEstimator, TransformerMixin
from sklearn.compose       import ColumnTransformer
from sklearn.pipeline      import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, PowerTransformer

from src.config import CLIP_FOLD, SELECT_K

logger = logging.getLogger(__name__)


# ============================================================
# CLIPPER — IQR-based outlier clipping transformer
# ============================================================

class Clipper(BaseEstimator, TransformerMixin):
    """
    Clips values to [Q1 - fold*IQR, Q3 + fold*IQR].
    Fitted on train set → bounds applied to train + test.
    Prevents outlier leakage through scaling.

    get_feature_names_out() implemented so sklearn ColumnTransformer
    can propagate clean feature names downstream (fixes f0, f1 warning).

    Why this matters for Ames Housing:
        GrLivArea, LotArea, SalePrice are heavily right-skewed.
        Without clipping, a single 5000+ sqft mansion inflates
        StandardScaler's std, compressing all other values.
    """

    def __init__(self, fold: float = CLIP_FOLD):
        self.fold = fold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        q1  = np.quantile(X, 0.25, axis=0)
        q3  = np.quantile(X, 0.75, axis=0)
        iqr = q3 - q1

        self.lower_ = q1 - self.fold * iqr
        self.upper_ = q3 + self.fold * iqr

        # Avoid zero-width clip range (e.g. binary-like numeric cols)
        eps         = 1e-9
        self.upper_ = np.where(
            self.upper_ == self.lower_,
            self.upper_ + eps,
            self.upper_
        )

        # Store n_features for get_feature_names_out
        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        """
        Required by sklearn ColumnTransformer to propagate feature names.
        Returns input_features unchanged — Clipper does not add/remove columns.
        """
        if input_features is not None:
            return np.array(input_features, dtype=object)
        n = getattr(self, "n_features_in_", 1)
        return np.array([f"x{i}" for i in range(n)], dtype=object)


# ============================================================
# SAFE FEATURE COUNT HELPER
# ============================================================

def safe_k(requested_k: int, preprocessor: ColumnTransformer,
           X_sample: pd.DataFrame) -> int:
    """
    Returns min(requested_k, actual_output_features_of_preprocessor).
    Prevents SelectKBest crash when k > n_features.

    Ames Housing can produce 100+ features after ordinal encoding
    all the quality strings — safe_k ensures SELECT_K=25 never
    exceeds the actual transformed feature count.
    """
    fitted = preprocessor.fit(X_sample)

    try:
        feat_names = fitted.get_feature_names_out()
    except Exception:
        arr = fitted.transform(X_sample)
        if hasattr(arr, "toarray"):
            arr = arr.toarray()
        feat_names = [f"f{i}" for i in range(arr.shape[1])]

    k = min(requested_k, max(1, len(feat_names)))
    logger.info(
        "safe_k: requested=%d  available=%d  using=%d",
        requested_k, len(feat_names), k
    )
    return k


# ============================================================
# PREPROCESSOR BUILDER
# ============================================================

def build_preprocessors(
    ord_cols:  List[str],
    cont_cols: List[str],
    bin_cols:  List[str],
    X_train:   pd.DataFrame,
    clip_fold: float = CLIP_FOLD
) -> Tuple[ColumnTransformer, ColumnTransformer, List[int], List[str]]:
    """
    Builds two ColumnTransformers for the dual-pipeline approach:

        preprocessor_scaled   → distance / linear models
                                 (Ridge, ElasticNet, SVR, KNN)
        preprocessor_unscaled → tree-based models
                                 (RF, XGB, LightGBM, CatBoost, GBM)

    Both use the same Clipper → then scaled adds PowerTransform +
    StandardScaler on skewed continuous cols.

    Returns
    -------
    preprocessor_scaled   : ColumnTransformer
    preprocessor_unscaled : ColumnTransformer
    categorical_indices   : List[int]  — empty for regression (no SMOTE)
    feature_order         : List[str]  — column order after transform
    """

    # ── Detect skewed continuous columns ─────────────────────
    # Ames: GrLivArea, LotArea, total_sqft, garage_area are right-skewed
    skewed     = [c for c in cont_cols
                  if c in X_train.columns and abs(X_train[c].skew()) > 0.8]
    non_skewed = [c for c in cont_cols
                  if c in X_train.columns and c not in skewed]

    logger.info("Skewed cols    (%d): %s", len(skewed),     skewed[:10])
    logger.info("Non-skewed cols(%d): %s", len(non_skewed), non_skewed[:10])

    # ── Guard: filter to columns that actually exist ──────────
    ord_cols  = [c for c in ord_cols  if c in X_train.columns]
    bin_cols  = [c for c in bin_cols  if c in X_train.columns]

    # ── Ordinal encoder factory ───────────────────────────────
    # FIX: _ord_pipeline() called twice → returns independent Pipeline
    # objects → prevents shared fitted state between scaled/unscaled
    # preprocessors when both are fit() on the same X_train.
    def _ord_pipeline():
        return Pipeline([
            ("ord", OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ))
        ])

    # ── Scaled transformers ───────────────────────────────────
    scaled_transformers = []

    if skewed:
        scaled_transformers.append((
            "skewed",
            Pipeline([
                ("clip",  Clipper(fold=clip_fold)),
                ("power", PowerTransformer(method="yeo-johnson",
                                           standardize=False)),
                ("scale", StandardScaler())
            ]),
            skewed
        ))

    if non_skewed:
        scaled_transformers.append((
            "non_skew",
            Pipeline([
                ("clip",  Clipper(fold=clip_fold)),
                ("scale", StandardScaler())
            ]),
            non_skewed
        ))

    # ── Unscaled transformers ─────────────────────────────────
    unscaled_transformers = []

    if skewed:
        unscaled_transformers.append((
            "skewed",
            Pipeline([("clip", Clipper(fold=clip_fold))]),
            skewed
        ))

    if non_skewed:
        unscaled_transformers.append((
            "non_skew",
            Pipeline([("clip", Clipper(fold=clip_fold))]),
            non_skewed
        ))

    # ── Build ColumnTransformers ──────────────────────────────
    preprocessor_scaled = ColumnTransformer(
        transformers=[
            ("ord", _ord_pipeline(), ord_cols),
            *scaled_transformers,
            ("bin", "passthrough", bin_cols),
        ],
        remainder="drop"
    )

    preprocessor_unscaled = ColumnTransformer(
        transformers=[
            ("ord", _ord_pipeline(), ord_cols),
            *unscaled_transformers,
            ("bin", "passthrough", bin_cols),
        ],
        remainder="drop"
    )

    # ── Feature order ─────────────────────────────────────────
    feature_order = ord_cols + skewed + non_skewed + bin_cols

    # ── categorical_indices ───────────────────────────────────
    # For regression there is no SMOTE, so this is returned as
    # an empty list. Kept in the return signature for API
    # consistency with the classification project.
    categorical_indices: List[int] = []

    logger.info("Feature order (%d cols): %s ...", len(feature_order),
                feature_order[:8])
    logger.info("Preprocessors built  |  scaled_transformers=%d"
                "  unscaled_transformers=%d",
                len(scaled_transformers), len(unscaled_transformers))

    return (preprocessor_scaled, preprocessor_unscaled,
            categorical_indices, feature_order)
