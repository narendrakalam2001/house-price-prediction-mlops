# ============================================================
# PREDICTION SERVICE — House Price Prediction
# ============================================================
# Regression equivalent of the classification prediction_service.
#
# Key differences from credit risk version:
#   - model.predict()      instead of model.predict_proba()
#   - np.expm1()           to convert log-space → USD price
#   - score_property()     instead of score_applicant()
#   - impute_missing_values() called before feature engineering
#     (Ames has many NA columns that must be handled at inference)
#   - No threshold arg     (regression has no decision threshold)
#
# Same patterns kept:
#   - prepare_features()   — mirrors training pipeline exactly
#   - predict_property()   — single property prediction flow
#   - logger.info()        — same log format
# ============================================================

import numpy as np
import pandas as pd
import logging

from src.scoring_engine import score_property
from src.data_loader    import impute_missing_values, add_engineered_features
from src.config         import LOG_TRANSFORM_TARGET

logger = logging.getLogger(__name__)


# ============================================================
# PREPARE FEATURES — for API inference
# ============================================================

def prepare_features(input_data: dict) -> pd.DataFrame:
    """
    Takes raw API input dict → returns engineered feature DataFrame.
    Auto-fills any columns the model expects but API didn't provide.
    """
    df = pd.DataFrame([input_data])
    df = impute_missing_values(df)
    df = add_engineered_features(df)

    # ── Inference-time column defaults ────────────────────────
    # Columns present in training data but not in API schema.
    # These are filled with Ames dataset modal/median values.
    MISSING_COL_DEFAULTS = {
        "MSSubClass":   60,
        "LotShape":     "Reg",
        "LotFrontage":  65.0,
        "BsmtFinType2": "Unf",
        "Heating":      "GasA",
        "CentralAir":   "Y",
        "LowQualFinSF": 0.0,
        "BsmtFinSF2":   0.0,
        "2ndFlrSF":     0.0,
        "3SsnPorch":    0.0,
        "ScreenPorch":  0.0,
        "MiscVal":      0.0,
        "MiscFeature":  "None",
        "PoolQC":       "None",
        "Condition2":   "Norm",
        "RoofMatl":     "CompShg",
        "Exterior2nd":  "VinylSd",
    }

    for col, default in MISSING_COL_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default

    # 1stFlrSF — if missing, approximate from GrLivArea
    if "1stFlrSF" not in df.columns:
        df["1stFlrSF"] = df.get(
            "GrLivArea", pd.Series([1000], index=df.index)
        )

    return df


# ============================================================
# PREDICT — single property
# ============================================================

def predict_property(model, input_data: dict) -> dict:
    """
    Full prediction flow for one property:
        1. Feature engineering + imputation
        2. Model prediction (log-space)
        3. Inverse transform → USD price
        4. Scoring engine (rules + price band + decision)

    Args
    ----
    model      : loaded sklearn Pipeline (from load_latest_model)
    input_data : raw property features dict (from API request)

    Returns
    -------
    Structured valuation output dict:
        predicted_price      : float  — USD
        price_band           : str    — AFFORDABLE/MID_RANGE/PREMIUM/LUXURY
        valuation_range_low  : float  — predicted_price × 0.90
        valuation_range_high : float  — predicted_price × 1.10
        decision             : str    — APPROVE/REVIEW/FLAG_HIGH/FLAG_LOW
        rule_triggered       : str|None
    """
    df = prepare_features(input_data)

    # ── Model prediction ──────────────────────────────────────
    try:
        y_pred_log = float(model.predict(df)[0])
    except Exception as e:
        logger.error("model.predict() failed: %s", e)
        # Fallback: return median Ames price in log space
        y_pred_log = float(np.log1p(163_000))

    # ── Inverse transform: log1p → USD ───────────────────────
    # LOG_TRANSFORM_TARGET=True means model was trained on
    # log1p(SalePrice) → expm1 recovers the original USD scale
    predicted_price = (
        float(np.expm1(y_pred_log))
        if LOG_TRANSFORM_TARGET
        else float(y_pred_log)
    )

    # ── Scoring engine: rules + price band + decision ─────────
    row    = df.iloc[0].to_dict()
    result = score_property(row, predicted_price)

    logger.info(
        "Prediction  |  price=%.0f  band=%s  decision=%s  rule=%s",
        result["predicted_price"],
        result["price_band"],
        result["decision"],
        result["rule_triggered"],
    )

    return result
