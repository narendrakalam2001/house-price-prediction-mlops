# ============================================================
# MODEL CARD — House Price Prediction
# ============================================================
# Builds and saves a structured model card — standard practice
# in production ML systems (Google Model Cards standard).
#
# Contains:
#   - Model metadata (name, version, date, project)
#   - Dataset split info
#   - All evaluation metrics (RMSE, R², MAE, MAPE, RMSLE)
#   - Valuation decision summary (APPROVE/REVIEW/FLAG counts)
#   - Cost evaluation result (over/under-valuation impact)
#   - Feature importances (optional)
#   - SHAP top features (optional)
#   - Pipeline config (feature_order, selector_k)
#
# Differences from credit risk model_card.py:
#   - No threshold fields  (regression has no decision threshold)
#   - No calibration_size  (no probability calibration step)
#   - No loan_rate_train   (no class imbalance metric)
#   - "valuation_decisions" replaces "risk_decisions"
#   - Regression metrics block (RMSE, R², MAE, MAPE, RMSLE)
#   - price_band_accuracy added (bank LTV tier assignment quality)
# ============================================================

import os
import json
import time
import logging

from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# BUILD MODEL CARD
# ============================================================

def build_model_card(
    selected_name:    str,
    train_size:       int,
    test_size:        int,
    price_mean_train: float,
    price_std_train:  float,
    metrics:          dict,
    cost_result:      dict,
    decision_counts:  dict,
    feature_order:    list,
    selector_k:       int,
    version:          str           = "v1",
    fi_dict:          Optional[dict] = None,
    shap_dict:        Optional[dict] = None,
) -> dict:
    """
    Assembles the full model card dictionary for House Price Prediction.

    Args
    ----
    selected_name    : winning model name (e.g. 'LightGBM')
    train_size       : rows used for model training
    test_size        : rows used for final evaluation
    price_mean_train : mean SalePrice in training set (USD)
    price_std_train  : std  SalePrice in training set (USD)
    metrics          : dict with keys:
                           test_rmse_log, test_r2, test_mae_usd,
                           test_mape, test_rmsle, top10_accuracy,
                           train_test_gap, cv_mean_rmse, cv_std_rmse
    cost_result      : output of valuation_cost_evaluation()
    decision_counts  : {decision: count} from scoring_engine()
    feature_order    : column order used by preprocessor
    selector_k       : k used in SelectKBest
    version          : model version string
    fi_dict          : feature importances dict (optional)
    shap_dict        : SHAP top features dict (optional)

    Returns
    -------
    model_card dict (JSON-serialisable)
    """

    card = {

        # ── Identity ──────────────────────────────────────────
        "model_version": version,
        "model_name":    selected_name,
        "trained_at":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "project":       "House Price Prediction — Bank Property Valuation",

        # ── Dataset info ──────────────────────────────────────
        "dataset": {
            "train_size":       train_size,
            "test_size":        test_size,
            "price_mean_train": round(float(price_mean_train), 0),
            "price_std_train":  round(float(price_std_train),  0),
            "dataset_name":     "Ames Housing (De Cock, 2011)",
        },

        # ── Evaluation metrics ────────────────────────────────
        # Primary: log-space (model selection + Champion-Challenger gate)
        # Secondary: USD-space (business interpretation)
        "metrics": {
            # Log-space (primary)
            "test_rmse_log":   round(float(metrics.get("test_rmse_log",  0)), 4),
            "train_rmse_log":  round(float(metrics.get("train_rmse_log", 0)), 4),
            "train_test_gap":  round(float(metrics.get("train_test_gap", 0)), 4),
            "test_r2":         round(float(metrics.get("test_r2",        0)), 4),
            "cv_mean_rmse":    round(float(metrics.get("cv_mean_rmse",   0)), 4),
            "cv_std_rmse":     round(float(metrics.get("cv_std_rmse",    0)), 4),
            # USD-space (business)
            "test_rmse_usd":   round(float(metrics.get("test_rmse_usd",  0)), 0),
            "test_mae_usd":    round(float(metrics.get("test_mae_usd",   0)), 0),
            "test_mape":       round(float(metrics.get("test_mape",      0)), 4),
            "test_rmsle":      round(float(metrics.get("test_rmsle",     0)), 4),
            # Business accuracy
            "top10_accuracy":  round(float(metrics.get("top10_accuracy", 0)), 4),
        },

        # ── Valuation decisions ───────────────────────────────
        # APPROVE / REVIEW / FLAG_HIGH / FLAG_LOW / FLAG_DATA_ERROR
        # (replaces risk_decisions from credit risk model card)
        "valuation_decisions": decision_counts,

        # ── Cost evaluation ───────────────────────────────────
        # Over/under-valuation dollar impact (bank business metric)
        "cost_evaluation": cost_result,

        # ── Pipeline config ───────────────────────────────────
        "pipeline_config": {
            "feature_order": feature_order,
            "selector_k":    selector_k,
            "log_transform": True,   # LOG_TRANSFORM_TARGET always True for Ames
        },
    }

    # ── Optional: feature importances ────────────────────────
    if fi_dict is not None:
        card["feature_importances"] = fi_dict

    # ── Optional: SHAP ───────────────────────────────────────
    if shap_dict is not None:
        card["shap_top_features"] = shap_dict

    return card


# ============================================================
# SAVE MODEL CARD
# ============================================================

def save_model_card(
    card:          dict,
    model_dir:     str,
    selected_name: str,
    version:       str = "v1"
) -> str:
    """
    Saves model card as JSON to model_dir.
    Returns the path of the saved file.
    Same signature and behaviour as credit risk version.
    """
    os.makedirs(model_dir, exist_ok=True)

    card_path = os.path.join(
        model_dir, f"model_card_{selected_name}_{version}.json"
    )

    with open(card_path, "w") as f:
        json.dump(card, f, indent=2, default=str)

    logger.info("Model card saved → %s", card_path)

    return card_path


# ============================================================
# LOAD MODEL CARD
# ============================================================

def load_model_card(
    model_dir:     str,
    selected_name: str,
    version:       str = "v1"
) -> dict:
    """
    Loads existing model card JSON.
    Used by dashboard and API /model_info endpoint.
    Same signature as credit risk version.
    """
    card_path = os.path.join(
        model_dir, f"model_card_{selected_name}_{version}.json"
    )

    if not os.path.exists(card_path):
        raise FileNotFoundError(f"Model card not found: {card_path}")

    with open(card_path) as f:
        card = json.load(f)

    logger.info("Model card loaded ← %s", card_path)

    return card
