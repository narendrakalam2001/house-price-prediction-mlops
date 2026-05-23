# ============================================================
# SCORING ENGINE — House Price Prediction
# ============================================================
# Bank-grade property valuation decision system.
# Regression equivalent of risk_engine.py.
#
# Decision tiers (replaces APPROVE / REVIEW / DECLINE):
#   APPROVE      → model prediction within normal bounds,
#                  no rule violations — bank can use value as-is
#   REVIEW       → borderline accuracy signal OR soft rule flag
#                  → send to human appraiser for verification
#   FLAG_HIGH    → predicted price anomalously high relative to
#                  property features → possible overvaluation
#   FLAG_LOW     → predicted price below minimum livable threshold
#                  → possible data error or distressed property
#
# Decision hierarchy:
#   1. Hard data-quality rules  (override model — clear errors)
#   2. Soft business rules      (flag for review — edge cases)
#   3. ML model prediction      (use MAPE confidence signal)
#
# Used by:
#   - training_pipeline.py  (batch evaluation on test set)
#   - prediction_service.py (single property at API inference)
# ============================================================

import numpy as np
import pandas as pd
import logging

from src.config import (
    PRICE_BANDS,
    MIN_PRICE_RULE,
    MAX_PRICE_RULE,
    MIN_LIVABLE_SQFT_RULE,
    MAX_YEAR_BUILT_RULE,
    MIN_OVERALL_QUAL_RULE,
)

logger = logging.getLogger(__name__)


# ============================================================
# PRICE BAND — predicted price → valuation tier
# ============================================================

def get_price_band(predicted_price: float) -> str:
    """
    Maps a predicted sale price (USD) to a valuation band.

    Bands (from config.py):
        AFFORDABLE  : < $150,000
        MID_RANGE   : $150,000 – $250,000
        PREMIUM     : $250,000 – $400,000
        LUXURY      : > $400,000

    Used by dashboard and API response for quick tier labelling.
    """
    for band, (lo, hi) in PRICE_BANDS.items():
        if lo <= predicted_price < hi:
            return band
    return "LUXURY"


# ============================================================
# SCORING ENGINE — batch evaluation on DataFrame
# ============================================================

def scoring_engine(
    property_df:       pd.DataFrame,
    predicted_prices:  np.ndarray,
    mape_threshold:    float = 0.15,
) -> list:
    """
    For each property row → returns valuation decision string.

    Rule priority:
      1. year_built > MAX_YEAR_BUILT_RULE        → FLAG_DATA_ERROR (hard)
      2. overall_qual < MIN_OVERALL_QUAL_RULE     → FLAG_DATA_ERROR (hard)
      3. GrLivArea < MIN_LIVABLE_SQFT_RULE        → FLAG_LOW       (hard)
      4. predicted_price < MIN_PRICE_RULE         → FLAG_LOW       (soft)
      5. predicted_price > MAX_PRICE_RULE         → FLAG_HIGH      (soft)
      6. else                                     → APPROVE

    Args:
        property_df      : feature DataFrame (engineered, pre-split)
        predicted_prices : model output in USD (after expm1 if log-transformed)
        mape_threshold   : unused in batch mode; reserved for live MAPE drift

    Returns:
        list of decision strings, one per row
    """
    decisions = []

    for idx, (_, row) in enumerate(property_df.iterrows()):

        pred = predicted_prices[idx]

        # ── Hard rule 1: impossible year built ───────────────
        yr_built = row.get("YearBuilt", 1900)
        if yr_built > MAX_YEAR_BUILT_RULE:
            decisions.append("FLAG_DATA_ERROR")
            continue

        # ── Hard rule 2: invalid quality score ────────────────
        qual = row.get("OverallQual", 5)
        if qual < MIN_OVERALL_QUAL_RULE:
            decisions.append("FLAG_DATA_ERROR")
            continue

        # ── Hard rule 3: sub-livable square footage ───────────
        sqft = row.get("GrLivArea", row.get("total_sqft", 500))
        if sqft < MIN_LIVABLE_SQFT_RULE:
            decisions.append("FLAG_LOW")
            continue

        # ── Soft rule 4: anomalously low prediction ───────────
        if pred < MIN_PRICE_RULE:
            decisions.append("FLAG_LOW")
            continue

        # ── Soft rule 5: anomalously high prediction ──────────
        if pred > MAX_PRICE_RULE:
            decisions.append("FLAG_HIGH")
            continue

        # ── ML model: prediction within normal bounds ─────────
        decisions.append("APPROVE")

    return decisions


# ============================================================
# SCORE PROPERTY — single property for API
# ============================================================

def score_property(
    row:             dict,
    predicted_price: float,
    confidence_band: float = 0.10,
) -> dict:
    """
    Returns structured valuation output for a single property.
    Used by FastAPI /predict endpoint.

    Args:
        row              : engineered feature dict (from prediction_service)
        predicted_price  : model output in USD (after expm1 if log target)
        confidence_band  : ± fraction for valuation range (default ±10%)

    Returns:
        dict with:
            predicted_price     : float — USD
            price_band          : str   — AFFORDABLE / MID_RANGE / PREMIUM / LUXURY
            valuation_range_low : float — predicted_price × (1 - confidence_band)
            valuation_range_high: float — predicted_price × (1 + confidence_band)
            decision            : str   — APPROVE / REVIEW / FLAG_HIGH / FLAG_LOW
                                          / FLAG_DATA_ERROR
            rule_triggered      : str | None
    """
    price_band     = get_price_band(predicted_price)
    rule_triggered = None

    # ── Hard rule: impossible year built ─────────────────────
    yr_built = row.get("YearBuilt", 1900)
    if yr_built > MAX_YEAR_BUILT_RULE:
        decision       = "FLAG_DATA_ERROR"
        rule_triggered = "INVALID_YEAR_BUILT"

    # ── Hard rule: invalid quality ────────────────────────────
    elif row.get("OverallQual", 5) < MIN_OVERALL_QUAL_RULE:
        decision       = "FLAG_DATA_ERROR"
        rule_triggered = "INVALID_OVERALL_QUAL"

    # ── Hard rule: sub-livable sqft ───────────────────────────
    elif row.get("GrLivArea", row.get("total_sqft", 500)) < MIN_LIVABLE_SQFT_RULE:
        decision       = "FLAG_LOW"
        rule_triggered = "BELOW_LIVABLE_SQFT"

    # ── Soft rule: anomalously low prediction ─────────────────
    elif predicted_price < MIN_PRICE_RULE:
        decision       = "FLAG_LOW"
        rule_triggered = "PRICE_BELOW_MINIMUM"

    # ── Soft rule: anomalously high prediction ────────────────
    elif predicted_price > MAX_PRICE_RULE:
        decision       = "FLAG_HIGH"
        rule_triggered = "PRICE_ABOVE_MAXIMUM"

    # ── Model: price within expected range ────────────────────
    else:
        decision = "APPROVE"

    # ── Valuation range (confidence band) ─────────────────────
    low  = round(predicted_price * (1 - confidence_band), 0)
    high = round(predicted_price * (1 + confidence_band), 0)

    result = {
        "predicted_price":      round(float(predicted_price), 0),
        "price_band":           price_band,
        "valuation_range_low":  low,
        "valuation_range_high": high,
        "decision":             decision,
        "rule_triggered":       rule_triggered,
    }

    logger.info(
        "Valuation  |  price=%.0f  band=%s  decision=%s  rule=%s",
        predicted_price, price_band, decision, rule_triggered
    )

    return result
