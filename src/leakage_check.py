# ============================================================
# LEAKAGE CHECK — House Price Prediction
# ============================================================
# Detects potential data leakage before model training.
#
# Two checks:
#   1. Exact match  — feature column identical to target
#   2. Near-perfect correlation — corr >= threshold with target
#
# Special concern for Ames Housing:
#   Some columns like 'SaleCondition', 'SaleType' describe the
#   TRANSACTION itself — not the property. These are checked
#   for leakage and flagged if suspiciously correlated.
# ============================================================

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ── Transaction-related columns (higher leakage risk) ────────
TRANSACTION_COLS = ["SaleType", "SaleCondition", "YrSold", "MoSold"]


def detect_leakage(
    X_train:        pd.DataFrame,
    y_train:        pd.Series,
    threshold_corr: float = 0.99
) -> list:
    """
    Runs leakage heuristics on training set.

    Args:
        X_train        : feature DataFrame (after split, before preprocessing)
        y_train        : target Series (raw SalePrice or log1p-transformed)
        threshold_corr : Pearson |corr| threshold above which feature is flagged

    Returns:
        List of warning strings. Empty list = no leakage detected.
    """
    warnings = []

    for col in X_train.columns:
        try:
            # ── Check 1: exact match with target ─────────────
            if X_train[col].equals(y_train.astype(X_train[col].dtype)):
                warnings.append(
                    f"[LEAKAGE] '{col}' is identical to target → remove immediately"
                )
                continue

            # ── Check 2: near-perfect numeric correlation ─────
            if np.issubdtype(X_train[col].dtype, np.number):
                corr = abs(
                    np.corrcoef(
                        X_train[col].fillna(0),
                        y_train.fillna(0)
                    )[0, 1]
                )
                if corr >= threshold_corr:
                    warnings.append(
                        f"[LEAKAGE] '{col}' has corr={corr:.4f} with target "
                        f"(>= {threshold_corr}) → possible leakage"
                    )
                # ── Check 3: transaction columns at lower threshold ─
                elif col in TRANSACTION_COLS and corr >= 0.85:
                    warnings.append(
                        f"[WARNING] Transaction col '{col}' has corr={corr:.4f} "
                        f"with target — review before including in production"
                    )

        except Exception as e:
            logger.warning("Leakage check failed for column '%s': %s", col, e)

    # ── Log results ───────────────────────────────────────────
    if warnings:
        for w in warnings:
            logger.warning(w)
    else:
        logger.info("Leakage check passed — no obvious leakage detected")

    return warnings
