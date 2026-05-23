# ============================================================
# METRICS — House Price Prediction
# ============================================================
# Regression metrics replacing classification metrics.
#
# Metric map (classification → regression):
#   tune_threshold  → (not needed; regression has no threshold)
#   F1, ROC-AUC     → RMSE, R², MAE, MAPE, RMSLE
#   recall_at_k     → top_k_accuracy (% of top-k predictions
#                      within ±10% of actual price)
#   lift_at_k       → price_lift_at_k (premium accuracy in
#                      top-k high-value properties)
#   KS statistic    → residual_normality (how Gaussian errors are)
#   cost_sensitive  → valuation_cost_evaluation (bank over/
#                      under-valuation dollar impact)
#   PSI             → identical implementation (distribution shift)
# ============================================================

import numpy as np
import pandas as pd
import logging
from scipy import stats

from src.config import PRICE_BANDS, PSI_MODERATE, PSI_HIGH, INTERVAL_COVERAGE

logger = logging.getLogger(__name__)


# ============================================================
# CORE REGRESSION METRICS
# ============================================================

def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error (same unit as target — USD)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error (USD)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred, epsilon: float = 1.0) -> float:
    """
    Mean Absolute Percentage Error.
    epsilon prevents division by zero on near-zero prices.
    Returns a fraction (0.10 = 10% error).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))))


def rmsle(y_true, y_pred) -> float:
    """
    Root Mean Squared Log Error.
    Standard Kaggle metric for house price competitions.
    Less sensitive to large price outliers than RMSE.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Clip to avoid log(0) or log(negative)
    y_true = np.clip(y_true, 1, None)
    y_pred = np.clip(y_pred, 1, None)

    return float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2)))


def r2_score(y_true, y_pred) -> float:
    """
    Coefficient of Determination R².
    R² = 1 → perfect. R² = 0 → mean baseline. R² < 0 → worse than mean.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1 - ss_res / ss_tot)


def adjusted_r2(y_true, y_pred, n_features: int) -> float:
    """
    Adjusted R² — penalises extra features.
    More honest than R² when comparing models with different feature counts.
    """
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    if n <= n_features + 1:
        return r2
    return float(1 - (1 - r2) * (n - 1) / (n - n_features - 1))


# ============================================================
# LOG-SPACE METRICS (for log1p-transformed target)
# ============================================================

def rmse_log(y_true_log, y_pred_log) -> float:
    """
    RMSE in log space.
    Primary Champion-Challenger gate metric.
    Equivalent to Kaggle competition leaderboard RMSLE.
    """
    return rmse(y_true_log, y_pred_log)


def inverse_transform_predictions(y_pred_log: np.ndarray) -> np.ndarray:
    """
    Convert log1p-space predictions back to USD prices.
    Use after model.predict() when LOG_TRANSFORM_TARGET=True.
    """
    return np.expm1(np.asarray(y_pred_log, dtype=float))


# ============================================================
# TOP-K ACCURACY
# ============================================================

def top_k_accuracy(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    k:         float = 0.10,
    tolerance: float = 0.10
) -> float:
    """
    % of predictions within ±tolerance% of actual price,
    evaluated on the top-k% most expensive properties.

    Bank equivalent: how accurate are we on premium collateral?
    (Banks care most about accuracy on high-value loans.)

    Args:
        k         : top fraction of properties by true price (0.10 = top 10%)
        tolerance : acceptable prediction band (0.10 = ±10%)

    Returns:
        fraction of top-k properties predicted within tolerance
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Sort by actual price, take top-k
    n      = max(1, int(len(y_true) * k))
    idx    = np.argsort(y_true)[-n:]

    y_t = y_true[idx]
    y_p = y_pred[idx]

    within = np.abs(y_t - y_p) / (y_t + 1.0) <= tolerance
    return float(within.mean())


# ============================================================
# PRICE BAND ACCURACY
# ============================================================

def price_band_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    % of properties correctly classified into AFFORDABLE /
    MID_RANGE / PREMIUM / LUXURY bands.

    Banks use valuation bands for LTV ratio tiers and
    mortgage product assignment.

    Returns dict: {band: accuracy_fraction}
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    def _band(price):
        for band, (lo, hi) in PRICE_BANDS.items():
            if lo <= price < hi:
                return band
        return "LUXURY"

    bands_true = np.array([_band(p) for p in y_true])
    bands_pred = np.array([_band(p) for p in y_pred])

    result = {}
    for band in PRICE_BANDS:
        mask = bands_true == band
        if mask.sum() > 0:
            result[band] = float((bands_pred[mask] == band).mean())
        else:
            result[band] = None

    overall = float((bands_true == bands_pred).mean())
    result["overall"] = overall

    logger.info("Price band accuracy: %s", result)
    return result


# ============================================================
# RESIDUAL NORMALITY — regression-equivalent of KS statistic
# ============================================================

def residual_normality(y_true, y_pred) -> dict:
    """
    Tests whether residuals are approximately normal.
    Normal residuals → model is well-specified (no systematic bias).

    Returns:
        shapiro_stat : Shapiro-Wilk W statistic
        shapiro_p    : p-value (< 0.05 → non-normal residuals)
        skewness     : residual skewness
        kurtosis     : excess kurtosis
    """
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)

    try:
        # Use a sample for Shapiro-Wilk (max 5000 for speed)
        sample = residuals if len(residuals) <= 5000 else \
            np.random.choice(residuals, 5000, replace=False)
        stat, p = stats.shapiro(sample)
    except Exception:
        stat, p = float("nan"), float("nan")

    return {
        "shapiro_stat": round(float(stat), 4),
        "shapiro_p":    round(float(p),    4),
        "skewness":     round(float(stats.skew(residuals)),     4),
        "kurtosis":     round(float(stats.kurtosis(residuals)), 4),
    }


# ============================================================
# PREDICTION INTERVAL — coverage check
# ============================================================

def prediction_interval_coverage(
    y_true:    np.ndarray,
    y_pred:    np.ndarray,
    residuals_train: np.ndarray,
    coverage:  float = INTERVAL_COVERAGE
) -> dict:
    """
    Naive prediction interval using training residual std.

    Interval: y_pred ± z * std(residuals_train)
    where z comes from the standard normal for target coverage.

    Returns:
        interval_half_width : ± value in USD
        empirical_coverage  : actual fraction within interval
        target_coverage     : what we aimed for
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    z     = stats.norm.ppf((1 + coverage) / 2)
    sigma = np.std(residuals_train)
    hw    = z * sigma

    within = np.abs(y_true - y_pred) <= hw
    empirical = float(within.mean())

    logger.info(
        "Prediction interval  |  ±%.0f USD  |  coverage=%.1f%%  target=%.1f%%",
        hw, empirical * 100, coverage * 100
    )

    return {
        "interval_half_width": round(float(hw),       0),
        "empirical_coverage":  round(empirical,        4),
        "target_coverage":     round(coverage,         4),
    }


# ============================================================
# PSI — Population Stability Index
# ============================================================

def psi(expected, actual, buckets: int = 10) -> float:
    """
    Population Stability Index — measures distribution shift.

    PSI < 0.1   → stable
    PSI 0.1–0.2 → moderate drift  (monitor)
    PSI > 0.2   → critical drift  (retrain)

    CORRECT implementation:
      1. Compute quantile bin EDGES from `expected` (reference only)
      2. Bin BOTH distributions using those SAME edges
      3. Compare proportions via PSI formula

    Common bug: ranking both distributions independently makes
    both uniform → PSI always ~0. This implementation avoids that.
    """
    try:
        expected = np.asarray(expected, dtype=float)
        actual   = np.asarray(actual,   dtype=float)

        # Step 1: bin edges from REFERENCE distribution only
        quantiles = np.linspace(0, 100, buckets + 1)
        bin_edges = np.percentile(expected, quantiles)

        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 2:
            return 0.0

        # Extend to cover full range of actual (avoids edge overflow)
        bin_edges[0]  = min(bin_edges[0],  actual.min()) - 1e-9
        bin_edges[-1] = max(bin_edges[-1], actual.max()) + 1e-9

        # Step 2: bin BOTH using the SAME edges
        exp_hist, _ = np.histogram(expected, bins=bin_edges)
        act_hist, _ = np.histogram(actual,   bins=bin_edges)

        # Step 3: proportions (avoid div-by-zero)
        exp_pct = exp_hist / (exp_hist.sum() + 1e-9)
        act_pct = act_hist / (act_hist.sum() + 1e-9)

        exp_pct = np.where(exp_pct == 0, 1e-6, exp_pct)
        act_pct = np.where(act_pct == 0, 1e-6, act_pct)

        # Step 4: PSI formula
        psi_value = float(np.sum((exp_pct - act_pct) * np.log(exp_pct / act_pct)))

        return psi_value

    except Exception as e:
        logger.warning("PSI computation failed: %s", e)
        return float("nan")


# ============================================================
# VALUATION COST EVALUATION — bank business impact
# ============================================================

def valuation_cost_evaluation(
    y_true:              np.ndarray,
    y_pred:              np.ndarray,
    ltv_ratio:           float = 0.80,   # bank loans up to 80% LTV
    overval_risk_factor: float = 0.05,   # 5% loss on over-valued collateral
    underval_opp_factor: float = 0.02,   # 2% opportunity cost on under-valued
) -> dict:
    """
    Bank collateral valuation impact.

    When a model over-values a property:
        Bank lends more than 80% of true value → collateral shortfall
        If borrower defaults → bank takes a loss

    When a model under-values a property:
        Bank lends less than it could → opportunity cost

    Args:
        y_true              : actual sale prices (USD)
        y_pred              : model-predicted prices (USD)
        ltv_ratio           : bank's Loan-To-Value ratio (default 80%)
        overval_risk_factor : fraction of over-valuation gap as potential loss
        underval_opp_factor : fraction of under-valuation gap as opportunity cost

    Returns:
        dict with overvaluation count, undervaluation count, and dollar estimates
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    gap = y_pred - y_true  # positive = over-valued, negative = under-valued

    # ── Over-valuation ────────────────────────────────────────
    overval_mask  = gap > 0
    overval_count = int(overval_mask.sum())
    overval_gap   = gap[overval_mask].sum()
    overval_loss  = float(overval_gap * ltv_ratio * overval_risk_factor)

    # ── Under-valuation ───────────────────────────────────────
    underval_mask  = gap < 0
    underval_count = int(underval_mask.sum())
    underval_gap   = np.abs(gap[underval_mask]).sum()
    underval_cost  = float(underval_gap * ltv_ratio * underval_opp_factor)

    # ── Mean absolute valuation error in USD ──────────────────
    mean_abs_error = float(np.abs(gap).mean())
    median_error   = float(np.median(gap))

    total_impact = overval_loss + underval_cost

    result = {
        "overvaluation_count":     overval_count,
        "undervaluation_count":    underval_count,
        "mean_abs_error_usd":      round(mean_abs_error, 0),
        "median_error_usd":        round(median_error,   0),
        "estimated_overval_loss":  round(overval_loss,   0),
        "opportunity_cost":        round(underval_cost,  0),
        "total_business_impact":   round(total_impact,   0),
    }

    logger.info(
        "Valuation cost  |  overval=%d (loss=%.0f)  underval=%d (opp=%.0f)"
        "  total_impact=%.0f",
        overval_count, overval_loss,
        underval_count, underval_cost,
        total_impact
    )

    return result


# ============================================================
# DRIFT REPORT — feature mean shift
# ============================================================

def simple_drift_report(
    X_ref: pd.DataFrame,
    X_new: pd.DataFrame,
    top_n: int = 10
) -> pd.Series:
    """
    Returns top-N features ranked by normalised mean shift
    between reference (train) and new (test/live) distributions.
    """
    diffs = (X_ref.mean() - X_new.mean()).abs()
    rel   = (diffs / (X_ref.std().replace(0, 1))).sort_values(ascending=False)
    return rel.head(top_n)
