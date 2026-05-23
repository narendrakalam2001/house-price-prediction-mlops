# ============================================================
# CONFIGURATION — House Price Prediction ML System
# ============================================================

import os

# ── Reproducibility ──────────────────────────────────────────
RANDOM_STATE  = 42
N_JOBS        = -1

# ── Cross-validation ─────────────────────────────────────────
CV_FOLDS             = 5
RANDOM_SEARCH_ITERS  = 20

# ── Feature selection ────────────────────────────────────────
SELECT_K = 25           # Ames has ~80 raw features → top 25 after engineering

# ── Outlier clipping ─────────────────────────────────────────
CLIP_FOLD = 1.5

# ── Feature engineering thresholds ───────────────────────────
ORDINAL_UNIQUE_THRESHOLD = 15

# ── Target transformation ─────────────────────────────────────
# SalePrice is right-skewed → log1p transform before training
# inverse: np.expm1(y_pred_log)
LOG_TRANSFORM_TARGET = True

# ── Price bands (predicted price → valuation tier) ───────────
# Bands based on Ames, Iowa housing market ranges (USD)
PRICE_BANDS = {
    "AFFORDABLE": (0,       150_000),
    "MID_RANGE":  (150_000, 250_000),
    "PREMIUM":    (250_000, 400_000),
    "LUXURY":     (400_000, float("inf")),
}

# ── Business rule thresholds ─────────────────────────────────
# Used by scoring_engine for valuation alerts
MIN_PRICE_RULE          = 30_000     # flag anomalously low predictions
MAX_PRICE_RULE          = 800_000    # flag anomalously high predictions (outlier check)
MIN_LIVABLE_SQFT_RULE   = 300        # GrLivArea < 300 sqft → flag for review
MAX_YEAR_BUILT_RULE     = 2025       # YearBuilt > current year → data error
MIN_OVERALL_QUAL_RULE   = 1          # OverallQual must be 1-10

# ── PSI drift thresholds ─────────────────────────────────────
PSI_MODERATE    = 0.10   # PSI >= 0.10 → moderate drift, monitor
PSI_HIGH        = 0.20   # PSI >= 0.20 → critical drift, retrain

# ── Score monitoring alert ────────────────────────────────────
# Alert if mean absolute % error on live predictions drifts above this
MAPE_ALERT_THRESHOLD = 0.15          # 15% MAPE alert threshold

# ── Prediction interval coverage ─────────────────────────────
INTERVAL_COVERAGE = 0.90             # Target 90% prediction interval coverage

# ── Champion-Challenger promotion gates ──────────────────────
# Challenger replaces champion ONLY if ALL 3 gates pass
MIN_RMSE_IMPROVEMENT    = 0.005      # challenger log-RMSE must improve by >= 0.5%
MIN_R2_THRESHOLD        = 0.85       # challenger R² must be >= 0.85
MAX_GENERALIZATION_GAP  = 0.10       # train-test RMSE gap must be <= 10%

# ── Paths ────────────────────────────────────────────────────
MODEL_DIR   = "house_models"
METRICS_LOG = "house_models/metrics_log.csv"
TESTS_DIR   = "tests"
SERVING_DIR = "serving"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("logs",    exist_ok=True)
