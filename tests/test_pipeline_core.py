# ============================================================
# PYTEST UNIT TESTS — House Price Prediction
# ============================================================
# Run with:
#   pytest tests/test_pipeline_core.py -v
#   pytest tests/ -v --cov=src --cov-report=term-missing
#
# Tests cover (32 tests total):
#   TestClipper            (6)  — IQR clipping transformer
#   TestBuildPreprocessors (5)  — dual ColumnTransformer builder
#   TestDetectFeatureTypes (3)  — ordinal/continuous/binary detection
#   TestDetectLeakage      (4)  — pre-training leakage heuristics
#   TestRegressionMetrics  (6)  — RMSE, MAE, MAPE, RMSLE, R², PSI
#   TestPSI                (3)  — Population Stability Index
#   TestTopKAccuracy       (2)  — top-k accuracy (±10% tolerance)
#   TestScoringEngine      (7)  — get_price_band, score_property
#   TestConfig             (4)  — config thresholds + gate values
#
# Differences from credit risk tests:
#   - No TestTuneThreshold  (regression has no decision threshold)
#   - No TestRecallAtK      (replaced by TestTopKAccuracy)
#   - No TestLiftAtK        (not applicable to regression)
#   - No TestKSStatistic    (classification-specific)
#   - TestRiskEngine → TestScoringEngine (regression decisions)
#   - Config: F1/ROC gates → RMSE/R² gates
#   - Metrics: psi identical + rmse/mae/mape/rmsle/r2 added
# ============================================================

import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import pytest
import numpy as np
import pandas as pd

from src.preprocessing  import Clipper, build_preprocessors
from src.data_loader    import detect_feature_types, add_engineered_features
from src.leakage_check  import detect_leakage
from src.metrics        import (rmse, mae, mape, rmsle, r2_score,
                                 top_k_accuracy, psi)
from src.scoring_engine import get_price_band, score_property
from src.config         import (
    PRICE_BANDS, PSI_MODERATE, PSI_HIGH,
    MIN_RMSE_IMPROVEMENT, MIN_R2_THRESHOLD, MAX_GENERALIZATION_GAP,
    MIN_PRICE_RULE, MAX_PRICE_RULE, MIN_LIVABLE_SQFT_RULE,
    MAX_YEAR_BUILT_RULE, LOG_TRANSFORM_TARGET
)


# ============================================================
# CLIPPER TESTS  (6 tests)
# ============================================================

class TestClipper:

    def test_fit_transform_shape(self):
        """Output shape must match input shape."""
        X = np.array([[500.0], [5000.0], [800.0], [1200.0]])
        clip = Clipper(fold=1.5)
        clip.fit(X)
        assert clip.transform(X).shape == X.shape

    def test_clips_outliers(self):
        """Extreme GrLivArea-like outliers must be clipped."""
        X = np.array([[800.0], [1000.0], [1200.0], [99999.0]])
        clip = Clipper(fold=1.5)
        clip.fit(X)
        assert clip.transform(X).max() < 99999.0, \
            "Outlier should have been clipped"

    def test_no_change_on_normal_data(self):
        """Values within IQR range must not be changed."""
        X = np.array([[1000.0], [1100.0], [1200.0], [1300.0]])
        clip = Clipper(fold=1.5)
        clip.fit(X)
        np.testing.assert_array_almost_equal(X, clip.transform(X), decimal=3)

    def test_1d_input(self):
        """1D array should be handled without error."""
        X = np.array([1000.0, 1200.0, 1400.0, 50000.0])
        clip = Clipper(fold=1.5)
        clip.fit(X)
        assert clip.transform(X).shape[0] == 4

    def test_get_feature_names_out(self):
        """get_feature_names_out must return array of correct length."""
        X = np.array([[1000.0, 5.0], [1200.0, 6.0], [1500.0, 7.0]])
        clip = Clipper()
        clip.fit(X)
        names = clip.get_feature_names_out(["GrLivArea", "OverallQual"])
        assert list(names) == ["GrLivArea", "OverallQual"]

    def test_fit_on_train_applied_to_test(self):
        """
        Clipper fitted on train must use training bounds on test —
        not re-fit on test data (prevents data leakage).
        Ames: model trained on houses up to 4000 sqft;
        test house at 9999 sqft must be clipped to training bounds.
        """
        X_train = np.array([[800.0], [1000.0], [1200.0], [1400.0]])
        X_test  = np.array([[9999.0]])
        clip = Clipper(fold=1.5)
        clip.fit(X_train)
        clipped = clip.transform(X_test)
        assert clipped[0, 0] < 9999.0, \
            "Test outlier should be clipped to training bounds"


# ============================================================
# PREPROCESSOR TESTS  (5 tests)
# ============================================================

class TestBuildPreprocessors:

    def _sample_df(self):
        """Minimal Ames-like DataFrame for preprocessor tests."""
        return pd.DataFrame({
            "GrLivArea":   [800.0, 1200.0, 1500.0, 2000.0, 2500.0],
            "YearBuilt":   [1950,  1965,   1980,   1995,   2005 ],
            "LotArea":     [5000.0, 7000.0, 8500.0, 10000.0, 12000.0],
            "OverallQual": [3, 5, 6, 7, 9],
            "has_garage":  [0, 1, 1, 1, 0],
        })

    def test_returns_four_outputs(self):
        """build_preprocessors must return
        (pre_scaled, pre_unscaled, cat_idx, feat_order)."""
        df = self._sample_df()
        result = build_preprocessors(
            ["OverallQual"], ["GrLivArea", "LotArea", "YearBuilt"],
            ["has_garage"], df
        )
        assert len(result) == 4

    def test_categorical_indices_empty_for_regression(self):
        """
        Regression has no SMOTE — categorical_indices must be
        an empty list (unlike classification which uses SMOTENC).
        """
        df = self._sample_df()
        _, _, cat_idx, _ = build_preprocessors(
            ["OverallQual"], ["GrLivArea", "LotArea"], ["has_garage"], df
        )
        assert isinstance(cat_idx, list)
        assert cat_idx == [], \
            "Regression pipeline must return empty cat_idx (no SMOTE)"

    def test_feature_order_coverage(self):
        """feature_order must contain all input columns."""
        df       = self._sample_df()
        ord_cols  = ["OverallQual"]
        cont_cols = ["GrLivArea", "LotArea", "YearBuilt"]
        bin_cols  = ["has_garage"]
        _, _, _, feat_order = build_preprocessors(
            ord_cols, cont_cols, bin_cols, df
        )
        for col in ord_cols + cont_cols + bin_cols:
            assert col in feat_order

    def test_scaled_preprocessor_no_nan(self):
        """Scaled preprocessor output must contain no NaN values."""
        df = self._sample_df()
        pre_scaled, _, _, _ = build_preprocessors(
            ["OverallQual"], ["GrLivArea", "LotArea"], ["has_garage"], df
        )
        out = pre_scaled.fit_transform(df)
        assert not np.isnan(out).any()

    def test_unscaled_preprocessor_no_nan(self):
        """Unscaled preprocessor output must contain no NaN values."""
        df = self._sample_df()
        _, pre_unscaled, _, _ = build_preprocessors(
            ["OverallQual"], ["GrLivArea", "LotArea"], ["has_garage"], df
        )
        out = pre_unscaled.fit_transform(df)
        assert not np.isnan(out).any()


# ============================================================
# FEATURE TYPE DETECTION TESTS  (3 tests)
# ============================================================

class TestDetectFeatureTypes:

    def test_binary_detected(self):
        """has_garage and is_new (0/1 flags) must be detected as binary."""
        df = pd.DataFrame({
            "has_garage": [0, 1, 0, 1, 0],
            "is_new":     [0, 0, 1, 0, 1],
            "SalePrice":  [120000, 180000, 220000, 150000, 300000],
        })
        _, _, bin_cols = detect_feature_types(df, threshold=15)
        assert "has_garage" in bin_cols

    def test_target_excluded(self):
        """SalePrice (the target) must not appear in any feature list."""
        df = pd.DataFrame({
            "GrLivArea": [800.0, 1200.0, 1500.0, 2000.0, 2500.0],
            "SalePrice": [120000, 180000, 220000, 150000, 300000],
        })
        ord_cols, cont_cols, bin_cols = detect_feature_types(df, threshold=15)
        assert "SalePrice" not in ord_cols + cont_cols + bin_cols

    def test_continuous_detected(self):
        """GrLivArea (many unique values) must be detected as continuous."""
        df = pd.DataFrame({
            "GrLivArea": [800.0, 850.0, 950.0, 1100.0, 1250.0, 1400.0,
                          1550.0, 1700.0, 1900.0, 2100.0, 2300.0, 2500.0,
                          2700.0, 2900.0, 3100.0, 3300.0],  # 16 unique > threshold=15
            "SalePrice": [110000, 120000, 135000, 150000, 165000, 180000,
                          190000, 210000, 230000, 250000, 270000, 290000,
                          310000, 330000, 350000, 370000],
        })
        _, cont_cols, _ = detect_feature_types(df, threshold=15)
        assert "GrLivArea" in cont_cols


# ============================================================
# LEAKAGE CHECK TESTS  (4 tests)
# ============================================================

class TestDetectLeakage:

    def test_catches_identical_feature(self):
        """Feature identical to SalePrice (log-space) must be flagged."""
        log_prices = np.log1p([120000, 180000, 250000, 150000, 320000])
        X = pd.DataFrame({"leaky_col": log_prices})
        y = pd.Series(log_prices)
        warnings = detect_leakage(X, y, threshold_corr=0.99)
        assert len(warnings) > 0
        assert any("leaky_col" in w for w in warnings)

    def test_no_false_positives_on_clean_data(self):
        """Normal property features must not be flagged."""
        np.random.seed(42)
        X = pd.DataFrame({
            "GrLivArea": np.random.uniform(800, 3000, 100)
        })
        y = pd.Series(np.random.uniform(11.0, 13.0, 100))  # log-space prices
        warnings = detect_leakage(X, y, threshold_corr=0.99)
        assert len(warnings) == 0

    def test_catches_high_correlation(self):
        """
        Near-perfect correlation with target must be flagged.
        qual_x_sqft could be near-perfect if engineered incorrectly
        from the target itself.
        """
        vals = np.linspace(11.0, 13.5, 60)        # log-space prices
        X    = pd.DataFrame({"qual_x_sqft": vals})
        y    = pd.Series(vals + np.random.normal(0, 0.01, 60))
        warnings = detect_leakage(X, y, threshold_corr=0.85)
        assert len(warnings) > 0

    def test_empty_dataframe_no_crash(self):
        """Empty feature set must not raise an exception."""
        X = pd.DataFrame()
        y = pd.Series(np.log1p([150000, 200000, 250000, 180000]))
        warnings = detect_leakage(X, y)
        assert isinstance(warnings, list)


# ============================================================
# REGRESSION METRICS TESTS  (6 tests)
# ============================================================

class TestRegressionMetrics:

    def test_rmse_perfect_prediction(self):
        """RMSE must be 0 for perfect predictions."""
        y = np.array([150000.0, 200000.0, 250000.0])
        assert rmse(y, y) == pytest.approx(0.0, abs=1e-6)

    def test_rmse_known_value(self):
        """RMSE of a known case must match manual calculation."""
        y_true = np.array([100000.0, 200000.0])
        y_pred = np.array([110000.0, 190000.0])
        expected = float(np.sqrt(((10000.0**2 + 10000.0**2) / 2)))
        assert rmse(y_true, y_pred) == pytest.approx(expected, rel=1e-4)

    def test_mae_less_than_rmse_with_outlier(self):
        """
        With one large error, MAE < RMSE because RMSE penalises
        large errors more heavily — key insight for Ames outliers.
        """
        y_true = np.array([150000.0, 200000.0, 250000.0, 300000.0])
        y_pred = np.array([150000.0, 200000.0, 250000.0, 500000.0])  # large error on last
        assert mae(y_true, y_pred) < rmse(y_true, y_pred)

    def test_mape_returns_fraction(self):
        """MAPE must return a fraction (0.10 = 10%), not a percentage."""
        y_true = np.array([200000.0, 300000.0])
        y_pred = np.array([180000.0, 330000.0])
        result = mape(y_true, y_pred)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0, \
            f"MAPE should be a fraction in [0,1], got {result}"

    def test_rmsle_lower_than_rmse_on_skewed_errors(self):
        """
        RMSLE should be less sensitive to outlier errors than RMSE —
        justifies using RMSLE as the Kaggle competition metric.
        """
        y_true = np.array([100000.0, 200000.0, 300000.0, 400000.0])
        y_pred = np.array([100000.0, 200000.0, 300000.0, 1000000.0])  # big overpredict
        assert rmsle(y_true, y_pred) < rmse(y_true, y_pred)

    def test_r2_perfect_model(self):
        """R² must be 1.0 for perfect predictions."""
        y = np.array([120000.0, 180000.0, 240000.0, 300000.0])
        assert r2_score(y, y) == pytest.approx(1.0, abs=1e-6)

    def test_r2_below_zero_for_bad_model(self):
        """R² must be negative when model is worse than mean baseline."""
        y_true = np.array([100000.0, 200000.0, 300000.0, 400000.0])
        y_pred = np.array([400000.0, 300000.0, 200000.0, 100000.0])  # reversed
        assert r2_score(y_true, y_pred) < 0.0


# ============================================================
# PSI TESTS  (3 tests)
# ============================================================

class TestPSI:

    def test_identical_distributions(self):
        """PSI of identical distributions should be near 0."""
        rng = np.random.RandomState(7)
        x   = rng.normal(200000, 60000, 500)   # realistic SalePrice-like
        assert psi(x, x) < 0.05, \
            "PSI for identical distributions should be ~0"

    def test_shifted_distribution_higher_psi(self):
        """
        A shifted price distribution (market shift) should have
        higher PSI than the identical baseline.
        """
        rng = np.random.RandomState(42)
        ref = rng.normal(200000, 50000, 1000)   # train-time prices
        new = rng.normal(300000, 50000, 1000)   # price inflation scenario
        assert psi(ref, new) > psi(ref, ref)

    def test_uses_reference_edges_not_actual(self):
        """
        PSI must bin BOTH arrays using edges from reference only.
        Common bug: ranking both independently → PSI always ~0.
        Test: completely disjoint price distributions (PSI >> 0.20).
        """
        rng = np.random.RandomState(0)
        ref = rng.normal(150000, 20000, 500)   # affordable market
        new = rng.normal(500000, 30000, 500)   # luxury market (disjoint)
        score = psi(ref, new)
        assert score > 0.20, (
            f"Completely shifted distributions should have PSI >> 0.20, "
            f"got {score:.4f}"
        )


# ============================================================
# TOP-K ACCURACY TESTS  (2 tests)
# ============================================================

class TestTopKAccuracy:

    def test_perfect_model_high_top_k_accuracy(self):
        """
        Perfect predictions → top-k accuracy should be 1.0.
        Top-k accuracy: fraction of top-k (by true price)
        predictions within ±10% tolerance.
        """
        y_true = np.array([200000.0, 300000.0, 400000.0, 500000.0,
                           600000.0, 700000.0, 800000.0, 900000.0,
                           1000000.0, 1100000.0])
        # Predictions within 5% of true → all within ±10% tolerance
        y_pred = y_true * 1.05
        acc = top_k_accuracy(y_true, y_pred, k=0.50, tolerance=0.10)
        assert acc == pytest.approx(1.0, abs=0.01)

    def test_random_model_lower_accuracy(self):
        """Random predictions should have lower top-k accuracy
        than a near-perfect model."""
        rng    = np.random.RandomState(99)
        y_true = rng.uniform(100000, 600000, 50)
        y_bad  = rng.uniform(50000,  700000, 50)     # random
        y_good = y_true * rng.uniform(0.95, 1.05, 50)  # ±5% noise

        acc_bad  = top_k_accuracy(y_true, y_bad,  k=0.20, tolerance=0.10)
        acc_good = top_k_accuracy(y_true, y_good, k=0.20, tolerance=0.10)
        assert acc_good > acc_bad


# ============================================================
# SCORING ENGINE TESTS  (7 tests)
# ============================================================

class TestScoringEngine:

    def test_get_price_band_affordable(self):
        """Price < $150K → AFFORDABLE band."""
        assert get_price_band(120_000) == "AFFORDABLE"

    def test_get_price_band_mid_range(self):
        """$150K – $250K → MID_RANGE band."""
        assert get_price_band(200_000) == "MID_RANGE"

    def test_get_price_band_premium(self):
        """$250K – $400K → PREMIUM band."""
        assert get_price_band(320_000) == "PREMIUM"

    def test_get_price_band_luxury(self):
        """Price > $400K → LUXURY band."""
        assert get_price_band(550_000) == "LUXURY"

    def test_score_property_approve(self):
        """Normal mid-range property must return APPROVE."""
        row = {
            "GrLivArea":  1500,
            "OverallQual": 6,
            "YearBuilt":   1990,
            "total_sqft":  2200,
        }
        result = score_property(row, predicted_price=195_000)
        assert result["decision"] == "APPROVE"
        assert result["price_band"] == "MID_RANGE"
        assert result["rule_triggered"] is None

    def test_score_property_flag_high(self):
        """Predicted price above MAX_PRICE_RULE must trigger FLAG_HIGH."""
        row = {
            "GrLivArea":   2000,
            "OverallQual":  8,
            "YearBuilt":   2005,
            "total_sqft":  3000,
        }
        result = score_property(row, predicted_price=MAX_PRICE_RULE + 1)
        assert result["decision"]       == "FLAG_HIGH"
        assert result["rule_triggered"] == "PRICE_ABOVE_MAXIMUM"

    def test_score_property_flag_low_sqft(self):
        """GrLivArea below MIN_LIVABLE_SQFT_RULE must trigger FLAG_LOW."""
        row = {
            "GrLivArea":   MIN_LIVABLE_SQFT_RULE - 1,  # below livable threshold
            "OverallQual":  5,
            "YearBuilt":   1980,
            "total_sqft":  200,
        }
        result = score_property(row, predicted_price=80_000)
        assert result["decision"]       == "FLAG_LOW"
        assert result["rule_triggered"] == "BELOW_LIVABLE_SQFT"

    def test_score_property_output_keys_complete(self):
        """Response must always contain all 6 required keys."""
        row = {
            "GrLivArea":   1800,
            "OverallQual":  7,
            "YearBuilt":   2000,
            "total_sqft":  2600,
        }
        result = score_property(row, predicted_price=230_000)
        for key in ("predicted_price", "price_band",
                    "valuation_range_low", "valuation_range_high",
                    "decision", "rule_triggered"):
            assert key in result, f"Key '{key}' missing from score_property output"

    def test_score_property_valuation_range_correct(self):
        """
        Valuation range must be ±10% of predicted price (default band).
        Banks use this range for LTV calculation.
        """
        row = {
            "GrLivArea":   1600,
            "OverallQual":  6,
            "YearBuilt":   1985,
            "total_sqft":  2400,
        }
        result = score_property(row, predicted_price=200_000,
                                confidence_band=0.10)
        assert result["valuation_range_low"]  == pytest.approx(180_000, rel=1e-3)
        assert result["valuation_range_high"] == pytest.approx(220_000, rel=1e-3)


# ============================================================
# CONFIG TESTS  (4 tests)
# ============================================================

class TestConfig:

    def test_psi_thresholds_ordered(self):
        """Moderate PSI threshold must be strictly less than High."""
        assert PSI_MODERATE < PSI_HIGH

    def test_challenger_gates_reasonable(self):
        """
        Regression promotion gates must be in valid numeric ranges.
        Replaces F1/ROC-AUC gate test from credit risk version.
        """
        assert 0.0  < MIN_RMSE_IMPROVEMENT < 0.1,   \
            f"MIN_RMSE_IMPROVEMENT={MIN_RMSE_IMPROVEMENT} out of range"
        assert 0.5  < MIN_R2_THRESHOLD     < 1.0,   \
            f"MIN_R2_THRESHOLD={MIN_R2_THRESHOLD} out of range"
        assert 0.0  < MAX_GENERALIZATION_GAP < 1.0, \
            f"MAX_GENERALIZATION_GAP={MAX_GENERALIZATION_GAP} out of range"

    def test_price_band_boundaries_valid(self):
        """
        All price band boundaries must be positive numbers.
        Replaces risk_band boundaries test from credit risk version.
        """
        bounds = list(PRICE_BANDS.values())
        for i, (lo, hi) in enumerate(bounds):
            assert lo >= 0, f"Band {i} lower boundary must be >= 0"
            if hi != float("inf"):
                assert hi > lo, f"Band {i} upper must be > lower"
        # Bands must be contiguous
        for i in range(len(bounds) - 1):
            assert bounds[i][1] == bounds[i + 1][0], \
                "Price bands must be contiguous (no gap between bands)"

    def test_business_rule_thresholds_valid(self):
        """
        All business rule thresholds must be positive and ordered.
        MIN_PRICE_RULE < MAX_PRICE_RULE, sqft > 0, year reasonable.
        """
        assert MIN_PRICE_RULE          >  0
        assert MAX_PRICE_RULE          >  MIN_PRICE_RULE
        assert MIN_LIVABLE_SQFT_RULE   >  0
        assert MAX_YEAR_BUILT_RULE     >= 2020
        assert LOG_TRANSFORM_TARGET    is True, \
            "LOG_TRANSFORM_TARGET must be True for Ames Housing"