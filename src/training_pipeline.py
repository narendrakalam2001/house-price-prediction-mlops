# ============================================================
# TRAINING PIPELINE — House Price Prediction
# ============================================================
# Full end-to-end orchestration for the Ames Housing model.
#
# Key differences from classification pipeline:
#   Step 3  — No calibration split (regression, no probabilities)
#   Step 4  — Train/test split: no stratify (continuous target)
#   Step 10 — No SMOTE args in tune_models (regression)
#   Step 12 — Detailed eval: plot_residuals() instead of
#              confusion matrix + ROC curves
#   Step 13 — scoring_engine() instead of risk_engine()
#   Step 14 — valuation_cost_evaluation() instead of
#              cost_sensitive_evaluation()
#   Step 15 — No calibration step (removed entirely)
#   Step 16 — Repeated KFold (not StratifiedKFold)
#   Step 19 — Monitor scores: predicted_price + price_band
#              instead of score + risk_band
#   Step 20 — Model card: regression metrics + no threshold
#   Step 21 — save_model_and_card() — no threshold arg
#   Step 22 — Challenger: RMSE + R² gates (not F1 + ROC-AUC)
#
# Same structure kept:
#   24 numbered steps, same ordering
#   PSI drift report → feature_drift_report.csv
#   SHAP + feature importance
#   MLflow logging
#   monitor_scores.csv for dashboard
#   challenger_log.json for dashboard
# ============================================================

import os
import time
import logging

import warnings
# ── Suppress harmless training warnings before any imports ───
# Must be set BEFORE sklearn imports so child processes inherit them
import os as _os
_os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")   # belt-and-suspenders for main process

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — NEVER open a GUI window
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import (train_test_split, cross_val_score,
                                      RepeatedKFold)

from src.config        import (RANDOM_STATE, N_JOBS, CV_FOLDS,
                                MODEL_DIR, SELECT_K, LOG_TRANSFORM_TARGET,
                                PRICE_BANDS)
from src.data_loader   import (validate_input_data, impute_missing_values,
                                add_engineered_features, detect_feature_types)
from src.preprocessing import build_preprocessors, safe_k
from src.model_tuning  import (scaled_models, unscaled_models,
                                tune_models, train_mlp_pipeline)
from src.evaluation    import (evaluate_models, select_best_model,
                                compute_feature_importance, compute_shap,
                                save_model_and_card, mlflow_log_run,
                                safe_predict, to_usd, plot_residuals)
from src.leakage_check import detect_leakage
from src.model_card    import build_model_card, save_model_card
from src.model_loader  import run_challenger_comparison
from src.metrics       import (rmse, mae, mape, rmsle, r2_score, rmse_log,
                                top_k_accuracy, price_band_accuracy,
                                residual_normality, prediction_interval_coverage,
                                valuation_cost_evaluation, psi)
from src.scoring_engine import scoring_engine, get_price_band

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def run_training():

    # ─────────────────────────────────────────────────────────
    # 1. LOAD & VALIDATE DATA
    # ─────────────────────────────────────────────────────────
    # Supports both Kaggle competition format (train.csv) and
    # original AmesHousing.csv — data_loader normalises both.
    DATA_PATH = os.environ.get("DATA_PATH", r"D:\Data Science Datasets\house-prices-advanced-regression-techniques\train.csv")

    logger.info("Loading data from: %s", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df = validate_input_data(df)

    # ─────────────────────────────────────────────────────────
    # 2. MISSING VALUE IMPUTATION
    # ─────────────────────────────────────────────────────────
    # Domain-aware imputation (NA = feature absent, not missing)
    # Must run BEFORE feature engineering to avoid NaN propagation
    df = impute_missing_values(df)
    logger.info("Imputation done  |  shape=%s", df.shape)

    # ─────────────────────────────────────────────────────────
    # 3. LOG-TRANSFORM TARGET
    # ─────────────────────────────────────────────────────────
    # SalePrice is right-skewed (skew ≈ 1.8) — log1p transform
    # makes it approximately normal, improving all model types.
    # Inverse: np.expm1(y_pred_log) to recover USD predictions.
    price_mean_raw = float(df["SalePrice"].mean())
    price_std_raw  = float(df["SalePrice"].std())

    if LOG_TRANSFORM_TARGET:
        df["SalePrice"] = np.log1p(df["SalePrice"])
        logger.info(
            "Target log1p-transformed  |  new_mean=%.4f  new_std=%.4f",
            df["SalePrice"].mean(), df["SalePrice"].std()
        )

    # ─────────────────────────────────────────────────────────
    # 4. FEATURE ENGINEERING
    # ─────────────────────────────────────────────────────────
    df = add_engineered_features(df)

    # ─────────────────────────────────────────────────────────
    # 5. FEATURE TYPE DETECTION
    # ─────────────────────────────────────────────────────────
    ord_cols, cont_cols, bin_cols = detect_feature_types(
        df, threshold=15
    )

    X = df.drop(columns=["SalePrice"])
    y = df["SalePrice"]

    logger.info(
        "Dataset  |  shape=%s  |  target_mean=%.4f  target_std=%.4f",
        df.shape, y.mean(), y.std()
    )

    # ─────────────────────────────────────────────────────────
    # 6. TRAIN / TEST SPLIT
    # ─────────────────────────────────────────────────────────
    # No stratify — continuous regression target (unlike classification)
    # No calibration split — regression has no probabilities to calibrate
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.20,
        random_state = RANDOM_STATE
        # stratify=None  ← intentional for regression
    )

    logger.info(
        "Split  |  train=%d  test=%d  (80/20)",
        len(X_train), len(X_test)
    )

    # ─────────────────────────────────────────────────────────
    # 7. LEAKAGE DETECTION
    # ─────────────────────────────────────────────────────────
    # Checks for features with near-perfect correlation to target.
    # Special check for transaction cols (SaleType, SaleCondition)
    # which describe the deal, not the property.
    leak_warnings = detect_leakage(X_train, y_train)
    if leak_warnings:
        for w in leak_warnings:
            logger.warning("LEAKAGE: %s", w)
    else:
        logger.info("Leakage check passed ✅")

    # ─────────────────────────────────────────────────────────
    # 8. BUILD PREPROCESSORS
    # ─────────────────────────────────────────────────────────
    # Returns dual ColumnTransformers:
    #   pre_scaled   → Ridge, Lasso, ElasticNet, KNN (need scaling)
    #   pre_unscaled → RF, XGB, LGBM, CatBoost (tree-based, no scaling)
    # categorical_indices is [] for regression (no SMOTE)
    pre_scaled, pre_unscaled, cat_indices, feature_order = build_preprocessors(
        ord_cols, cont_cols, bin_cols, X_train
    )

    k_safe = safe_k(SELECT_K, pre_scaled, X_train)
    logger.info("Selector k_safe = %d", k_safe)

    # ─────────────────────────────────────────────────────────
    # 9. TUNE SCALED MODELS
    # ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Tuning scaled models (Ridge, Lasso, ElasticNet, KNN...)")
    scaled_pipelines = tune_models(
        scaled_models, pre_scaled,
        X_train, y_train,
        selector_k = k_safe
        # No use_smote / cat_indices — regression has no class imbalance
    )

    # ─────────────────────────────────────────────────────────
    # 10. TUNE UNSCALED MODELS
    # ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Tuning unscaled models (RF, XGB, LGBM, CatBoost...)")
    unscaled_pipelines = tune_models(
        unscaled_models, pre_unscaled,
        X_train, y_train,
        selector_k = k_safe
    )

    # ─────────────────────────────────────────────────────────
    # 11. TRAIN NEURAL NETWORK (separately — no CV search)
    # ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    mlp_pipe = train_mlp_pipeline(X_train, y_train, pre_scaled)

    all_pipelines = {
        **scaled_pipelines,
        **unscaled_pipelines,
        "NeuralNet": mlp_pipe
    }

    logger.info(
        "Total pipelines trained: %d", len(all_pipelines)
    )

    # ─────────────────────────────────────────────────────────
    # 12. EVALUATE ALL MODELS
    # ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Evaluating all models ...")
    summary = evaluate_models(
        all_pipelines, X_train, y_train, X_test, y_test
    )

    print("\n" + "=" * 60)
    print("ALL MODELS SUMMARY  (sorted by test_rmse_log ASC)")
    print("=" * 60)
    print(summary.to_string())

    # ─────────────────────────────────────────────────────────
    # 13. SELECT BEST MODEL
    # ─────────────────────────────────────────────────────────
    selected_name, selected_pipe = select_best_model(
        summary, scaled_pipelines, unscaled_pipelines
    )

    print(f"\n✅ Selected model: {selected_name}")

    # ─────────────────────────────────────────────────────────
    # 14. DETAILED EVALUATION — SELECTED MODEL
    # ─────────────────────────────────────────────────────────
    y_pred_log = safe_predict(selected_pipe, X_test)
    y_true_usd = to_usd(y_test.values)   if LOG_TRANSFORM_TARGET else y_test.values
    y_pred_usd = to_usd(y_pred_log)      if LOG_TRANSFORM_TARGET else y_pred_log

    print("\n" + "=" * 60)
    print(f"BEST MODEL DETAILED METRICS: {selected_name}")
    print("=" * 60)

    # Log-space
    test_rmse_log  = rmse_log(y_test.values, y_pred_log)
    test_r2        = r2_score(y_test.values, y_pred_log)

    # USD-space
    test_rmse_usd  = rmse( y_true_usd, y_pred_usd)
    test_mae_usd   = mae(  y_true_usd, y_pred_usd)
    test_mape_val  = mape( y_true_usd, y_pred_usd)
    test_rmsle_val = rmsle(y_true_usd, y_pred_usd)
    top10_acc      = top_k_accuracy(y_true_usd, y_pred_usd, k=0.10)

    print(f"  RMSE (log-space)    : {test_rmse_log:.4f}")
    print(f"  R²                  : {test_r2:.4f}")
    print(f"  RMSE (USD)          : ${test_rmse_usd:>10,.0f}")
    print(f"  MAE  (USD)          : ${test_mae_usd:>10,.0f}")
    print(f"  MAPE                : {test_mape_val:.2%}")
    print(f"  RMSLE               : {test_rmsle_val:.4f}")
    print(f"  Top-10% accuracy    : {top10_acc:.2%}")

    # Residual analysis plot (saves to house_models/)
    plot_residuals(
        y_true_usd, y_pred_usd,
        model_name = selected_name,
        save_path  = os.path.join("docs", "plots", "residual_analysis.png")
    )

    # Predicted vs actual scatter (additional diagnostic)
    _plot_pred_vs_actual_by_band(y_true_usd, y_pred_usd, selected_name)

    # ─────────────────────────────────────────────────────────
    # 15. SCORING ENGINE DECISIONS
    # ─────────────────────────────────────────────────────────
    # Regression equivalent of risk_engine() decisions
    decisions = scoring_engine(X_test, y_pred_usd)
    decision_counts = pd.Series(decisions).value_counts()

    print("\nSCORING ENGINE DECISIONS")
    print(decision_counts.to_string())

    # ─────────────────────────────────────────────────────────
    # 16. COST-SENSITIVE EVALUATION (bank business impact)
    # ─────────────────────────────────────────────────────────
    # Over/under-valuation → LTV shortfall + opportunity cost
    cost_result = valuation_cost_evaluation(y_true_usd, y_pred_usd)

    print("\nVALUATION COST EVALUATION")
    for k_name, v in cost_result.items():
        print(f"  {k_name:<30}: {v:,.0f}" if isinstance(v, float) else
              f"  {k_name:<30}: {v}")

    # ─────────────────────────────────────────────────────────
    # 17. PRICE BAND ACCURACY
    # ─────────────────────────────────────────────────────────
    band_acc = price_band_accuracy(y_true_usd, y_pred_usd)
    print("\nPRICE BAND ACCURACY  (bank LTV tier assignment)")
    for band, acc in band_acc.items():
        if acc is not None:
            print(f"  {band:<14}: {acc:.2%}")

    # ─────────────────────────────────────────────────────────
    # 18. REPEATED KFold STABILITY CHECK
    # ─────────────────────────────────────────────────────────
    # Equivalent of Repeated StratifiedKFold in classification.
    # RepeatedKFold — no stratify needed for regression.
    try:
        rkf = RepeatedKFold(
            n_splits  = 5,
            n_repeats = 5,
            random_state = RANDOM_STATE
        )
        rep_scores = cross_val_score(
            selected_pipe, X_train, y_train,
            scoring = "neg_root_mean_squared_error",
            cv      = rkf,
            n_jobs  = 1       # n_jobs=1 avoids Windows joblib crash
        )
        rep_rmse_mean = float(-rep_scores.mean())
        rep_rmse_std  = float(rep_scores.std())
        logger.info(
            "Repeated KFold  |  mean_rmse=%.4f  std=%.4f",
            rep_rmse_mean, rep_rmse_std
        )
        print(f"\nRepeated KFold (5×5)  |  RMSE mean={rep_rmse_mean:.4f}"
              f"  std={rep_rmse_std:.4f}")
    except Exception as e:
        logger.warning("Repeated CV failed: %s", e)
        rep_rmse_mean = None
        rep_rmse_std  = None

    # ─────────────────────────────────────────────────────────
    # 19. RESIDUAL NORMALITY CHECK
    # ─────────────────────────────────────────────────────────
    residuals_train = (
        to_usd(safe_predict(selected_pipe, X_train)) - to_usd(y_train.values)
        if LOG_TRANSFORM_TARGET
        else safe_predict(selected_pipe, X_train) - y_train.values
    )
    norm_stats = residual_normality(y_true_usd, y_pred_usd)
    logger.info(
        "Residual normality  |  skew=%.4f  kurt=%.4f  shapiro_p=%.4f",
        norm_stats["skewness"], norm_stats["kurtosis"],
        norm_stats["shapiro_p"]
    )

    # Prediction interval coverage
    pi_result = prediction_interval_coverage(
        y_true_usd, y_pred_usd, residuals_train
    )
    logger.info(
        "Prediction interval  |  ±$%.0f  coverage=%.1f%%",
        pi_result["interval_half_width"],
        pi_result["empirical_coverage"] * 100
    )

    # ─────────────────────────────────────────────────────────
    # 20. FEATURE IMPORTANCE
    # ─────────────────────────────────────────────────────────
    fi = compute_feature_importance(selected_pipe, X_train, y_train)
    if fi is not None:
        print("\nTOP FEATURE IMPORTANCES")
        print(fi.head(10).round(4).to_string())

        # Feature importance bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        fi.head(20)[::-1].plot(kind="barh", ax=ax, color="#2196F3", alpha=0.85)
        ax.set_title(f"Top 20 Feature Importances — {selected_name}",
                     pad=12)
        ax.set_xlabel("Importance")
        plt.tight_layout()
        os.makedirs(os.path.join("docs", "plots"), exist_ok=True)
        plt.savefig(os.path.join("docs", "plots", "feature_importance.png"),
                    dpi=120, bbox_inches="tight")
        plt.close()

    # ─────────────────────────────────────────────────────────
    # 21. SHAP EXPLAINABILITY
    # ─────────────────────────────────────────────────────────
    shap_result = compute_shap(
        selected_pipe, X_train, X_test.head(200)
    )

    # ─────────────────────────────────────────────────────────
    # 22. PSI — FEATURE DRIFT (train vs test)
    # ─────────────────────────────────────────────────────────
    psi_scores = {}
    for col in cont_cols:
        if col in X_train.columns and col in X_test.columns:
            psi_scores[col] = psi(
                X_train[col].values,
                X_test[col].values
            )

    psi_df = (
        pd.Series(psi_scores)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "feature", 0: "drift_score"})
    )
    psi_df.to_csv(
        os.path.join(MODEL_DIR, "feature_drift_report.csv"),
        index=False
    )
    logger.info("PSI drift report saved")
    print("\nTOP PSI (train vs test):")
    print(psi_df.head(10).to_string(index=False))

    # ─────────────────────────────────────────────────────────
    # 23. SAVE MONITOR SCORES (for Streamlit dashboard)
    # ─────────────────────────────────────────────────────────
    # Regression equivalent of monitor_scores.csv:
    #   predicted_price  → score in classification
    #   price_band       → risk_band in classification
    #   decision         → decision (APPROVE/FLAG_HIGH/etc.)
    #   actual_price     → label in classification
    monitor_df = pd.DataFrame({
        "predicted_price": y_pred_usd.round(0),
        "actual_price":    y_true_usd.round(0),
        "price_band":      [get_price_band(p) for p in y_pred_usd],
        "decision":        decisions,
        "abs_error":       np.abs(y_true_usd - y_pred_usd).round(0),
        "pct_error":       (
            np.abs(y_true_usd - y_pred_usd) /
            (y_true_usd + 1.0)
        ).round(4),
    })
    monitor_df.to_csv(
        os.path.join(MODEL_DIR, "monitor_scores.csv"),
        index=False
    )
    logger.info("Monitor scores saved → %s/monitor_scores.csv", MODEL_DIR)

    # ─────────────────────────────────────────────────────────
    # 24. MODEL CARD
    # ─────────────────────────────────────────────────────────
    # Build selected model's row from summary for cv metrics
    sel_row = summary[summary["model"] == selected_name]
    cv_mean = float(sel_row["cv_mean_rmse"].iloc[0]) if not sel_row.empty else 0.0
    cv_std  = float(sel_row["cv_std_rmse"].iloc[0])  if not sel_row.empty else 0.0
    tr_log  = float(sel_row["train_rmse_log"].iloc[0]) if (
        not sel_row.empty and sel_row["train_rmse_log"].notna().all()
    ) else 0.0

    model_card = build_model_card(
        selected_name    = selected_name,
        train_size       = int(len(X_train)),
        test_size        = int(len(X_test)),
        price_mean_train = price_mean_raw,
        price_std_train  = price_std_raw,
        metrics = {
            "test_rmse_log":  test_rmse_log,
            "train_rmse_log": tr_log,
            "train_test_gap": abs(tr_log - test_rmse_log),
            "test_r2":        test_r2,
            "cv_mean_rmse":   cv_mean,
            "cv_std_rmse":    cv_std,
            "test_rmse_usd":  test_rmse_usd,
            "test_mae_usd":   test_mae_usd,
            "test_mape":      test_mape_val,
            "test_rmsle":     test_rmsle_val,
            "top10_accuracy": top10_acc,
        },
        cost_result     = cost_result,
        decision_counts = decision_counts.to_dict(),
        feature_order   = feature_order,
        selector_k      = k_safe,
        fi_dict         = (fi.head(20).to_dict()
                           if fi is not None else None),
        shap_dict       = (shap_result.get("shap_top", {})
                           if shap_result is not None else None),
    )

    # Save card → path needed for challenger registry
    card_path = save_model_card(model_card, MODEL_DIR, selected_name)

    # ─────────────────────────────────────────────────────────
    # 25. SAVE MODEL
    # ─────────────────────────────────────────────────────────
    model_path = save_model_and_card(
        selected_name, selected_pipe, model_card
    )

    # ─────────────────────────────────────────────────────────
    # 26. CHAMPION vs CHALLENGER COMPARISON
    # ─────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Running Champion vs Challenger comparison ...")

    # Generalisation gap: train RMSE (log) vs test RMSE (log)
    y_train_pred_log = safe_predict(selected_pipe, X_train)
    gen_gap = abs(
        rmse_log(y_train.values, y_train_pred_log) - test_rmse_log
    )

    challenger_result = run_challenger_comparison(
        challenger_name      = selected_name,
        challenger_rmse_log  = test_rmse_log,
        challenger_r2        = test_r2,
        challenger_gap       = gen_gap,
        challenger_model_path = model_path,
        challenger_card_path  = card_path,  # direct path — no string parsing
    )

    print("\n" + "=" * 60)
    print(f"CHALLENGER RESULT : {challenger_result['decision']}")
    print(f"Reason            : {challenger_result['reason']}")
    print("=" * 60)

    # ─────────────────────────────────────────────────────────
    # 27. MLFLOW LOGGING
    # ─────────────────────────────────────────────────────────
    run_name = f"{time.strftime('%Y%m%d_%H%M%S')}_{selected_name}"
    mlflow_log_run(
        run_name, selected_name, selected_pipe,
        model_card, X_train_sample=X_train
    )

    # ─────────────────────────────────────────────────────────
    # DONE
    # ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"TRAINING COMPLETE  |  Best model : {selected_name}")
    print(f"  RMSE (log)       : {test_rmse_log:.4f}")
    print(f"  R²               : {test_r2:.4f}")
    print(f"  RMSE (USD)       : ${test_rmse_usd:>10,.0f}")
    print(f"  MAPE             : {test_mape_val:.2%}")
    print(f"  Challenger       : {challenger_result['decision']}")
    print("=" * 60)

    return selected_name, selected_pipe, model_card


# ============================================================
# HELPERS
# ============================================================

def _plot_pred_vs_actual_by_band(
    y_true_usd: np.ndarray,
    y_pred_usd: np.ndarray,
    model_name: str
):
    """
    Scatter plot of predicted vs actual, coloured by price band.
    Shows model accuracy across AFFORDABLE/MID/PREMIUM/LUXURY tiers.
    Saved to house_models/pred_vs_actual_by_band.png.
    """
    band_colours = {
        "AFFORDABLE": "#4CAF50",
        "MID_RANGE":  "#2196F3",
        "PREMIUM":    "#FF9800",
        "LUXURY":     "#F44336",
    }

    def _band(p):
        for b, (lo, hi) in PRICE_BANDS.items():
            if lo <= p < hi:
                return b
        return "LUXURY"

    bands = [_band(p) for p in y_true_usd]

    fig, ax = plt.subplots(figsize=(10, 8))
    for band, colour in band_colours.items():
        mask = [b == band for b in bands]
        if any(mask):
            ax.scatter(
                y_true_usd[mask], y_pred_usd[mask],
                alpha=0.4, s=12, color=colour, label=band
            )

    lim = max(y_true_usd.max(), y_pred_usd.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1.5, label="Perfect")
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.set_xlabel("Actual SalePrice")
    ax.set_ylabel("Predicted SalePrice")
    ax.set_title(f"Predicted vs Actual by Price Band — {model_name}",
                 pad=12)
    ax.legend(fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.join("docs", "plots"), exist_ok=True)
    plt.savefig(
        os.path.join("docs", "plots", "pred_vs_actual_by_band.png"),
        dpi=120, bbox_inches="tight"
    )
    plt.close()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    start = time.time()
    name, model, card = run_training()
    logger.info("Finished in %.1fs", time.time() - start)