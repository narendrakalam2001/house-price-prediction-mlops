# ============================================================
# EVALUATION — House Price Prediction
# ============================================================
# Regression equivalent of the classification evaluation.py.
#
# Key differences from classification version:
#   - evaluate_models()     → RMSE, R², MAE, MAPE, RMSLE
#   - select_best_model()   → filters on RMSE + R² + gen_gap
#   - No calibration step   → regression has no probabilities
#   - SHAP                  → "regressor" step name
#   - plot_residuals()      → replaces ROC + confusion matrix
#   - save_model_and_card() → no threshold field
#   - mlflow_log_run()      → regression metrics
#
# Same patterns kept:
#   - safe_predict() wrapper (like safe_predict_proba)
#   - _get_feature_names()  — strips sklearn prefixes
#   - compute_feature_importance() — feature_importances_ / coef_
#   - permutation_importance fallback
#   - progressive relaxation in select_best_model()
#   - MLflow + SHAP optional import guards
# ============================================================

import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — no pop-up windows during training
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import joblib

from scipy import stats
from typing import Dict, List, Optional, Tuple

from sklearn.model_selection import cross_val_score, KFold
from sklearn.inspection      import permutation_importance
from sklearn.pipeline        import Pipeline

from src.config         import (RANDOM_STATE, N_JOBS, CV_FOLDS,
                                 MODEL_DIR, LOG_TRANSFORM_TARGET)
from src.metrics        import (rmse, mae, mape, rmsle, r2_score,
                                 rmse_log, top_k_accuracy,
                                 valuation_cost_evaluation, psi)
from src.scoring_engine import scoring_engine

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except Exception:
    MLFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)


# ============================================================
# SAFE PREDICT
# ============================================================

def safe_predict(pipe, X) -> Optional[np.ndarray]:
    """
    Regression wrapper for pipeline.predict().
    Falls back to manual step-by-step if predict() raises.
    Equivalent of safe_predict_proba() in classification.
    """
    try:
        return pipe.predict(X)
    except Exception:
        logger.warning("predict() failed — trying manual extraction")
        try:
            pre  = pipe.named_steps["preprocessor"]
            sel  = pipe.named_steps.get("selector", None)
            reg  = pipe.named_steps["regressor"]
            X_pre = pre.transform(X)
            X_in  = sel.transform(X_pre) if sel is not None else X_pre
            return reg.predict(X_in)
        except Exception as e:
            logger.error("safe_predict fully failed: %s", e)
    return None


def to_usd(y_log: np.ndarray) -> np.ndarray:
    """Convert log1p-space predictions back to USD (expm1)."""
    return np.expm1(np.asarray(y_log, dtype=float))


# ============================================================
# EVALUATE ALL MODELS
# ============================================================

def evaluate_models(
    pipelines:    Dict,
    X_train:      pd.DataFrame,
    y_train:      pd.Series,
    X_test:       pd.DataFrame,
    y_test:       pd.Series,
) -> pd.DataFrame:
    """
    Evaluates every pipeline on train + test set.
    y_train/y_test are in log1p space when LOG_TRANSFORM_TARGET=True.
    Reports metrics in log-space (model selection) and USD (business).

    Saves → house_models/model_experiment_results.csv
    Returns → pd.DataFrame sorted by test_rmse_log ASC
    """
    rows = []

    y_test_np  = np.asarray(y_test,  dtype=float)
    y_train_np = np.asarray(y_train, dtype=float)

    y_test_usd  = to_usd(y_test_np)  if LOG_TRANSFORM_TARGET else y_test_np
    y_train_usd = to_usd(y_train_np) if LOG_TRANSFORM_TARGET else y_train_np

    for name, pipe in pipelines.items():

        logger.info("Evaluating: %s", name)

        try:
            y_train_pred_log = safe_predict(pipe, X_train)
        except Exception:
            y_train_pred_log = None

        y_test_pred_log = safe_predict(pipe, X_test)
        if y_test_pred_log is None:
            logger.warning("%s: predict failed — skipping", name)
            continue

        y_test_pred_usd  = (to_usd(y_test_pred_log)  if LOG_TRANSFORM_TARGET
                            else y_test_pred_log)
        y_train_pred_usd = (to_usd(y_train_pred_log) if (LOG_TRANSFORM_TARGET and
                             y_train_pred_log is not None)
                            else y_train_pred_log)

        # ── Log-space metrics (model selection) ───────────────
        test_rmse_log  = rmse_log(y_test_np,  y_test_pred_log)
        test_r2        = r2_score(y_test_np,  y_test_pred_log)
        train_rmse_log = (rmse_log(y_train_np, y_train_pred_log)
                          if y_train_pred_log is not None else None)
        gen_gap        = abs((train_rmse_log or 0) - test_rmse_log)

        # ── USD-space metrics (business) ──────────────────────
        test_rmse_usd = rmse( y_test_usd, y_test_pred_usd)
        test_mae_usd  = mae(  y_test_usd, y_test_pred_usd)
        test_mape_val = mape( y_test_usd, y_test_pred_usd)
        test_rmsle    = rmsle(y_test_usd, y_test_pred_usd)
        top10_acc     = top_k_accuracy(y_test_usd, y_test_pred_usd,
                                       k=0.10, tolerance=0.10)

        # ── CV stability ──────────────────────────────────────
        try:
            cv_scores = cross_val_score(
                pipe, X_train, y_train,
                scoring = "neg_root_mean_squared_error",
                cv      = KFold(CV_FOLDS, shuffle=True,
                                random_state=RANDOM_STATE),
                n_jobs  = N_JOBS
            )
            cv_mean = float(-cv_scores.mean())
            cv_std  = float(cv_scores.std())
        except Exception:
            cv_mean = None
            cv_std  = None

        rows.append({
            "model":           name,
            "test_rmse_log":   round(test_rmse_log,  4),
            "train_rmse_log":  round(train_rmse_log, 4) if train_rmse_log else None,
            "train_test_gap":  round(gen_gap,        4),
            "test_r2":         round(test_r2,        4),
            "cv_mean_rmse":    round(cv_mean,        4) if cv_mean else None,
            "cv_std_rmse":     round(cv_std,         4) if cv_std  else None,
            "cv_test_gap":     round(abs((cv_mean or 0) - test_rmse_log), 4),
            "test_rmse_usd":   round(test_rmse_usd,  0),
            "test_mae_usd":    round(test_mae_usd,   0),
            "test_mape":       round(test_mape_val,  4),
            "test_rmsle":      round(test_rmsle,     4),
            "top10_accuracy":  round(top10_acc,      4),
        })

    summary = (
        pd.DataFrame(rows)
        .sort_values(["test_rmse_log", "test_r2"],
                     ascending=[True, False])
        .reset_index(drop=True)
    )

    os.makedirs(MODEL_DIR, exist_ok=True)
    summary.to_csv(
        os.path.join(MODEL_DIR, "model_experiment_results.csv"),
        index=False
    )
    logger.info("Experiment results → %s/model_experiment_results.csv",
                MODEL_DIR)
    return summary


# ============================================================
# SELECT BEST MODEL
# ============================================================

def select_best_model(
    summary:        pd.DataFrame,
    scaled_pipes:   Dict,
    unscaled_pipes: Dict,
) -> Tuple[str, object]:
    """
    Progressive relaxation on:
        train_test_gap (generalisation)
        cv_std_rmse    (stability)
        test_r2        (minimum quality)

    Sort: test_rmse_log ASC, test_r2 DESC, cv_std_rmse ASC
    """

    def _filter(df, max_gap, max_cv_std, min_r2):
        mask = (
            df["train_test_gap"].notna() &
            df["cv_std_rmse"].notna()    &
            (df["train_test_gap"] <= max_gap)   &
            (df["cv_std_rmse"]    <= max_cv_std) &
            (df["test_r2"]        >= min_r2)
        )
        return df[mask].copy()

    thresholds = [
        (0.05, 0.02, 0.90),
        (0.08, 0.03, 0.87),
        (0.10, 0.05, 0.85),
        (0.20, 0.10, 0.80),
        (1.00, 1.00, 0.00),
    ]

    candidates = pd.DataFrame()
    for max_gap, max_cv_std, min_r2 in thresholds:
        candidates = _filter(summary, max_gap, max_cv_std, min_r2)
        if not candidates.empty:
            logger.info(
                "Candidates found: gap<=%.2f cv_std<=%.2f R²>=%.2f",
                max_gap, max_cv_std, min_r2
            )
            break

    if candidates.empty:
        selected_name = summary.iloc[0]["model"]
    else:
        candidates    = candidates.sort_values(
            ["test_rmse_log", "test_r2", "cv_std_rmse"],
            ascending=[True, False, True]
        ).reset_index(drop=True)
        selected_name = candidates.iloc[0]["model"]

    logger.info("Selected model: %s", selected_name)

    selected_pipe = (scaled_pipes.get(selected_name) or
                     unscaled_pipes.get(selected_name))
    if selected_pipe is None:
        raise RuntimeError(
            f"Selected model '{selected_name}' not found in pipelines"
        )

    return selected_name, selected_pipe


# ============================================================
# FEATURE NAMES + IMPORTANCE
# ============================================================

def _get_feature_names(pipe, X_sample) -> Optional[List[str]]:
    """
    Strips ColumnTransformer prefixes (ord__, skewed__, bin__, etc.)
    and applies SelectKBest mask. Same as credit risk version.
    """
    try:
        pre       = pipe.named_steps["preprocessor"]
        raw_names = list(pre.get_feature_names_out())
        clean     = [n.split("__", 1)[1] if "__" in n else n
                     for n in raw_names]
        sel = pipe.named_steps.get("selector", None)
        if sel is not None:
            mask  = sel.get_support()
            clean = [n for n, m in zip(clean, mask) if m]
        return clean
    except Exception as e:
        logger.warning("Feature name extraction failed: %s", e)
        return None


def compute_feature_importance(
    selected_pipe,
    X_train,
    y_train,
    top_k: int = 20
) -> Optional[pd.Series]:
    """
    Feature importance: tree → coef → permutation (fallback).
    Scoring: neg_root_mean_squared_error (regression).
    """
    reg   = selected_pipe.named_steps["regressor"]
    names = _get_feature_names(selected_pipe, X_train)

    if hasattr(reg, "feature_importances_"):
        imp   = np.asarray(reg.feature_importances_)
        names = (names if (names and len(names) == len(imp))
                 else [f"f{i}" for i in range(len(imp))])
        return pd.Series(imp, index=names).sort_values(ascending=False).head(top_k)

    if hasattr(reg, "coef_"):
        coef  = np.abs(reg.coef_).ravel()
        names = (names if (names and len(names) == len(coef))
                 else [f"f{i}" for i in range(len(coef))])
        return pd.Series(coef, index=names).sort_values(ascending=False).head(top_k)

    logger.info("Using permutation importance fallback...")
    try:
        r   = permutation_importance(
            selected_pipe, X_train, y_train,
            n_repeats    = 10,
            scoring      = "neg_root_mean_squared_error",
            n_jobs       = N_JOBS,
            random_state = RANDOM_STATE
        )
        idx = np.argsort(r.importances_mean)[::-1][:top_k]
        return pd.Series(r.importances_mean[idx],
                         index=[f"f{i}" for i in idx])
    except Exception as e:
        logger.exception("Permutation importance failed: %s", e)
        return None


# ============================================================
# SHAP EXPLAINABILITY
# ============================================================

def compute_shap(
    selected_pipe,
    X_train,
    X_explain,
    max_explain: int = 200
) -> Optional[dict]:
    """
    SHAP for regression. Step name: "regressor" (not "classifier").
    Same TreeExplainer / KernelExplainer logic as credit risk version.
    """
    if not SHAP_AVAILABLE:
        logger.info("SHAP not available — skipping")
        return None

    reg = selected_pipe.named_steps["regressor"]
    pre = selected_pipe.named_steps["preprocessor"]
    sel = selected_pipe.named_steps.get("selector", None)

    try:
        X_pre = pre.transform(X_train)
        X_tr  = sel.transform(X_pre) if sel is not None else X_pre
        X_ex  = (sel.transform(pre.transform(X_explain))
                 if sel is not None else pre.transform(X_explain))
        X_ex  = np.asarray(X_ex)[:max_explain]
        names = _get_feature_names(selected_pipe, X_train)

        tree_regressors = (
            "RandomForestRegressor", "ExtraTreesRegressor",
            "GradientBoostingRegressor", "XGBRegressor",
            "LGBMRegressor", "CatBoostRegressor",
            "AdaBoostRegressor", "DecisionTreeRegressor"
        )

        if type(reg).__name__ in tree_regressors:
            explainer = shap.TreeExplainer(reg)
            try:
                vals = np.array(explainer(X_ex).values)
            except Exception:
                vals = np.array(explainer.shap_values(X_ex))
        else:
            bg = shap.sample(X_tr, min(200, len(X_tr)))
            explainer = shap.KernelExplainer(reg.predict, bg)
            vals      = np.array(explainer.shap_values(X_ex, nsamples=100))

        if vals.ndim == 1:
            vals = vals.reshape(1, -1)

        mean_abs  = np.abs(vals).mean(axis=0)
        feat_names = (names[:mean_abs.shape[0]] if names
                      else [f"f{i}" for i in range(mean_abs.shape[0])])
        fi_series  = pd.Series(mean_abs, index=feat_names).sort_values(ascending=False)

        try:
            shap.summary_plot(vals, X_ex, feature_names=feat_names, show=False)
        except Exception:
            pass

        logger.info("SHAP done  |  explainer=%s", type(explainer).__name__)
        return {"shap_top": fi_series.head(20).to_dict(),
                "explainer": type(explainer).__name__}

    except Exception as e:
        logger.exception("SHAP failed: %s", e)
        return None


# ============================================================
# RESIDUAL ANALYSIS PLOT
# ============================================================

def plot_residuals(
    y_true_usd:  np.ndarray,
    y_pred_usd:  np.ndarray,
    model_name:  str,
    save_path:   Optional[str] = None
):
    """
    4-panel residual diagnostic plot.
    Replaces ROC + confusion matrix from the classification version.

    Panels:
        1. Predicted vs Actual scatter + 45° line
        2. Residual histogram
        3. Residuals vs Predicted (homoscedasticity check)
        4. QQ plot of residuals (normality check)
    """
    residuals = y_true_usd - y_pred_usd
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    lim_lo = min(y_true_usd.min(), y_pred_usd.min()) * 0.95
    lim_hi = max(y_true_usd.max(), y_pred_usd.max()) * 1.05

    # 1. Predicted vs Actual
    axes[0, 0].scatter(y_true_usd, y_pred_usd,
                       alpha=0.35, s=12, color="#2196F3")
    axes[0, 0].plot([lim_lo, lim_hi], [lim_lo, lim_hi],
                    "r--", lw=1.5, label="Perfect")
    axes[0, 0].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    axes[0, 0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    axes[0, 0].set_xlabel("Actual SalePrice")
    axes[0, 0].set_ylabel("Predicted SalePrice")
    axes[0, 0].set_title("Predicted vs Actual", pad=12)
    axes[0, 0].legend(fontsize=9)

    # 2. Residual histogram
    axes[0, 1].hist(residuals, bins=60, color="#4CAF50",
                    edgecolor="white", alpha=0.8)
    axes[0, 1].axvline(0, color="red", linestyle="--", lw=1.5)
    axes[0, 1].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    axes[0, 1].set_xlabel("Residual (Actual − Predicted)")
    axes[0, 1].set_title(
        f"Residual Distribution\n"
        f"mean=${residuals.mean():,.0f}  std=${residuals.std():,.0f}",
        pad=12
    )

    # 3. Residuals vs Predicted
    axes[1, 0].scatter(y_pred_usd, residuals,
                       alpha=0.35, s=12, color="#FF9800")
    axes[1, 0].axhline(0, color="red", linestyle="--", lw=1.5)
    axes[1, 0].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    axes[1, 0].yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    axes[1, 0].set_xlabel("Predicted SalePrice")
    axes[1, 0].set_ylabel("Residual")
    axes[1, 0].set_title(
        "Residuals vs Predicted\n(random scatter = homoscedastic)", pad=12)

    # 4. QQ plot
    stats.probplot(residuals, plot=axes[1, 1])
    axes[1, 1].set_title(
        "QQ Plot of Residuals\n(points on line = normal residuals)", pad=12)

    plt.suptitle(f"Residual Analysis — {model_name}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
        logger.info("Residual plot saved → %s", save_path)

    plt.close()


# ============================================================
# SAVE MODEL AND REGISTRY
# ============================================================

def save_model_and_card(
    selected_name: str,
    pipe,
    model_card:    dict,
    version:       str = "v1"
) -> str:
    """
    Saves pipeline as .joblib and updates latest_model.json.
    model_card_path stored directly — no brittle string parsing
    (same fix as credit risk model_loader.py).
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR, f"house_model_{selected_name}_{version}.joblib"
    )
    joblib.dump(pipe, model_path)

    card_path = os.path.join(
        MODEL_DIR, f"model_card_{selected_name}_{version}.json"
    )
    registry = {
        "model_name":      os.path.basename(model_path),
        "model_card_path": card_path,
    }
    with open(os.path.join(MODEL_DIR, "latest_model.json"), "w") as f:
        json.dump(registry, f, indent=2)

    logger.info("Model saved  → %s", model_path)
    logger.info("Registry     → %s/latest_model.json", MODEL_DIR)
    return model_path


# ============================================================
# MLFLOW LOGGING
# ============================================================

def mlflow_log_run(
    run_name:       str,
    selected_name:  str,
    pipe,
    model_card:     dict,
    X_train_sample: "pd.DataFrame" = None
):
    """
    Logs regression run to MLflow with all 3 warning fixes:
        1. name= instead of artifact_path=
        2. pip_requirements explicit list
        3. input_example for schema inference
    """
    if not MLFLOW_AVAILABLE:
        logger.info("MLflow not installed — skipping")
        return

    try:
        mlflow.set_experiment("house_price_experiments")
        metrics_dict = model_card.get("metrics", model_card)

        with mlflow.start_run(run_name=run_name):

            mlflow.log_param("model_name",            selected_name)
            mlflow.log_param("selector_k",
                             model_card.get("pipeline_config", {})
                                       .get("selector_k", "?"))
            mlflow.log_param("log_transform_target",  LOG_TRANSFORM_TARGET)

            mlflow.log_metric("test_rmse_log",
                              float(metrics_dict.get("test_rmse_log",  0)))
            mlflow.log_metric("test_r2",
                              float(metrics_dict.get("test_r2",        0)))
            mlflow.log_metric("test_mae_usd",
                              float(metrics_dict.get("test_mae_usd",   0)))
            mlflow.log_metric("test_mape",
                              float(metrics_dict.get("test_mape",      0)))
            mlflow.log_metric("test_rmsle",
                              float(metrics_dict.get("test_rmsle",     0)))
            mlflow.log_metric("top10_accuracy",
                              float(metrics_dict.get("top10_accuracy", 0)))

            try:
                log_kwargs = {
                    "sk_model":         pipe,
                    "name":             "model",
                    "pip_requirements": [
                        "scikit-learn==1.3.2",
                        "lightgbm", "xgboost",
                        "pandas", "numpy",
                    ],
                }
                if X_train_sample is not None:
                    log_kwargs["input_example"] = (
                        X_train_sample.iloc[:5].astype(float)
                    )
                mlflow.sklearn.log_model(**log_kwargs)
            except Exception as e:
                logger.warning("mlflow log_model failed: %s", e)

        logger.info("MLflow run logged: %s", run_name)

    except Exception as e:
        logger.exception("MLflow logging failed: %s", e)