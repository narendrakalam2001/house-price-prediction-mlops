# ============================================================
# MONITORING DASHBOARD — House Price Prediction
# ============================================================
# Regression equivalent of the Credit Risk monitoring dashboard.
# Same 5-section layout, all metrics adapted for regression.
#
# Section 1 — Real-Time Monitoring Alerts
#             (MAPE drift, FLAG rate, PSI alerts)
# Section 2 — Champion vs Challenger History
#             (RMSE gate + R² gate + gap gate — not F1/ROC gates)
# Section 3 — KPI Metrics + Charts
#             (predicted price distribution, decision breakdown,
#              price band distribution, error statistics)
# Section 4 — Feature Drift Report (PSI)
#             (identical to credit risk — PSI is model-agnostic)
# Section 5 — Recent Predictions
#             (predicted_price, actual_price, pct_error, decision)
#
# Differences from credit risk dashboard:
#   - Sidebar: property features instead of applicant features
#   - Section 1: MAPE alert instead of score mean alert
#                FLAG rate instead of decline rate
#   - Section 2: RMSE/R² metrics instead of F1/ROC-AUC
#                3 gates renamed: RMSE / R² / Gap
#   - Section 3: predicted_price distribution (not risk score)
#                price bands (not risk bands)
#                error histogram + pct_error stats
#   - Section 4: identical PSI implementation
#   - Section 5: predicted_price + pct_error columns
# ============================================================

import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json
import os

st.set_page_config(page_title="House Price Dashboard", layout="wide")
st.title("🏠 House Price Prediction — Monitoring Dashboard")

# ── API URL ───────────────────────────────────────────────────
API_URL = os.getenv(
    "HOUSE_PRICE_API_URL",
    "https://house-price-prediction-mlops-bam8.onrender.com"
) + "/predict"

# ── Thresholds ────────────────────────────────────────────────
PSI_MODERATE    = 0.10
PSI_HIGH        = 0.20
MAPE_ALERT      = 0.15    # 15% MAPE → alert (SCORE_MEAN_ALERT equivalent)
FLAG_RATE_ALERT = 0.10    # > 10% FLAG decisions → alert
REVIEW_RATE_MAX = 0.20    # > 20% REVIEW queue → alert

# ── Path resolution — Streamlit Cloud safe ───────────────────
try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    BASE_DIR    = os.path.dirname(_SCRIPT_DIR)
except Exception:
    BASE_DIR = os.getcwd()

MONITOR_PATH    = os.path.join(BASE_DIR, "house_models", "monitor_scores.csv")
LOG_PATH        = os.path.join(BASE_DIR, "logs",         "prediction_logs.csv")
PSI_PATH        = os.path.join(BASE_DIR, "house_models", "feature_drift_report.csv")
CHALLENGER_PATH = os.path.join(BASE_DIR, "house_models", "challenger_log.json")


# ============================================================
# SIDEBAR — LIVE PROPERTY VALUATION
# ============================================================

st.sidebar.header("🔮 Predict Property Value")

# Core features (required)
gr_liv_area  = st.sidebar.number_input(
    "Living Area (sqft)", value=1500, min_value=300, max_value=6000, step=50
)
overall_qual = st.sidebar.slider(
    "Overall Quality (1-10)", min_value=1, max_value=10, value=6
)
year_built   = st.sidebar.number_input(
    "Year Built", value=1990, min_value=1872, max_value=2025, step=1
)
total_bsmt   = st.sidebar.number_input(
    "Basement Area (sqft)", value=800, min_value=0, max_value=3000, step=50
)
garage_cars  = st.sidebar.selectbox(
    "Garage Capacity (cars)", [0, 1, 2, 3, 4], index=2
)
full_bath    = st.sidebar.selectbox("Full Bathrooms", [1, 2, 3, 4], index=1)
neighborhood = st.sidebar.selectbox(
    "Neighborhood",
    ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst",
     "NridgHt", "Gilbert", "Sawyer", "NWAmes", "SawyerW",
     "Mitchel", "BrkSide", "Crawfor", "IDOTRR", "Timber",
     "NoRidge", "StoneBr", "SWISU", "ClearCr", "MeadowV"],
    index=0
)
overall_cond = st.sidebar.slider(
    "Overall Condition (1-9)", min_value=1, max_value=9, value=5
)
lot_area     = st.sidebar.number_input(
    "Lot Area (sqft)", value=8000, min_value=1000, max_value=200000, step=500
)

if st.sidebar.button("🏠 Predict Property Value"):
    payload = {
        "GrLivArea":    gr_liv_area,
        "OverallQual":  overall_qual,
        "YearBuilt":    year_built,
        "TotalBsmtSF":  total_bsmt,
        "GarageCars":   garage_cars,
        "FullBath":     full_bath,
        "Neighborhood": neighborhood,
        "OverallCond":  overall_cond,
        "LotArea":      lot_area,
        "YrSold":       2010,
        "MoSold":       6,
    }
    with st.sidebar:
        with st.spinner("Calling API... First request may take 30-60s (Render cold start)"):
            try:
                response = requests.post(API_URL, json=payload, timeout=90)
                if response.status_code == 200:
                    result   = response.json()
                    decision = result["decision"]
                    color    = {
                        "APPROVE":         "green",
                        "REVIEW":          "orange",
                        "FLAG_HIGH":       "red",
                        "FLAG_LOW":        "red",
                        "FLAG_DATA_ERROR": "gray"
                    }.get(decision, "gray")

                    st.success("Valuation received!")
                    st.markdown(
                        f"**Predicted Price:** "
                        f"`${result['predicted_price']:,.0f}`"
                    )
                    st.markdown(f"**Price Band:** `{result['price_band']}`")
                    st.markdown(
                        f"**Valuation Range:** "
                        f"`${result['valuation_range_low']:,.0f}` – "
                        f"`${result['valuation_range_high']:,.0f}`"
                    )
                    st.markdown(
                        f"<h3 style='color:{color}'>Decision: {decision}</h3>",
                        unsafe_allow_html=True
                    )
                    if result.get("rule_triggered"):
                        st.warning(f"Rule triggered: {result['rule_triggered']}")
                else:
                    st.error(f"API error: HTTP {response.status_code}")
                    st.code(response.text[:300])
            except requests.exceptions.Timeout:
                st.warning(
                    "Request timed out (90s). Render is waking up. "
                    "Wait 30s and try again."
                )
            except Exception as e:
                st.error(f"Connection error: {e}")


# ============================================================
# SECTION 1 — REAL-TIME MONITORING ALERTS
# ============================================================

st.markdown("---")
st.subheader("🚨 Real-Time Monitoring Alerts")

alerts_found = False

if os.path.exists(MONITOR_PATH):
    df_monitor = pd.read_csv(MONITOR_PATH)

    # ── MAPE alert (equivalent of score_mean_alert) ───────────
    if "pct_error" in df_monitor.columns:
        avg_mape = df_monitor["pct_error"].mean()
        if avg_mape > MAPE_ALERT:
            st.error(
                f"🔴 HIGH PREDICTION ERROR: avg MAPE={avg_mape:.1%} "
                f"(threshold {MAPE_ALERT:.0%}) — model accuracy degraded."
            )
            alerts_found = True

    # ── FLAG rate alert (equivalent of decline rate alert) ────
    if "decision" in df_monitor.columns:
        flag_rate   = df_monitor["decision"].str.contains("FLAG").mean()
        review_rate = df_monitor["decision"].str.contains("REVIEW").mean()

        if flag_rate > FLAG_RATE_ALERT:
            st.error(
                f"🔴 HIGH FLAG RATE: {flag_rate:.1%} predictions flagged "
                f"(expected < {FLAG_RATE_ALERT:.0%}). Check data quality."
            )
            alerts_found = True

        if review_rate > REVIEW_RATE_MAX:
            st.warning(
                f"🟡 HIGH REVIEW QUEUE: {review_rate:.1%} "
                f"(expected < {REVIEW_RATE_MAX:.0%})."
            )
            alerts_found = True

    # ── Predicted price range sanity check ───────────────────
    if "predicted_price" in df_monitor.columns:
        p_min = df_monitor["predicted_price"].min()
        p_max = df_monitor["predicted_price"].max()
        if p_min < 20_000:
            st.warning(
                f"🟡 ANOMALOUSLY LOW PREDICTIONS: min=${p_min:,.0f} "
                f"— possible feature encoding issue."
            )
            alerts_found = True
        if p_max > 900_000:
            st.warning(
                f"🟡 ANOMALOUSLY HIGH PREDICTIONS: max=${p_max:,.0f} "
                f"— possible outlier input."
            )
            alerts_found = True

if os.path.exists(PSI_PATH):
    df_psi_alert = pd.read_csv(PSI_PATH)
    if "drift_score" in df_psi_alert.columns:
        max_psi     = df_psi_alert["drift_score"].max()
        top_feature = (df_psi_alert.iloc[0]["feature"]
                       if "feature" in df_psi_alert.columns else "unknown")
        if max_psi >= PSI_HIGH:
            st.error(
                f"🔴 CRITICAL DRIFT: PSI={max_psi:.4f} on "
                f"'{top_feature}'. Retrain recommended."
            )
            alerts_found = True
        elif max_psi >= PSI_MODERATE:
            st.warning(
                f"🟡 MODERATE DRIFT: PSI={max_psi:.4f} on "
                f"'{top_feature}'. Monitor closely."
            )
            alerts_found = True

if not alerts_found:
    st.success("✅ All systems normal — no alerts triggered")


# ============================================================
# SECTION 2 — CHAMPION vs CHALLENGER HISTORY
# ============================================================

st.markdown("---")
st.subheader("🏆 Champion vs Challenger History")

if os.path.exists(CHALLENGER_PATH):
    with open(CHALLENGER_PATH) as f:
        challenger_log = json.load(f)

    if challenger_log:
        latest         = challenger_log[-1]
        decision_color = "green" if latest["decision"] == "PROMOTED" else "red"
        icon           = "✅" if latest["decision"] == "PROMOTED" else "❌"

        # ── Latest challenger metrics ─────────────────────────
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Latest Challenger",
                      latest.get("challenger_name", "—"))
        with col2:
            rmse_val = latest.get("challenger_rmse_log", "—")
            st.metric(
                "Challenger RMSE (log)",
                f"{rmse_val:.4f}" if isinstance(rmse_val, float) else rmse_val
            )
        with col3:
            champ_rmse = latest.get("champion_rmse_log")
            st.metric(
                "Champion RMSE (log)",
                f"{champ_rmse:.4f}" if isinstance(champ_rmse, float)
                else "First Run"
            )
        with col4:
            r2_val = latest.get("challenger_r2", "—")
            st.metric(
                "Challenger R²",
                f"{r2_val:.4f}" if isinstance(r2_val, float) else r2_val
            )

        st.markdown(
            f"<h4 style='color:{decision_color}'>"
            f"{icon} Decision: {latest['decision']} — "
            f"{latest.get('reason', '')}</h4>",
            unsafe_allow_html=True
        )

        # ── 3-Gate Visual (RMSE / R² / Gap — not F1/ROC) ──────
        if latest.get("gates"):
            g = latest["gates"]
            gcol1, gcol2, gcol3 = st.columns(3)
            gcol1.metric(
                "RMSE Gate",
                "✅ Pass" if g.get("rmse_improvement_passed") else "❌ Fail"
            )
            gcol2.metric(
                "R² Gate",
                "✅ Pass" if g.get("r2_passed") else "❌ Fail"
            )
            gcol3.metric(
                "Gap Gate",
                "✅ Pass" if g.get("gap_passed") else "❌ Fail"
            )

        if len(challenger_log) > 1:
            with st.expander("View full challenger history"):
                history_df   = pd.DataFrame(challenger_log)
                display_cols = [
                    c for c in [
                        "evaluated_at", "challenger_name",
                        "challenger_rmse_log", "challenger_r2",
                        "champion_name", "champion_rmse_log",
                        "decision", "reason"
                    ]
                    if c in history_df.columns
                ]
                st.dataframe(history_df[display_cols],
                             use_container_width=True)
else:
    st.info("No challenger log found — run train_model.py to generate.")


# ============================================================
# SECTION 3 — KPI METRICS + CHARTS
# ============================================================

st.markdown("---")
st.subheader("📊 Model Performance KPIs")

if os.path.exists(MONITOR_PATH):
    df = pd.read_csv(MONITOR_PATH)

    # ── Top KPI metrics row ───────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if "predicted_price" in df.columns:
            st.metric(
                "Median Predicted Price",
                f"${df['predicted_price'].median():,.0f}"
            )
    with col2:
        if "decision" in df.columns:
            approve_rate = (df["decision"] == "APPROVE").mean()
            st.metric("Auto-Approve Rate", f"{approve_rate:.1%}")
    with col3:
        if "decision" in df.columns:
            review_rate = df["decision"].str.contains("REVIEW").mean()
            st.metric("Review Queue Rate", f"{review_rate:.1%}")
    with col4:
        if "pct_error" in df.columns:
            avg_mape = df["pct_error"].mean()
            st.metric("Avg MAPE", f"{avg_mape:.2%}")

    # ── Price distribution + decision breakdown ───────────────
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Predicted Price Distribution")
        if "predicted_price" in df.columns:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(df["predicted_price"], bins=50,
                    alpha=0.75, color="#2196F3", edgecolor="white")
            ax.axvline(150_000, color="#4CAF50", linestyle="--",
                       lw=1.5, label="$150K (AFFORDABLE)")
            ax.axvline(250_000, color="#FF9800", linestyle="--",
                       lw=1.5, label="$250K (MID→PREMIUM)")
            ax.axvline(400_000, color="#F44336", linestyle="--",
                       lw=1.5, label="$400K (LUXURY)")
            ax.xaxis.set_major_formatter(
                mticker.FuncFormatter(
                    lambda x, _: f"${x/1000:.0f}K"
                )
            )
            ax.set_xlabel("Predicted SalePrice (USD)")
            ax.set_ylabel("Count")
            ax.legend(fontsize=7)
            ax.set_title("Predicted Price Distribution")
            st.pyplot(fig)
            plt.close(fig)

    with col_b:
        st.subheader("Valuation Decision Distribution")
        if "decision" in df.columns:
            dec_counts = df["decision"].value_counts()
            fig, ax    = plt.subplots(figsize=(7, 4))
            colors     = {
                "APPROVE":         "#4CAF50",
                "REVIEW":          "#FF9800",
                "FLAG_HIGH":       "#F44336",
                "FLAG_LOW":        "#9C27B0",
                "FLAG_DATA_ERROR": "#607D8B",
            }
            bar_colors = [
                colors.get(d, "#90A4AE") for d in dec_counts.index
            ]
            ax.bar(dec_counts.index, dec_counts.values,
                   color=bar_colors, alpha=0.85)
            ax.set_xlabel("Decision")
            ax.set_ylabel("Count")
            ax.set_title("Decision Distribution")
            st.pyplot(fig)
            plt.close(fig)

    # ── Price band breakdown ──────────────────────────────────
    if "price_band" in df.columns:
        st.subheader("Price Band Breakdown")
        band_counts  = df["price_band"].value_counts()
        band_order   = ["AFFORDABLE", "MID_RANGE", "PREMIUM", "LUXURY"]
        band_counts  = band_counts.reindex(
            [b for b in band_order if b in band_counts.index]
        )
        band_colors  = ["#4CAF50", "#2196F3", "#FF9800", "#F44336"]

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].bar(band_counts.index, band_counts.values,
                    color=band_colors[:len(band_counts)], alpha=0.85)
        axes[0].set_title("Price Band Count")
        axes[0].set_ylabel("Properties")

        axes[1].pie(
            band_counts.values,
            labels=band_counts.index,
            colors=band_colors[:len(band_counts)],
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 10}
        )
        axes[1].set_title("Price Band Share")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Prediction error distribution ────────────────────────
    if "pct_error" in df.columns:
        st.subheader("Prediction Error Distribution")
        col_err1, col_err2 = st.columns(2)
        with col_err1:
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(df["pct_error"] * 100, bins=40,
                    color="#9C27B0", alpha=0.75, edgecolor="white")
            ax.axvline(10, color="orange", linestyle="--",
                       lw=1.5, label="10% error")
            ax.axvline(15, color="red", linestyle="--",
                       lw=1.5, label="15% error (alert)")
            ax.set_xlabel("Absolute % Error")
            ax.set_ylabel("Count")
            ax.set_title("% Error Distribution")
            ax.legend(fontsize=8)
            st.pyplot(fig)
            plt.close(fig)
        with col_err2:
            st.subheader("Prediction Error Statistics")
            err_stats = df["pct_error"].describe().rename({
                "count": "n", "mean": "mean MAPE",
                "std": "std", "min": "min",
                "25%": "p25", "50%": "median",
                "75%": "p75", "max": "max"
            }) * 100
            st.dataframe(
                err_stats.to_frame("% Error").round(2),
                use_container_width=True
            )

    # ── Predicted price statistics ────────────────────────────
    if "predicted_price" in df.columns:
        st.subheader("Predicted Price Statistics")
        st.write(
            df["predicted_price"].describe().to_frame().T
            .map(lambda x: f"${x:,.0f}")
        )
else:
    st.warning(
        "No monitor scores found. Run `python scripts/train_model.py` "
        "to generate monitor_scores.csv."
    )


# ============================================================
# SECTION 4 — PSI DRIFT REPORT
# ============================================================

st.markdown("---")
st.subheader("📉 Feature Drift Report (PSI)")

if os.path.exists(PSI_PATH):
    df_psi = pd.read_csv(PSI_PATH)
    if "drift_score" in df_psi.columns:

        def _psi_flag(val):
            if val >= PSI_HIGH:       return "🔴 CRITICAL"
            elif val >= PSI_MODERATE: return "🟡 MODERATE"
            return "🟢 OK"

        df_psi["status"] = df_psi["drift_score"].apply(_psi_flag)
        st.dataframe(df_psi.head(10), use_container_width=True)

        # ── PSI bar chart (same as credit risk) ───────────────
        fig, ax = plt.subplots(figsize=(12, 4))
        top10   = df_psi.head(10)
        colors  = [
            "#E74C3C" if v >= PSI_HIGH
            else "#F39C12" if v >= PSI_MODERATE
            else "#2ECC71"
            for v in top10["drift_score"]
        ]
        ax.barh(
            top10["feature"][::-1],
            top10["drift_score"][::-1],
            color=colors[::-1]
        )
        ax.axvline(PSI_MODERATE, color="orange", linestyle="--",
                   label=f"Moderate ({PSI_MODERATE})")
        ax.axvline(PSI_HIGH,     color="red",    linestyle="--",
                   label=f"Critical ({PSI_HIGH})")
        ax.set_title("Feature PSI Drift Scores (Top 10)")
        ax.set_xlabel("PSI Score")
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("PSI file found but 'drift_score' column missing.")
else:
    st.warning("Feature drift report not found.")
    st.caption(f"Path checked: `{PSI_PATH}`")
    st.caption(f"BASE_DIR: `{BASE_DIR}`")
    house_dir = os.path.join(BASE_DIR, "house_models")
    if os.path.exists(house_dir):
        st.caption(f"Files in house_models/: {os.listdir(house_dir)}")
    else:
        st.caption("house_models/ folder not found at this path")


# ============================================================
# SECTION 5 — RECENT PREDICTIONS
# ============================================================

st.markdown("---")
st.subheader("📋 Recent Predictions")

if os.path.exists(LOG_PATH):
    log_df = pd.read_csv(LOG_PATH)

    # Format price columns for readability
    for col in ["predicted_price"]:
        if col in log_df.columns:
            log_df[col] = log_df[col].apply(
                lambda x: f"${x:,.0f}" if pd.notna(x) else "—"
            )

    st.dataframe(log_df.tail(20), use_container_width=True)
else:
    st.info(
        "Prediction logs are written by the Render API — "
        "not available on Streamlit Cloud. "
        "Run locally to see live prediction logs."
    )
