# 🏠 House Price Prediction — ML System

[![CI](https://github.com/narendrakalam2001/house-price-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/narendrakalam2001/house-price-prediction-mlops/actions)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-green.svg)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io)
[![Champion](https://img.shields.io/badge/Champion-CatBoost-brightgreen.svg)](#-champion-model-results)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![MLflow](https://img.shields.io/badge/MLflow-Tracked-orange.svg)](https://mlflow.org)
[![Tests](https://img.shields.io/badge/Tests-43%20passing-brightgreen.svg)](#-test-coverage)

> **Domain:** BFSI / Real Estate · Bank Collateral Assessment
> **Problem:** Regression — Automated Property Valuation (log-space RMSE)
> **Dataset:** [Ames Housing — 2,930 properties · 79 raw features → 12 engineered](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset)
> **Industry Context:** Simulates a bank-grade Automated Valuation Model (AVM) — 4-tier APPROVE / FLAG decision engine for loan-collateral assessment

---

## 💡 Why This Project Matters

When a customer applies for a **home loan**, the bank must assess the property's market value to:

- Set the **Loan-to-Value (LTV) ratio** — how much to lend relative to property value
- Assess **collateral adequacy** — can the bank recover losses if the borrower defaults?
- Assign **LTV tier** — AFFORDABLE / MID_RANGE / PREMIUM / LUXURY, which affects loan product and rate

This system enables **Automated Valuation (AVM)**, reducing reliance on costly human appraisers
while maintaining bank-grade accuracy and explainability:

- A **CatBoost regressor** (selected from 15 tuned models) predicts log-transformed sale price
  from 12 engineered features — quality-area interactions, age signals, neighborhood zones
- A **4-tier Valuation Decision Engine** applies hard + soft business rules **before** the value
  is used — an implausible `YearBuilt` or `OverallQual` rejects the input outright
- Every model promotion goes through a **3-gate Champion vs Challenger** check (RMSE, R²,
  generalization gap) — no model reaches production without demonstrably better accuracy
- A **Valuation Cost Evaluation** translates prediction error into real dollar impact —
  over-valuation collateral shortfall vs under-valuation opportunity cost

---

## 🏆 Champion Model Results

**Best Model — CatBoost**

| Metric | Value |
|---|---|
| **Champion Model** | `CatBoost` |
| **RMSE (log-space)** | `0.1264` |
| **R²** | `0.9053` |
| **RMSE (USD)** | `$20,128` |
| **MAE (USD)** | `$14,249` |
| **MAPE** | `8.91%` |
| **RMSLE** | `0.1264` |
| **Top-10% Accuracy (±10%)** | `68.97%` |
| **CV Mean RMSE** | `0.1251 ± 0.0104` |
| **Train-Test Gap** | `0.0578` |
| **Repeated 5×5 KFold RMSE** | `0.1276 ± 0.0106` |

**Residual diagnostics:** skew `-0.0114` · kurtosis `2.505` · Shapiro-Wilk p `0.0000`
**90%-target prediction interval:** `±$21,091` (actual coverage `78.1%`)

> *See `house_models/model_card_CatBoost_v1.json` for full metrics*

---

## 🔗 Live Links

| Service | URL |
|---|---|
| 🚀 **API Docs (Swagger UI)** | [house-price-prediction-mlops-bam8.onrender.com/docs](https://house-price-prediction-mlops-bam8.onrender.com/docs) |
| 📊 **Monitoring Dashboard** | [house-price-prediction-mlops-dashboard.streamlit.app](https://house-price-prediction-mlops-dashboard.streamlit.app) |
| 📓 **EDA Notebook** | [notebooks/house_price_eda.ipynb](notebooks/house_price_eda.ipynb) |

> ⚠️ Render free tier: first request may take 30–60 seconds (cold start).

---

## 🏗️ System Architecture

![System Architecture](docs/architecture/system_architecture.svg)

```
╔══════════════════════════════════════════════════════════════════════════════════╗
║             HOUSE PRICE PREDICTION — 5-LAYER PRODUCTION SYSTEM                   ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║                                                                                  ║
║  ┌─────────────────────────────── DATA LAYER ──────────────────────────────┐     ║
║  │  Property CSV  →  Validate + Impute  →  12 Feature Engineering          │     ║
║  │  2,930 properties · quality-area interactions · age signals · zones     │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌─────────────────────────── TRAINING PIPELINE ───────────────────────────┐     ║
║  │                                                                         │     ║
║  │  ┌──────────────────┐    ┌───────────────┐    ┌──────────────────────┐  │     ║
║  │  │  Dual Column     │    │  15 Models    │    │  Evaluation          │  │     ║
║  │  │  Transformer +   │───▶│  Tuned on     │───▶│  RMSE(log) · R² ·   │  │     ║
║  │  │  log1p target    │    │  log1p target │    │  MAE · MAPE · RMSLE  │  │     ║
║  │  └──────────────────┘    └───────────────┘    └──────────────────────┘  │     ║
║  │                                                                         │     ║
║  │  Ridge · Lasso · ElasticNet · Huber · SGD · KNN · DecisionTree ·        │     ║
║  │  RandomForest · ExtraTrees · GradientBoosting · AdaBoost · XGBoost ·    │     ║
║  │  LightGBM · CatBoost ⭐ · MLP NeuralNet                                │     ║
║  │                                                                         │     ║
║  │  Filter: gap ≤ 0.08 · cv_std ≤ 0.03 · R² ≥ 0.87                         │     ║
║  │  CHAMPION → CatBoost  RMSE=0.1264  R²=0.9053  RMSE(USD)=$20,128         │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌──────────────────────── CHAMPION-CHALLENGER ────────────────────────────┐     ║
║  │                                                                         │     ║
║  │  Gate 1: RMSE improvement  ≥ 0.005   →  ✅ PASS / ❌ FAIL              │     ║
║  │  Gate 2: R²                ≥ 0.85    →  ✅ PASS / ❌ FAIL              │     ║
║  │  Gate 3: Train-test gap    ≤ 10%     →  ✅ PASS / ❌ FAIL              │     ║
║  │                                                                         │     ║
║  │  ALL gates pass → PROMOTED (latest_model.json updated)                  │     ║
║  │  ANY gate fails → REJECTED (champion retained, result logged)           │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌──────────────────────────── SERVING LAYER ──────────────────────────────┐     ║
║  │                                                                         │     ║
║  │  Model Loader  →  Prediction Service  →  Scoring Engine  →  FastAPI     │     ║
║  │                                                                         │     ║
║  │  POST /predict → single property valuation (expm1 inverse of log price) │     ║
║  │  GET  /health  → API health check            (→ {status, model_loaded}) │     ║
║  │  GET  /model_info → champion model card       (→ metrics + LTV tiers)   │     ║
║  │                                                                         │     ║
║  │  Scoring Engine:  Data-error check → ML Value → Range/Band checks       │     ║
║  │                   → APPROVE / FLAG_HIGH / FLAG_LOW / FLAG_DATA_ERROR    │     ║
║  └───────────────────────────────────┬─────────────────────────────────────┘     ║
║                                      ▼                                           ║
║  ┌─────────────────── MONITORING LAYER — STREAMLIT DASHBOARD ──────────────┐     ║
║  │                                                                         │     ║
║  │  Section 1: Model Performance KPIs → median price · MAPE · approve rate │     ║
║  │  Section 2: Prediction Error Stats → error histogram · percentiles      │     ║
║  │  Section 3: Price Band Breakdown   → AFFORDABLE/MID/PREMIUM/LUXURY      │     ║
║  │  Section 4: PSI Drift              → per-feature 🟢🟡🔴 flags         │     ║
║  │  Section 5: Recent Predictions     → price band · decision · rule fired │     ║
║  │                                                                         │     ║
║  │  Simulator: 3 scenarios (random · budget · luxury) → hits /predict API  │     ║
║  └─────────────────────────────────────────────────────────────────────────┘     ║
╚══════════════════════════════════════════════════════════════════════════════════╝
```

---

## 📸 Dashboard Screenshots

### 🖥️ Full Dashboard UI

Live property valuation + Champion vs Challenger + Model KPIs.

![Dashboard](docs/screenshots/dashboard_full_ui.png)

---

### 📈 Model Performance KPIs

Median predicted price, auto-approve rate, MAPE, price distribution, and decision breakdown.

![KPIs](docs/screenshots/model_performance_KPIs.png)

---

### 💰 Prediction Error Distribution & Statistics

Error histogram with 10%/15% alert thresholds, full percentile breakdown, and predicted price statistics.

![Prediction Error](docs/screenshots/prediction_error_distribution_and_stats.png)

---

### 🏷️ Price Band Breakdown

Count and share across AFFORDABLE / MID_RANGE / PREMIUM / LUXURY bands.

![Price Band](docs/screenshots/price_band_breakdown.png)

---

### 📉 Feature Drift Report (PSI)

Per-feature PSI scores with 🟢 OK / 🟡 MODERATE / 🔴 CRITICAL thresholds.

![Drift Report](docs/screenshots/Feature_Drift_Report.png)
![Feature Drift](docs/screenshots/feature_drift.png)

---

### 🔍 Recent Predictions Log

Live prediction log with price band and decision columns.

![Recent Predictions](docs/screenshots/Recent_Predictions.png)

---

## 📊 Training Reports

| All Models Summary + Best Model | Champion vs Challenger |
|---|---|
| ![Model Summary](docs/reports/models_summary_and_best_model.png) | ![Challenger](docs/reports/challenger_evaluation.png) |

| Test Coverage |
|---|
| ![Tests](docs/reports/test_coverage.png) |

| Predicted vs Actual by Band | Residual Analysis |
|---|---|
| ![Pred vs Actual](docs/plots/pred_vs_actual_by_band.png) | ![Residuals](docs/plots/residual_analysis.png) |

| Top 20 Feature Importances |
|---|
| ![Feature Importance](docs/plots/feature_importance.png) |

---

## 🎬 System Demo

![System Demo](docs/gifs/system_demo.gif)

---

## 📁 Project Structure

```
house-price-prediction-mlops/
│
├── src/                                 # Core ML system
│   ├── config.py                        # Constants + price band thresholds + gate constants
│   ├── data_loader.py                   # Validation + imputation + 12-feature engineering
│   ├── preprocessing.py                 # Clipper + dual ColumnTransformer (clone fix)
│   ├── model_tuning.py                  # 15 model grids + tune_models (incl. MLP)
│   ├── metrics.py                       # RMSE, MAE, MAPE, RMSLE, R², PSI, valuation cost
│   ├── scoring_engine.py                # 4-tier valuation decision engine + business rules
│   ├── evaluation.py                    # Eval pipeline, residual plots, SHAP, model save
│   ├── leakage_check.py                 # Pre-training leakage detection
│   ├── model_card.py                    # Structured model card (JSON)
│   ├── model_loader.py                  # Champion load + 3-gate challenger comparison
│   └── training_pipeline.py             # Full 27-step orchestration
│
├── services/
│   └── prediction_service.py            # Feature prep + expm1 inverse + model inference
│
├── serving/
│   └── house_price_api.py               # FastAPI: /predict · /health · /model_info
│
├── monitoring/
│   └── monitoring_dashboard.py          # Streamlit real-time monitoring dashboard
│
├── simulation/
│   └── property_simulator.py            # 3-scenario property simulator
│
├── scripts/
│   ├── train_model.py                   # Entry point for training pipeline
│   ├── run_api.py                       # Launch FastAPI server
│   ├── run_dashboard.py                 # Launch Streamlit dashboard
│   └── run_simulation.py                # Run property simulation
│
├── tests/
│   └── test_pipeline_core.py            # 43 pytest unit tests (43/43 passing)
│
├── notebooks/
│   └── house_price_eda.ipynb            # 25-step professional EDA
│
├── house_models/                        # Model artifacts — all files pushed to GitHub
│   ├── house_model_CatBoost_v1.joblib   # Trained champion model
│   ├── latest_model.json                # Current champion registry
│   ├── model_card_CatBoost_v1.json      # Structured model card
│   ├── challenger_log.json              # Champion vs Challenger history
│   ├── model_experiment_results.csv     # All 15 models comparison table
│   ├── monitor_scores.csv               # Test set scores for monitoring
│   └── feature_drift_report.csv         # PSI drift scores per feature
│
├── data/
│   └── sample_ames_data                 # A representative balanced sample dataset is provided in quick testing
│
├── docs/
│   ├── architecture/
│   │   └── system_architecture.svg      # 5-layer system architecture diagram
│   ├── gifs/
│   │   └── system_demo.gif              # End-to-end demo recording
│   ├── plots/
│   │   ├── feature_importance.png
│   │   ├── pred_vs_actual_by_band.png
│   │   └── residual_analysis.png
│   ├── reports/
│   │   ├── models_summary_and_best_model.png
│   │   ├── challenger_evaluation.png
│   │   ├── simulation.png
│   │   └── test_coverage.png
│   └── screenshots/
│       ├── dashboard_full_ui.png
│       ├── model_performance_KPIs.png
│       ├── prediction_error_distribution_and_stats.png
│       ├── price_band_breakdown.png
│       ├── Feature_Drift_Report.png
│       ├── feature_drift.png
│       └── Recent_Predictions.png
│
├── logs/
│   └── prediction_logs.csv              # API prediction log (auto-created)
│
├── Dockerfile                           # API Docker image (multi-stage)
├── Dockerfile.dashboard                 # Streamlit Docker image
├── docker-compose.yml                   # API + Dashboard together
├── .dockerignore
├── .github/workflows/ci.yml             # GitHub Actions — pytest on every push
├── .gitignore
├── LICENSE                              # MIT License
├── README.md                            # This file
├── requirements.txt                     # Full dependencies
├── requirements_api.txt                 # API-only (Render deployment)
├── requirements_dashboard.txt           # Dashboard-only (Streamlit Cloud)
├── runtime.txt                          # Python version for Render
└── render.yaml                          # Render deployment config
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/narendrakalam2001/house-price-prediction-mlops.git
cd house-price-prediction-mlops
pip install -r requirements.txt
```

### 2. Download Dataset

Download the [Ames Housing dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset) → place `AmesHousing.csv` in `data/` (gitignored).

```
data/
└── sample_ames_data.csv

 A representative balanced sample dataset is provided in quick testing
```

### 3. Train Model

```bash
python scripts/train_model.py
```

Expected output:
```
INFO  Candidates found: gap<=0.08 cv_std<=0.03 R²>=0.87
INFO  Selected model: CatBoost
BEST MODEL DETAILED METRICS: CatBoost
  RMSE (log-space)   : 0.1264
  R²                 : 0.9053
  RMSE (USD)         : $20,128
  MAE (USD)          : $14,249
  MAPE               : 8.91%
  Top-10% accuracy   : 68.97%
INFO  CHAMPION vs CHALLENGER
      Champion  : CatBoost   RMSE=0.1264  R²=0.9053
      Challenger: CatBoost   RMSE=0.1264  R²=0.9053
❌ CHALLENGER REJECTED — champion 'CatBoost' retained
INFO  TRAINING COMPLETE  |  Best model: CatBoost
```

### 4. Start API

```bash
python scripts/run_api.py
# → http://localhost:8000/docs
```

### 5. Start Monitoring Dashboard

```bash
python scripts/run_dashboard.py
# → http://localhost:8501
```

### 6. Run Property Simulator

```bash
python scripts/run_simulation.py
```

### 7. Run Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
# 43 collected · 43 passed
```

---

## 🐳 Docker

```bash
# Build and start API + Dashboard
docker compose up --build

# API only
docker build -t house-price-api .
docker run -p 8000:8000 -v $(pwd)/house_models:/app/house_models house-price-api

# Dashboard only
docker build -f Dockerfile.dashboard -t house-price-dashboard .
docker run -p 8501:8501 -v $(pwd)/house_models:/app/house_models house-price-dashboard
```

| Service | URL |
|---|---|
| FastAPI + Swagger | `http://localhost:8000/docs` |
| Streamlit Dashboard | `http://localhost:8501` |

> **Note:** Train the model locally first (`python scripts/train_model.py`) so `house_models/` contains the trained artifacts before starting Docker.

---

## 🔌 API Reference

### POST /predict — Single Property Valuation

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "GrLivArea": 1500,
    "OverallQual": 7,
    "YearBuilt": 2000,
    "TotalBsmtSF": 900,
    "GarageCars": 2,
    "FullBath": 2,
    "Neighborhood": "CollgCr"
  }'
```

**Response:**
```json
{
  "predicted_price": 214500.0,
  "price_band": "MID_RANGE",
  "valuation_range_low": 193050.0,
  "valuation_range_high": 235950.0,
  "decision": "APPROVE",
  "rule_triggered": null,
  "latency_seconds": 0.031
}
```

### GET /health

```json
{"status": "running", "model_loaded": true}
```

### GET /model_info

```json
{
  "model_name": "house_model_CatBoost_v1.joblib",
  "metrics": {
    "rmse_log": 0.1264,
    "r2": 0.9053,
    "rmse_usd": 20128,
    "mape": 0.0891
  },
  "price_band_accuracy": {
    "AFFORDABLE": 0.928,
    "MID_RANGE": 0.8707,
    "PREMIUM": 0.766,
    "LUXURY": 0.75,
    "overall": 0.8767
  }
}
```

---

## 🧠 Technical Standards

| Component | Implementation |
|---|---|
| **Target Transform** | `log1p` on sale price, `expm1` inverse at inference |
| **Dual Preprocessors** | `preprocessor_scaled` (linear models) + `preprocessor_unscaled` (tree models) |
| **Engineered Features** | 12 features — quality-area interactions, age signals, neighborhood zones, garage ratios |
| **Models Tuned** | Ridge · Lasso · ElasticNet · HuberRegressor · SGDRegressor · KNN · DecisionTree · RandomForest · ExtraTrees · GradientBoosting · AdaBoost · XGBoost · LightGBM · **CatBoost** · MLP |
| **Selection Filter** | `train_test_gap ≤ 0.08` · `cv_std_rmse ≤ 0.03` · `R² ≥ 0.87` |
| **Champion-Challenger** | 3-gate: RMSE improvement ≥ 0.005 · R² ≥ 0.85 · Train-test gap ≤ 10% |
| **Explainability** | SHAP `TreeExplainer` — top feature: `qual_x_sqft` (importance = 24.59) |
| **Experiment Tracking** | MLflow — metrics · params · model artifact per run |
| **Model Card** | Structured JSON — metrics + valuation cost impact |
| **Leakage Detection** | Exact match · zero-variance skip · correlation guard |
| **Scoring Engine** | Hard + soft rules → APPROVE / FLAG_HIGH / FLAG_LOW / FLAG_DATA_ERROR |
| **CI/CD** | GitHub Actions — pytest on every push |
| **Deployment** | Render.com (FastAPI) + Streamlit Cloud (Dashboard) |

---

## 📊 All 15 Models — Comparison Table

Full evaluation run, sorted by `test_rmse_log` ascending:

| Model | Test RMSE (log) | Test R² | RMSE (USD) | MAE (USD) | MAPE | Top-10% Acc | Gen. Gap |
|---|---|---|---|---|---|---|---|
| **CatBoost** ⭐ | **0.1264** | **0.9053** | $20,128 | $14,249 | 8.91% | 68.97% | 0.0578 |
| Ridge | 0.1327 | 0.8955 | $22,243 | $16,193 | 9.79% | 68.97% | 0.0058 |
| ElasticNet | 0.1327 | 0.8955 | $22,037 | $16,063 | 9.78% | 75.86% | 0.0056 |
| GradientBoosting | 0.1329 | 0.8952 | $22,694 | $15,766 | 9.59% | 68.97% | 0.0400 |
| HuberRegressor | 0.1340 | 0.8936 | $22,557 | $16,487 | 9.97% | 68.97% | 0.0041 |
| XGBoost | 0.1353 | 0.8914 | $22,704 | $15,351 | 9.51% | 65.52% | 0.0507 |
| Lasso | 0.1364 | 0.8896 | $22,842 | $16,824 | 10.20% | 58.62% | 0.0049 |
| LightGBM | 0.1367 | 0.8892 | $23,147 | $15,995 | 9.81% | 68.97% | 0.0547 |
| ExtraTrees | 0.1409 | 0.8822 | $21,785 | $15,541 | 9.95% | 62.07% | 0.1380 |
| RandomForest | 0.1444 | 0.8763 | $22,854 | $16,138 | 10.19% | 68.97% | 0.0928 |
| KNN | 0.1545 | 0.8584 | $24,865 | $18,054 | 11.16% | 37.93% | 0.1516 |
| AdaBoost | 0.1653 | 0.8379 | $27,674 | $20,455 | 12.26% | 48.28% | 0.0230 |
| DecisionTree | 0.1809 | 0.8059 | $33,534 | $22,215 | 13.41% | 51.72% | 0.0596 |
| NeuralNet (MLP) | 0.2835 | 0.5233 | $58,219 | $36,703 | 20.82% | 31.03% | 0.0483 |
| SGDRegressor | 0.3292 | 0.3570 | $93,282 | $49,875 | 26.56% | 6.90% | 0.0170 |

> Selection rule: candidates filtered to `train_test_gap ≤ 0.08`, `cv_std_rmse ≤ 0.03`, `R² ≥ 0.87`,
> then lowest RMSE wins → **CatBoost** selected. Note ExtraTrees, KNN, and RandomForest had
> competitive raw RMSE but were excluded/deprioritized by the generalization-gap filter.
> Full comparison generated at training time in `house_models/model_experiment_results.csv`
> and visualised in `docs/reports/models_summary_and_best_model.png`.

---

## 💰 Valuation Cost Evaluation

Bank collateral cost model (equivalent to Credit Risk ECL):

| Event | Cost Model |
|---|---|
| Over-valuation | Bank lends above true LTV → collateral shortfall on default |
| Under-valuation | Bank lends less than it could → opportunity cost |

**Result on test set (292 properties):**

| Metric | Value |
|---|---|
| Over-valued Properties | `152` |
| Under-valued Properties | `140` |
| Mean Absolute Error | `$14,249` |
| Median Error | `$858` |
| Estimated Over-val Loss | `$86,347` |
| Opportunity Cost | `$32,035` |
| **Total Business Impact** | **`$118,382`** |

**Price band prediction accuracy** (bank LTV tier assignment):

| Band | Accuracy |
|---|---|
| AFFORDABLE | `92.80%` |
| MID_RANGE | `87.07%` |
| PREMIUM | `76.60%` |
| LUXURY | `75.00%` |
| **Overall** | **`87.67%`** |

---

## 🎯 4-Tier Valuation Decision Engine

Unlike plain regression (just output a number), this system uses a
**4-tier bank valuation decision engine**:

| Decision | Trigger |
|---|---|
| `APPROVE` | Prediction within normal bounds — bank can use value as-is |
| `FLAG_HIGH` | Predicted price > $800K — possible overvaluation |
| `FLAG_LOW` | Predicted price < $30K OR GrLivArea < 300 sqft — distressed or data error |
| `FLAG_DATA_ERROR` | Invalid YearBuilt (> 2025) or OverallQual (< 1) — reject input |

Rules are evaluated **before** ML — matching real bank underwriting systems.

**Real run — scoring engine decisions** (test set, `n=292`): `APPROVE = 292`

---

## 🏆 Champion vs Challenger System

Every new training run is compared against the production champion using **3 promotion gates**:

| Gate | Condition | Rationale |
|---|---|---|
| RMSE Improvement | Challenger log-RMSE must beat champion by ≥ 0.005 | Meaningful accuracy gain only |
| R² Threshold | Challenger R² must be ≥ 0.85 | Minimum variance explained |
| Generalization Gap | Train-test RMSE gap must be ≤ 10% | No overfitting |

**Real run example:**

```
CHAMPION vs CHALLENGER — House Price Model
  Champion  : CatBoost    RMSE=0.1264  R²=0.9053
  Challenger: CatBoost    RMSE=0.1264  R²=0.9053
❌ CHALLENGER REJECTED — champion 'CatBoost' retained
   Reason: Gates failed: RMSE improvement +0.0000 < 0.005
           (challenger RMSE=0.1264 vs champion=0.1264)
```

Results logged to `house_models/challenger_log.json` and visible in the dashboard with per-gate ✅/❌ status.

---

## 📈 Monitoring Dashboard — 5 Sections

| Section | What it shows |
|---|---|
| **1. Model Performance KPIs** | Median predicted price · auto-approve rate · MAPE |
| **2. Prediction Error Stats** | Error histogram with 10%/15% alert thresholds · percentiles |
| **3. Price Band Breakdown** | Count and share across AFFORDABLE/MID/PREMIUM/LUXURY |
| **4. PSI Drift** | Per-feature PSI with 🟢 OK / 🟡 MODERATE / 🔴 CRITICAL flags |
| **5. Recent Predictions** | Price band · decision · rule triggered per property |

---

## 🔬 Feature Importance & Drift (SHAP TreeExplainer)

Top features by CatBoost SHAP importance, with PSI drift (train vs test):

| Feature | Importance | PSI (train vs test) |
|---|---|---|
| `qual_x_sqft` | 24.5940 | — |
| `neighborhood_price_zone` | 7.8213 | — |
| `total_bathrooms` | 7.6667 | — |
| `quality_score` | 7.0266 | — |
| `total_sqft` | 6.0553 | — |
| `GrLivArea` | 5.7875 | 0.044262 |
| `house_age` | 4.3601 | 0.051604 |
| `qual_x_garage` | 4.0160 | — |
| `TotalBsmtSF` | 3.6352 | 0.054034 |
| `OverallQual` | 3.5542 | — |
| `1stFlrSF` | — | 0.091208 |
| `BsmtUnfSF` | — | 0.059247 |
| `LotArea` | — | 0.049778 |
| `bsmt_finish_ratio` | — | 0.045366 |
| `GarageArea` | — | 0.043741 |

> All PSI values are well below the `0.10` "stable" threshold — no significant train/test drift detected.

---

## 🧪 Test Coverage — 43/43 Passing

![Tests](docs/reports/test_coverage.png)

43 unit tests across 9 test classes:

| Class | Tests | What it covers |
|---|---|---|
| `TestClipper` | 6 | Shape, outlier clipping, feature name passthrough |
| `TestBuildPreprocessors` | 5 | 4-tuple return, clone fix (no shared state), dual preprocessors |
| `TestDetectFeatureTypes` | 3 | Ordinal, continuous, binary detection |
| `TestDetectLeakage` | 4 | Clean data, injected leakage, near-perfect corr |
| `TestRegressionMetrics` | 7 | RMSE, MAE, MAPE, RMSLE, R², residual normality |
| `TestPSI` | 3 | Stable dist, shifted dist, edge-based (not rank-based) |
| `TestTopKAccuracy` | 2 | Perfect model, random model |
| `TestScoringEngine` | 9 | All 4 decision tiers, price bands, rule triggers |
| `TestConfig` | 4 | Gate constants, PSI thresholds, band boundaries |

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## 🔬 12 Engineered Features

| Feature | Business Signal |
|---|---|
| `qual_x_sqft` | OverallQual × total_sqft — primary bank appraisal driver |
| `neighborhood_price_zone` | Neighborhood quartile zone (1–4) — collateral location tier |
| `total_bathrooms` | Full + 0.5×Half + Basement — amenity value |
| `quality_score` | OverallQual × OverallCond — composite condition rating |
| `total_sqft` | GrLivArea + TotalBsmtSF — total usable space |
| `house_age` | YrSold − YearBuilt — depreciation signal |
| `qual_x_garage` | OverallQual × GarageCars — garage value interaction |
| `remodel_age` | YrSold − YearRemodAdd — renovation recency |
| `bsmt_finish_ratio` | BsmtFinSF1 / TotalBsmtSF — basement utility ratio |
| `floor_area_ratio` | GrLivArea / LotArea — living efficiency |
| `is_peak_season` | Sold Apr–Aug — seasonal pricing signal |
| `total_porch` | Sum of all porch areas — outdoor living value |

---

## 🛡️ Ethical Considerations

- Model valuations must be reviewed by a qualified appraiser before final loan-approval decisions
- Regular fairness audits recommended — `neighborhood_price_zone` is a strong predictor and can
  encode historical location-based bias; monitor for disparate valuation across protected classes
- Not designed for: fully automated collateral decisions on `FLAG_*` properties without human review
- Trained on the Ames, Iowa market — re-validate thresholds and price bands before use in a
  different housing market or macroeconomic regime
- The 78.1% actual prediction-interval coverage (vs 90% target) means published ranges are
  narrower than nominal — communicate this uncertainty honestly to loan officers

---

## 👨‍💻 About

**Narendra Kalam** — MSc Computer Science (Gold Medalist — NASSCOM, Full Stack Data Science + AI)

> Building 30+ industry-level, end-to-end ML systems across all domains.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/narendra-kalam)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF?logo=kaggle)](https://www.kaggle.com/narendrakalam)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-green?logo=github)](https://narendrakalam2001.github.io)
[![Email](https://img.shields.io/badge/Email-Contact-red?logo=gmail)](mailto:kalamnarendra2001@gmail.com)

### Portfolio Projects

| # | Project | Domain | Champion Model | Key Metric |
|---|---|---|---|---|
| 1 | Credit Card Fraud Detection | BFSI / Fintech | ExtraTrees | F1 = 0.8962 · 284K transactions |
| 2 | Credit Risk Prediction | BFSI / Lending | LightGBM | F1 = 0.9741 · ROC-AUC = 0.9991 |
| 3 | Customer Churn Prediction | Telecom / BFSI | CatBoost | F1 = 0.634 · Recall = 0.7312 |
| 4 | **House Price Prediction** | **Real Estate** | **CatBoost** | **RMSE = $20,128 · R² = 0.9053** |
| 5 | Store Sales Forecasting | Retail / Supply Chain | LightGBM (Ensemble) | RMSLE = 0.3739 · R² = 0.9761 |
| 6 | Energy Demand Forecasting | Energy / Utilities | ElasticNet | RMSE = 712.04 MW · R² = 0.9759 |
| 7 | Stock Price & Risk Forecasting | Fintech / Capital Markets | Ridge | DirAcc = 53.44% · Sharpe = 0.80 |
| 8 | Resume Screener AI | HR Tech | LightGBM | F1 = 0.7608 · Top-3 = 0.9416 |
| 9 | ABSA Sentiment Analysis | E-Commerce / Banking | RidgeClassifier | Macro-F1 = 0.6212 · ROC-AUC = 0.823 |
| 10 | Fake News Detector | Media Tech / Gov Tech | XGBoost | F1 = 0.9993 · ROC = 1.0000 |
| 11 | BC5CDR Clinical NER | Biomedical NLP | BioBERT | F1 = 0.8847 · Chemical F1 = 0.9239 |
| 12 | News Topic Modeling | Media Analytics | LDA (Gensim) | Cv = 0.6225 · Diversity = 0.92 |
| 13 | Chest X-Ray Diagnosis | Healthcare AI | DenseNet121 | Mean AUC = 0.7864 · 14 classes |
| 14 | Real-Time Object Detection | Computer Vision / Retail-Security | YOLOv8s | mAP50-95 = 0.5341 · 32 FPS |
| 15 | Face Emotion Recognition | EdTech / Retail CX | CNN-from-scratch | Macro-F1 = 0.5950 · 7 classes |
| 16 | Customer Segmentation Engine | E-Commerce / BFSI | DBSCAN (Unsupervised) | Silhouette = 0.4056 |
| 17 | Market Basket Analysis (Instacart) | Retail / Quick-Commerce | Apriori | 68,820 rules · mean lift = 15.66 |
| 18 | E-Commerce / OTT Recommender | E-Commerce / Streaming | Hybrid (SVD + Content) | NDCG@10 = 0.0407 · 4 candidates |
| 19 | Hospital Readmission Prediction | Healthcare / Hospital Ops | ExtraTrees | F1 = 0.2702 · ROC-AUC = 0.6513 |
| 20 | HR Policy Intelligence Chatbot | HR Tech / Enterprise GenAI | Gemini 3.6 Flash + RAG | 30/30 tests · guardrail threshold=0.35 |
| 21 | Employee Attrition Prediction | HR Tech / People Analytics | NeuralNet (MLP) | F1 = 0.3902 · ROC-AUC = 0.6698 |
| 22 | ANN From Scratch — MNIST Digit Recognizer | Deep Learning Fundamentals | From-scratch ANN | Test Acc = 0.9740 · Macro F1 = 0.9739 |
| 23 | Insurance Premium Prediction | Insurance / Actuarial ML | RandomForest | RMSLE = 1.1586 · 1.2M real policies |
| 24 | Health Insurance Cross-Sell | Insurance / BFSI | ExtraTrees | ROC-AUC = 0.8404 · 67.8% calls saved |
| 25 | Ride Fare Price Prediction | Mobility / Ride-Hailing | LightGBM | RMSE = $3.81 · R² = 0.8419 · 55M rows |
| 26 | E-Commerce BI & SQL Analytics | Retail Analytics / BI | SQL + FastAPI + Streamlit | 40 tests passing · 100K orders |
| 27 | AgriSense AI | AgriTech | EfficientNetB3 | Accuracy = 98.44% · Macro-F1 = 0.9843 · 38 classes |
| 28 | AI Loan Underwriting Platform | BFSI / Fintech | XGBoost (credit + fraud) | Credit ROC-AUC = 0.858 · Fraud ROC-AUC = 0.955 · 242 tests |
| 29 | CineMatch Pro | Entertainment / Media Tech | Hybrid SVD + TF-IDF + SBERT · CLIP · RoBERTa | RMSE = 0.8005 · Sentiment Acc = 94.26% · 56K posters |
| 30 | DriveGuard AI | Computer Vision / Smart Cities | YOLOv8m + DeepSORT + Gemini RAG | mAP@0.5 = 0.680 · 31 API routes · 364 tests |
| 31 | MathVision AI | EdTech / Computer Vision | TrOCR-large + SymPy | CER = 0.138 · 350/350 symbolic solved |

---

## 📄 License

MIT License — see [LICENSE](LICENSE)