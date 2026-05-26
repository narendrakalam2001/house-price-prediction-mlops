# 🏠 House Price Prediction ML System

⭐ **If you find this project useful, consider giving it a star!**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Production-orange)
![Tests](https://img.shields.io/badge/Tests-43%20passing-brightgreen)
![MLflow](https://img.shields.io/badge/MLflow-Tracked-blue)
![CI](https://github.com/narendrakalam2001/house-price-prediction-mlops/actions/workflows/ci.yml/badge.svg)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

Production-grade end-to-end machine learning system for **property valuation and bank collateral assessment**
using the Ames Housing dataset. Features log-transform regression, a **4-tier valuation decision engine**,
Champion vs Challenger model promotion, SHAP explainability, PSI drift monitoring,
and a real-time FastAPI + Streamlit monitoring dashboard.

---

## 🚀 Project Overview

This project builds a complete **Bank-grade Automated Valuation Model (AVM)** that mirrors
how real banks assess property collateral before approving home loans:

- Automated ML training pipeline (**15 models**, hyperparameter tuning)
- Rich feature engineering — **12 engineered features** (quality-area interactions, age signals, neighborhood zones, garage ratios)
- Dual ColumnTransformer — scaled preprocessor for linear models, unscaled for tree models
- Log1p target transformation with expm1 inverse at inference
- **4-tier valuation decision engine** with hard + soft business rules
- **3-gate Champion vs Challenger** model promotion system (RMSE, R², Generalisation Gap)
- Valuation cost evaluation — over/under-valuation dollar impact (LTV-based)
- SHAP explainability (TreeExplainer / KernelExplainer)
- MLflow experiment tracking
- PSI drift monitoring with visual dashboard
- Leakage detection before training
- **43 pytest unit tests** — 43/43 passing
- Real-time FastAPI + Property Simulator (3 scenarios)
- Streamlit monitoring dashboard with real-time alerts
- Docker-ready (API + Dashboard)

---

## 💡 Why This Project Matters

When a customer applies for a **home loan**, the bank must assess the property's market value to:
- Set the **Loan-to-Value (LTV) ratio** — how much to lend relative to property value
- Assess **collateral adequacy** — can the bank recover losses if the borrower defaults?
- Assign **LTV tier** — AFFORDABLE / MID_RANGE / PREMIUM / LUXURY affects loan product and rate

This system enables **Automated Valuation (AVM)**, reducing reliance on costly human appraisers
while maintaining bank-grade accuracy and explainability.

---

## 🌐 Live Demo

🚀 **House Price API (Live)**
👉 [house-price-prediction-mlops.onrender.com](https://house-price-prediction-mlops-bam8.onrender.com)

📊 **Monitoring Dashboard (Live)**
👉 [house-price-prediction-mlops.streamlit.app](https://house-price-prediction-mlops-l9ybvbdwupbedch3edwigw.streamlit.app/)

📄 **API Docs (Swagger UI)**
👉 [house-price-prediction-mlops.onrender.com/docs](https://house-price-prediction-mlops-bam8.onrender.com/docs)

---

## 🎬 System Demo

![System Demo](docs/gifs/system_demo.gif)

---

## 🏗 System Architecture

![Architecture](docs/architecture/system_architecture.svg)

---

## 📈 Model Results

### Best Model — CatBoost

![Best Model & All Models Summary](docs/reports/models_summary_and_best_model.png)

| Metric | Value |
|--------|-------|
| **Best Model** | **CatBoost** |
| RMSE (log-space) | 0.1264 |
| R² | 0.9053 |
| RMSE (USD) | $20,128 |
| MAE (USD) | $14,249 |
| MAPE | 8.91% |
| RMSLE | 0.1264 |
| Top-10% Accuracy (±10%) | 68.97% |
| CV Mean RMSE | 0.1251 ± 0.0104 |
| Train-Test Gap | 0.0579 |

> *See `house_models/model_card_CatBoost_v1.json` for full metrics*

### Champion vs Challenger

![Challenger Evaluation](docs/reports/challenger_evaluation.png)

---

## 📈 Evaluation Plots

### Predicted vs Actual by Price Band

![Predicted vs Actual](docs/plots/pred_vs_actual_by_band.png)

### Residual Analysis

![Residual Analysis](docs/plots/residual_analysis.png)

### Top 20 Feature Importances

![Feature Importance](docs/plots/feature_importance.png)

---

## 📊 Monitoring Dashboard

Real-time monitoring dashboard built with **Streamlit**.

### 🖥️ Full Dashboard UI

Live property valuation + Champion vs Challenger + Model KPIs.

![Dashboard](docs/screenshots/dashboard_full_ui.png)

---

### 📈 Model Performance KPIs

Median predicted price, auto-approve rate, MAPE, price distribution and decision breakdown.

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

### PSI Drift Report

Per-feature PSI scores with 🟢 OK / 🟡 MODERATE / 🔴 CRITICAL thresholds.

![Drift Report](docs/screenshots/feature_drift_report.png)

### Feature Drift — Top 10 PSI Scores

![Feature Drift](docs/screenshots/feature_drift.png)

### Recent Predictions Log

Live prediction log with price band and decision columns.

![Recent Predictions](docs/screenshots/recent_predictions.png)

---

## 🧪 Test Coverage — 43/43 Passing

![Test Coverage](docs/reports/test_coverage.png)

43 unit tests across 9 test classes:

| Class | Tests | What it covers |
|-------|-------|----------------|
| `TestClipper` | 6 | Shape, outlier clipping, feature name passthrough |
| `TestBuildPreprocessors` | 5 | 4-tuple return, clone fix (no shared state), dual preprocessors |
| `TestDetectFeatureTypes` | 3 | Ordinal, continuous, binary detection |
| `TestDetectLeakage` | 4 | Clean data, injected leakage, near-perfect corr |
| `TestRegressionMetrics` | 7 | RMSE, MAE, MAPE, RMSLE, R², residual normality |
| `TestPSI` | 3 | Stable dist, shifted dist, edge-based (not rank-based) |
| `TestTopKAccuracy` | 2 | Perfect model, random model |
| `TestScoringEngine` | 9 | All 4 decision tiers, price bands, rule triggers |
| `TestConfig` | 4 | Gate constants, PSI thresholds, band boundaries |

---

## 🎯 4-Tier Valuation Decision Engine

Unlike plain regression (just output a number), this system uses a
**4-tier bank valuation decision engine**:

| Decision | Trigger |
|----------|---------|
| `APPROVE` | Prediction within normal bounds — bank can use value as-is |
| `FLAG_HIGH` | Predicted price > $800K — possible overvaluation |
| `FLAG_LOW` | Predicted price < $30K OR GrLivArea < 300 sqft — distressed or data error |
| `FLAG_DATA_ERROR` | Invalid YearBuilt (> 2025) or OverallQual (< 1) — reject input |

Rules are evaluated **before** ML — matching real bank underwriting systems.

---

## 🏆 Champion vs Challenger System

Every new training run is compared against the production champion using **3 promotion gates**:

| Gate | Condition | Rationale |
|------|-----------|-----------|
| RMSE Improvement | Challenger log-RMSE must beat champion by ≥ 0.005 | Meaningful accuracy gain only |
| R² Threshold | Challenger R² must be ≥ 0.85 | Minimum variance explained |
| Generalisation Gap | Train-test RMSE gap must be ≤ 10% | No overfitting |

> **Run 1:** CatBoost auto-promoted as first champion (RMSE=0.1264, R²=0.9053)
> **Subsequent runs:** Challenger rejected — no RMSE improvement over existing champion

Results logged to `house_models/challenger_log.json` and visible in dashboard with per-gate ✅/❌ status.

---

## 💰 Valuation Cost Evaluation

Bank collateral cost model (equivalent to Credit Risk ECL):

| Event | Cost Model |
|-------|-----------|
| Over-valuation (152 properties) | Bank lends above true LTV → collateral shortfall on default |
| Under-valuation (140 properties) | Bank lends less than it could → opportunity cost |

**Result on test set (292 properties):**

| Metric | Value |
|--------|-------|
| Mean Absolute Error | $14,249 |
| Median Error | $858 |
| Estimated Over-val Loss | $86,347 |
| Opportunity Cost | $32,035 |
| **Total Business Impact** | **$118,382** |

---

## 📊 All 15 Models Evaluated

| Category | Models |
|----------|--------|
| Scaled (linear/distance) | Ridge · Lasso · ElasticNet · HuberRegressor · SGDRegressor · KNN |
| Unscaled (tree-based) | DecisionTree · RandomForest · ExtraTrees · GradientBoosting · AdaBoost · XGBoost · LightGBM · CatBoost |
| Separate | MLP NeuralNet |

---

## 📈 Evaluation Metrics Used

| Metric | Description |
|--------|-------------|
| RMSE (log) | Primary selection metric — Kaggle Ames standard |
| R² | Variance explained — minimum 0.85 for production |
| MAE (USD) | Mean absolute dollar error — business communication |
| MAPE | Mean absolute % error — easy to explain to stakeholders |
| RMSLE | Robust to outliers — Kaggle competition metric |
| Top-10% Accuracy | % premium properties predicted within ±10% |
| Train-Test Gap | Generalisation check |
| CV Stability | 5-fold KFold variance |

---

## ⚙️ Engineered Features (12 total)

| Feature | Business Signal |
|---------|----------------|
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

## 🐳 Docker

Run the full system locally with Docker Compose:

```bash
# Build and start API + Dashboard
docker compose up --build

# API available at:   http://localhost:8000
# Dashboard at:       http://localhost:8501
# Swagger docs at:    http://localhost:8000/docs
```

Run services individually:

```bash
# API only
docker build -t house-price-api .
docker run -p 8000:8000 -v $(pwd)/house_models:/app/house_models house-price-api

# Dashboard only
docker build -f Dockerfile.dashboard -t house-price-dashboard .
docker run -p 8501:8501 -v $(pwd)/house_models:/app/house_models house-price-dashboard
```

> **Note:** Train the model locally first (`python scripts/train_model.py`) so `house_models/` contains trained artifacts before starting Docker.

---

## ⚙️ How to Run

### 1. Train Model

```bash
python scripts/train_model.py
```

### 2. Start API

```bash
python scripts/run_api.py
```

### 3. Run Property Simulator

```bash
python scripts/run_simulation.py
```

### 4. Start Monitoring Dashboard

```bash
python scripts/run_dashboard.py
```

---

## 🧪 Run Tests

```bash
# Run all 43 tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov-report=term-missing
```

---

## ⚡ Real-Time Prediction API

### Endpoint

```
POST /predict
```

### Example Request

```json
{
  "GrLivArea": 1500,
  "OverallQual": 7,
  "YearBuilt": 2000,
  "TotalBsmtSF": 900,
  "GarageCars": 2,
  "FullBath": 2,
  "Neighborhood": "CollgCr"
}
```

### Example Response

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

---

## 🔁 Property Simulator

```bash
python scripts/run_simulation.py
```

Supports **3 scenarios**:

| Scenario | Profile |
|----------|---------
| `random` | Mixed realistic properties across all neighborhoods |
| `budget` | Small area + low quality + older construction |
| `luxury` | Large area + top quality + recent build + premium neighborhood |

---

## 📂 Project Structure

```
house-price-prediction-mlops/
│
├── src/
│   ├── config.py              ← constants + price band thresholds + gate constants
│   ├── data_loader.py         ← validation + imputation + 12 feature engineering
│   ├── preprocessing.py       ← Clipper + dual ColumnTransformer (clone fix)
│   ├── model_tuning.py        ← 15 model grids + tune_models + MLP
│   ├── metrics.py             ← RMSE, MAE, MAPE, RMSLE, R², PSI, valuation cost
│   ├── scoring_engine.py      ← 4-tier valuation decision engine + business rules
│   ├── evaluation.py          ← eval pipeline, residual plots, SHAP, model save
│   ├── leakage_check.py       ← pre-training leakage detection
│   ├── model_card.py          ← build + save structured model card JSON
│   ├── model_loader.py        ← champion load + 3-gate challenger comparison
│   └── training_pipeline.py   ← full 27-step orchestration
│
├── services/
│   └── prediction_service.py  ← feature prep + expm1 inverse + model inference
│
├── serving/
│   └── house_price_api.py     ← FastAPI /predict /health /model_info
│
├── monitoring/
│   └── monitoring_dashboard.py← Streamlit real-time monitoring dashboard
│
├── simulation/
│   └── property_simulator.py  ← 3-scenario property simulator
│
├── scripts/
│   ├── train_model.py         ← entry point for training pipeline
│   ├── run_api.py             ← launch FastAPI server
│   ├── run_dashboard.py       ← launch Streamlit dashboard
│   └── run_simulation.py      ← run property simulation
│
├── tests/
│   └── test_pipeline_core.py  ← 43 pytest unit tests (43/43 passing)
│
├── house_models/
│   ├── house_model_CatBoost_v1.joblib   ← trained champion model
│   ├── latest_model.json                ← current champion registry
│   ├── model_card_CatBoost_v1.json      ← structured model card
│   ├── challenger_log.json              ← champion vs challenger history
│   ├── model_experiment_results.csv     ← all 15 models comparison table
│   ├── monitor_scores.csv               ← test set scores for monitoring
│   └── feature_drift_report.csv         ← PSI drift scores per feature
│
├── docs/
│   ├── architecture/
│   │   └── system_architecture.svg          ← 5-layer system architecture diagram
│   ├── gifs/
│   │   └── system_demo.gif                  ← end-to-end demo recording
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
├── notebooks/
│   └── house_price_eda.ipynb  ← 25-step professional EDA
│
├── data/
│   └── (AmesHousing.csv — download from Kaggle, gitignored)
│
├── logs/
│   └── prediction_logs.csv    ← API prediction log (auto-created)
│
├── Dockerfile                 ← API Docker image (multi-stage)
├── Dockerfile.dashboard       ← Streamlit Docker image
├── docker-compose.yml         ← API + Dashboard together
├── .dockerignore
├── .github/
│   └── workflows/
│       └── ci.yml             ← GitHub Actions — pytest only
├── requirements.txt           ← full dependencies
├── requirements_api.txt       ← API-only (Render deployment)
├── requirements_dashboard.txt ← dashboard-only (Streamlit Cloud)
├── runtime.txt                ← Python version for Render
├── render.yaml                ← Render deployment config
└── README.md
```

---

## 🛠 Tech Stack

Python · Scikit-Learn · XGBoost · LightGBM · CatBoost ·
FastAPI · Uvicorn · Streamlit · SHAP · MLflow · SciPy · Pytest ·
Pandas · NumPy · Seaborn · Matplotlib ·
Docker · GitHub Actions · Render · Streamlit Cloud

---

## 👤 Author

**Narendra Kalam**

Machine Learning & Data Science | MSc Computer Science | Gold Medalist NASSCOM

📧 kalamnarendra2001@gmail.com

🔗 [linkedin.com/in/narendra-kalam](https://www.linkedin.com/in/narendra-kalam)