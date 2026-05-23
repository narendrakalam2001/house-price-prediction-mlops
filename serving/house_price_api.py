# ============================================================
# HOUSE PRICE PREDICTION API — FastAPI Serving
# ============================================================
# Regression equivalent of credit_risk_api.py.
#
# Key differences from credit risk version:
#   - Input schema    : PropertyInput (Ames Housing features)
#   - load_latest_model() returns (model,) not (model, threshold)
#   - /predict response: predicted_price + price_band +
#                        valuation_range_low/high + decision
#   - No threshold    : regression has no decision threshold
#   - Log records     : predicted_price, price_band, pct_error
#   - Title/desc      : House Price Prediction
#
# Same patterns kept:
#   - Startup model load with try/except
#   - /  /health  /model_info  /predict routes
#   - CSV prediction log (append mode)
#   - latency_seconds added to response
#   - logging.basicConfig
# ============================================================

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional
import pandas as pd
import numpy as np
import logging
import time
import os
import json

from src.model_loader             import load_latest_model
from services.prediction_service  import predict_property

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title       = "House Price Prediction API",
    description = (
        "Bank-grade property valuation API using the Ames Housing dataset. "
        "Returns predicted SalePrice, price band (AFFORDABLE / MID_RANGE / "
        "PREMIUM / LUXURY), valuation range, and decision "
        "(APPROVE / REVIEW / FLAG_HIGH / FLAG_LOW)."
    ),
    version = "1.0.0",
)

# ── Load champion model on startup ───────────────────────────
try:
    model = load_latest_model()
    logger.info("Champion model loaded successfully")
except Exception as e:
    logger.error("Model loading failed: %s", e)
    model = None


# ============================================================
# INPUT SCHEMA
# ============================================================

class PropertyInput(BaseModel):
    """
    Ames Housing property features for price prediction.
    All fields mirror the dataset columns used during training.
    Optional fields default to 0 / sensible values so the API
    works even when only core features are provided.
    """

    # ── Core size features (highest impact) ──────────────────
    GrLivArea:    float = Field(...,  description="Above-ground living area (sqft)")
    TotalBsmtSF:  float = Field(0.0, description="Total basement area (sqft)")

    # ── Quality & condition ───────────────────────────────────
    OverallQual:  int   = Field(...,  ge=1, le=10,
                                description="Overall material quality (1-10)")
    OverallCond:  int   = Field(5,    ge=1, le=9,
                                description="Overall condition (1-9)")

    # ── Age ───────────────────────────────────────────────────
    YearBuilt:    int   = Field(...,  ge=1872, le=2025,
                                description="Year house was built")
    YearRemodAdd: Optional[int] = Field(None, description="Year of last remodel (None if never)")
    YrSold:       int   = Field(2010, ge=2006, le=2010,
                                description="Year sold (2006-2010 for Ames dataset)")
    MoSold:       int   = Field(6,    ge=1,    le=12,
                                description="Month sold (1-12)")

    # ── Garage ────────────────────────────────────────────────
    GarageCars:   int   = Field(1,    ge=0, le=5,
                                description="Garage capacity (number of cars)")
    GarageArea:   float = Field(0.0,  description="Garage area (sqft)")
    GarageYrBlt:  Optional[int] = Field(None, description="Year garage was built")

    # ── Bathrooms ─────────────────────────────────────────────
    FullBath:     int   = Field(1,    ge=0, le=4,
                                description="Full bathrooms above ground")
    HalfBath:     int   = Field(0,    ge=0, le=2,
                                description="Half bathrooms above ground")
    BsmtFullBath: int   = Field(0,    ge=0, le=3,
                                description="Full bathrooms in basement")
    BsmtHalfBath: int   = Field(0,    ge=0, le=2,
                                description="Half bathrooms in basement")

    # ── Lot & location ────────────────────────────────────────
    LotArea:      float = Field(8000.0, description="Lot size (sqft)")
    LotFrontage:  float = Field(None,   description="Lot frontage (ft)")
    Neighborhood: str   = Field("NAmes", description="Ames neighborhood name")
    MSZoning:     str   = Field("RL",    description="Zoning classification")

    # ── Rooms ─────────────────────────────────────────────────
    TotRmsAbvGrd: int   = Field(6,    ge=1, le=15,
                                description="Total rooms above ground")
    Fireplaces:   int   = Field(0,    ge=0, le=4,
                                description="Number of fireplaces")
    BedroomAbvGr: int   = Field(3,    ge=0, le=8,
                                description="Bedrooms above ground")
    KitchenAbvGr: int   = Field(1,    ge=1, le=3,
                                description="Kitchens above ground")

    # ── Porch & outdoor ───────────────────────────────────────
    WoodDeckSF:    float = Field(0.0, description="Wood deck area (sqft)")
    OpenPorchSF:   float = Field(0.0, description="Open porch area (sqft)")
    EnclosedPorch: float = Field(0.0, description="Enclosed porch area (sqft)")
    PoolArea:      float = Field(0.0, description="Pool area (sqft)")

    # ── Basement detail ───────────────────────────────────────
    BsmtFinSF1:   float = Field(0.0, description="Basement finished area type 1 (sqft)")
    BsmtFinSF2:   float = Field(0.0, description="Basement finished area type 2 (sqft)")
    BsmtUnfSF:    float = Field(0.0, description="Basement unfinished area (sqft)")

    # ── Masonry ───────────────────────────────────────────────
    MasVnrArea:   float = Field(0.0, description="Masonry veneer area (sqft)")
    MasVnrType:   str   = Field("None", description="Masonry veneer type")

    # ── House type & style ────────────────────────────────────
    BldgType:     str   = Field("1Fam",  description="Building type")
    HouseStyle:   str   = Field("1Story", description="House style")
    Foundation:   str   = Field("PConc",  description="Foundation type")
    RoofStyle:    str   = Field("Gable",  description="Roof style")
    Exterior1st:  str   = Field("VinylSd", description="Exterior material")

    # ── Sale info ─────────────────────────────────────────────
    SaleType:     str   = Field("WD",    description="Sale type")
    SaleCondition:str   = Field("Normal", description="Sale condition")

    # ── Quality strings ───────────────────────────────────────
    ExterQual:    str   = Field("TA", description="External quality (Ex/Gd/TA/Fa/Po)")
    ExterCond:    str   = Field("TA", description="External condition")
    KitchenQual:  str   = Field("TA", description="Kitchen quality")
    BsmtQual:     str   = Field("None", description="Basement quality (None if no bsmt)")
    BsmtCond:     str   = Field("None", description="Basement condition")
    BsmtExposure: str   = Field("None", description="Basement exposure")
    BsmtFinType1: str   = Field("None", description="Basement finish type 1")
    HeatingQC:    str   = Field("TA",   description="Heating quality")
    Electrical:   str   = Field("SBrkr", description="Electrical system")
    Functional:   str   = Field("Typ",   description="Functionality rating")

    # ── Garage quality ────────────────────────────────────────
    GarageType:   str   = Field("None", description="Garage type (None if no garage)")
    GarageFinish: str   = Field("None", description="Garage interior finish")
    GarageQual:   str   = Field("None", description="Garage quality")
    GarageCond:   str   = Field("None", description="Garage condition")

    # ── Misc ──────────────────────────────────────────────────
    Fence:        str   = Field("None", description="Fence quality")
    FireplaceQu:  str   = Field("None", description="Fireplace quality")
    Utilities:    str   = Field("AllPub", description="Utilities available")
    Street:       str   = Field("Pave",   description="Road access type")
    Alley:        str   = Field("None",   description="Alley access type")
    LandContour:  str   = Field("Lvl",    description="Flatness of property")
    LotConfig:    str   = Field("Inside", description="Lot configuration")
    LandSlope:    str   = Field("Gtl",    description="Slope of property")
    Condition1:   str   = Field("Norm",   description="Proximity to main road/rail")
    PavedDrive:   str   = Field("Y",      description="Paved driveway")

    class Config:
        # Allow extra fields — forward-compat with new dataset versions
        extra = "allow"


# ============================================================
# ROUTES
# ============================================================

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is live 🏠",
        "docs":    "/docs",
        "health":  "/health",
        "model":   "/model_info",
    }


@app.get("/health")
def health():
    return {
        "status":       "running",
        "model_loaded": model is not None,
    }


@app.get("/model_info")
def model_info():
    """
    Returns current champion model metadata from registry.
    Includes RMSE, R², training date, price band config.
    """
    registry_path = "house_models/latest_model.json"
    if not os.path.exists(registry_path):
        return {"error": "Model registry not found — run train_model.py first"}

    with open(registry_path) as f:
        registry = json.load(f)

    # Also attach model card metrics if available
    card_path = registry.get("model_card_path", "")
    if card_path and os.path.exists(card_path):
        with open(card_path) as f:
            card = json.load(f)
        registry["metrics"]  = card.get("metrics", {})
        registry["model_name_friendly"] = card.get("model_name", "")
        registry["trained_at"]          = card.get("trained_at", "")

    return registry


# ── Prediction endpoint ───────────────────────────────────────

@app.post("/predict")
def predict(property_in: PropertyInput):
    """
    Predicts SalePrice for a given property.

    Returns:
        predicted_price      : USD
        price_band           : AFFORDABLE / MID_RANGE / PREMIUM / LUXURY
        valuation_range_low  : predicted_price × 0.90  (±10% band)
        valuation_range_high : predicted_price × 1.10
        decision             : APPROVE / REVIEW / FLAG_HIGH / FLAG_LOW / FLAG_DATA_ERROR
        rule_triggered       : rule name if a business rule fired, else null
        latency_seconds      : API response time
    """
    if model is None:
        return {
            "error":   "Model not loaded",
            "message": "Run scripts/train_model.py first, then restart the API"
        }

    start      = time.time()
    input_data = property_in.dict()

    # ── Handle None fields (Pydantic allows Optional) ─────────
    if input_data.get("YearRemodAdd") is None:
        input_data["YearRemodAdd"] = input_data.get("YearBuilt", 1970)
    if input_data.get("GarageYrBlt") is None:
        input_data["GarageYrBlt"] = input_data.get("YearBuilt", 1970)
    if input_data.get("LotFrontage") is None:
        input_data["LotFrontage"] = 65.0  # Ames median

    result = predict_property(model, input_data)

    # ── Log prediction ────────────────────────────────────────
    log_record = {
        "timestamp":         time.time(),
        "GrLivArea":         input_data.get("GrLivArea"),
        "OverallQual":       input_data.get("OverallQual"),
        "YearBuilt":         input_data.get("YearBuilt"),
        "Neighborhood":      input_data.get("Neighborhood"),
        "predicted_price":   result["predicted_price"],
        "price_band":        result["price_band"],
        "decision":          result["decision"],
        "rule_triggered":    result.get("rule_triggered"),
    }

    log_path = "logs/prediction_logs.csv"
    os.makedirs("logs", exist_ok=True)

    log_df = pd.DataFrame([log_record])
    if os.path.exists(log_path):
        log_df.to_csv(log_path, mode="a", header=False, index=False)
    else:
        log_df.to_csv(log_path, index=False)

    result["latency_seconds"] = round(time.time() - start, 4)

    return result
