# ============================================================
# DATA LOADER + FEATURE ENGINEERING — House Price Prediction
# ============================================================
# Dataset : Ames Housing (AmesHousing.csv or train.csv from Kaggle)
# Target  : SalePrice (continuous, right-skewed → log1p transform)
# Domain  : Real Estate / Bank Property Valuation
# ============================================================

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ── Required columns (Ames Housing minimum) ──────────────────
REQUIRED_COLS = [
    "SalePrice", "GrLivArea", "OverallQual", "YearBuilt",
    "TotalBsmtSF", "GarageCars", "FullBath"
]

# ── Columns to drop (IDs, leaky, or near-constant) ───────────
DROP_COLS = ["Id", "PID", "Order"]

# ── High-cardinality or administrative columns ────────────────
HIGH_CARDINALITY_COLS = ["Condition2", "RoofMatl", "Exterior2nd",
                          "MiscFeature", "Alley", "PoolQC", "Fence"]

# ── Ordinal quality mappings ─────────────────────────────────
QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "NA": 0,
               "None": 0, None: 0}


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_input_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validates and cleans the Ames Housing dataset.
    Handles both Kaggle competition format (train.csv) and
    the original AmesHousing.csv format.
    """

    # ── Normalize column names ────────────────────────────────
    df = df.copy()

    # Handle AmesHousing.csv column name format (spaces)
    df.columns = df.columns.str.strip()

    # ── Drop ID / administrative columns ─────────────────────
    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            logger.info("Dropped column: %s", col)

    # ── Normalize 'SalePrice' column name ────────────────────
    # AmesHousing.csv may use 'SalePrice' or 'Sale Price'
    if "Sale Price" in df.columns and "SalePrice" not in df.columns:
        df.rename(columns={"Sale Price": "SalePrice"}, inplace=True)
    if "Gr Liv Area" in df.columns and "GrLivArea" not in df.columns:
        df.rename(columns={"Gr Liv Area": "GrLivArea"}, inplace=True)

    # ── Convert spaced column names (AmesHousing.csv) ────────
    df.columns = df.columns.str.replace(" ", "")

    # ── Check required columns ────────────────────────────────
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Target validation ─────────────────────────────────────
    if df["SalePrice"].isnull().any():
        raise ValueError("SalePrice contains null values — check data source")
    if (df["SalePrice"] <= 0).any():
        raise ValueError("SalePrice must be positive")

    # ── Remove extreme outliers per Ames Housing paper ────────
    # De Cock (2011) recommends removing GrLivArea > 4000 sqft outliers
    before = len(df)
    df = df[~((df["GrLivArea"] > 4000) & (df["SalePrice"] < 200_000))].copy()
    removed = before - len(df)
    if removed:
        logger.info("Removed %d outlier rows (GrLivArea > 4000 + low price)", removed)

    # ── Minimum size check ────────────────────────────────────
    if df.shape[0] < 100:
        raise ValueError("Dataset too small (< 100 rows)")

    # ── Deduplication ─────────────────────────────────────────
    before = len(df)
    df.drop_duplicates(ignore_index=True, inplace=True)
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d duplicate rows", dropped)

    # ── Log summary ───────────────────────────────────────────
    logger.info(
        "Data validation passed  |  shape=%s  |  price_median=%.0f  |  price_mean=%.0f",
        df.shape,
        df["SalePrice"].median(),
        df["SalePrice"].mean()
    )

    return df


# ============================================================
# MISSING VALUE IMPUTATION
# ============================================================

def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Domain-aware imputation for Ames Housing.

    Many 'NA' values in this dataset mean 'feature absent'
    (e.g. no garage, no basement) — not missing data.
    """
    df = df.copy()

    # ── NA = feature absent → encode as 0 / "None" ───────────
    fill_zero_cols = [
        "GarageYrBlt", "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
        "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath",
        "MasVnrArea", "WoodDeckSF", "OpenPorchSF",
        "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea"
    ]
    fill_none_cols = [
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "MasVnrType", "Electrical", "FireplaceQu",
        "PoolQC", "Fence", "MiscFeature", "Alley"
    ]

    for col in fill_zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    for col in fill_none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # ── LotFrontage — impute with neighborhood median ─────────
    if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )
        df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    # ── Remaining numeric nulls → median ─────────────────────
    num_cols = df.select_dtypes(include=np.number).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
            logger.info("Imputed %s with median", col)

    # ── Remaining categorical nulls → mode ───────────────────
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
            logger.info("Imputed %s with mode", col)

    return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Real-estate grade feature engineering for property valuation.
    All features map to real appraisal signals used by banks.

    Features mirror the 5 approaches in USPAP property appraisal:
        1. Size & space efficiency
        2. Age & condition
        3. Location & lot
        4. Amenities & quality
        5. Market timing
    """
    df = df.copy()

    # ── SAFE GETTER — returns Series even when column is absent ──
    # df.get(col, 0) returns int 0 when col not in df.
    # At API inference time, many optional Ames columns are absent.
    # This helper ensures we always get a fillable Series.
    def _get(col, default=0):
        val = df.get(col, None)
        if val is None or isinstance(val, (int, float)):
            return pd.Series(default, index=df.index, dtype=float)
        return val

    # ── 1. TOTAL SQUARE FOOTAGE (most important predictor) ────
    df["total_sqft"] = (
        _get("GrLivArea").fillna(0) +
        _get("TotalBsmtSF").fillna(0)
    )

    # Floor area ratio — living efficiency
    lot = _get("LotArea", 1).replace(0, 1)
    df["floor_area_ratio"] = _get("GrLivArea") / lot

    # Basement finished ratio
    bsmt_total = _get("TotalBsmtSF", 0).replace(0, 1)
    df["bsmt_finish_ratio"] = _get("BsmtFinSF1") / bsmt_total

    # ── 2. AGE & CONDITION ────────────────────────────────────
    yr_sold  = df.get("YrSold",    pd.Series(2010, index=df.index))
    yr_built = df.get("YearBuilt", pd.Series(1970, index=df.index))
    yr_remod = df.get("YearRemodAdd", yr_built)

    df["house_age"]   = (yr_sold - yr_built).clip(lower=0)
    df["remodel_age"] = (yr_sold - yr_remod).clip(lower=0)
    df["is_new"]      = (df["house_age"] <= 2).astype(int)
    df["was_remodeled"] = (yr_remod > yr_built).astype(int)

    # ── 3. QUALITY SCORE (key bank appraisal driver) ──────────
    overall_qual = df.get("OverallQual", pd.Series(5, index=df.index))
    overall_cond = df.get("OverallCond", pd.Series(5, index=df.index))
    df["quality_score"]    = overall_qual * overall_cond
    df["quality_per_sqft"] = overall_qual / df["total_sqft"].replace(0, 1) * 1000

    # ── 4. BATHROOMS (strong price driver) ───────────────────
    full_bath  = df.get("FullBath",     pd.Series(0, index=df.index))
    half_bath  = df.get("HalfBath",     pd.Series(0, index=df.index))
    bsmt_full  = df.get("BsmtFullBath", pd.Series(0, index=df.index))
    bsmt_half  = df.get("BsmtHalfBath", pd.Series(0, index=df.index))
    df["total_bathrooms"] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half

    # ── 5. GARAGE VALUE SIGNAL ────────────────────────────────
    df["has_garage"]  = (_get("GarageArea") > 0).astype(int)
    df["garage_area"] = _get("GarageArea").fillna(0)
    # Garage age
    garage_yr = df.get("GarageYrBlt", yr_built)
    if isinstance(garage_yr, (int, float)):
        garage_yr = pd.Series(garage_yr, index=df.index, dtype=float)
    garage_yr = garage_yr.fillna(yr_built)
    df["garage_age"] = (yr_sold - garage_yr).clip(lower=0)

    # ── 6. OUTDOOR & LOT FEATURES ─────────────────────────────
    df["has_pool"]    = (_get("PoolArea") > 0).astype(int)
    df["has_fence"]   = (df.get("Fence", "None") != "None").astype(int)
    df["total_porch"] = (
        _get("WoodDeckSF").fillna(0) +
        _get("OpenPorchSF").fillna(0) +
        _get("EnclosedPorch").fillna(0) +
        _get("3SsnPorch").fillna(0) +
        _get("ScreenPorch").fillna(0)
    )

    # ── 7. INTERACTION FEATURES ───────────────────────────────
    df["qual_x_sqft"]     = overall_qual * df["total_sqft"]
    df["qual_x_garage"]   = overall_qual * _get("GarageCars").fillna(0)
    df["age_x_condition"] = df["house_age"] * overall_cond

    # ── 8. MARKET TIMING ──────────────────────────────────────
    mo_sold = df.get("MoSold", pd.Series(6, index=df.index))
    df["sale_season"] = pd.cut(
        mo_sold,
        bins=[0, 3, 6, 9, 12],
        labels=[1, 2, 3, 4],
        include_lowest=True
    ).astype(float)
    df["is_peak_season"] = mo_sold.isin([4, 5, 6, 7, 8]).astype(int)

    # ── 9. KITCHEN & ROOMS ────────────────────────────────────
    tot_rms = df.get("TotRmsAbvGrd", pd.Series(6, index=df.index))
    df["rooms_per_sqft"]   = tot_rms / df.get("GrLivArea", pd.Series(1000, index=df.index)).replace(0, 1)
    df["has_fireplace"]    = (_get("Fireplaces") > 0).astype(int)
    df["kitchen_quality"]  = _get("KitchenAbvGr", 1)

    # ── 10. PRICE ZONE INDICATOR (neighborhood quartile) ──────
    # Banks use neighborhood as a primary collateral zone
    if "Neighborhood" in df.columns:
        if "SalePrice" in df.columns:
            nbhd_map = df.groupby("Neighborhood")["SalePrice"].transform("median")
            try:
                df["neighborhood_price_zone"] = pd.qcut(
                    nbhd_map, q=4, labels=[1, 2, 3, 4], duplicates="drop"
                ).astype(float).fillna(2)
            except ValueError:
                df["neighborhood_price_zone"] = 2.0
        else:
            # API inference: SalePrice absent — use static neighborhood map
            NBHD_ZONE_MAP = {
                "MeadowV": 1, "IDOTRR": 1, "BrDale": 1, "OldTown": 1, "Edwards": 1,
                "BrkSide": 1, "Sawyer": 1, "Blueste": 1, "SWISU": 1, "NPkVill": 1,
                "NAmes": 2, "Mitchel": 2, "SawyerW": 2, "NWAmes": 2, "Gilbert": 2,
                "Blmngtn": 2, "CollgCr": 2, "Crawfor": 2, "ClearCr": 2, "Landmrk": 2,
                "Somerst": 3, "Timber": 3, "Veenker": 3, "GrnHill": 3, "NoRidge": 4,
                "NridgHt": 4, "StoneBr": 4,
            }
            df["neighborhood_price_zone"] = (
                df["Neighborhood"].map(NBHD_ZONE_MAP).fillna(2).astype(float)
            )
    else:
        df["neighborhood_price_zone"] = 2.0
        
    # ── Drop high-cardinality / leaky / low-info cols ─────────
    drop_these = [c for c in HIGH_CARDINALITY_COLS if c in df.columns]
    if drop_these:
        df.drop(columns=drop_these, inplace=True)
        logger.info("Dropped high-cardinality cols: %s", drop_these)

    logger.info("Feature engineering done  |  total columns=%d", df.shape[1])

    return df


# ============================================================
# FEATURE TYPE DETECTION
# ============================================================

def detect_feature_types(df: pd.DataFrame, threshold: int = 15):
    """
    Auto-detect: ordinal / continuous / binary columns.
    Excludes target column 'SalePrice'.
    """
    ordinal_cols    = []
    continuous_cols = []
    binary_cols     = []

    for col in df.columns:
        if col == "SalePrice":
            continue

        dtype_name = df[col].dtype.name
        n_unique   = df[col].nunique(dropna=False)

        if dtype_name in ("object", "category", "bool"):
            ordinal_cols.append(col)

        elif np.issubdtype(df[col].dtype, np.number):
            if n_unique == 2:
                binary_cols.append(col)
            elif 3 <= n_unique <= threshold:
                ordinal_cols.append(col)
            else:
                continuous_cols.append(col)
        else:
            ordinal_cols.append(col)

    logger.info(
        "Feature types  |  ordinal=%d  continuous=%d  binary=%d",
        len(ordinal_cols), len(continuous_cols), len(binary_cols)
    )

    return ordinal_cols, continuous_cols, binary_cols