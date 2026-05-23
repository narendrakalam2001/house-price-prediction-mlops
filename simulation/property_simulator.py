# ============================================================
# PROPERTY SIMULATOR — House Price Prediction
# ============================================================
# Regression equivalent of applicant_simulator.py.
#
# Generates synthetic Ames Housing property records and sends
# them to the House Price Prediction API for live testing.
#
# 3 scenarios (replaces risky / safe / random):
#   random  — mixed realistic Ames properties (all price bands)
#   budget  — small, older, lower-quality homes
#             → expected band: AFFORDABLE / low MID_RANGE
#   luxury  — large, new, high-quality homes
#             → expected band: PREMIUM / LUXURY
#
# Key differences from credit risk applicant_simulator.py:
#   - generate_property() instead of generate_applicant()
#   - send_property()    instead of send_applicant()
#   - simulate_properties() instead of simulate_applications()
#   - Print: GrLivArea, OverallQual, YearBuilt → price + band
#   - API env var: HOUSE_PRICE_API_URL
#   - All 3 Ames neighborhoods sampled realistically
# ============================================================

import requests
import random
import time
import os

# ── API URL — local dev vs deployed ──────────────────────────
# For local use:   python scripts/run_simulation.py  (API must be on :8000)
# For production:  export HOUSE_PRICE_API_URL=https://your-render-url.onrender.com
API_URL = os.getenv(
    "HOUSE_PRICE_API_URL",
    "http://127.0.0.1:8000"
) + "/predict"

# ── Ames neighborhood pools by typical price tier ────────────
BUDGET_NEIGHBORHOODS  = [
    "MeadowV", "IDOTRR", "BrkSide", "OldTown",
    "Edwards", "Sawyer", "SWISU", "Blueste"
]
MID_NEIGHBORHOODS     = [
    "NAmes", "Mitchel", "SawyerW", "NWAmes",
    "Gilbert", "Blmngtn", "CollgCr", "Crawfor"
]
LUXURY_NEIGHBORHOODS  = [
    "NoRidge", "NridgHt", "StoneBr", "Veenker",
    "Timber", "Somerst", "ClearCr"
]

EXTERIOR_OPTIONS  = ["VinylSd", "HdBoard", "MetalSd", "Plywood",
                     "WdShing", "CemntBd", "BrkFace", "Stucco"]
FOUNDATION_OPTIONS = ["PConc", "CBlock", "BrkTil", "Wood", "Slab"]
BLDG_TYPES         = ["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"]
HOUSE_STYLES       = ["1Story", "2Story", "1.5Fin", "SFoyer", "SLvl"]


# ============================================================
# GENERATE SYNTHETIC PROPERTY
# ============================================================

def generate_property(scenario: str = "random") -> dict:
    """
    Generates a realistic Ames Housing property record.

    Scenarios
    ---------
    random  : mixed properties across all price bands
    budget  : small, older, lower-quality homes
    luxury  : large, new, high-quality homes

    Returns dict matching PropertyInput schema in house_price_api.py
    """

    if scenario == "budget":
        # ── Budget property ───────────────────────────────────
        # Small, older, low-quality → AFFORDABLE / low MID_RANGE
        year_built   = random.randint(1920, 1975)
        overall_qual = random.randint(2, 5)
        gr_liv_area  = random.randint(600, 1200)
        total_bsmt   = random.randint(0, 800)
        garage_cars  = random.choice([0, 1])
        return {
            "GrLivArea":    gr_liv_area,
            "TotalBsmtSF":  total_bsmt,
            "OverallQual":  overall_qual,
            "OverallCond":  random.randint(3, 6),
            "YearBuilt":    year_built,
            "YearRemodAdd": random.choice([year_built,
                                           year_built + random.randint(5, 20)]),
            "YrSold":       random.choice([2008, 2009, 2010]),
            "MoSold":       random.randint(1, 12),
            "GarageCars":   garage_cars,
            "GarageArea":   garage_cars * random.randint(200, 400),
            "GarageYrBlt":  year_built if garage_cars > 0 else None,
            "FullBath":     random.choice([1, 1, 2]),
            "HalfBath":     random.choice([0, 0, 1]),
            "BsmtFullBath": 0,
            "BsmtHalfBath": 0,
            "LotArea":      random.randint(4000, 9000),
            "LotFrontage":  random.uniform(40, 70),
            "Neighborhood": random.choice(BUDGET_NEIGHBORHOODS),
            "MSZoning":     random.choice(["RM", "RM", "RH"]),
            "TotRmsAbvGrd": random.randint(4, 7),
            "Fireplaces":   0,
            "BedroomAbvGr": random.randint(2, 4),
            "KitchenAbvGr": 1,
            "WoodDeckSF":   0.0,
            "OpenPorchSF":  random.uniform(0, 80),
            "EnclosedPorch":random.uniform(0, 100),
            "PoolArea":     0.0,
            "BsmtFinSF1":   random.uniform(0, 400),
            "BsmtFinSF2":   0.0,
            "BsmtUnfSF":    random.uniform(0, 400),
            "MasVnrArea":   0.0,
            "MasVnrType":   "None",
            "BldgType":     random.choice(["1Fam", "Duplex", "2fmCon"]),
            "HouseStyle":   random.choice(["1Story", "1.5Fin", "SFoyer"]),
            "Foundation":   random.choice(["CBlock", "BrkTil", "Slab"]),
            "RoofStyle":    "Gable",
            "Exterior1st":  random.choice(["MetalSd", "HdBoard", "Plywood"]),
            "SaleType":     "WD",
            "SaleCondition":"Normal",
            "ExterQual":    random.choice(["Fa", "TA"]),
            "ExterCond":    random.choice(["Fa", "TA"]),
            "KitchenQual":  random.choice(["Fa", "TA"]),
            "BsmtQual":     "TA" if total_bsmt > 0 else "None",
            "BsmtCond":     "TA" if total_bsmt > 0 else "None",
            "BsmtExposure": random.choice(["No", "Mn"]) if total_bsmt > 0 else "None",
            "BsmtFinType1": "Unf" if total_bsmt > 0 else "None",
            "HeatingQC":    "TA",
            "Electrical":   "SBrkr",
            "Functional":   "Typ",
            "GarageType":   "Detchd" if garage_cars > 0 else "None",
            "GarageFinish": "Unf" if garage_cars > 0 else "None",
            "GarageQual":   "TA" if garage_cars > 0 else "None",
            "GarageCond":   "TA" if garage_cars > 0 else "None",
            "Fence":        random.choice(["None", "MnWw", "GdWo"]),
            "FireplaceQu":  "None",
            "Utilities":    "AllPub",
            "Street":       "Pave",
            "Alley":        random.choice(["None", "Grvl"]),
            "LandContour":  "Lvl",
            "LotConfig":    "Inside",
            "LandSlope":    "Gtl",
            "Condition1":   random.choice(["Feedr", "Artery", "RRAe"]),
            "PavedDrive":   random.choice(["Y", "N", "P"]),
        }

    elif scenario == "luxury":
        # ── Luxury property ───────────────────────────────────
        # Large, new, high-quality → PREMIUM / LUXURY
        year_built   = random.randint(1995, 2009)
        overall_qual = random.randint(7, 10)
        gr_liv_area  = random.randint(2000, 4000)
        total_bsmt   = random.randint(1200, 3000)
        garage_cars  = random.choice([2, 3])
        return {
            "GrLivArea":    gr_liv_area,
            "TotalBsmtSF":  total_bsmt,
            "OverallQual":  overall_qual,
            "OverallCond":  random.randint(6, 9),
            "YearBuilt":    year_built,
            "YearRemodAdd": random.choice([year_built,
                                           min(year_built + random.randint(3, 10), 2010)]),
            "YrSold":       random.choice([2008, 2009, 2010]),
            "MoSold":       random.randint(1, 12),
            "GarageCars":   garage_cars,
            "GarageArea":   garage_cars * random.randint(350, 600),
            "GarageYrBlt":  year_built,
            "FullBath":     random.choice([2, 3]),
            "HalfBath":     random.choice([0, 1]),
            "BsmtFullBath": random.choice([0, 1]),
            "BsmtHalfBath": 0,
            "LotArea":      random.randint(10000, 40000),
            "LotFrontage":  random.uniform(80, 130),
            "Neighborhood": random.choice(LUXURY_NEIGHBORHOODS),
            "MSZoning":     "RL",
            "TotRmsAbvGrd": random.randint(8, 14),
            "Fireplaces":   random.choice([1, 2]),
            "BedroomAbvGr": random.randint(3, 5),
            "KitchenAbvGr": 1,
            "WoodDeckSF":   random.uniform(100, 500),
            "OpenPorchSF":  random.uniform(50, 200),
            "EnclosedPorch":0.0,
            "PoolArea":     random.choice([0.0, 0.0, 0.0, 512.0]),
            "BsmtFinSF1":   random.uniform(600, 1500),
            "BsmtFinSF2":   0.0,
            "BsmtUnfSF":    random.uniform(0, 400),
            "MasVnrArea":   random.uniform(100, 500),
            "MasVnrType":   random.choice(["BrkFace", "Stone"]),
            "BldgType":     "1Fam",
            "HouseStyle":   random.choice(["2Story", "1Story"]),
            "Foundation":   "PConc",
            "RoofStyle":    random.choice(["Hip", "Gable"]),
            "Exterior1st":  random.choice(["VinylSd", "CemntBd", "BrkFace"]),
            "SaleType":     "WD",
            "SaleCondition":"Normal",
            "ExterQual":    random.choice(["Gd", "Ex"]),
            "ExterCond":    "TA",
            "KitchenQual":  random.choice(["Gd", "Ex"]),
            "BsmtQual":     random.choice(["Gd", "Ex"]),
            "BsmtCond":     "TA",
            "BsmtExposure": random.choice(["Gd", "Av", "Mn"]),
            "BsmtFinType1": random.choice(["GLQ", "ALQ"]),
            "HeatingQC":    random.choice(["Gd", "Ex"]),
            "Electrical":   "SBrkr",
            "Functional":   "Typ",
            "GarageType":   random.choice(["Attchd", "BuiltIn"]),
            "GarageFinish": random.choice(["Fin", "RFn"]),
            "GarageQual":   "TA",
            "GarageCond":   "TA",
            "Fence":        "None",
            "FireplaceQu":  random.choice(["Gd", "Ex"]),
            "Utilities":    "AllPub",
            "Street":       "Pave",
            "Alley":        "None",
            "LandContour":  "Lvl",
            "LotConfig":    random.choice(["Inside", "Corner", "CulDSac"]),
            "LandSlope":    "Gtl",
            "Condition1":   "Norm",
            "PavedDrive":   "Y",
        }

    else:  # random — mixed realistic properties
        year_built   = random.randint(1940, 2008)
        overall_qual = random.randint(3, 9)
        gr_liv_area  = random.randint(700, 3000)
        total_bsmt   = random.randint(0, 2000)
        garage_cars  = random.choice([0, 1, 2, 2])
        neighborhood  = random.choice(
            BUDGET_NEIGHBORHOODS + MID_NEIGHBORHOODS + LUXURY_NEIGHBORHOODS
        )
        return {
            "GrLivArea":    gr_liv_area,
            "TotalBsmtSF":  total_bsmt,
            "OverallQual":  overall_qual,
            "OverallCond":  random.randint(3, 9),
            "YearBuilt":    year_built,
            "YearRemodAdd": random.choice([year_built,
                                           min(year_built + random.randint(5, 30), 2010)]),
            "YrSold":       random.choice([2006, 2007, 2008, 2009, 2010]),
            "MoSold":       random.randint(1, 12),
            "GarageCars":   garage_cars,
            "GarageArea":   garage_cars * random.randint(200, 550),
            "GarageYrBlt":  year_built if garage_cars > 0 else None,
            "FullBath":     random.choice([1, 1, 2, 2]),
            "HalfBath":     random.choice([0, 0, 1]),
            "BsmtFullBath": random.choice([0, 0, 1]),
            "BsmtHalfBath": 0,
            "LotArea":      random.randint(5000, 20000),
            "LotFrontage":  random.uniform(40, 110),
            "Neighborhood": neighborhood,
            "MSZoning":     random.choice(["RL", "RL", "RM", "FV"]),
            "TotRmsAbvGrd": random.randint(4, 11),
            "Fireplaces":   random.choice([0, 0, 1]),
            "BedroomAbvGr": random.randint(2, 5),
            "KitchenAbvGr": 1,
            "WoodDeckSF":   random.uniform(0, 300),
            "OpenPorchSF":  random.uniform(0, 150),
            "EnclosedPorch":random.uniform(0, 80),
            "PoolArea":     0.0,
            "BsmtFinSF1":   random.uniform(0, 800),
            "BsmtFinSF2":   0.0,
            "BsmtUnfSF":    random.uniform(0, 600),
            "MasVnrArea":   random.choice([0.0, 0.0, random.uniform(50, 300)]),
            "MasVnrType":   random.choice(["None", "None", "BrkFace", "Stone"]),
            "BldgType":     random.choice(BLDG_TYPES),
            "HouseStyle":   random.choice(HOUSE_STYLES),
            "Foundation":   random.choice(FOUNDATION_OPTIONS),
            "RoofStyle":    random.choice(["Gable", "Gable", "Hip"]),
            "Exterior1st":  random.choice(EXTERIOR_OPTIONS),
            "SaleType":     random.choice(["WD", "WD", "New", "COD"]),
            "SaleCondition":random.choice(["Normal", "Normal", "Partial", "Abnorml"]),
            "ExterQual":    random.choice(["Fa", "TA", "TA", "Gd"]),
            "ExterCond":    random.choice(["Fa", "TA", "TA"]),
            "KitchenQual":  random.choice(["Fa", "TA", "TA", "Gd"]),
            "BsmtQual":     random.choice(["TA", "Gd", "None"]) if total_bsmt > 0 else "None",
            "BsmtCond":     "TA" if total_bsmt > 0 else "None",
            "BsmtExposure": random.choice(["No", "Mn", "Av"]) if total_bsmt > 0 else "None",
            "BsmtFinType1": random.choice(["Unf", "ALQ", "GLQ"]) if total_bsmt > 0 else "None",
            "HeatingQC":    random.choice(["TA", "Gd", "Ex"]),
            "Electrical":   "SBrkr",
            "Functional":   "Typ",
            "GarageType":   random.choice(["Attchd", "Detchd", "None"]) if garage_cars > 0 else "None",
            "GarageFinish": random.choice(["Fin", "RFn", "Unf"]) if garage_cars > 0 else "None",
            "GarageQual":   "TA" if garage_cars > 0 else "None",
            "GarageCond":   "TA" if garage_cars > 0 else "None",
            "Fence":        random.choice(["None", "None", "MnPrv", "GdWo"]),
            "FireplaceQu":  random.choice(["None", "TA", "Gd"]),
            "Utilities":    "AllPub",
            "Street":       "Pave",
            "Alley":        random.choice(["None", "None", "Grvl"]),
            "LandContour":  random.choice(["Lvl", "Lvl", "Bnk", "Low"]),
            "LotConfig":    random.choice(["Inside", "Inside", "Corner", "CulDSac"]),
            "LandSlope":    random.choice(["Gtl", "Gtl", "Mod"]),
            "Condition1":   random.choice(["Norm", "Norm", "Feedr", "Artery"]),
            "PavedDrive":   random.choice(["Y", "Y", "P", "N"]),
        }


# ============================================================
# SEND TO API + PRINT RESULT
# ============================================================

def send_property(prop: dict, idx: int):
    """
    Sends one property to the API and prints the result.
    Regression equivalent of send_applicant().
    """
    try:
        response = requests.post(API_URL, json=prop, timeout=10)

        if response.status_code == 200:
            result = response.json()
            print(
                f"[{idx+1:>2}]  "
                f"Area={prop['GrLivArea']:>4.0f}sqft  "
                f"Qual={prop['OverallQual']}  "
                f"Yr={prop['YearBuilt']}  "
                f"Nbhd={prop['Neighborhood']:<10}  "
                f"→  price=${result['predicted_price']:>9,.0f}  "
                f"band={result['price_band']:<12}  "
                f"decision={result['decision']}"
            )
        elif response.status_code == 422:
            try:
                detail = response.json().get("detail", "validation error")
            except Exception:
                detail = response.text[:200]
            print(f"[{idx+1:>2}] API error: HTTP 422 — {detail}")
        else:
            print(f"[{idx+1:>2}] API error: HTTP {response.status_code}")

    except Exception as e:
        print(f"[{idx+1:>2}] Connection error: {e}")


# ============================================================
# RUN SIMULATION
# ============================================================

def simulate_properties(n: int = 20, scenario: str = "random"):
    """
    Simulates n property valuation requests.
    Regression equivalent of simulate_applications().

    Args
    ----
    n        : number of properties to simulate
    scenario : 'random' | 'budget' | 'luxury'
    """
    print(
        f"\nSimulating {n} properties  |  scenario={scenario}\n"
        + "-" * 70
    )

    for i in range(n):
        prop = generate_property(scenario)
        send_property(prop, i)
        time.sleep(0.5)

    print("-" * 70 + "\nSimulation complete")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    simulate_properties(20, scenario="random")