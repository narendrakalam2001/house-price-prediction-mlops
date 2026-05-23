# ============================================================
# MODEL LOADER + CHALLENGER SYSTEM — House Price Prediction
# ============================================================
#
# CHALLENGER MODEL SYSTEM:
#   Real banks never blindly replace a production model.
#   They run a formal Champion vs Challenger comparison:
#
#   Champion   = current production model (latest_model.json)
#   Challenger = newly trained model (from training_pipeline)
#
#   Promotion logic — challenger promoted ONLY if ALL 3 gates pass:
#       1. RMSE improvement  → challenger log-RMSE must be
#                              <= champion log-RMSE − MIN_RMSE_IMPROVEMENT
#       2. R² threshold      → challenger R² >= MIN_R2_THRESHOLD
#       3. Generalisation gap → challenger train-test gap <=
#                               MAX_GENERALIZATION_GAP
#
#   If challenger loses → champion stays, challenger archived.
#   Full comparison saved to house_models/challenger_log.json
#
# Differences from credit risk model_loader.py:
#   - Gates: RMSE improvement + R² + gen_gap (not F1 + ROC-AUC + gap)
#   - No threshold field in registry (regression, no decision thr.)
#   - load_latest_model() returns (model,) not (model, threshold)
#   - _load_champion_metrics() reads rmse/r2 from model card
#   - run_challenger_comparison() args renamed accordingly
#   - _update_registry() removes threshold field
#
# Same patterns kept:
#   - model_card_path stored directly in registry (no brittle parsing)
#   - auto-promote when no champion exists
#   - _save_challenger_log() — appends to JSON array
#   - Full gates dict in result for dashboard display
# ============================================================

import os
import json
import joblib
import logging
import time

from src.config import (MODEL_DIR,
                         MIN_RMSE_IMPROVEMENT,
                         MIN_R2_THRESHOLD,
                         MAX_GENERALIZATION_GAP)

logger = logging.getLogger(__name__)

CHALLENGER_LOG = os.path.join(MODEL_DIR, "challenger_log.json")


# ============================================================
# LOAD LATEST (CHAMPION) MODEL
# ============================================================

def load_latest_model():
    """
    Reads house_models/latest_model.json → loads .joblib pipeline.

    Returns
    -------
    model : fitted sklearn Pipeline

    Note: no threshold returned (unlike credit risk version)
    because regression has no binary decision threshold.
    """
    registry_path = os.path.join(MODEL_DIR, "latest_model.json")

    if not os.path.exists(registry_path):
        raise FileNotFoundError(
            f"Model registry not found at {registry_path}. "
            f"Run scripts/train_model.py first."
        )

    with open(registry_path) as f:
        registry = json.load(f)

    model_path = os.path.join(MODEL_DIR, registry["model_name"])

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)

    logger.info("Champion model loaded: %s", model_path)

    return model


# ============================================================
# LOAD CHAMPION METRICS FROM MODEL CARD
# ============================================================

def _load_champion_metrics() -> dict:
    """
    Reads the current champion model card to get its metrics.
    Returns empty dict if no champion exists yet.

    FIX: reads model_card_path directly from registry —
    no brittle filename string parsing (same fix as credit risk).
    """
    registry_path = os.path.join(MODEL_DIR, "latest_model.json")

    if not os.path.exists(registry_path):
        return {}

    with open(registry_path) as f:
        registry = json.load(f)

    # Direct path — no string parsing needed
    card_path = registry.get("model_card_path", "")

    # Backward-compat fallback for old registries without model_card_path
    if not card_path:
        model_name = registry.get("model_name", "")
        parts      = model_name.replace("house_model_", "").replace(".joblib", "")
        card_path  = os.path.join(MODEL_DIR, f"model_card_{parts}.json")
        logger.warning(
            "model_card_path missing in registry — fallback: %s", card_path
        )

    if not os.path.exists(card_path):
        logger.warning("Champion model card not found: %s", card_path)
        return {}

    with open(card_path) as f:
        card = json.load(f)

    metrics = card.get("metrics", card)

    return {
        "model_name":     card.get("model_name", "unknown"),
        "rmse_log":       float(metrics.get("test_rmse_log",  9999)),
        "r2":             float(metrics.get("test_r2",         0.0)),
        "train_test_gap": float(metrics.get("train_test_gap",  9999)),
    }


# ============================================================
# CHALLENGER COMPARISON — CORE LOGIC
# ============================================================

def run_challenger_comparison(
    challenger_name:       str,
    challenger_rmse_log:   float,
    challenger_r2:         float,
    challenger_gap:        float,
    challenger_model_path: str,
    challenger_card_path:  str = "",
) -> dict:
    """
    Compares challenger vs current champion on 3 promotion gates.

    Gate 1 — RMSE improvement:
        challenger_rmse_log <= champion_rmse_log - MIN_RMSE_IMPROVEMENT
        (lower RMSE = better model)

    Gate 2 — R² quality:
        challenger_r2 >= MIN_R2_THRESHOLD  (default 0.85)

    Gate 3 — Generalisation:
        challenger_gap <= MAX_GENERALIZATION_GAP  (default 0.10)

    Args
    ----
    challenger_name        : model name e.g. 'LightGBM'
    challenger_rmse_log    : challenger test log-RMSE (lower is better)
    challenger_r2          : challenger test R²
    challenger_gap         : challenger train-test log-RMSE gap
    challenger_model_path  : path to challenger .joblib file
    challenger_card_path   : path to challenger model_card JSON

    Returns
    -------
    result dict with decision: 'PROMOTED' or 'REJECTED'
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    champion = _load_champion_metrics()

    # ── No champion → auto-promote first model ────────────────
    if not champion:
        logger.info("No champion found — challenger auto-promoted as first model")
        _update_registry(challenger_model_path, challenger_card_path)
        result = {
            "decision":             "PROMOTED",
            "reason":               "No existing champion — first model auto-promoted",
            "evaluated_at":         time.strftime("%Y-%m-%d %H:%M:%S"),
            "challenger_name":      challenger_name,
            "challenger_rmse_log":  round(challenger_rmse_log, 4),
            "challenger_r2":        round(challenger_r2,       4),
            "challenger_gap":       round(challenger_gap,      4),
            "champion_name":        None,
            "champion_rmse_log":    None,
            "champion_r2":          None,
        }
        _save_challenger_log(result)
        return result

    champion_rmse = champion.get("rmse_log",  9999)
    champion_r2   = champion.get("r2",         0.0)
    champion_name = champion.get("model_name", "unknown")

    logger.info("=" * 58)
    logger.info("CHAMPION vs CHALLENGER — House Price Model")
    logger.info("  Champion  : %-20s  RMSE=%.4f  R²=%.4f",
                champion_name, champion_rmse, champion_r2)
    logger.info("  Challenger: %-20s  RMSE=%.4f  R²=%.4f",
                challenger_name, challenger_rmse_log, challenger_r2)
    logger.info("=" * 58)

    # ── 3 Promotion gates ─────────────────────────────────────

    # Gate 1: RMSE must improve by at least MIN_RMSE_IMPROVEMENT
    # (lower log-RMSE = better, so challenger must be sufficiently lower)
    gate1_rmse = (
        (champion_rmse - challenger_rmse_log) >= MIN_RMSE_IMPROVEMENT
    )

    # Gate 2: R² must meet minimum quality threshold
    gate2_r2   = challenger_r2 >= MIN_R2_THRESHOLD

    # Gate 3: generalisation gap must be within acceptable range
    gate3_gap  = challenger_gap <= MAX_GENERALIZATION_GAP

    gates_passed = gate1_rmse and gate2_r2 and gate3_gap

    if gates_passed:
        decision = "PROMOTED"
        reason   = (
            f"Challenger beats champion: "
            f"RMSE {champion_rmse:.4f} → {challenger_rmse_log:.4f} "
            f"(improvement {champion_rmse - challenger_rmse_log:.4f})"
        )
        logger.info("✅ CHALLENGER PROMOTED → new champion: %s",
                    challenger_name)
        _update_registry(challenger_model_path, challenger_card_path)

    else:
        decision = "REJECTED"
        failed   = []

        if not gate1_rmse:
            improvement = champion_rmse - challenger_rmse_log
            failed.append(
                f"RMSE improvement {improvement:+.4f} < {MIN_RMSE_IMPROVEMENT} "
                f"(challenger RMSE={challenger_rmse_log:.4f} vs champion={champion_rmse:.4f})"
            )
        if not gate2_r2:
            failed.append(
                f"R² {challenger_r2:.4f} < {MIN_R2_THRESHOLD}"
            )
        if not gate3_gap:
            failed.append(
                f"train-test gap {challenger_gap:.4f} > {MAX_GENERALIZATION_GAP}"
            )

        reason = "Gates failed: " + " | ".join(failed)
        logger.info("❌ CHALLENGER REJECTED — champion '%s' retained",
                    champion_name)
        logger.info("   Reason: %s", reason)

    result = {
        "decision":            decision,
        "reason":              reason,
        "evaluated_at":        time.strftime("%Y-%m-%d %H:%M:%S"),
        "challenger_name":     challenger_name,
        "challenger_rmse_log": round(challenger_rmse_log, 4),
        "challenger_r2":       round(challenger_r2,       4),
        "challenger_gap":      round(challenger_gap,      4),
        "champion_name":       champion_name,
        "champion_rmse_log":   round(champion_rmse,       4),
        "champion_r2":         round(champion_r2,         4),
        "gates": {
            "rmse_improvement_passed": gate1_rmse,
            "r2_passed":               gate2_r2,
            "gap_passed":              gate3_gap,
        },
    }

    _save_challenger_log(result)
    return result


# ============================================================
# HELPERS
# ============================================================

def _update_registry(
    model_path:     str,
    model_card_path: str = ""
):
    """
    Updates latest_model.json with new champion details.

    FIX: model_card_path stored directly in registry —
    eliminates brittle filename string parsing that caused
    card lookup failures in the credit risk version.

    Note: no threshold field — regression has no decision threshold.
    """
    registry = {
        "model_name":      os.path.basename(model_path),
        "model_card_path": model_card_path or "",
    }
    with open(os.path.join(MODEL_DIR, "latest_model.json"), "w") as f:
        json.dump(registry, f, indent=2)
    logger.info("Registry updated → %s", registry["model_name"])


def _save_challenger_log(result: dict):
    """
    Appends challenger comparison result to challenger_log.json.
    Used by Streamlit dashboard Champion vs Challenger section.
    Same implementation as credit risk version.
    """
    history = []
    if os.path.exists(CHALLENGER_LOG):
        try:
            with open(CHALLENGER_LOG) as f:
                history = json.load(f)
        except Exception:
            history = []

    history.append(result)

    with open(CHALLENGER_LOG, "w") as f:
        json.dump(history, f, indent=2)

    logger.info("Challenger log saved → %s", CHALLENGER_LOG)
