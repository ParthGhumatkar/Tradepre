"""
Step 5 — Daily Predictor
Loads trained models and generates ensemble prediction for today.
Called by run_daily.py each morning.
"""

from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import config
from utils import calculate_signal_risk, setup_logger

logger = setup_logger("predictor")


def load_models(symbol: str | None = None):
    """Load all saved models and metadata."""
    if symbol:
        config.apply_symbol_context(symbol)
    models = {
        "xgboost": joblib.load(config.XGBOOST_MODEL_FILE),
        "random_forest": joblib.load(config.RANDOM_FOREST_MODEL_FILE),
        "logistic": joblib.load(config.LOGISTIC_MODEL_FILE),
    }
    scaler = joblib.load(config.SCALER_MODEL_FILE)
    feature_cols = joblib.load(config.FEATURE_COLS_MODEL_FILE)

    logger.info(f"Loaded 3 models with {len(feature_cols)} features")
    return models, scaler, feature_cols


def load_intraday_models(symbol: str | None = None):
    """Load 5-minute ensemble models and feature list."""
    if symbol:
        config.apply_symbol_context(symbol)
    models = {
        "xgboost": joblib.load(config.XGBOOST_MODEL_5MIN_FILE),
        "random_forest": joblib.load(config.RANDOM_FOREST_MODEL_5MIN_FILE),
        "logistic": joblib.load(config.LOGISTIC_MODEL_5MIN_FILE),
    }
    scaler = joblib.load(config.SCALER_MODEL_5MIN_FILE)
    feature_cols = joblib.load(config.FEATURE_COLS_MODEL_5MIN_FILE)
    logger.info("Loaded 5-min models with %s features", len(feature_cols))
    return models, scaler, feature_cols


def _to_float_array(arr):
    try:
        return np.array(arr, dtype=np.float64)
    except Exception:
        flat = []
        for v in np.array(arr).flat:
            try:
                flat.append(float(v))
            except (ValueError, TypeError):
                flat.append(0.0)
        return np.array(
            flat, dtype=np.float64
        ).reshape(arr.shape)


def predict_single_row(row: pd.Series, models: dict, scaler, feature_cols: list) -> dict:
    """
    Generate prediction from all 3 models for a single data row.
    Returns dict with individual and ensemble predictions.
    """
    X_base = _to_float_array(
        row[feature_cols].values.reshape(1, -1)
    )
    X_clean = np.nan_to_num(X_base, nan=0.0)

    xgb_proba = models["xgboost"]\
        .predict_proba(X_clean)[0][1]
    xgb_pred = int(xgb_proba >= 0.5)

    rf_proba = models["random_forest"]\
        .predict_proba(X_clean)[0][1]
    rf_pred = int(rf_proba >= 0.5)

    X_lr_scaled = scaler.transform(X_clean)
    lr_proba = models["logistic"]\
        .predict_proba(X_lr_scaled)[0][1]
    lr_pred = int(lr_proba >= 0.5)

    votes = [xgb_pred, rf_pred, lr_pred]
    bullish_votes = sum(votes)
    avg_proba = np.mean([xgb_proba, rf_proba, lr_proba])

    if bullish_votes == 3:
        ensemble_pred = 1
    elif bullish_votes == 0:
        ensemble_pred = 0
    else:
        ensemble_pred = -1

    all_agree = bullish_votes == 3 or bullish_votes == 0
    strong_prob = avg_proba >= config.STRONG_BULL_THRESHOLD or avg_proba <= config.STRONG_BEAR_THRESHOLD

    if all_agree and strong_prob:
        confidence = "HIGH"
    elif all_agree and not strong_prob:
        confidence = "MEDIUM"
    elif not all_agree and strong_prob:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    vix = row.get("vix_close")
    vix_val = (
        round(float(vix), 2) if pd.notna(vix) else None
    )

    result = {
        "date": str(row.get("date", datetime.now().date())),
        "symbol": config.STOCK_SYMBOL,
        "xgboost": {"prediction": xgb_pred, "probability": round(xgb_proba, 4)},
        "random_forest": {"prediction": rf_pred, "probability": round(rf_proba, 4)},
        "logistic": {"prediction": lr_pred, "probability": round(lr_proba, 4)},
        "ensemble": {
            "prediction": ensemble_pred,
            "bullish_votes": bullish_votes,
            "avg_probability": round(avg_proba, 4),
            "confidence": confidence,
            "signal": (
                "NO_TRADE"
                if ensemble_pred == -1
                else "BULLISH"
                if ensemble_pred == 1
                else "BEARISH"
            ),
        },
        "context": {
            "rsi": round(float(row.get("rsi", 0)), 2),
            "macd_histogram": round(float(row.get("macd_histogram", 0)), 4),
            "volume_ratio": round(float(row.get("volume_ratio", 0)), 2),
            "gap_pct": round(float(row.get("gap_pct", 0)), 2),
            "ema_alignment": int(row.get("ema_alignment", 0)),
            "adx": round(float(row.get("adx", 0)), 2),
            "bb_position": round(float(row.get("bb_position", 0)), 2),
            "atr_pct": round(float(row.get("atr_pct", 0)), 2),
            "cpr_width_pct": round(float(row.get("cpr_width_pct", 0)), 4),
            "vix_close": vix_val,
            "consecutive_candles": int(row.get("consecutive_candles", 0)),
            "dist_from_ema20_pct": round(float(row.get("dist_from_ema20_pct", 0)), 2),
        },
    }

    # Add risk metrics
    result["risk"] = calculate_signal_risk(
        signal=result["ensemble"]["signal"],
        current_price=float(row.get("close", 0)),
        r1=float(row.get("r1", 0)),
        s1=float(row.get("s1", 0)),
        pivot=float(row.get("pivot", 0)),
        atr_pct=float(row.get("atr_pct", 0))
    )
    
    # Risk quality gate: override to NO_TRADE if poor R:R and not HIGH confidence
    if result["risk"]["quality"] == "POOR" and confidence != "HIGH":
        result["risk_override"] = True
        result["risk_override_reason"] = "R:R below 1.0 with non-HIGH confidence"
        result["ensemble"]["signal"] = "NO_TRADE"
        result["ensemble"]["prediction"] = -1
    else:
        result["risk_override"] = False

    return result


def predict_latest(df: pd.DataFrame, symbol: str | None = None) -> dict:
    """
    Load models and predict on the latest row of the dataset.
    This is the main function called by run_daily.py
    """
    models, scaler, feature_cols = load_models(symbol=symbol)
    latest_row = df.iloc[-1]

    result = predict_single_row(latest_row, models, scaler, feature_cols)

    signal = result["ensemble"]["signal"]
    conf = result["ensemble"]["confidence"]
    avg_p = result["ensemble"]["avg_probability"]

    logger.info(
        f"Prediction for {result['date']}: {signal} "
        f"(confidence={conf}, avg_prob={avg_p:.4f}, "
        f"votes={result['ensemble']['bullish_votes']}/3)"
    )

    return result


def format_prediction_report(result: dict) -> str:
    """Format prediction result as readable text."""
    e = result["ensemble"]
    ctx = result["context"]
    xg = result["xgboost"]
    rf = result["random_forest"]
    lr = result["logistic"]
    xg_dir = "Bullish" if xg["prediction"] else "Bearish"
    rf_dir = "Bullish" if rf["prediction"] else "Bearish"
    lr_dir = "Bullish" if lr["prediction"] else "Bearish"

    lines = [
        f"{'='*50}",
        f"PREDICTION: {result['symbol']} — {result['date']}",
        f"{'='*50}",
        f"",
        f"Signal:     {e['signal']}",
        f"Confidence: {e['confidence']}",
        f"Avg Prob:   {e['avg_probability']:.4f}",
        f"Votes:      {e['bullish_votes']}/3 bullish",
        f"",
        f"Model Breakdown:",
        f"  XGBoost:         {xg_dir} ({xg['probability']:.4f})",
        f"  Random Forest:   {rf_dir} ({rf['probability']:.4f})",
        f"  Logistic:        {lr_dir} ({lr['probability']:.4f})",
        f"",
        f"Market Context:",
        f"  RSI:              {ctx['rsi']}",
        f"  MACD Histogram:   {ctx['macd_histogram']}",
        f"  Volume Ratio:     {ctx['volume_ratio']}x avg",
        f"  Gap:              {ctx['gap_pct']}%",
        f"  EMA Alignment:    {ctx['ema_alignment']}/3",
        f"  ADX:              {ctx['adx']}",
        f"  BB Position:      {ctx['bb_position']}",
        f"  ATR:              {ctx['atr_pct']}%",
        f"  CPR Width:        {ctx['cpr_width_pct']}%",
        f"  VIX:              {ctx['vix_close']}",
        f"  Streak:           {ctx['consecutive_candles']} candles",
        f"  Dist from EMA20:  {ctx['dist_from_ema20_pct']}%",
        f"{'='*50}",
    ]
    return "\n".join(lines)
