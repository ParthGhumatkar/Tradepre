"""
Shared utility functions for TradePre.
"""

import csv
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd

import config

logger = logging.getLogger(__name__)
if not logger.handlers:
    _utils_handler = logging.StreamHandler()
    _utils_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(_utils_handler)
    logger.setLevel(logging.INFO)


def setup_logger(name: str, log_file: str = None) -> logging.Logger:
    """Create a logger with console + optional file output."""
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    log.addHandler(ch)

    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        log.addHandler(fh)

    return log


def ensure_dirs():
    """Create project directories if they don't exist."""
    for d in [config.DATA_DIR, config.MODELS_DIR, config.LOGS_DIR, config.OUTPUTS_DIR]:
        os.makedirs(d, exist_ok=True)


def calculate_pivot_levels(high: float, low: float, close: float) -> dict:
    """
    Calculate Standard Pivot Point levels from previous day's HLC.
    Returns dict with pivot, r1, r2, r3, s1, s2, s3, tc, bc, cpr_width.
    """
    pivot = (high + low + close) / 3.0
    bc = (high + low) / 2.0
    tc = (pivot - bc) + pivot

    r1 = (2 * pivot) - low
    s1 = (2 * pivot) - high
    r2 = pivot + (high - low)
    s2 = pivot - (high - low)
    r3 = high + 2 * (pivot - low)
    s3 = low - 2 * (high - pivot)

    cpr_width = abs(tc - bc) / pivot * 100  # as percentage of pivot

    return {
        "pivot": round(pivot, 2),
        "tc": round(tc, 2),
        "bc": round(bc, 2),
        "r1": round(r1, 2),
        "r2": round(r2, 2),
        "r3": round(r3, 2),
        "s1": round(s1, 2),
        "s2": round(s2, 2),
        "s3": round(s3, 2),
        "cpr_width_pct": round(cpr_width, 4),
    }


def load_csv(filepath: str) -> pd.DataFrame:
    """Load CSV with date parsing."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def save_csv(df: pd.DataFrame, filepath: str):
    """Save DataFrame to CSV."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info("Saved %s rows to %s", len(df), filepath)


def _make_serializable(obj):
    """Recursively convert numpy types to native Python types."""
    import numpy as np
    if isinstance(obj, dict):
        return {
            k: _make_serializable(v)
            for k, v in obj.items()
        }
    elif isinstance(obj, list):
        return [
            _make_serializable(v)
            for v in obj
        ]
    elif isinstance(obj, (
        np.integer, np.int32, np.int64
    )):
        return int(obj)
    elif isinstance(obj, (
        np.floating, np.float32, np.float64
    )):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


HISTORY_CSV_FIELDS = [
    "id",
    "timestamp",
    "symbol",
    "signal",
    "confidence",
    "avg_prob",
    "votes",
    "r1",
    "s1",
    "pivot",
    "price_at_signal",
    "model_xgb",
    "model_rf",
    "model_lr",
    "openai_signal",
    "openai_reason",
    "outcome",
    "correct",
    "scored_at",
]


def _model_vote_label(block: dict | None) -> str:
    if not isinstance(block, dict):
        return ""
    pred = block.get("prediction")
    if pred == 1:
        return "BULLISH"
    if pred == 0:
        return "BEARISH"
    return ""


def save_to_history(prediction: dict) -> None:
    """Append one scored prediction row to outputs/prediction_history.csv."""
    path = Path(config.OUTPUTS_DIR) / "prediction_history.csv"
    path.parent.mkdir(parents=True, exist_ok=True)

    ens = prediction.get("ensemble") or {}
    ctx = prediction.get("context") or {}
    risk = prediction.get("risk") if isinstance(prediction.get("risk"), dict) else {}
    syn = prediction.get("claude_synthesis") or {}

    sig = ens.get("signal") or prediction.get("signal") or ""
    r1 = ctx.get("r1") or risk.get("target") or prediction.get("r1") or ""
    s1 = ctx.get("s1") or risk.get("stop") or prediction.get("s1") or ""
    pivot = ctx.get("pivot") or prediction.get("pivot") or ""
    price = (
        ctx.get("current_price")
        or prediction.get("price_at_signal")
        or risk.get("current_price")
        or ""
    )

    row = {
        "id": str(uuid.uuid4()),
        "timestamp": str(prediction.get("timestamp") or datetime.now().isoformat()),
        "symbol": str(prediction.get("symbol") or getattr(config, "STOCK_SYMBOL", "")),
        "signal": str(sig),
        "confidence": str(ens.get("confidence") or ""),
        "avg_prob": ens.get("avg_probability", ""),
        "votes": ens.get("bullish_votes", ""),
        "r1": r1,
        "s1": s1,
        "pivot": pivot,
        "price_at_signal": price,
        "model_xgb": _model_vote_label(prediction.get("xgboost")),
        "model_rf": _model_vote_label(prediction.get("random_forest")),
        "model_lr": _model_vote_label(prediction.get("logistic")),
        "openai_signal": str(syn.get("final_signal") or ""),
        "openai_reason": str(syn.get("reasoning") or "")[:100],
        "outcome": "",
        "correct": "",
        "scored_at": "",
    }

    file_exists = path.is_file() and path.stat().st_size > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_CSV_FIELDS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def log_prediction(prediction: dict, log_dir: str = None, log_basename: str = None):
    """Append a prediction dict as one JSON line to the log file."""
    log_dir = log_dir or config.LOGS_DIR
    os.makedirs(log_dir, exist_ok=True)

    name = log_basename or os.path.basename(config.PREDICTIONS_JSONL)
    log_file = os.path.join(log_dir, name)
    with open(log_file, "a") as f:
        f.write(
            json.dumps(_make_serializable(prediction))
            + "\n"
        )
    try:
        save_to_history(prediction)
    except Exception as ex:
        logger.warning("save_to_history failed: %s", ex)


def get_market_open_time() -> str:
    """Indian market opens at 09:15 IST."""
    return config.MARKET_OPEN


def is_trading_day(date: datetime = None) -> bool:
    """Basic check — weekday only. Add holiday list for production."""
    date = date or datetime.now()
    return date.weekday() < 5  # Mon-Fri


def calculate_signal_risk(
    signal: str,
    current_price: float,
    r1: float,
    s1: float,
    pivot: float,
    atr_pct: float
) -> dict:
    """
    Calculate risk metrics for a signal.
    All values are in price points.
    """
    if signal == "BULLISH":
        target = r1
        stop = s1
        potential_gain = target - current_price
        potential_loss = current_price - stop
    elif signal == "BEARISH":
        target = s1
        stop = r1
        potential_gain = current_price - target
        potential_loss = stop - current_price
    else:
        return {
            "signal": signal,
            "target": None,
            "stop": None,
            "risk_reward": None,
            "dist_to_target_pct": None,
            "dist_to_stop_pct": None,
            "quality": "NO_TRADE"
        }

    rr = (potential_gain / potential_loss 
          if potential_loss > 0 else 0)
    
    dist_target = (
        abs(target - current_price) 
        / current_price * 100
    )
    dist_stop = (
        abs(current_price - stop) 
        / current_price * 100
    )

    # Quality gate
    if rr >= 2.0 and dist_target <= atr_pct * 3:
        quality = "GOOD"
    elif rr >= 1.5:
        quality = "ACCEPTABLE"
    elif rr >= 1.0:
        quality = "MARGINAL"
    else:
        quality = "POOR"

    return {
        "signal": signal,
        "target": round(target, 2),
        "stop": round(stop, 2),
        "potential_gain_pts": round(
            potential_gain, 2),
        "potential_loss_pts": round(
            potential_loss, 2),
        "risk_reward": round(rr, 2),
        "dist_to_target_pct": round(
            dist_target, 4),
        "dist_to_stop_pct": round(
            dist_stop, 4),
        "quality": quality
    }
