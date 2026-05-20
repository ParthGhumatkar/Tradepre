"""
TradePre Configuration
Fill in your API keys and adjust parameters as needed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_DIR = Path(__file__).resolve().parent
ENV_PATH = _PROJECT_DIR / ".env"
load_dotenv(ENV_PATH)

# ─────────────────────────────────────────────
# API KEYS (use .env file or set directly)
# ─────────────────────────────────────────────
KITE_API_KEY = os.getenv("KITE_API_KEY", "your_kite_api_key")
KITE_API_SECRET = os.getenv("KITE_API_SECRET", "your_kite_api_secret")
KITE_ACCESS_TOKEN = os.getenv("KITE_ACCESS_TOKEN", "your_access_token")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your_openai_key")

# ─────────────────────────────────────────────
# STOCK CONFIG
# ─────────────────────────────────────────────
WATCH_SYMBOLS = ["AVALON", "KPITTECH"]
PRIMARY_SYMBOL = "AVALON"

# For backward compatibility
STOCK_SYMBOL = PRIMARY_SYMBOL
EXCHANGE = "NSE"
INSTRUMENT_TOKEN = None  # Will be looked up automatically if None
TRADING_SYMBOL = f"{EXCHANGE}:{STOCK_SYMBOL}"

# Kite instrument tokens (for fallback / reference)
AVALON_INSTRUMENT_TOKEN = 3854849
VIX_INSTRUMENT_TOKEN = 264969

# ─────────────────────────────────────────────
# KITE AUTH
# ─────────────────────────────────────────────
KITE_CALLBACK_PORT = 17380
KITE_CALLBACK_HOST = "127.0.0.1"
KITE_REDIRECT_URL = f"http://{KITE_CALLBACK_HOST}:{KITE_CALLBACK_PORT}/callback"
KITE_OAUTH_WAIT_SECONDS = 120

# ─────────────────────────────────────────────
# KITE DATA LIMITS & INTERVALS
# ─────────────────────────────────────────────
KITE_INTRADAY_DAYS_LIMIT = 60
KITE_INTRADAY_LOOKBACK_DAYS = 58
KITE_RECENT_DAYS_FETCH = 5
KITE_INTERVAL_DAILY = "day"
KITE_INTERVAL_5MIN = "5minute"
KITE_INTERVAL_1MIN = "minute"

# ─────────────────────────────────────────────
# MARKET STRUCTURE
# ─────────────────────────────────────────────
CANDLES_PER_SESSION = 75
LOOP_START_TIME = "09:20"
LOOP_END_TIME = "15:25"
EOD_REPORT_START = "15:30"
EOD_REPORT_END = "15:36"
DAILY_SIGNAL_HOUR = 8

# ─────────────────────────────────────────────
# DATA CONFIG
# ─────────────────────────────────────────────
YEARS_OF_DATA = 3
DATA_DIR = "data"
MODELS_DIR = "models"
LOGS_DIR = "logs"
OUTPUTS_DIR = "outputs"

# Per-stock path helpers
def get_raw_file(symbol: str) -> str:
    return f"{DATA_DIR}/{symbol}_raw_ohlcv.csv"

def get_raw_intraday_file(symbol: str) -> str:
    return f"{DATA_DIR}/{symbol}_raw_5min.csv"

def get_features_file(symbol: str) -> str:
    return f"{DATA_DIR}/{symbol}_features.csv"

def get_features_intraday_file(
    symbol: str
) -> str:
    return f"{DATA_DIR}/{symbol}_features_5min.csv"

def get_labeled_file(symbol: str) -> str:
    return f"{DATA_DIR}/{symbol}_labeled.csv"

def get_labeled_intraday_file(
    symbol: str
) -> str:
    return f"{DATA_DIR}/{symbol}_labeled_5min.csv"

def get_model_path(
    symbol: str, 
    model_name: str,
    intraday: bool = False
) -> str:
    suffix = "_5min" if intraday else ""
    return f"{MODELS_DIR}/{symbol}_{model_name}{suffix}.pkl"


def apply_symbol_context(symbol: str | None = None) -> str:
    """
    Point module-level paths at ``symbol`` (daily + intraday data/models).
    Returns the normalized symbol string.
    """
    sym = str(symbol or PRIMARY_SYMBOL).strip().upper()
    global STOCK_SYMBOL, TRADING_SYMBOL
    global RAW_DATA_FILE, FEATURES_FILE, LABELED_FILE
    global RAW_INTRADAY_FILE, FEATURES_INTRADAY_FILE, LABELED_INTRADAY_FILE
    global XGBOOST_MODEL_FILE, RANDOM_FOREST_MODEL_FILE, LOGISTIC_MODEL_FILE
    global SCALER_MODEL_FILE, FEATURE_COLS_MODEL_FILE
    global XGBOOST_MODEL_5MIN_FILE, RANDOM_FOREST_MODEL_5MIN_FILE
    global LOGISTIC_MODEL_5MIN_FILE, SCALER_MODEL_5MIN_FILE
    global FEATURE_COLS_MODEL_5MIN_FILE
    STOCK_SYMBOL = sym
    TRADING_SYMBOL = f"{EXCHANGE}:{sym}"
    RAW_DATA_FILE = get_raw_file(sym)
    FEATURES_FILE = get_features_file(sym)
    LABELED_FILE = get_labeled_file(sym)
    RAW_INTRADAY_FILE = get_raw_intraday_file(sym)
    FEATURES_INTRADAY_FILE = get_features_intraday_file(sym)
    LABELED_INTRADAY_FILE = get_labeled_intraday_file(sym)
    XGBOOST_MODEL_FILE = get_model_path(sym, "xgboost")
    RANDOM_FOREST_MODEL_FILE = get_model_path(sym, "random_forest")
    LOGISTIC_MODEL_FILE = get_model_path(sym, "logistic")
    SCALER_MODEL_FILE = get_model_path(sym, "scaler")
    FEATURE_COLS_MODEL_FILE = get_model_path(sym, "feature_cols")
    XGBOOST_MODEL_5MIN_FILE = get_model_path(sym, "xgboost", intraday=True)
    RANDOM_FOREST_MODEL_5MIN_FILE = get_model_path(sym, "random_forest", intraday=True)
    LOGISTIC_MODEL_5MIN_FILE = get_model_path(sym, "logistic", intraday=True)
    SCALER_MODEL_5MIN_FILE = get_model_path(sym, "scaler", intraday=True)
    FEATURE_COLS_MODEL_5MIN_FILE = get_model_path(sym, "feature_cols", intraday=True)
    return sym


def cli_symbol_from_argv(argv: list[str] | None = None) -> str | None:
    """Parse ``--symbol SYM`` or ``--symbol=SYM`` from CLI args."""
    import sys

    args = argv if argv is not None else sys.argv
    for i, arg in enumerate(args):
        if arg == "--symbol" and i + 1 < len(args):
            return str(args[i + 1]).strip().upper()
        if arg.startswith("--symbol="):
            return str(arg.split("=", 1)[1]).strip().upper()
    return None


# Legacy paths for PRIMARY_SYMBOL
RAW_DATA_FILE = get_raw_file(PRIMARY_SYMBOL)
FEATURES_FILE = get_features_file(PRIMARY_SYMBOL)
LABELED_FILE = get_labeled_file(PRIMARY_SYMBOL)

RAW_EXPORT_DEFAULT = f"{DATA_DIR}/raw_export.csv"
PREDICTIONS_JSONL = f"{LOGS_DIR}/predictions.jsonl"

# ─────────────────────────────────────────────
# INTRADAY (5-minute) — parallel to daily; use --intraday on scripts
# ─────────────────────────────────────────────
TIMEFRAME = KITE_INTERVAL_5MIN
CANDLES_PER_DAY = CANDLES_PER_SESSION
MARKET_OPEN = "09:15"
MARKET_CLOSE = "15:30"
MARKET_OPEN_TIME = MARKET_OPEN
MARKET_CLOSE_TIME = MARKET_CLOSE

# Prediction horizon — how many 5-min candles ahead to check label
# 6  = 30 minutes | 12 = 1 hour | 24 = 2 hours | 75 = full day
LABEL_HORIZON = 24

LEVEL_TOUCH_BUFFER = 0.001

RAW_INTRADAY_FILE = get_raw_intraday_file(PRIMARY_SYMBOL)
FEATURES_INTRADAY_FILE = get_features_intraday_file(PRIMARY_SYMBOL)
LABELED_INTRADAY_FILE = get_labeled_intraday_file(PRIMARY_SYMBOL)

WALK_FORWARD_FOLDS_INTRADAY = 4

XGBOOST_MODEL_5MIN_FILE = get_model_path(PRIMARY_SYMBOL, "xgboost", intraday=True)
RANDOM_FOREST_MODEL_5MIN_FILE = get_model_path(PRIMARY_SYMBOL, "random_forest", intraday=True)
LOGISTIC_MODEL_5MIN_FILE = get_model_path(PRIMARY_SYMBOL, "logistic", intraday=True)
SCALER_MODEL_5MIN_FILE = get_model_path(PRIMARY_SYMBOL, "scaler", intraday=True)
FEATURE_COLS_MODEL_5MIN_FILE = get_model_path(PRIMARY_SYMBOL, "feature_cols", intraday=True)

PREDICTIONS_5MIN_JSONL = f"{LOGS_DIR}/predictions_5min.jsonl"
VALIDATION_RESULTS_5MIN_JSON = f"{OUTPUTS_DIR}/validation_results_5min.json"
FEATURE_IMPORTANCE_5MIN_CSV = f"{OUTPUTS_DIR}/feature_importance_5min.csv"
BACKTEST_RESULTS_5MIN_CSV = f"{OUTPUTS_DIR}/backtest_results_5min.csv"
BACKTEST_SUMMARY_5MIN_JSON = f"{OUTPUTS_DIR}/backtest_summary_5min.json"

XGBOOST_MODEL_FILE = get_model_path(PRIMARY_SYMBOL, "xgboost")
RANDOM_FOREST_MODEL_FILE = get_model_path(PRIMARY_SYMBOL, "random_forest")
LOGISTIC_MODEL_FILE = get_model_path(PRIMARY_SYMBOL, "logistic")
SCALER_MODEL_FILE = get_model_path(PRIMARY_SYMBOL, "scaler")
FEATURE_COLS_MODEL_FILE = get_model_path(PRIMARY_SYMBOL, "feature_cols")

FEATURE_IMPORTANCE_CSV = f"{OUTPUTS_DIR}/feature_importance.csv"
VALIDATION_RESULTS_JSON = f"{OUTPUTS_DIR}/validation_results.json"
BACKTEST_RESULTS_CSV = f"{OUTPUTS_DIR}/backtest_results.csv"
BACKTEST_SUMMARY_JSON = f"{OUTPUTS_DIR}/backtest_summary.json"
LIVE_ACCURACY_CSV = f"{OUTPUTS_DIR}/live_accuracy.csv"

# ─────────────────────────────────────────────
# FEATURE ENGINEERING PARAMS
# ─────────────────────────────────────────────
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
EMA_SHORT = 9
EMA_MID = 20
EMA_LONG = 50
VOLUME_MA_PERIOD = 20
ATR_PERIOD = 14
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2

# ─────────────────────────────────────────────
# CPR (Central Pivot Range) — calculated daily
# ─────────────────────────────────────────────
# Pivot = (High + Low + Close) / 3
# BC (Bottom CPR) = (High + Low) / 2
# TC (Top CPR) = (Pivot - BC) + Pivot
# R1 = (2 * Pivot) - Low
# S1 = (2 * Pivot) - High

# ─────────────────────────────────────────────
# MODEL CONFIG
# ─────────────────────────────────────────────
WARMUP_ROWS = 200       # Rows to skip (indicator warmup)
TEST_SPLIT_DAYS = 60    # Last N days for walk-forward test
WALK_FORWARD_FOLDS = 5  # Number of walk-forward windows

# Model names (used in file paths and dicts)
MODEL_NAMES = ["xgboost", "random_forest", "logistic"]
MODEL_ARTIFACTS = ["xgboost", "random_forest", "logistic", "scaler", "feature_cols"]

# ─────────────────────────────────────────────
# PIPELINE / TRACKING THRESHOLDS
# ─────────────────────────────────────────────
INTRADAY_DATA_DAYS = KITE_INTRADAY_LOOKBACK_DAYS
MODEL_MAX_AGE_DAYS = 30
MIN_TRADES_FOR_ACCURACY = 20
ACCURACY_TRACKING_WINDOW = 20
CIRCUIT_BREAKER_LOSS_COUNT = 5
ACCURACY_DEGRADED_THRESHOLD = 0.55
ACCURACY_PAUSED_THRESHOLD = 0.50
RETRAIN_DATA_GAP_DAYS = 7
DRIFT_WARN_THRESHOLD = 10.0
DRIFT_PAUSED_THRESHOLD = 20.0

# ─────────────────────────────────────────────
# LATENCY THRESHOLDS (ms) — intraday loop
# ─────────────────────────────────────────────
LATENCY_KITE_MS = 1000.0
LATENCY_FEATURES_MS = 500.0
LATENCY_MODEL_MS = 200.0
LATENCY_OPENAI_MS = 6000.0
LATENCY_TOTAL_MS = 8000.0

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "eval_metric": "logloss",
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "random_state": 42,
}

# ─────────────────────────────────────────────
# PREDICTION THRESHOLDS
# ─────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.55    # Min probability to act
HIGH_CONFIDENCE = 0.65         # Strong signal threshold
ENSEMBLE_AGREEMENT_MIN = 3     # Unanimous only — 2-1 splits are NO_TRADE
STRONG_BULL_THRESHOLD = 0.60   # Above this = strong bullish
STRONG_BEAR_THRESHOLD = 0.40   # Below this = strong bearish

# ─────────────────────────────────────────────
# UI DIMENSIONS
# ─────────────────────────────────────────────
DETAIL_CHART_HEIGHT_PX = 380
DETAIL_CHART_WIDTH_PX = 1400
FEATURE_BOX_HEIGHT_PX = 280

# ─────────────────────────────────────────────
# OPENAI (LLM synthesis)
# ─────────────────────────────────────────────
OPENAI_MODEL = "gpt-4o"
