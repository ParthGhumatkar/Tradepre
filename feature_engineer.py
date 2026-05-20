"""
Step 2 — Feature Engineering
Converts raw OHLCV into meaningful signals for the ML model.
Each column answers: "what was the market telling us that day?"

Run after data_collector.py: python feature_engineer.py
Intraday: python feature_engineer.py --intraday
"""

import sys

import numpy as np
import pandas as pd
import ta

import config
from utils import calculate_pivot_levels, load_csv, save_csv, setup_logger

logger = setup_logger("feature_engineer")


def add_pivot_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate next-day pivot levels from today's HLC.
    These are the levels that WILL BE active tomorrow.
    Shifted so row N has the pivots calculated FROM day N-1.
    """
    pivots = df.apply(
        lambda row: calculate_pivot_levels(row["high"], row["low"], row["close"]),
        axis=1,
        result_type="expand",
    )

    # Shift forward — today's pivots were calculated from yesterday's candle
    for col in pivots.columns:
        df[col] = pivots[col].shift(1)

    logger.info("Added pivot levels (P, R1-R3, S1-S3, TC, BC, CPR width)")
    return df


def add_trend_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Moving averages, EMA, trend direction."""
    df["ema_9"] = ta.trend.ema_indicator(df["close"], window=config.EMA_SHORT)
    df["ema_20"] = ta.trend.ema_indicator(df["close"], window=config.EMA_MID)
    df["ema_50"] = ta.trend.ema_indicator(df["close"], window=config.EMA_LONG)

    df["above_ema9"] = (df["close"] > df["ema_9"]).astype(int)
    df["above_ema20"] = (df["close"] > df["ema_20"]).astype(int)
    df["above_ema50"] = (df["close"] > df["ema_50"]).astype(int)

    df["ema_alignment"] = df["above_ema9"] + df["above_ema20"] + df["above_ema50"]

    df["dist_from_ema20_pct"] = ((df["close"] - df["ema_20"]) / df["ema_20"]) * 100

    macd = ta.trend.MACD(
        df["close"],
        window_slow=config.MACD_SLOW,
        window_fast=config.MACD_FAST,
        window_sign=config.MACD_SIGNAL,
    )
    df["macd"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_histogram"] = macd.macd_diff()
    df["macd_bullish"] = (df["macd"] > df["macd_signal"]).astype(int)

    adx = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14)
    df["adx"] = adx.adx()

    logger.info("Added trend indicators (EMA, MACD, ADX)")
    return df


def add_momentum_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """RSI, Stochastic, momentum signals."""
    df["rsi"] = ta.momentum.rsi(df["close"], window=config.RSI_PERIOD)

    df["rsi_oversold"] = (df["rsi"] < 30).astype(int)
    df["rsi_overbought"] = (df["rsi"] > 70).astype(int)

    stoch = ta.momentum.StochasticOscillator(
        df["high"], df["low"], df["close"], window=14, smooth_window=3
    )
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    df["roc_5"] = ta.momentum.roc(df["close"], window=5)
    df["roc_10"] = ta.momentum.roc(df["close"], window=10)

    logger.info("Added momentum indicators (RSI, Stochastic, ROC)")
    return df


def add_volatility_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Bollinger Bands, ATR, volatility measures."""
    bb = ta.volatility.BollingerBands(
        df["close"], window=config.BOLLINGER_PERIOD, window_dev=config.BOLLINGER_STD
    )
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_width"] = ((df["bb_upper"] - df["bb_lower"]) / df["close"]) * 100
    df["bb_position"] = (df["close"] - df["bb_lower"]) / (
        df["bb_upper"] - df["bb_lower"]
    )

    df["atr"] = ta.volatility.average_true_range(
        df["high"], df["low"], df["close"], window=config.ATR_PERIOD
    )
    df["atr_pct"] = (df["atr"] / df["close"]) * 100

    logger.info("Added volatility indicators (Bollinger, ATR)")
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume analysis features."""
    df["volume_ma20"] = df["volume"].rolling(window=config.VOLUME_MA_PERIOD).mean()

    df["volume_ratio"] = df["volume"] / df["volume_ma20"]

    df["high_volume"] = (df["volume_ratio"] > 1.5).astype(int)

    df["obv"] = ta.volume.on_balance_volume(df["close"], df["volume"])
    df["obv_change"] = df["obv"].diff()

    logger.info("Added volume features")
    return df


def add_candle_features(df: pd.DataFrame) -> pd.DataFrame:
    """Candlestick-derived features."""
    df["body_pct"] = abs(df["close"] - df["open"]) / (df["high"] - df["low"] + 0.01) * 100

    real_body_top = df[["open", "close"]].max(axis=1)
    real_body_bottom = df[["open", "close"]].min(axis=1)
    full_range = df["high"] - df["low"] + 0.01

    df["upper_wick_pct"] = (df["high"] - real_body_top) / full_range * 100
    df["lower_wick_pct"] = (real_body_bottom - df["low"]) / full_range * 100

    df["gap_pct"] = ((df["open"] - df["close"].shift(1)) / df["close"].shift(1)) * 100

    df["bullish_candle"] = (df["close"] > df["open"]).astype(int)

    direction = df["bullish_candle"].replace(0, -1)
    groups = (direction != direction.shift()).cumsum()
    df["consecutive_candles"] = direction.groupby(groups).cumsum()

    logger.info("Added candle features (body, wicks, gaps, streaks)")
    return df


def add_price_position_features(df: pd.DataFrame) -> pd.DataFrame:
    """Where is price relative to its pivots and range?"""
    df["intraday_position"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 0.01)

    if "pivot" in df.columns:
        df["dist_from_pivot_pct"] = ((df["close"] - df["pivot"]) / df["pivot"]) * 100

        df["above_r1"] = (df["close"] > df["r1"]).astype(int)
        df["below_s1"] = (df["close"] < df["s1"]).astype(int)

    for n in [1, 3, 5, 10]:
        df[f"return_{n}d"] = df["close"].pct_change(n) * 100

    logger.info("Added price position features")
    return df


def add_day_features(df: pd.DataFrame) -> pd.DataFrame:
    """Day of week effects (Mon/Fri can behave differently)."""
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_monday"] = (df["day_of_week"] == 0).astype(int)
    df["is_friday"] = (df["day_of_week"] == 4).astype(int)

    logger.info("Added day-of-week features")
    return df


def engineer_features(
    input_file: str = None,
    output_file: str = None,
    symbol: str | None = None,
) -> pd.DataFrame:
    """
    Main pipeline: load raw data → add all features → save.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    input_file = input_file or config.RAW_DATA_FILE
    output_file = output_file or config.FEATURES_FILE

    logger.info(f"Loading raw data from {input_file}")
    df = load_csv(input_file)
    logger.info(f"Loaded {len(df)} rows")

    df = add_pivot_levels(df)
    df = add_trend_indicators(df)
    df = add_momentum_indicators(df)
    df = add_volatility_indicators(df)
    df = add_volume_features(df)
    df = add_candle_features(df)
    df = add_price_position_features(df)
    df = add_day_features(df)

    feature_cols = [
        c
        for c in df.columns
        if c not in ["date", "open", "high", "low", "close", "volume"]
    ]
    logger.info(f"Total features created: {len(feature_cols)}")

    save_csv(df, output_file)

    print(f"\n--- Feature Engineering Complete ---")
    print(f"Input rows:   {len(df)}")
    print(f"Features:     {len(feature_cols)}")
    print(f"Output:       {output_file}")
    print(f"\nFeature list:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")

    return df


def load_previous_day_ohlc(
    trade_date: pd.Timestamp,
    daily_df: pd.DataFrame
) -> dict | None:
    """
    Find the most recent trading day before trade_date in daily_df and return its
    OHLC as a dict with keys: high, low, close, date
    Skips weekends automatically since daily_df only contains trading days.
    Returns None if no prior day found.
    """
    prior = daily_df[
        daily_df["date"].dt.date 
        < trade_date.date()
    ]
    if prior.empty:
        return None
    last = prior.iloc[-1]
    return {
        "high": float(last["high"]),
        "low": float(last["low"]),
        "close": float(last["close"]),
        "date": last["date"]
    }


def _merge_same_day_cpr_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Per trade_date, aggregate 5-min bars to one synthetic daily HLC,
    compute pivot pack, merge back (same-day CPR proxy per spec).
    """
    df = df.copy()
    df["_td"] = pd.to_datetime(df["trade_date"]).dt.normalize()

    agg = df.groupby("_td", as_index=False).agg(
        _d_high=("high", "max"),
        _d_low=("low", "min"),
        _d_close=("close", "last"),
    )

    piv = agg.apply(
        lambda row: calculate_pivot_levels(
            row["_d_high"], row["_d_low"], row["_d_close"]
        ),
        axis=1,
        result_type="expand",
    )
    cpr = pd.concat([agg["_td"], piv], axis=1)
    cpr.rename(columns={"_td": "trade_date"}, inplace=True)

    out = df.merge(cpr, on="trade_date", how="left")
    out.drop(columns=["_td"], inplace=True, errors="ignore")
    logger.info("Merged same-day CPR pivot levels onto 5-min bars")
    return out


def _add_intraday_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """time_of_day, session, VWAP, dist_from_vwap_pct, candles_since_open."""
    df = df.copy()
    td = pd.to_datetime(df["trade_date"]).dt.normalize()
    market_open = td + pd.Timedelta(hours=9, minutes=15)
    dt = pd.to_datetime(df["date"])
    df["time_of_day"] = ((dt - market_open).dt.total_seconds() / 60.0).astype(int)

    tmin = dt.dt.hour * 60 + dt.dt.minute
    df["session"] = 3
    df.loc[tmin < 840, "session"] = 2
    df.loc[tmin < 720, "session"] = 1
    df.loc[tmin < 600, "session"] = 0

    tpv = df["close"] * df["volume"]
    cum_pv = tpv.groupby(df["trade_date"]).cumsum()
    cum_v = df["volume"].groupby(df["trade_date"]).cumsum()
    df["vwap"] = cum_pv / cum_v.replace(0, np.nan)
    df["dist_from_vwap_pct"] = ((df["close"] - df["vwap"]) / df["vwap"]) * 100

    df["candles_since_open"] = df.groupby("trade_date").cumcount()

    logger.info(
        "Added intraday features (time_of_day, session, vwap, "
        "dist_from_vwap_pct, candles_since_open)"
    )
    return df


def _add_intraday_level_distance_features(df: pd.DataFrame) -> pd.DataFrame:
    """Distance to R1, S1, pivot as percentage (explicit intraday columns)."""
    df = df.copy()
    df["dist_from_r1_pct"] = ((df["close"] - df["r1"]) / df["r1"]) * 100
    df["dist_from_s1_pct"] = ((df["close"] - df["s1"]) / df["s1"]) * 100
    df["dist_from_pivot_pct"] = ((df["close"] - df["pivot"]) / df["pivot"]) * 100
    logger.info("Added dist_from_r1_pct, dist_from_s1_pct, dist_from_pivot_pct")
    return df


def engineer_intraday_features(
    input_file: str | None = None,
    output_file: str | None = None,
    df: pd.DataFrame | None = None,
    symbol: str | None = None,
) -> pd.DataFrame:
    """
    5-minute feature pipeline. Daily engineer_features() is unchanged.
    If ``df`` is provided, it is used instead of loading ``input_file``.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    input_file = input_file or config.RAW_INTRADAY_FILE
    output_file = output_file or config.FEATURES_INTRADAY_FILE

    if df is None:
        logger.info("Loading intraday raw from %s", input_file)
        df = load_csv(input_file)
    else:
        df = df.copy()

    if df.empty:
        logger.warning("Empty intraday frame — nothing to engineer.")
        save_csv(df, output_file)
        return df

    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info("Loaded %s intraday rows", len(df))

    # Load daily OHLCV file for prior-day CPR
    try:
        daily_df = pd.read_csv(
            config.RAW_DATA_FILE,
            parse_dates=["date"]
        )
        daily_df.sort_values("date", inplace=True)
        logger.info("Loaded daily OHLCV for prior-day CPR calculation")
    except FileNotFoundError:
        logger.warning(
            "Daily OHLCV not found. "
            "Using same-day CPR proxy. "
            "Run data_collector.py first."
        )
        daily_df = None

    cpr_rows = []
    for trade_date, group in df.groupby(
        "trade_date"
    ):
        if daily_df is not None:
            prior = load_previous_day_ohlc(
                pd.Timestamp(trade_date),
                daily_df
            )
        else:
            prior = None

        if prior is not None:
            levels = calculate_pivot_levels(
                prior["high"],
                prior["low"],
                prior["close"]
            )
            source = "prior_day"
        else:
            # Fallback: same-day proxy
            # Log warning once per trade_date
            logger.debug(
                f"No prior day for {trade_date}"
                f" — using same-day CPR proxy"
            )
            levels = calculate_pivot_levels(
                float(group["high"].max()),
                float(group["low"].min()),
                float(group["close"].iloc[-1])
            )
            source = "same_day_proxy"

        for idx in group.index:
            cpr_rows.append({
                "idx": idx,
                "cpr_source": source,
                **levels
            })

    cpr_df = pd.DataFrame(cpr_rows
      ).set_index("idx")
    
    # Merge CPR levels onto 5-min bars
    for col in cpr_df.columns:
        if col != "cpr_source":
            df[col] = cpr_df[col]
    df["cpr_source"] = cpr_df["cpr_source"]
    
    logger.info("Added CPR levels from prior-day OHLC")

    df = add_trend_indicators(df)
    df = add_momentum_indicators(df)
    df = add_volatility_indicators(df)
    df = add_volume_features(df)
    df = add_candle_features(df)

    # Price vs pivots (uses merged pivot/r1/s1); adds intraday_position, returns, etc.
    df = add_price_position_features(df)
    df = add_day_features(df)

    df = _add_intraday_calendar_features(df)
    df = _add_intraday_level_distance_features(df)

    feature_cols = [
        c
        for c in df.columns
        if c not in ["date", "open", "high", "low", "close", "volume"]
    ]
    logger.info("Total intraday features created: %s", len(feature_cols))

    save_csv(df, output_file)

    print("\n--- Intraday Feature Engineering Complete ---")
    print(f"Input rows:   {len(df)}")
    print(f"Features:     {len(feature_cols)}")
    print(f"Output:       {output_file}")

    return df


if __name__ == "__main__":
    _sym = config.cli_symbol_from_argv()
    if _sym:
        config.apply_symbol_context(_sym)
    if "--intraday" in sys.argv:
        engineer_intraday_features(symbol=_sym)
    else:
        engineer_features(symbol=_sym)
