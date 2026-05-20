"""
Step 1 — Raw Price Data Collection
Fetches OHLCV data from Kite Connect API for the configured stock.
Run this first: python data_collector.py
"""

import sys
from datetime import datetime, timedelta

import pandas as pd

import config
from kite_auth import get_kite_client
from utils import ensure_dirs, save_csv, setup_logger

logger = setup_logger("data_collector")


def find_instrument_token(kite, symbol: str, exchange: str) -> int:
    """Look up instrument token for a given symbol."""
    instruments = kite.instruments(exchange)
    for inst in instruments:
        if inst["tradingsymbol"] == symbol:
            logger.info(
                f"Found {symbol}: token={inst['instrument_token']}, "
                f"name={inst['name']}"
            )
            return inst["instrument_token"]

    raise ValueError(f"Symbol {symbol} not found on {exchange}")


def fetch_ohlcv(kite, instrument_token: int, from_date: str, to_date: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV data. Kite allows max 2000 candles per request
    for daily timeframe, so 3 years in one call is fine.
    """
    logger.info(f"Fetching data from {from_date} to {to_date}")

    records = kite.historical_data(
        instrument_token=instrument_token,
        from_date=from_date,
        to_date=to_date,
        interval=config.KITE_INTERVAL_DAILY,
    )

    df = pd.DataFrame(records)
    # Kite returns datetime with timezone — normalize to date
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

    logger.info(f"Fetched {len(df)} daily candles")
    return df


def fetch_intraday_ohlcv(
    kite, instrument_token: int, from_date: str, to_date: str
) -> pd.DataFrame:
    """Fetch 5-minute OHLCV (Kite interval name: 5minute)."""
    logger.info(
        "Fetching 5-minute data from %s to %s (interval=%s)",
        from_date,
        to_date,
        config.TIMEFRAME,
    )
    records = kite.historical_data(
        instrument_token=instrument_token,
        from_date=from_date,
        to_date=to_date,
        interval=config.TIMEFRAME,
    )
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    logger.info("Fetched %s 5-minute candles (pre-filter)", len(df))
    return df


def _filter_market_hours_5min(df: pd.DataFrame) -> pd.DataFrame:
    """Keep candles whose bar time is within NSE cash session (open timestamps)."""
    if df.empty:
        return df
    t_open = datetime.strptime(config.MARKET_OPEN, "%H:%M").time()
    t_last_open = datetime.strptime(config.LOOP_END_TIME, "%H:%M").time()
    tt = pd.to_datetime(df["date"]).dt.time
    mask = (tt >= t_open) & (tt <= t_last_open)
    return df.loc[mask].copy()


def collect_intraday_data(symbol: str | None = None):
    """
    Fetch last ~60 days of 5-minute OHLCV, session-filtered, save to RAW_INTRADAY_FILE.
    Daily collector (collect_data) is unchanged.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    ensure_dirs()
    kite = get_kite_client()

    token = config.INSTRUMENT_TOKEN
    if token is None:
        token = find_instrument_token(kite, config.STOCK_SYMBOL, config.EXCHANGE)

    to_dt = datetime.now()
    to_date = to_dt.strftime("%Y-%m-%d")
    from_dt = to_dt - timedelta(days=config.KITE_INTRADAY_LOOKBACK_DAYS)
    from_date = from_dt.strftime("%Y-%m-%d")

    df = fetch_intraday_ohlcv(kite, token, from_date, to_date)
    if df.empty:
        logger.warning("No intraday rows returned from Kite.")
        save_csv(df, config.RAW_INTRADAY_FILE)
        print("\n--- Intraday Data Summary ---")
        print("No rows fetched.")
        return df

    df = _filter_market_hours_5min(df)
    df["trade_date"] = pd.to_datetime(df["date"]).dt.normalize()
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    save_csv(df, config.RAW_INTRADAY_FILE)
    logger.info("Intraday raw saved to %s", config.RAW_INTRADAY_FILE)

    n = len(df)
    dmin, dmax = df["date"].min(), df["date"].max()
    per_day = df.groupby("trade_date").size()
    avg_candles = float(per_day.mean()) if len(per_day) else 0.0

    print("\n--- Intraday Data Summary ---")
    print(f"Symbol:              {config.STOCK_SYMBOL}")
    print(f"Total candles:       {n}")
    print(f"Datetime range:      {dmin} → {dmax}")
    print(f"Avg candles / day:   {avg_candles:.1f} (expect ~{config.CANDLES_PER_DAY})")
    print(f"Saved to:            {config.RAW_INTRADAY_FILE}")
    return df


def fetch_vix_data(kite, from_date: str, to_date: str) -> pd.DataFrame:
    """
    Fetch India VIX data. Token for INDIA VIX on NSE is config.VIX_INSTRUMENT_TOKEN.
    If this fails, VIX will be added manually later.
    """
    VIX_TOKEN = config.VIX_INSTRUMENT_TOKEN
    try:
        records = kite.historical_data(
            instrument_token=VIX_TOKEN,
            from_date=from_date,
            to_date=to_date,
            interval=config.KITE_INTERVAL_DAILY,
        )
        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df[["date", "close"]].rename(columns={"close": "vix_close"})
        logger.info(f"Fetched {len(df)} VIX records")
        return df
    except Exception as e:
        logger.warning(f"Could not fetch VIX data: {e}")
        logger.warning("VIX column will be empty — add manually or skip")
        return pd.DataFrame(columns=["date", "vix_close"])


def collect_data(symbol: str | None = None):
    """Main collection pipeline."""
    if symbol:
        config.apply_symbol_context(symbol)
    ensure_dirs()

    kite = get_kite_client()

    token = config.INSTRUMENT_TOKEN
    if token is None:
        token = find_instrument_token(kite, config.STOCK_SYMBOL, config.EXCHANGE)

    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=config.YEARS_OF_DATA * 365)).strftime(
        "%Y-%m-%d"
    )

    df = fetch_ohlcv(kite, token, from_date, to_date)

    vix_df = fetch_vix_data(kite, from_date, to_date)
    if not vix_df.empty:
        df["date_only"] = df["date"].dt.date
        vix_df["date_only"] = vix_df["date"].dt.date
        df = df.merge(vix_df[["date_only", "vix_close"]], on="date_only", how="left")
        df.drop(columns=["date_only"], inplace=True)
    else:
        df["vix_close"] = None

    save_csv(df, config.RAW_DATA_FILE)
    logger.info(f"Raw data saved to {config.RAW_DATA_FILE}")

    print("\n--- Data Summary ---")
    print(f"Symbol:     {config.STOCK_SYMBOL}")
    print(f"Rows:       {len(df)}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Columns:    {list(df.columns)}")
    print(f"Saved to:   {config.RAW_DATA_FILE}")

    return df


def load_from_csv(filepath: str) -> pd.DataFrame:
    """
    If you already have OHLCV data exported from Kite/Chartink/TradingView,
    load it here. Expected columns: date, open, high, low, close, volume
    """
    df = pd.read_csv(filepath, parse_dates=["date"])
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Found: {list(df.columns)}")

    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    save_csv(df, config.RAW_DATA_FILE)
    logger.info(f"Loaded {len(df)} rows from {filepath} → saved to {config.RAW_DATA_FILE}")
    return df


def _main() -> None:
    sym = config.cli_symbol_from_argv()
    if sym:
        config.apply_symbol_context(sym)
    if "--intraday" in sys.argv:
        collect_intraday_data(symbol=sym)
    elif len(sys.argv) > 1 and sys.argv[1] == "--from-csv":
        csv_path = sys.argv[2] if len(sys.argv) > 2 else config.RAW_EXPORT_DEFAULT
        load_from_csv(csv_path)
    else:
        collect_data(symbol=sym)


if __name__ == "__main__":
    _main()
