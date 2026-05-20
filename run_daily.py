"""
Daily Runner — Morning Prediction Pipeline
Orchestrates: fetch latest data → compute features → predict → synthesize → report

Usage:
  One-time run:     python run_daily.py
  Scheduled:        python run_daily.py --schedule
  Intraday 5-min:   python run_daily.py --intraday
"""

import json
import os
import sys
import threading
import time
from datetime import date, datetime, timedelta, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import config
from claude_synthesizer import format_synthesis_report, synthesize_prediction
from data_collector import (
    _filter_market_hours_5min,
    fetch_intraday_ohlcv,
    fetch_ohlcv,
    find_instrument_token,
)
from feature_engineer import engineer_features, engineer_intraday_features
from kite_auth import get_kite_client
from predictor import (
    format_prediction_report,
    load_intraday_models,
    predict_latest,
    predict_single_row,
)
from utils import (
    ensure_dirs,
    is_trading_day,
    load_csv,
    log_prediction,
    save_csv,
    setup_logger,
)

IST = ZoneInfo("Asia/Kolkata")

logger = setup_logger(
    "run_daily",
    log_file=f"{config.LOGS_DIR}/daily_{datetime.now().strftime('%Y%m')}.log",
)

# Intraday loop control + UI bridge (Flet app reads these)
intraday_loop_stop_event = threading.Event()
intraday_ui_lock = threading.Lock()
intraday_last_cycle_latency_ms: dict[str, float | None] = {}
intraday_last_candle_bar_time: str | None = None
intraday_last_prediction: dict | None = None
intraday_last_synthesis: dict | None = None
intraday_loop_thread_running = False


def should_retrain(symbol: str | None = None) -> tuple[bool, str]:
    """
    Return (True, reason) if models should be retrained before trading.
    Checks model file age, raw data freshness vs models, and backtest drift.
    """
    sym = config.apply_symbol_context(symbol) if symbol else config.STOCK_SYMBOL
    model_path = Path(config.XGBOOST_MODEL_FILE)
    raw_path = Path(config.RAW_DATA_FILE)

    if not model_path.is_file():
        return True, f"No trained model for {sym} — run model_trainer.py"

    model_mtime = datetime.fromtimestamp(model_path.stat().st_mtime)
    age_days = (datetime.now() - model_mtime).days
    if age_days >= config.MODEL_MAX_AGE_DAYS:
        return True, (
            f"Model is {age_days} days old "
            f"(max {config.MODEL_MAX_AGE_DAYS})"
        )

    if raw_path.is_file():
        raw_mtime = datetime.fromtimestamp(raw_path.stat().st_mtime)
        gap_days = (raw_mtime - model_mtime).days
        if gap_days >= config.RETRAIN_DATA_GAP_DAYS:
            return True, (
                f"Raw data is {gap_days} days newer than model "
                f"(threshold {config.RETRAIN_DATA_GAP_DAYS}d)"
            )

    summary_path = Path(config.BACKTEST_SUMMARY_JSON)
    if summary_path.is_file():
        try:
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
            acc = summary.get("accuracy")
            if acc is not None and float(acc) < config.ACCURACY_DEGRADED_THRESHOLD:
                return True, (
                    f"Backtest accuracy {float(acc):.1%} below "
                    f"{config.ACCURACY_DEGRADED_THRESHOLD:.0%}"
                )
        except Exception:
            pass

    return False, "models current"


_retrain_lock = threading.Lock()
_retrain_running = False


def _run_full_retrain(symbol: str | None = None, intraday: bool = False) -> None:
    """Retrain full pipeline in a background daemon thread."""
    global _retrain_running

    def worker() -> None:
        global _retrain_running
        try:
            sym = config.apply_symbol_context(symbol) if symbol else config.STOCK_SYMBOL
            logger.info("Auto-retrain started for %s (intraday=%s)", sym, intraday)
            if intraday:
                data_collector.collect_intraday_data(symbol=sym)
                feature_engineer.engineer_intraday_features(symbol=sym)
                label_creator.create_intraday_labels(symbol=sym)
                model_trainer.train_intraday_models(symbol=sym)
            else:
                data_collector.collect_data(symbol=sym)
                feature_engineer.engineer_features(symbol=sym)
                label_creator.create_labels(symbol=sym)
                model_trainer.train_all_models(symbol=sym)
            logger.info("Auto-retrain completed for %s", sym)
        except Exception as e:
            logger.exception("Auto-retrain failed: %s", e)
        finally:
            with _retrain_lock:
                _retrain_running = False

    with _retrain_lock:
        if _retrain_running:
            logger.info("Auto-retrain already in progress — skipping")
            return
        _retrain_running = True
    threading.Thread(target=worker, daemon=True, name="auto_retrain").start()


def retrain_is_running() -> bool:
    with _retrain_lock:
        return _retrain_running


def check_circuit_breaker() -> tuple[
    bool, str
]:
    """
    Returns (should_trade, reason).
    should_trade = False means pause.
    """
    try:
        from tracker import get_consecutive_count
        streak = get_consecutive_count()
    except Exception:
        return True, "tracker unavailable"
    
    if streak <= -config.CIRCUIT_BREAKER_LOSS_COUNT:
        return False, (
            f"Circuit breaker: "
            f"{abs(streak)} consecutive losses."
            f" Pausing signals. Review tracker."
        )
    
    # Check degraded accuracy
    try:
        import pandas as pd
        df = pd.read_csv(
            config.LIVE_ACCURACY_CSV
        )
        if len(df) >= config.ACCURACY_TRACKING_WINDOW:
            recent = df.tail(config.ACCURACY_TRACKING_WINDOW)
            scored = recent[
                recent["correct"].isin([0,1])
            ]
            if len(scored) >= config.MIN_TRADES_FOR_ACCURACY // 2:
                live_acc = (
                    scored["correct"].sum() 
                    / len(scored)
                )
                if live_acc < config.ACCURACY_PAUSED_THRESHOLD:
                    return False, (
                        f"Live accuracy "
                        f"{live_acc:.1%} on "
                        f"last {len(scored)} "
                        f"trades is below {config.ACCURACY_PAUSED_THRESHOLD:.0%}."
                        f" System paused."
                    )
    except Exception:
        pass
    
    return True, "ok"


def clear_intraday_loop_stop() -> None:
    """Clear stop flag before starting the intraday loop from the UI."""
    intraday_loop_stop_event.clear()


def request_intraday_loop_stop() -> None:
    """Request the intraday loop to exit (checked between cycles / sleeps)."""
    intraday_loop_stop_event.set()


def intraday_loop_is_running() -> bool:
    return intraday_loop_thread_running


def get_intraday_ui_snapshot() -> tuple[dict[str, float | None], str | None, dict | None, dict | None]:
    """Latest latency row (ms), candle time label, last prediction, last synthesis."""
    with intraday_ui_lock:
        return (
            dict(intraday_last_cycle_latency_ms),
            intraday_last_candle_bar_time,
            dict(intraday_last_prediction) if intraday_last_prediction else None,
            dict(intraday_last_synthesis) if intraday_last_synthesis else None,
        )


def _intraday_publish_cycle(
    *,
    kite_ms: float | None,
    feat_ms: float | None,
    model_ms: float | None,
    openai_ms: float | None,
    openai_skipped: bool,
    total_ms: float | None,
    candle_time: str | None,
    prediction: dict | None = None,
    synthesis: dict | None = None,
) -> None:
    with intraday_ui_lock:
        intraday_last_cycle_latency_ms.clear()
        intraday_last_cycle_latency_ms["kite_fetch"] = kite_ms
        intraday_last_cycle_latency_ms["feature_compute"] = feat_ms
        intraday_last_cycle_latency_ms["model_inference"] = model_ms
        intraday_last_cycle_latency_ms["openai_call"] = (
            None if openai_skipped or openai_ms is None else openai_ms
        )
        intraday_last_cycle_latency_ms["total_cycle"] = total_ms
        global intraday_last_candle_bar_time, intraday_last_prediction, intraday_last_synthesis
        intraday_last_candle_bar_time = candle_time
        if prediction is not None:
            intraday_last_prediction = prediction
        if synthesis is not None:
            intraday_last_synthesis = synthesis


def _intraday_sleep(seconds: float, chunk: float = 0.5) -> bool:
    """Sleep up to ``seconds``; return True if stop requested during sleep."""
    end = time.perf_counter() + max(0.0, seconds)
    while time.perf_counter() < end:
        if intraday_loop_stop_event.is_set():
            return True
        time.sleep(min(chunk, end - time.perf_counter()))
    return False


def _json_plain(obj):
    if obj is None:
        return None
    return json.loads(json.dumps(obj, default=str))


def _seconds_until_next_5min_boundary(now: datetime) -> float:
    """Wall-clock wait until the next 5-minute tick (aligned to :00,:05,...)."""
    sec = now.second + now.microsecond / 1e6
    elapsed = (now.minute % 5) * 60 + sec
    return max(2.0, 5 * 60 - elapsed)


def _merge_recent_intraday_fresh(
    raw_df: pd.DataFrame, fresh_df: pd.DataFrame
) -> pd.DataFrame:
    """Replace rows whose trade_date appears in fresh_df, then concat."""
    if fresh_df is None or fresh_df.empty:
        return raw_df
    raw_df = raw_df.copy()
    raw_df["trade_date"] = pd.to_datetime(raw_df["trade_date"]).dt.normalize()
    fresh_df = fresh_df.copy()
    fresh_df["trade_date"] = pd.to_datetime(fresh_df["trade_date"]).dt.normalize()
    fresh_td = set(fresh_df["trade_date"].unique())
    raw_keep = raw_df.loc[~raw_df["trade_date"].isin(fresh_td)].copy()
    combined = pd.concat([raw_keep, fresh_df], ignore_index=True)
    combined.sort_values("date", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined


def _latest_completed_intraday_row(feat_today: pd.DataFrame, now_wall: datetime) -> pd.Series | None:
    """
    Bar labeled by open time; bar completes at open + 5 minutes.
    Skip the 09:15 open row. Require completeness before now_wall.
    """
    if feat_today is None or feat_today.empty:
        return None
    dt = pd.to_datetime(feat_today["date"])
    if dt.dt.tz is not None:
        dt = dt.dt.tz_localize(None)
    now_naive = now_wall.replace(tzinfo=None) if now_wall.tzinfo else now_wall
    complete = dt + pd.Timedelta(minutes=5) <= pd.Timestamp(now_naive)
    mkt_open_h, mkt_open_m = int(config.MARKET_OPEN.split(":")[0]), int(config.MARKET_OPEN.split(":")[1])
    skip_first = dt.dt.time > dtime(mkt_open_h, mkt_open_m)
    mask = complete & skip_first
    sub = feat_today.loc[mask]
    if sub.empty:
        return None
    return sub.iloc[-1]


def _print_intraday_eod(signals_logged: list):
    print(f"\n{'='*60}")
    print("INTRADAY END-OF-DAY SUMMARY")
    print(f"{'='*60}")
    if not signals_logged:
        print("  No qualifying ensemble signals logged today.")
        return
    print(f"  Signals logged: {len(signals_logged)}")
    bull = sum(1 for s in signals_logged if s["signal"] == "BULLISH")
    bear = sum(1 for s in signals_logged if s["signal"] == "BEARISH")
    print(f"  BULLISH: {bull}  |  BEARISH: {bear}")
    hi = max(signals_logged, key=lambda x: _confidence_rank(x["confidence"]))
    print(
        f"  Highest confidence: {hi['signal']} ({hi['confidence']}) at {hi['time']}"
    )


def _confidence_rank(c: str) -> int:
    return {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(c, 0)


def run_intraday_loop():
    """
    Every 5 minutes during the session: merge raw → features → 5-min predict.
    Logs unanimous BULLISH/BEARISH with dedup until signal or confidence changes.
    """
    ensure_dirs()
    global intraday_loop_thread_running
    print("\nTradePre intraday loop — IST. Ctrl+C to stop.\n")
    log_name = os.path.basename(config.PREDICTIONS_5MIN_JSONL)
    try:
        models, scaler, feature_cols = load_intraday_models()
    except (FileNotFoundError, OSError) as e:
        print("5-minute models not found. Run: python model_trainer.py --intraday")
        logger.error("%s", e)
        return

    last_state: tuple[str, str] | None = None
    signals_logged: list = []
    eod_printed_for_date: date | None = None
    session_signals_date: date | None = None

    _TH_KITE = config.LATENCY_KITE_MS
    _TH_FEAT = config.LATENCY_FEATURES_MS
    _TH_MODEL = config.LATENCY_MODEL_MS
    _TH_OPENAI = config.LATENCY_OPENAI_MS
    _TH_TOTAL = config.LATENCY_TOTAL_MS

    _lat_steps = (
        "kite_fetch",
        "feature_compute",
        "model_inference",
        "openai_call",
        "total_cycle",
    )
    _lat_labels = {
        "kite_fetch": "kite_fetch",
        "feature_compute": "feature_compute",
        "model_inference": "model_inference",
        "openai_call": "openai_call",
        "total_cycle": "total_cycle",
    }
    _lat_flags = {
        "kite_fetch": "⚠ SLOW_FETCH",
        "feature_compute": "⚠ SLOW_FEATURES",
        "model_inference": "⚠ SLOW_MODELS",
        "openai_call": "⚠ SLOW_OPENAI",
        "total_cycle": "⚠ SLOW_CYCLE",
    }

    lat_stats: dict = {}
    cycles_today = 0
    openai_calls_today = 0
    cycles_with_any_slow = 0

    def _lat_reset_day() -> None:
        nonlocal lat_stats, cycles_today, openai_calls_today, cycles_with_any_slow
        cycles_today = 0
        openai_calls_today = 0
        cycles_with_any_slow = 0
        lat_stats = {
            k: {"sum": 0.0, "n": 0, "max": 0.0, "slow": 0} for k in _lat_steps
        }

    def _lat_record(step: str, ms: float | None, threshold: float | None) -> None:
        if ms is None:
            return
        st = lat_stats[step]
        st["sum"] += ms
        st["n"] += 1
        if ms > st["max"]:
            st["max"] = ms
        if threshold is not None and ms > threshold:
            st["slow"] += 1

    _lat_reset_day()

    intraday_loop_thread_running = True
    try:
        while True:
            if intraday_loop_stop_event.is_set():
                print("\nIntraday loop stop requested.")
                break
            try:
                now = datetime.now(IST)
                today_d = now.date()

                if not is_trading_day(now.replace(tzinfo=None)):
                    if _intraday_sleep(300):
                        break
                    continue

                if session_signals_date != today_d:
                    signals_logged = []
                    last_state = None
                    session_signals_date = today_d
                    _lat_reset_day()
    
                eod_start_h, eod_start_m = int(config.EOD_REPORT_START.split(":")[0]), int(config.EOD_REPORT_START.split(":")[1])
                eod_end_h, eod_end_m = int(config.EOD_REPORT_END.split(":")[0]), int(config.EOD_REPORT_END.split(":")[1])
                if dtime(eod_start_h, eod_start_m) <= now.time() < dtime(eod_end_h, eod_end_m):
                    if eod_printed_for_date != today_d:
                        _print_intraday_eod(signals_logged)
                        # ── End-of-day latency report (same block, intraday only) ──
                        print(f"\n{'═' * 32}")
                        print(f"LATENCY REPORT — {today_d.strftime('%d %b %Y')}")
                        print(f"{'═' * 32}")
                        hdr = f"{'Step':<16} {'Avg':>8}  {'Max':>8}  {'Slow cycles':>12}"
                        print(hdr)
                        for step in _lat_steps:
                            st = lat_stats[step]
                            avg_s = (
                                f"{st['sum'] / st['n']:.1f}ms"
                                if st["n"]
                                else "—"
                            )
                            max_s = f"{st['max']:.1f}ms" if st["n"] else "—"
                            if step == "openai_call":
                                extra = (
                                    f"  (called {openai_calls_today}/{cycles_today} cycles)"
                                    if cycles_today
                                    else ""
                                )
                                print(
                                    f"{_lat_labels[step]:<16} {avg_s:>8}  {max_s:>8}  "
                                    f"{st['slow']:>12}{extra}"
                                )
                            else:
                                print(
                                    f"{_lat_labels[step]:<16} {avg_s:>8}  {max_s:>8}  "
                                    f"{st['slow']:>12}"
                                )
                        print(f"{'═' * 32}")
                        _nb = [s for s in _lat_steps if s != "total_cycle"]
                        max_slow = max(lat_stats[s]["slow"] for s in _nb)
                        if max_slow == 0:
                            bottleneck_step = (
                                "total_cycle"
                                if lat_stats["total_cycle"]["slow"] > 0
                                else None
                            )
                        else:
                            cand = [s for s in _nb if lat_stats[s]["slow"] == max_slow]
                            bottleneck_step = max(cand, key=lambda s: lat_stats[s]["max"])
                        if bottleneck_step is None:
                            print("All steps within threshold.")
                        else:
                            print(
                                f"Bottleneck: {_lat_labels[bottleneck_step]} "
                                f"(flagged {lat_stats[bottleneck_step]['slow']} times)"
                            )
                            if bottleneck_step == "kite_fetch":
                                print(
                                    "Recommendation: consider caching candles and only\n"
                                    "fetching the delta (last 1-2 candles) each cycle."
                                )
                        print(f"{'═' * 32}\n")
    
                        _lat_path = os.path.join(config.LOGS_DIR, "latency_log.jsonl")
                        os.makedirs(config.LOGS_DIR, exist_ok=True)
                        avg_openai = (
                            lat_stats["openai_call"]["sum"] / lat_stats["openai_call"]["n"]
                            if lat_stats["openai_call"]["n"]
                            else None
                        )
                        rec = {
                            "date": str(today_d),
                            "avg_kite": round(
                                lat_stats["kite_fetch"]["sum"]
                                / max(1, lat_stats["kite_fetch"]["n"]),
                                1,
                            )
                            if lat_stats["kite_fetch"]["n"]
                            else None,
                            "max_kite": round(lat_stats["kite_fetch"]["max"], 1)
                            if lat_stats["kite_fetch"]["n"]
                            else None,
                            "avg_features": round(
                                lat_stats["feature_compute"]["sum"]
                                / max(1, lat_stats["feature_compute"]["n"]),
                                1,
                            )
                            if lat_stats["feature_compute"]["n"]
                            else None,
                            "max_features": round(lat_stats["feature_compute"]["max"], 1)
                            if lat_stats["feature_compute"]["n"]
                            else None,
                            "avg_models": round(
                                lat_stats["model_inference"]["sum"]
                                / max(1, lat_stats["model_inference"]["n"]),
                                1,
                            )
                            if lat_stats["model_inference"]["n"]
                            else None,
                            "max_models": round(lat_stats["model_inference"]["max"], 1)
                            if lat_stats["model_inference"]["n"]
                            else None,
                            "avg_openai": round(avg_openai, 1)
                            if avg_openai is not None
                            else None,
                            "max_openai": round(lat_stats["openai_call"]["max"], 1)
                            if lat_stats["openai_call"]["n"]
                            else None,
                            "avg_total": round(
                                lat_stats["total_cycle"]["sum"]
                                / max(1, lat_stats["total_cycle"]["n"]),
                                1,
                            )
                            if lat_stats["total_cycle"]["n"]
                            else None,
                            "max_total": round(lat_stats["total_cycle"]["max"], 1)
                            if lat_stats["total_cycle"]["n"]
                            else None,
                            "slow_cycles": cycles_with_any_slow,
                            "bottleneck": _lat_labels[bottleneck_step]
                            if bottleneck_step is not None
                            else "none",
                        }
                        with open(_lat_path, "a", encoding="utf-8") as _lf:
                            _lf.write(json.dumps(rec) + "\n")
    
                        eod_printed_for_date = today_d
                    if _intraday_sleep(20):
                        break
                    continue
    
                loop_start_h, loop_start_m = int(config.LOOP_START_TIME.split(":")[0]), int(config.LOOP_START_TIME.split(":")[1])
                loop_end_h, loop_end_m = int(config.LOOP_END_TIME.split(":")[0]), int(config.LOOP_END_TIME.split(":")[1])
                if now.time() < dtime(loop_start_h, loop_start_m) or now.time() > dtime(loop_end_h, loop_end_m):
                    if _intraday_sleep(min(60.0, _seconds_until_next_5min_boundary(now))):
                        break
                    continue
    
                wait = _seconds_until_next_5min_boundary(now)
                if _intraday_sleep(wait):
                    break
                now = datetime.now(IST)
    
                if not is_trading_day(now.replace(tzinfo=None)):
                    continue
                if now.time() < dtime(loop_start_h, loop_start_m) or now.time() > dtime(loop_end_h, loop_end_m):
                    continue
    
                kite_ms = feat_ms = model_ms = openai_ms = None
                openai_skipped = True
                prediction = None
                sig = None
                conf = None
                row = None
                flags: list[str] = []
    
                t_total0 = time.perf_counter()
                kite = get_kite_client()
                token = config.INSTRUMENT_TOKEN
                if token is None:
                    token = find_instrument_token(kite, config.STOCK_SYMBOL, config.EXCHANGE)
    
                to_s = now.strftime("%Y-%m-%d")
                from_s = (now - timedelta(days=config.KITE_RECENT_DAYS_FETCH)).strftime("%Y-%m-%d")
    
                t0 = time.perf_counter()
                try:
                    fresh = fetch_intraday_ohlcv(kite, token, from_s, to_s)
                    fresh = _filter_market_hours_5min(fresh)
                    if not fresh.empty:
                        fresh["trade_date"] = pd.to_datetime(fresh["date"]).dt.normalize()
                finally:
                    kite_ms = round((time.perf_counter() - t0) * 1000, 1)
    
                try:
                    raw_df = load_csv(config.RAW_INTRADAY_FILE)
                except FileNotFoundError:
                    logger.error(
                        "Missing %s — run: python data_collector.py --intraday",
                        config.RAW_INTRADAY_FILE,
                    )
                    total_ms = round((time.perf_counter() - t_total0) * 1000, 1)
                    _lat_record("kite_fetch", kite_ms, _TH_KITE)
                    _lat_record("total_cycle", total_ms, _TH_TOTAL)
                    cycles_today += 1
                    if kite_ms > _TH_KITE:
                        flags.append(_lat_flags["kite_fetch"])
                    if total_ms > _TH_TOTAL:
                        flags.append(_lat_flags["total_cycle"])
                    if flags:
                        cycles_with_any_slow += 1
                    ts_hms = now.strftime("%H:%M:%S")
                    flag_s = ("  " + " ".join(flags)) if flags else ""
                    print(
                        f"[{ts_hms}] kite={kite_ms:.1f}ms  features=SKIP  "
                        f"models=SKIP  openai=SKIP  total={total_ms:.1f}ms{flag_s}"
                    )
                    _intraday_publish_cycle(
                        kite_ms=kite_ms,
                        feat_ms=None,
                        model_ms=None,
                        openai_ms=None,
                        openai_skipped=True,
                        total_ms=total_ms,
                        candle_time=None,
                        prediction=None,
                        synthesis=None,
                    )
                    if _intraday_sleep(60):
                        break
                    continue
    
                if "trade_date" not in raw_df.columns:
                    raw_df["trade_date"] = pd.to_datetime(raw_df["date"]).dt.normalize()
                else:
                    raw_df["trade_date"] = pd.to_datetime(raw_df["trade_date"]).dt.normalize()
                combined = _merge_recent_intraday_fresh(raw_df, fresh)
                save_csv(combined, config.RAW_INTRADAY_FILE)
    
                t0 = time.perf_counter()
                try:
                    feat_full = engineer_intraday_features(df=combined)
                finally:
                    feat_ms = round((time.perf_counter() - t0) * 1000, 1)
    
                today_td = pd.Timestamp(today_d)
                feat_today = feat_full.loc[
                    pd.to_datetime(feat_full["trade_date"]).dt.normalize() == today_td
                ]
                row = _latest_completed_intraday_row(feat_today, now)
                if row is None:
                    logger.info("No completed bar yet for this cycle.")
                    t_total1 = time.perf_counter()
                    total_ms = round((t_total1 - t_total0) * 1000, 1)
                    _lat_record("kite_fetch", kite_ms, _TH_KITE)
                    _lat_record("feature_compute", feat_ms, _TH_FEAT)
                    _lat_record("total_cycle", total_ms, _TH_TOTAL)
                    cycles_today += 1
                    if kite_ms > _TH_KITE:
                        flags.append(_lat_flags["kite_fetch"])
                    if feat_ms > _TH_FEAT:
                        flags.append(_lat_flags["feature_compute"])
                    if total_ms > _TH_TOTAL:
                        flags.append(_lat_flags["total_cycle"])
                    if flags:
                        cycles_with_any_slow += 1
                    ts_hms = now.strftime("%H:%M:%S")
                    flag_s = ("  " + " ".join(flags)) if flags else ""
                    print(
                        f"[{ts_hms}] kite={kite_ms:.1f}ms  features={feat_ms:.1f}ms  "
                        f"models=0.0ms  openai=SKIP  total={total_ms:.1f}ms{flag_s}"
                    )
                    _intraday_publish_cycle(
                        kite_ms=kite_ms,
                        feat_ms=feat_ms,
                        model_ms=None,
                        openai_ms=None,
                        openai_skipped=True,
                        total_ms=total_ms,
                        candle_time=None,
                        prediction=None,
                        synthesis=None,
                    )
                    continue
    
                # Check circuit breaker before prediction
                should_trade, cb_reason = check_circuit_breaker()
                if not should_trade:
                    logger.warning(f"CIRCUIT BREAKER: {cb_reason}")
                    prediction = {
                        "date": str(row.get("date", datetime.now(IST).date())),
                        "symbol": config.STOCK_SYMBOL,
                        "signal": "PAUSED",
                        "reason": cb_reason,
                        "timestamp": datetime.now(IST).isoformat(),
                        "ensemble": {
                            "signal": "PAUSED",
                            "confidence": "NONE",
                            "avg_probability": 0.0,
                        },
                        "levels": {
                            "r1": float(row.get("r1", 0) or 0),
                            "s1": float(row.get("s1", 0) or 0),
                        }
                    }
                    sig = "PAUSED"
                    conf = "NONE"
                    model_ms = 0.0
                else:
                    t0 = time.perf_counter()
                    try:
                        prediction = predict_single_row(row, models, scaler, feature_cols)
                    finally:
                        model_ms = round((time.perf_counter() - t0) * 1000, 1)

                    prediction["timestamp"] = datetime.now(IST).isoformat()
                    prediction["levels"] = {
                        "r1": float(row.get("r1", 0) or 0),
                        "s1": float(row.get("s1", 0) or 0),
                    }
                    sig = prediction["ensemble"]["signal"]
                    conf = prediction["ensemble"]["confidence"]
    
                openai_ms = None
                synthesis_plain = None
                if sig in ("BULLISH", "BEARISH") and config.OPENAI_API_KEY != "your_openai_key":
                    openai_skipped = False
                    t0 = time.perf_counter()
                    try:
                        syn_obj = synthesize_prediction(prediction)
                        synthesis_plain = _json_plain(syn_obj)
                    finally:
                        openai_ms = round((time.perf_counter() - t0) * 1000, 1)
                    openai_calls_today += 1
                else:
                    openai_skipped = True
    
                t_total1 = time.perf_counter()
                total_ms = round((t_total1 - t_total0) * 1000, 1)
    
                cycles_today += 1
                _lat_record("kite_fetch", kite_ms, _TH_KITE)
                _lat_record("feature_compute", feat_ms, _TH_FEAT)
                _lat_record("model_inference", model_ms, _TH_MODEL)
                if not openai_skipped and openai_ms is not None:
                    _lat_record("openai_call", openai_ms, _TH_OPENAI)
                _lat_record("total_cycle", total_ms, _TH_TOTAL)
    
                if kite_ms > _TH_KITE:
                    flags.append(_lat_flags["kite_fetch"])
                if feat_ms > _TH_FEAT:
                    flags.append(_lat_flags["feature_compute"])
                if model_ms > _TH_MODEL:
                    flags.append(_lat_flags["model_inference"])
                if not openai_skipped and openai_ms is not None and openai_ms > _TH_OPENAI:
                    flags.append(_lat_flags["openai_call"])
                if total_ms > _TH_TOTAL:
                    flags.append(_lat_flags["total_cycle"])
    
                if flags:
                    cycles_with_any_slow += 1
    
                ts_hms = now.strftime("%H:%M:%S")
                flag_s = ("  " + " ".join(flags)) if flags else ""
                if openai_skipped:
                    oa_s = "SKIP"
                else:
                    oa_s = f"{openai_ms:.1f}ms"
                print(
                    f"[{ts_hms}] kite={kite_ms:.1f}ms  features={feat_ms:.1f}ms  "
                    f"models={model_ms:.1f}ms  openai={oa_s}  total={total_ms:.1f}ms{flag_s}"
                )

                candle_label = str(row["date"])
                pred_plain = _json_plain(prediction)
                _intraday_publish_cycle(
                    kite_ms=kite_ms,
                    feat_ms=feat_ms,
                    model_ms=model_ms,
                    openai_ms=openai_ms,
                    openai_skipped=openai_skipped,
                    total_ms=total_ms,
                    candle_time=candle_label,
                    prediction=pred_plain,
                    synthesis=synthesis_plain,
                )

                if sig in ("BULLISH", "BEARISH"):
                    state = (sig, conf)
                    if state != last_state:
                        last_state = state
                        ts = row["date"]
                        r1v = float(row.get("r1", 0) or 0)
                        s1v = float(row.get("s1", 0) or 0)
                        msg = (
                            f"{ts} | {sig} | conf={conf} | "
                            f"avg_p={prediction['ensemble']['avg_probability']:.4f} | "
                            f"R1={r1v:.2f} S1={s1v:.2f}"
                        )
                        print(msg)
                        log_prediction(prediction, log_basename=log_name)
                        signals_logged.append(
                            {
                                "time": str(ts),
                                "signal": sig,
                                "confidence": conf,
                                "r1": r1v,
                                "s1": s1v,
                            }
                        )
                    else:
                        print(".", end="", flush=True)
                else:
                    print(".", end="", flush=True)

            except KeyboardInterrupt:
                print("\nStopped intraday loop.")
                break
            except Exception as e:
                logger.exception("Intraday cycle error: %s", e)
                if _intraday_sleep(30):
                    break
    finally:
        intraday_loop_thread_running = False


def update_latest_data() -> pd.DataFrame:
    """
    Fetch the most recent trading data and append to existing dataset.
    Then recompute features on the full dataset.
    """
    logger.info("Fetching latest market data...")

    try:
        kite = get_kite_client()
        token = config.INSTRUMENT_TOKEN
        if token is None:
            token = find_instrument_token(kite, config.STOCK_SYMBOL, config.EXCHANGE)

        to_date = datetime.now().strftime("%Y-%m-%d")
        from_date = (datetime.now() - timedelta(days=15)).strftime("%Y-%m-%d")

        new_data = fetch_ohlcv(kite, token, from_date, to_date)

        try:
            existing = load_csv(config.RAW_DATA_FILE)
            existing["date_key"] = existing["date"].dt.date
            new_data["date_key"] = pd.to_datetime(new_data["date"]).dt.date
            new_dates = new_data[~new_data["date_key"].isin(existing["date_key"])]
            if len(new_dates) > 0:
                combined = pd.concat([existing, new_dates], ignore_index=True)
                combined.drop(columns=["date_key"], inplace=True)
                combined.sort_values("date", inplace=True)
                save_csv(combined, config.RAW_DATA_FILE)
                logger.info(f"Added {len(new_dates)} new rows")
            else:
                combined = existing.drop(columns=["date_key"])
                logger.info("No new data — dataset already up to date")
        except FileNotFoundError:
            new_data.drop(columns=["date_key"], errors="ignore", inplace=True)
            save_csv(new_data, config.RAW_DATA_FILE)
            combined = new_data
            logger.info(f"Created new raw data file with {len(new_data)} rows")

        logger.info("Recomputing features...")
        df = engineer_features()

        return df

    except Exception as e:
        logger.error(f"Failed to fetch latest data: {e}")
        logger.info("Falling back to existing dataset")
        return load_csv(config.FEATURES_FILE)


def run_prediction_pipeline(use_claude: bool = True):
    """
    Full daily prediction pipeline:
    1. Check circuit breaker
    2. Update data
    3. Compute features
    4. Run ensemble prediction
    5. (Optional) Claude synthesis
    6. Log and report
    """
    ensure_dirs()

    if not is_trading_day():
        logger.info("Not a trading day (weekend). Skipping.")
        return

    print(f"\n{'='*60}")
    print(f"TRADEPRE DAILY PREDICTION — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"Symbol: {config.STOCK_SYMBOL}")
    print(f"{'='*60}\n")

    need_retrain, retrain_reason = should_retrain()
    if need_retrain:
        logger.warning("Auto-retrain triggered: %s", retrain_reason)
        print(f"\nAuto-retrain started in background: {retrain_reason}")
        _run_full_retrain(symbol=config.STOCK_SYMBOL, intraday=False)

    # Check circuit breaker before prediction
    should_trade, reason = check_circuit_breaker()
    if not should_trade:
        logger.warning(f"CIRCUIT BREAKER: {reason}")
        result = {
            "date": str(datetime.now().date()),
            "symbol": config.STOCK_SYMBOL,
            "signal": "PAUSED",
            "reason": reason,
            "timestamp": datetime.now().isoformat(),
            "ensemble": {
                "signal": "PAUSED",
                "confidence": "NONE"
            }
        }
        log_prediction(result)
        print(f"\n⚠ CIRCUIT BREAKER ACTIVE")
        print(f"Reason: {reason}")
        print(f"Signal logged as PAUSED")
        return result

    try:
        df = update_latest_data()
    except Exception as e:
        logger.error("Data update failed: %s", e)
        logger.info(
            "Ensure Kite Connect access token is fresh (regenerate daily)."
        )
        return

    try:
        prediction = predict_latest(df)
    except FileNotFoundError:
        logger.error("Models not trained yet. Run: python model_trainer.py")
        return

    report = format_prediction_report(prediction)
    print(report)

    if use_claude and config.OPENAI_API_KEY != "your_openai_key":
        logger.info("Running OpenAI synthesis...")
        synthesis = synthesize_prediction(prediction)
        synthesis_report = format_synthesis_report(synthesis)
        print(synthesis_report)

        prediction["claude_synthesis"] = synthesis
    else:
        if use_claude:
            print("\n(OpenAI synthesis skipped — set OPENAI_API_KEY in .env)")
        prediction["claude_synthesis"] = None

    prediction["timestamp"] = datetime.now().isoformat()
    log_prediction(prediction)
    logger.info("Prediction logged to %s", config.PREDICTIONS_JSONL)

    signal = prediction["ensemble"]["signal"]
    if prediction.get("claude_synthesis") and prediction["claude_synthesis"].get(
        "final_signal"
    ):
        claude_signal = prediction["claude_synthesis"]["final_signal"]
        print(f"\n{'='*60}")
        print(f"ML ENSEMBLE:  {signal}")
        print(f"LLM FINAL: {claude_signal}")
        if signal != claude_signal:
            print(f"⚠️  DISAGREEMENT — LLM overrides to {claude_signal}")
        print(f"{'='*60}")
    else:
        print(f"\nFINAL SIGNAL: {signal}")

    return prediction


def run_scheduled():
    """Run prediction at 8:00 AM IST every trading day."""
    try:
        import schedule
        import time
    except ImportError:
        print("Install schedule: pip install schedule")
        return

    print("Scheduler started. Will run daily at 08:00 AM IST.")
    print("Press Ctrl+C to stop.\n")

    schedule.every().day.at("08:00").do(run_prediction_pipeline)

    while True:
        schedule.run_pending()
        time.sleep(60)


if __name__ == "__main__":
    if "--intraday" in sys.argv:
        run_intraday_loop()
    elif "--schedule" in sys.argv:
        run_scheduled()
    elif "--no-claude" in sys.argv:
        run_prediction_pipeline(use_claude=False)
    else:
        run_prediction_pipeline()
