"""
Live prediction vs outcome tracker.

Run each morning after run_daily.py:
  python tracker.py

Reads logs/predictions.jsonl, scores past predictions against Kite OHLC
using the same R1/S1-first logic as label_creator, appends to
outputs/live_accuracy.csv, and prints running accuracy.
"""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

import config
from data_collector import find_instrument_token
from kite_auth import get_kite_client
from label_creator import determine_r1_or_s1_hit_first
from utils import calculate_pivot_levels, ensure_dirs

_ROOT = Path(__file__).resolve().parent
_PREDICTIONS_PATH = _ROOT / config.PREDICTIONS_JSONL
_LIVE_CSV_PATH = _ROOT / config.LIVE_ACCURACY_CSV


def _parse_prediction_date(raw) -> date | None:
    if raw is None:
        return None
    try:
        ts = pd.Timestamp(raw)
        return ts.date()
    except Exception:
        return None


def _load_jsonl_predictions() -> list[dict]:
    if not _PREDICTIONS_PATH.is_file():
        return []
    rows: list[dict] = []
    with open(_PREDICTIONS_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _latest_by_pivot_date(predictions: list[dict]) -> dict[date, dict]:
    """Keep the prediction with the latest timestamp for each pivot bar date."""
    by_date: dict[date, tuple[datetime | None, dict]] = {}
    for pred in predictions:
        d = _parse_prediction_date(pred.get("date"))
        if d is None:
            continue
        ts_raw = pred.get("timestamp")
        try:
            ts = pd.Timestamp(ts_raw).to_pydatetime() if ts_raw else None
        except Exception:
            ts = None
        cur = by_date.get(d)
        if cur is None or (ts is not None and (cur[0] is None or ts >= cur[0])):
            by_date[d] = (ts, pred)
    return {d: v[1] for d, v in by_date.items()}


def _already_scored_dates() -> set[date]:
    if not _LIVE_CSV_PATH.is_file():
        return set()
    try:
        df = pd.read_csv(_LIVE_CSV_PATH, parse_dates=["date"])
        if df.empty or "date" not in df.columns:
            return set()
        return set(pd.to_datetime(df["date"]).dt.date.tolist())
    except Exception:
        return set()


def _get_pivot_and_next_session(kite, instrument_token: int, pivot_d: date):
    """Return (pivot_row Series, next_row Series) for daily bars; next is following session."""
    from_s = pivot_d - timedelta(days=7)
    to_s = pivot_d + timedelta(days=14)
    recs = kite.historical_data(
        instrument_token=instrument_token,
        from_date=from_s.strftime("%Y-%m-%d"),
        to_date=to_s.strftime("%Y-%m-%d"),
        interval=config.KITE_INTERVAL_DAILY,
    )
    if not recs:
        return None, None
    df = pd.DataFrame(recs)
    df["d"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize().dt.date
    df = df.sort_values("d").reset_index(drop=True)
    hit = df.index[df["d"] == pivot_d].tolist()
    if not hit:
        return None, None
    i = hit[0]
    pivot_row = df.iloc[i]
    if i + 1 >= len(df):
        return pivot_row, None
    return pivot_row, df.iloc[i + 1]


def _actual_label_from_rows(pivot_row: pd.Series, next_row: pd.Series) -> tuple[float, str]:
    piv = calculate_pivot_levels(
        float(pivot_row["high"]),
        float(pivot_row["low"]),
        float(pivot_row["close"]),
    )
    row = pd.Series(
        {
            "r1": piv["r1"],
            "s1": piv["s1"],
            "next_high": float(next_row["high"]),
            "next_low": float(next_row["low"]),
            "next_open": float(next_row["open"]),
            "next_close": float(next_row["close"]),
        }
    )
    lab = determine_r1_or_s1_hit_first(row)
    if pd.isna(lab):
        return lab, "NEITHER"
    if int(lab) == 1:
        return lab, "R1_FIRST"
    return lab, "S1_FIRST"


def _pred_direction(pred: dict) -> int | None:
    sig = pred.get("ensemble", {}).get("signal")
    if sig == "BULLISH":
        return 1
    if sig == "BEARISH":
        return 0
    return None


def score_prediction_pnl(prediction: dict, pivot_row: pd.Series, next_row: pd.Series) -> dict:
    """
    Calculate entry price, exit price, and PnL for a prediction.
    Entry price = open of next candle after signal timestamp.
    Exit price = R1 if bullish and R1 hit, S1 if bullish and S1 hit first,
                 session close if neither hit.
    Returns dict with entry_price, r1_level, s1_level, exit_price,
    risk_reward, pnl_points.
    """
    piv = calculate_pivot_levels(
        float(pivot_row["high"]),
        float(pivot_row["low"]),
        float(pivot_row["close"]),
    )
    r1 = piv["r1"]
    s1 = piv["s1"]
    
    # Entry price = next day's open
    entry_price = float(next_row["open"])
    
    sig = prediction.get("ensemble", {}).get("signal")
    next_high = float(next_row["high"])
    next_low = float(next_row["low"])
    next_close = float(next_row["close"])
    
    # Determine exit
    hit_r1 = next_high >= r1
    hit_s1 = next_low <= s1
    
    if sig == "BULLISH":
        if hit_r1 and hit_s1:
            # Both hit - use close as tiebreaker
            exit_price = r1 if next_close > entry_price else s1
        elif hit_r1:
            exit_price = r1
        elif hit_s1:
            exit_price = s1
        else:
            exit_price = next_close
        pnl_points = exit_price - entry_price
    elif sig == "BEARISH":
        if hit_r1 and hit_s1:
            # Both hit - use close as tiebreaker
            exit_price = s1 if next_close < entry_price else r1
        elif hit_s1:
            exit_price = s1
        elif hit_r1:
            exit_price = r1
        else:
            exit_price = next_close
        pnl_points = entry_price - exit_price
    else:
        exit_price = next_close
        pnl_points = 0.0
    
    # Risk reward
    if sig == "BULLISH":
        potential_gain = r1 - entry_price
        potential_loss = entry_price - s1
    elif sig == "BEARISH":
        potential_gain = entry_price - s1
        potential_loss = r1 - entry_price
    else:
        potential_gain = 0.0
        potential_loss = 0.0
    
    risk_reward = (
        potential_gain / potential_loss
        if potential_loss > 0
        else 0.0
    )
    
    return {
        "entry_price": round(entry_price, 2),
        "r1_level": round(r1, 2),
        "s1_level": round(s1, 2),
        "exit_price": round(exit_price, 2),
        "risk_reward": round(risk_reward, 2),
        "pnl_points": round(pnl_points, 2),
    }


def get_consecutive_count() -> int:
    """
    Read live_accuracy.csv in order and count current streak.
    Returns positive int for win streak, negative int for loss streak.
    Returns 0 if no data.
    """
    if not _LIVE_CSV_PATH.is_file():
        return 0
    try:
        df = pd.read_csv(_LIVE_CSV_PATH)
        mask = df["correct"].apply(lambda x: str(x) in ("0", "1"))
        scored = df[mask]
        if scored.empty:
            return 0
        
        # Count from the end
        streak = 0
        last_correct = None
        for idx in reversed(scored.index):
            correct = int(scored.loc[idx, "correct"])
            if last_correct is None:
                last_correct = correct
                streak = 1 if correct == 1 else -1
            elif correct == last_correct:
                if correct == 1:
                    streak += 1
                else:
                    streak -= 1
            else:
                break
        return streak
    except Exception:
        return 0


def _print_todays_prediction(latest: dict | None) -> None:
    print("--- Latest prediction (last line in predictions.jsonl) ---")
    if latest is None:
        print("  (no predictions logged yet)")
        return
    ens = latest.get("ensemble", {})
    print(f"  date:        {latest.get('date')}")
    print(f"  signal:      {ens.get('signal')}")
    print(f"  confidence:  {ens.get('confidence')}")
    print(f"  avg_prob:    {ens.get('avg_probability')}")
    print(f"  timestamp:   {latest.get('timestamp')}")


def _print_running_accuracy() -> None:
    if not _LIVE_CSV_PATH.is_file():
        print("Running accuracy: no live_accuracy.csv yet.")
        return
    acc_df = pd.read_csv(_LIVE_CSV_PATH)
    mask = acc_df["correct"].apply(lambda x: str(x) in ("0", "1"))
    sub = acc_df[mask]
    total = len(sub)
    if total == 0:
        print("Running accuracy: no scored BULLISH/BEARISH rows yet.")
        return
    n_ok = int(sub["correct"].astype(int).sum())
    pct = 100.0 * n_ok / total
    print(f"Running accuracy: {total} predictions, {n_ok} correct, {pct:.1f}%")


def _print_enhanced_summary() -> None:
    """Print enhanced live accuracy report with PnL, risk-reward, and status."""
    if not _LIVE_CSV_PATH.is_file():
        print("\n" + "="*35)
        print("LIVE ACCURACY REPORT")
        print("="*35)
        print("  No data yet")
        print("="*35)
        return
    
    df = pd.read_csv(_LIVE_CSV_PATH)
    mask = df["correct"].apply(lambda x: str(x) in ("0", "1"))
    scored = df[mask]
    
    if scored.empty:
        print("\n" + "="*35)
        print("LIVE ACCURACY REPORT")
        print("="*35)
        print("  No scored signals yet")
        print("="*35)
        return
    
    total = len(scored)
    correct = int(scored["correct"].astype(int).sum())
    wrong = total - correct
    live_acc_pct = 100.0 * correct / total if total > 0 else 0.0
    
    # By confidence
    high_mask = scored["confidence"] == "HIGH"
    med_mask = scored["confidence"] == "MEDIUM"
    high_total = high_mask.sum()
    med_total = med_mask.sum()
    high_correct = scored[high_mask]["correct"].astype(int).sum() if high_total > 0 else 0
    med_correct = scored[med_mask]["correct"].astype(int).sum() if med_total > 0 else 0
    high_acc = 100.0 * high_correct / high_total if high_total > 0 else 0.0
    med_acc = 100.0 * med_correct / med_total if med_total > 0 else 0.0
    
    # Risk-reward and PnL
    if "risk_reward" in scored.columns and "pnl_points" in scored.columns:
        avg_rr = scored["risk_reward"].mean() if not scored["risk_reward"].isna().all() else 0.0
        total_pnl = scored["pnl_points"].sum() if not scored["pnl_points"].isna().all() else 0.0
        best_trade = scored["pnl_points"].max() if not scored["pnl_points"].isna().all() else 0.0
        worst_trade = scored["pnl_points"].min() if not scored["pnl_points"].isna().all() else 0.0
    else:
        avg_rr = total_pnl = best_trade = worst_trade = 0.0
    
    # Consecutive streak
    streak = get_consecutive_count()
    if streak > 0:
        streak_str = f"{streak} consecutive WINS"
    elif streak < 0:
        streak_str = f"{abs(streak)} consecutive LOSSES"
    else:
        streak_str = "No streak"
    
    # Compare to backtest (hardcoded reference for now)
    backtest_acc = 59.4  # From PHASE 1 results
    drift = live_acc_pct - backtest_acc
    
    # Status determination
    if abs(drift) < config.DRIFT_WARN_THRESHOLD:
        status = "TRACKING"
    elif drift < -config.DRIFT_WARN_THRESHOLD and drift >= -config.DRIFT_PAUSED_THRESHOLD:
        status = "DEGRADED"
    elif drift < -config.DRIFT_PAUSED_THRESHOLD or streak <= -config.CIRCUIT_BREAKER_LOSS_COUNT:
        status = "PAUSED"
    else:
        status = "TRACKING"
    
    print("\n" + "="*35)
    print("LIVE ACCURACY REPORT")
    print("="*35)
    print(f"Total signals scored:  {total}")
    print(f"Correct:               {correct} ({live_acc_pct:.1f}%)")
    print(f"Wrong:                 {wrong} ({100.0 * wrong / total:.1f}%)")
    print()
    print(f"HIGH confidence:       {high_acc:.1f}% ({high_total} trades)")
    print(f"MEDIUM confidence:     {med_acc:.1f}% ({med_total} trades)")
    print()
    print(f"Avg risk-reward:       {avg_rr:.2f}")
    print(f"Total PnL (points):    {total_pnl:+.2f}")
    print(f"Best trade:            +{best_trade:.2f} points")
    print(f"Worst trade:           {worst_trade:.2f} points")
    print()
    print(f"Current streak:        {streak_str}")
    print()
    print(f"Backtest accuracy:     {backtest_acc:.1f}%")
    print(f"Live accuracy:         {live_acc_pct:.1f}%")
    print(f"Drift:                 {drift:+.1f}%")
    print()
    print(f"Status: {status}")
    if status == "TRACKING":
        print("  TRACKING  = live within 10% of backtest")
    elif status == "DEGRADED":
        print("  DEGRADED  = live 10-20% below backtest")
    elif status == "PAUSED":
        print("  PAUSED    = live >20% below backtest")
        print("              or 5+ consecutive losses")
    print("="*35)


def main() -> None:
    ensure_dirs()
    predictions = _load_jsonl_predictions()
    if not predictions:
        print(f"No predictions logged yet: {_PREDICTIONS_PATH}", file=sys.stderr)
        _print_todays_prediction(None)
        print()
        _print_running_accuracy()
        sys.exit(0)

    last_line = predictions[-1]
    _print_todays_prediction(last_line)
    print()

    by_pivot = _latest_by_pivot_date(predictions)
    scored = _already_scored_dates()
    today = datetime.now().date()

    kite = get_kite_client()
    token = config.INSTRUMENT_TOKEN
    if token is None:
        token = find_instrument_token(kite, config.STOCK_SYMBOL, config.EXCHANGE)

    new_rows: list[dict] = []

    for pivot_d in sorted(by_pivot.keys()):
        if pivot_d in scored:
            continue
        pred = by_pivot[pivot_d]
        direction = _pred_direction(pred)
        signal = pred.get("ensemble", {}).get("signal", "")
        confidence = pred.get("ensemble", {}).get("confidence", "")

        pivot_row, next_row = _get_pivot_and_next_session(kite, token, pivot_d)
        if pivot_row is None or next_row is None:
            continue

        next_d = next_row["d"]
        if next_d >= today:
            # Next session's daily bar not finished relative to local calendar day
            continue

        lab, outcome_str = _actual_label_from_rows(pivot_row, next_row)

        if direction is None:
            correct: int | str = ""
        elif pd.isna(lab):
            correct = ""
        else:
            correct = 1 if int(lab) == direction else 0

        # Calculate PnL and risk metrics
        pnl_data = score_prediction_pnl(pred, pivot_row, next_row)
        
        new_rows.append(
            {
                "date": pivot_d.isoformat(),
                "signal": signal,
                "confidence": confidence,
                "actual_outcome": outcome_str,
                "correct": correct,
                "entry_price": pnl_data["entry_price"],
                "r1_level": pnl_data["r1_level"],
                "s1_level": pnl_data["s1_level"],
                "exit_price": pnl_data["exit_price"],
                "risk_reward": pnl_data["risk_reward"],
                "pnl_points": pnl_data["pnl_points"],
            }
        )

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        
        # Calculate consecutive count for each new row
        for idx in range(len(new_df)):
            write_header = not _LIVE_CSV_PATH.is_file()
            new_df.iloc[idx:idx+1].to_csv(
                _LIVE_CSV_PATH,
                mode="a",
                index=False,
                header=write_header,
            )
            write_header = False  # Only write header once
            # Recalculate streak after each append
            streak = get_consecutive_count()
            # Update the consecutive column in the file
            if _LIVE_CSV_PATH.is_file():
                temp_df = pd.read_csv(_LIVE_CSV_PATH)
                if "consecutive" not in temp_df.columns:
                    temp_df["consecutive"] = 0
                temp_df.iloc[-1, temp_df.columns.get_loc("consecutive")] = streak
                temp_df.to_csv(_LIVE_CSV_PATH, index=False)
        
        print(f"Appended {len(new_rows)} row(s) to {_LIVE_CSV_PATH.name}")

    _print_enhanced_summary()


if __name__ == "__main__":
    main()
