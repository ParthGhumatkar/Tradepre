"""
Step 3 — Label Creation
The most critical step. Creates the target variable:
  1 = price hit R1 before S1 next day (bullish)
  0 = price hit S1 before R1 next day (bearish)
  NaN = neither was hit (skip row)

For daily data without intraday detail, we approximate using
next day's OHLC to determine which level was reached first.

Run after feature_engineer.py: python label_creator.py
Intraday: python label_creator.py --intraday
"""

import sys

import numpy as np
import pandas as pd

import config
from utils import calculate_pivot_levels, load_csv, save_csv, setup_logger

logger = setup_logger("label_creator")


def determine_r1_or_s1_hit_first(row: pd.Series) -> float:
    """
    Given today's pivot levels and TOMORROW's OHLC, determine if
    R1 was hit before S1 or vice versa.

    Logic using next day's candle:
    1. If next_high >= R1 and next_low <= S1:
       - Both were hit. Use candle direction as tiebreaker:
         - If open > close (bearish candle): likely S1 first → 0
         - If close > open (bullish candle): likely R1 first → 1
    2. If next_high >= R1 and next_low > S1: R1 hit, S1 not → 1
    3. If next_low <= S1 and next_high < R1: S1 hit, R1 not → 0
    4. If neither hit: NaN (no trade signal)
    """
    r1 = row["r1"]
    s1 = row["s1"]
    next_high = row["next_high"]
    next_low = row["next_low"]
    next_open = row["next_open"]
    next_close = row["next_close"]

    if pd.isna(r1) or pd.isna(s1) or pd.isna(next_high):
        return np.nan

    hit_r1 = next_high >= r1
    hit_s1 = next_low <= s1

    if hit_r1 and hit_s1:
        if next_close > next_open:
            return 1.0
        else:
            return 0.0
    elif hit_r1:
        return 1.0
    elif hit_s1:
        return 0.0
    else:
        return np.nan


def create_labels(
    input_file: str = None,
    output_file: str = None,
    symbol: str | None = None,
) -> pd.DataFrame:
    """
    Main labeling pipeline.
    Adds 'target' column and cleans the dataset for training.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    input_file = input_file or config.FEATURES_FILE
    output_file = output_file or config.LABELED_FILE

    logger.info(f"Loading features from {input_file}")
    df = load_csv(input_file)
    logger.info(f"Loaded {len(df)} rows")

    pivots_for_next_day = df.apply(
        lambda row: calculate_pivot_levels(row["high"], row["low"], row["close"]),
        axis=1,
        result_type="expand",
    )
    for col in pivots_for_next_day.columns:
        df[f"label_{col}"] = pivots_for_next_day[col]

    df["next_open"] = df["open"].shift(-1)
    df["next_high"] = df["high"].shift(-1)
    df["next_low"] = df["low"].shift(-1)
    df["next_close"] = df["close"].shift(-1)

    df["r1_for_label"] = df["label_r1"]
    df["s1_for_label"] = df["label_s1"]

    label_df = df.copy()
    label_df["r1"] = label_df["r1_for_label"]
    label_df["s1"] = label_df["s1_for_label"]

    logger.info("Applying R1/S1 labeling logic...")
    df["target"] = label_df.apply(determine_r1_or_s1_hit_first, axis=1)

    temp_cols = [
        "next_open", "next_high", "next_low", "next_close",
        "r1_for_label", "s1_for_label",
    ]
    label_cols = [c for c in df.columns if c.startswith("label_")]
    df.drop(columns=temp_cols + label_cols, inplace=True, errors="ignore")

    before_warmup = len(df)
    df = df.iloc[config.WARMUP_ROWS:]
    logger.info(f"Removed {config.WARMUP_ROWS} warmup rows ({before_warmup} → {len(df)})")

    before_na = len(df)
    df_clean = df.dropna(subset=["target"]).copy()
    skipped = before_na - len(df_clean)
    logger.info(f"Removed {skipped} rows where neither R1 nor S1 was hit")

    feature_cols = [
        c for c in df_clean.columns if c not in ["date", "target"]
    ]
    before_feat_na = len(df_clean)
    df_clean = df_clean.dropna(subset=feature_cols)
    logger.info(
        f"Removed {before_feat_na - len(df_clean)} rows with missing feature values"
    )

    df_clean.reset_index(drop=True, inplace=True)
    df_clean["target"] = df_clean["target"].astype(int)

    save_csv(df_clean, output_file)

    bullish = (df_clean["target"] == 1).sum()
    bearish = (df_clean["target"] == 0).sum()
    total = len(df_clean)

    print(f"\n--- Label Creation Complete ---")
    print(f"Total labeled rows:  {total}")
    print(f"Bullish (R1 first):  {bullish} ({bullish/total*100:.1f}%)")
    print(f"Bearish (S1 first):  {bearish} ({bearish/total*100:.1f}%)")
    print(f"Skipped (no hit):    {skipped}")
    print(
        f"Class balance:       "
        f"{'OK' if 0.35 < bullish/total < 0.65 else 'IMBALANCED — consider resampling'}"
    )
    print(f"Output:              {output_file}")

    return df_clean


def create_intraday_labels(
    input_file: str | None = None,
    output_file: str | None = None,
    symbol: str | None = None,
) -> pd.DataFrame:
    """
    Intraday R1/S1 first-touch labels within LABEL_HORIZON bars, same day only.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    input_file = input_file or config.FEATURES_INTRADAY_FILE
    output_file = output_file or config.LABELED_INTRADAY_FILE

    logger.info("Loading intraday features from %s", input_file)
    df = load_csv(input_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    n = len(df)
    logger.info("Loaded %s rows", n)

    r1_factor = 1.0 - config.LEVEL_TOUCH_BUFFER
    s1_factor = 1.0 + config.LEVEL_TOUCH_BUFFER
    horizon = int(config.LABEL_HORIZON)

    labels = np.full(n, np.nan, dtype=float)

    for td, g in df.groupby("trade_date", sort=True):
        idx_list = g.index.tolist()
        for pos, i in enumerate(idx_list):
            r1 = df.at[i, "r1"]
            s1 = df.at[i, "s1"]
            if pd.isna(r1) or pd.isna(s1):
                continue

            r1_line = float(r1) * r1_factor
            s1_line = float(s1) * s1_factor

            future_idx = idx_list[pos + 1 : pos + 1 + horizon]
            if not future_idx:
                continue

            for j in future_idx:
                h = float(df.at[j, "high"])
                lo = float(df.at[j, "low"])
                hit_r = h >= r1_line
                hit_s = lo <= s1_line
                if hit_r and hit_s:
                    labels[i] = (
                        1.0
                        if float(df.at[j, "close"]) > float(df.at[j, "open"])
                        else 0.0
                    )
                    break
                if hit_r:
                    labels[i] = 1.0
                    break
                if hit_s:
                    labels[i] = 0.0
                    break

    df["target"] = labels

    before_warmup = len(df)
    df = df.iloc[config.WARMUP_ROWS :].copy()
    logger.info(
        "Removed %s warmup rows (%s → %s)",
        config.WARMUP_ROWS,
        before_warmup,
        len(df),
    )

    before_na = len(df)
    df_clean = df.dropna(subset=["target"]).copy()
    skipped_no_hit = before_na - len(df_clean)
    logger.info("Removed %s rows with no R1/S1 resolution in horizon", skipped_no_hit)

    feature_cols = [c for c in df_clean.columns if c not in ["date", "target"]]
    before_feat_na = len(df_clean)
    df_clean = df_clean.dropna(subset=feature_cols)
    logger.info(
        "Removed %s rows with missing feature values", before_feat_na - len(df_clean)
    )

    df_clean.reset_index(drop=True, inplace=True)
    df_clean["target"] = df_clean["target"].astype(int)

    save_csv(df_clean, output_file)

    bullish = int((df_clean["target"] == 1).sum())
    bearish = int((df_clean["target"] == 0).sum())
    total = len(df_clean)
    horizon_min = config.LABEL_HORIZON * 5

    print("\n--- Intraday Label Creation Complete ---")
    print(f"Total candles labeled:  {total}")
    if total:
        print(f"Bullish (R1 first):     {bullish} ({bullish/total*100:.1f}%)")
        print(f"Bearish (S1 first):     {bearish} ({bearish/total*100:.1f}%)")
    else:
        print("Bullish (R1 first):     0")
        print("Bearish (S1 first):     0")
    print(f"Skipped (no label):     {skipped_no_hit}")
    print(
        f"Class balance:          "
        f"{'OK' if total and 0.35 < bullish/total < 0.65 else 'IMBALANCED — consider resampling'}"
    )
    print(
        f"LABEL_HORIZON:          {config.LABEL_HORIZON} bars "
        f"(≈ {horizon_min} minutes lookahead)"
    )
    print(f"Output:                 {output_file}")

    return df_clean


if __name__ == "__main__":
    _sym = config.cli_symbol_from_argv()
    if _sym:
        config.apply_symbol_context(_sym)
    if "--intraday" in sys.argv:
        create_intraday_labels(symbol=_sym)
    else:
        create_labels(symbol=_sym)
