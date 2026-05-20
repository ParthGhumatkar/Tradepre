"""
Standalone pipeline diagnostics.
Run from the tradepre folder: python debug_tool.py (checks 1–7)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import dotenv_values

import config

# Deferred imports inside checks where failure is informative
_PLACEHOLDER_FRAGMENTS = (
    "your_kite_api_key",
    "your_kite_api_secret",
    "your_access_token",
    "your_openai_key",
    "your_access_token_here",
    "your_kite_api_key_here",
    "your_kite_api_secret_here",
    "your_openai_api_key_here",
)

_ENV_KEYS = (
    "KITE_API_KEY",
    "KITE_API_SECRET",
    "KITE_ACCESS_TOKEN",
    "OPENAI_API_KEY",
)

_MODEL_FILES = (
    ("xgboost.pkl", config.XGBOOST_MODEL_FILE),
    ("random_forest.pkl", config.RANDOM_FOREST_MODEL_FILE),
    ("logistic.pkl", config.LOGISTIC_MODEL_FILE),
    ("scaler.pkl", config.SCALER_MODEL_FILE),
    ("feature_cols.pkl", config.FEATURE_COLS_MODEL_FILE),
)


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    s = str(value).strip()
    if not s:
        return True
    low = s.lower()
    return any(p in low for p in _PLACEHOLDER_FRAGMENTS)


def _print_key_status(name: str, status: str) -> None:
    print(f"  {name}: {status}")


def check_1_env() -> str:
    """CHECK 1 — ENV & CREDENTIALS"""
    print("\n" + "=" * 60)
    print("CHECK 1 — ENV & CREDENTIALS")
    print("=" * 60)

    env_path = config.ENV_PATH
    if not env_path.is_file():
        print(f"  .env file not found at {env_path}")
        for k in _ENV_KEYS:
            _print_key_status(k, "MISSING")
        return "FAIL — create .env from .env.example"

    raw = dotenv_values(env_path)
    all_ok = True
    token_for_profile: str | None = None

    for key in _ENV_KEYS:
        val = raw.get(key)
        if val is None or str(val).strip() == "":
            _print_key_status(key, "MISSING")
            all_ok = False
            continue
        if _is_placeholder(val):
            _print_key_status(key, "FAIL (placeholder)")
            all_ok = False
            continue
        _print_key_status(key, "PASS")
        if key == "KITE_ACCESS_TOKEN":
            token_for_profile = str(val).strip()

    token_status_line = ""
    if token_for_profile and not _is_placeholder(token_for_profile):
        try:
            from kiteconnect import KiteConnect

            kite = KiteConnect(api_key=str(raw.get("KITE_API_KEY", "")).strip())
            kite.set_access_token(token_for_profile)
            kite.profile()
            print("  Kite session: TOKEN VALID")
            token_status_line = "TOKEN VALID"
        except ImportError:
            print("  Kite session: SKIP (kiteconnect not installed)")
            token_status_line = "SKIP"
        except Exception as e:
            print(
                "  Kite session: TOKEN EXPIRED — run python kite_auth.py\n"
                f"    ({e})"
            )
            token_status_line = "TOKEN EXPIRED"
            all_ok = False
    elif raw.get("KITE_ACCESS_TOKEN"):
        print("  Kite session: (skipped — token missing or placeholder)")
    else:
        print("  Kite session: (skipped — no token)")
        all_ok = False

    if all_ok and token_status_line != "TOKEN EXPIRED":
        return "PASS"
    if token_status_line == "TOKEN EXPIRED":
        return "FAIL — run python kite_auth.py"
    return "FAIL — fix .env placeholders or missing keys"


def _csv_info(path: Path) -> tuple[int, str, str] | None:
    if not path.is_file():
        return None
    df = pd.read_csv(path, parse_dates=["date"])
    if df.empty:
        return 0, "", ""
    dmin = df["date"].min()
    dmax = df["date"].max()
    return len(df), str(dmin.date()), str(dmax.date())


def check_2_data() -> str:
    """CHECK 2 — DATA FILES"""
    print("\n" + "=" * 60)
    print("CHECK 2 — DATA FILES")
    print("=" * 60)

    files = [
        ("raw OHLCV", _project_root() / config.RAW_DATA_FILE),
        ("features", _project_root() / config.FEATURES_FILE),
        ("labeled", _project_root() / config.LABELED_FILE),
    ]
    ok = True
    labeled_rows = 0

    for label, path in files:
        info = _csv_info(path)
        if info is None:
            print(f"  {path.name}: MISSING")
            ok = False
            continue
        n, d0, d1 = info
        if n == 0:
            print(f"  {path.name}: FOUND (0 rows)")
            ok = False
        else:
            print(f"  {path.name}: FOUND ({n} rows, {d0} to {d1})")
        if "labeled" in path.name:
            labeled_rows = n

    labeled_path = _project_root() / config.LABELED_FILE
    if labeled_path.is_file():
        df = pd.read_csv(labeled_path, parse_dates=["date"])
        if not df.empty and "target" in df.columns:
            t = df["target"]
            n = len(t)
            bull = int((t == 1).sum())
            bear = int((t == 0).sum())
            print(
                f"  Class balance: {100 * bull / n:.1f}% bullish / "
                f"{100 * bear / n:.1f}% bearish"
            )
        if labeled_rows > 0 and labeled_rows < 300:
            print(
                f"  WARNING: labeled file has only {labeled_rows} rows "
                "(recommended: 300+)"
            )

    return "PASS" if ok else "FAIL — run data_collector / feature_engineer / label_creator"


def check_3_models() -> str:
    """CHECK 3 — TRAINED MODELS"""
    print("\n" + "=" * 60)
    print("CHECK 3 — TRAINED MODELS")
    print("=" * 60)

    all_found = True
    for name, rel in _MODEL_FILES:
        path = _project_root() / rel
        if path.is_file():
            print(f"  {name}: FOUND")
        else:
            print(f"  {name}: MISSING")
            all_found = False

    if not all_found:
        return "MISSING — run python model_trainer.py"

    fc_path = _project_root() / config.FEATURE_COLS_MODEL_FILE
    feature_cols = joblib.load(fc_path)
    print(f"  feature_cols.pkl: {len(feature_cols)} features")

    xgb_path = _project_root() / config.XGBOOST_MODEL_FILE
    xgb = joblib.load(xgb_path)
    n_est = getattr(xgb, "n_estimators", None)
    print(f"  xgboost.pkl: loaded, n_estimators={n_est}")
    return "PASS"


def check_4_features() -> str:
    """CHECK 4 — FEATURE INTEGRITY"""
    print("\n" + "=" * 60)
    print("CHECK 4 — FEATURE INTEGRITY")
    print("=" * 60)

    labeled_path = _project_root() / config.LABELED_FILE
    if not labeled_path.is_file():
        print("  Skipped — labeled CSV missing")
        return "SKIP (no labeled file)"

    df = pd.read_csv(labeled_path, parse_dates=["date"])
    if df.empty:
        print("  Labeled file is empty")
        return "FAIL — empty labeled file"

    feature_cols = [c for c in df.columns if c not in ("date", "target")]
    nan_counts = df[feature_cols].isna().sum()
    bad_nan = nan_counts[nan_counts > 0]
    if bad_nan.empty:
        print("  NaN in feature columns: none")
    else:
        print("  NaN counts per column (feature columns only):")
        for col, cnt in bad_nan.items():
            print(f"    {col}: {int(cnt)}")

    if "target" not in df.columns:
        print("  No 'target' column")
        return "FAIL"

    t = df["target"]
    invalid = t[~t.isin([0, 1])]
    if invalid.empty:
        print("  target: only 0 and 1")
    else:
        print(f"  target anomalies: {len(invalid)} non-(0,1) values")
        print(f"    unique bad values: {invalid.unique().tolist()[:10]}")

    d = df["date"]
    dupes = d.duplicated().sum()
    is_sorted = d.is_monotonic_increasing
    if dupes == 0 and is_sorted:
        print("  date: sorted ascending, no duplicates")
    else:
        print(f"  date: sorted={is_sorted}, duplicate dates={int(dupes)}")

    raw_path = _project_root() / config.RAW_DATA_FILE
    warmup_ok = True
    if raw_path.is_file():
        raw = pd.read_csv(raw_path, parse_dates=["date"]).sort_values("date")
        lab = df.sort_values("date")
        first_lab = lab["date"].iloc[0]
        pos = int(raw["date"].searchsorted(first_lab, side="left"))
        if pos < config.WARMUP_ROWS:
            print(
                f"  Warmup: first labeled date aligns before raw row index "
                f"{config.WARMUP_ROWS} (index {pos}) — warmup may be wrong"
            )
            warmup_ok = False
        else:
            print(
                f"  Warmup: first labeled date aligns at raw index {pos} "
                f"(>= {config.WARMUP_ROWS})"
            )
    else:
        print("  Warmup: skipped (raw file missing)")

    failed = (
        not bad_nan.empty
        or not invalid.empty
        or dupes > 0
        or not is_sorted
        or not warmup_ok
    )
    return "FAIL — fix labeled data or regenerate" if failed else "PASS"


def check_5_pipeline() -> str:
    """CHECK 5 — PIPELINE DRY RUN"""
    print("\n" + "=" * 60)
    print("CHECK 5 — PIPELINE DRY RUN")
    print("=" * 60)

    features_path = _project_root() / config.FEATURES_FILE
    if not features_path.is_file():
        print("  features CSV missing")
        return "FAIL — run feature_engineer.py"

    try:
        from predictor import load_models, predict_single_row

        models, scaler, feature_cols = load_models()
    except Exception as e:
        print(f"  load_models failed: {e}")
        return "FAIL — train or fix models"

    df = pd.read_csv(features_path, parse_dates=["date"])
    if df.empty:
        print("  features file empty")
        return "FAIL"

    row = df.iloc[-1]

    try:
        result = predict_single_row(row, models, scaler, feature_cols)
    except Exception as e:
        print(f"  predict_single_row failed: {e}")
        # Narrow down which model fails
        try:
            X = row[feature_cols].values.reshape(1, -1)
        except Exception as e2:
            print(f"  Feature row build failed: {e2}")
            return "FAIL — feature mismatch vs feature_cols.pkl"

        for name, key in (
            ("XGBoost", "xgboost"),
            ("Random Forest", "random_forest"),
            ("Logistic", "logistic"),
        ):
            try:
                m = models[key]
                if key == "logistic":
                    Xs = scaler.transform(X)
                    m.predict_proba(Xs)
                else:
                    m.predict_proba(X)
                print(f"    {name}: OK in isolation")
            except Exception as me:
                print(f"    {name}: FAILED — {me}")
        return "FAIL — see errors above"

    print("  Prediction output:")
    print(json.dumps(result, indent=2, default=str))
    return "PASS"


def check_6_openai() -> str:
    """CHECK 6 — OPENAI API"""
    print("\n" + "=" * 60)
    print("CHECK 6 — OPENAI API")
    print("=" * 60)

    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or _is_placeholder(key):
        print("  OPENAI_API_KEY missing or placeholder")
        return "FAIL — set OPENAI_API_KEY in .env"

    try:
        from openai import OpenAI

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
        response = client.chat.completions.create(
            model=config.OPENAI_MODEL,
            max_tokens=10,
            messages=[{"role": "user", "content": "Reply with the single word OK"}],
        )
        result = (response.choices[0].message.content or "").strip()
        print(f"  Response: {result!r}")
        print("  OPENAI API LIVE")
        return "PASS"
    except Exception as e:
        print(f"  OPENAI API FAILED — {e}")
        return f"FAIL — {e}"


def check_7_intraday_leakage() -> str:
    """CHECK 7 — INTRADAY FEATURE LEAKAGE SCAN"""
    print("\n" + "=" * 60)
    print("CHECK 7 - INTRADAY FEATURE LEAKAGE SCAN")
    print("=" * 60)

    root = _project_root()
    labeled_path = root / config.LABELED_INTRADAY_FILE
    feat_path = root / config.FEATURES_INTRADAY_FILE
    fc_path = root / config.FEATURE_COLS_MODEL_5MIN_FILE
    imp_path = root / config.FEATURE_IMPORTANCE_5MIN_CSV

    fail_high_corr = False
    fail_concentration = False
    fail_future = False
    medium_corr_count = 0
    high_corr_count = 0
    clean_corr_count = 0
    warn_fold = False

    # SUB-CHECK 7A - PIVOT CORRELATION TEST
    print("\n  SUB-CHECK 7A - PIVOT CORRELATION TEST")
    if not labeled_path.is_file():
        print(f"  SKIP - {labeled_path.name} not found")
        return "SKIP — run intraday label_creator first"

    lab = pd.read_csv(labeled_path, parse_dates=["date"])
    if "trade_date" in lab.columns:
        lab["trade_date"] = pd.to_datetime(lab["trade_date"]).dt.normalize()
    if "target" not in lab.columns or lab.empty:
        print("  SKIP - labeled intraday has no target or is empty")
        return "SKIP — intraday labeled file unusable"

    y = lab["target"].astype(float)
    feature_cols: list = []
    if fc_path.is_file():
        feature_cols = list(joblib.load(fc_path))
    else:
        print("  feature_cols_5min.pkl: MISSING - using model_trainer columns")
        from model_trainer import get_intraday_feature_columns

        feature_cols = get_intraday_feature_columns(lab)

    try:
        from scipy.stats import pearsonr as _pearsonr_scipy
    except ImportError:
        _pearsonr_scipy = None

    for col in feature_cols:
        if col not in lab.columns:
            continue
        s = pd.to_numeric(lab[col], errors="coerce")
        mask = s.notna() & y.notna()
        if int(mask.sum()) < 2:
            continue
        if _pearsonr_scipy is not None:
            r, _ = _pearsonr_scipy(s[mask].values, y[mask].values)
            r = float(r) if np.isfinite(r) else 0.0
        else:
            r = float(s.corr(y))
            if not np.isfinite(r):
                r = 0.0

        ar = abs(float(r))
        if ar > 0.3:
            fail_high_corr = True
            high_corr_count += 1
            print(f"  [!] HIGH CORRELATION: {col}  r={r:.2f}")
        elif ar > 0.15:
            medium_corr_count += 1
            print(f"  [*] MEDIUM CORRELATION: {col}  r={r:.2f}")
        else:
            clean_corr_count += 1

    n_checked = high_corr_count + medium_corr_count + clean_corr_count
    if n_checked > 0:
        print(f"  [+] {clean_corr_count} features below correlation threshold")

    # SUB-CHECK 7B - SINGLE CLASS FOLD DETECTOR
    print("\n  SUB-CHECK 7B - SINGLE CLASS FOLD DETECTOR")
    if "trade_date" not in lab.columns:
        print("  SKIP - labeled file has no trade_date (required for walk-forward)")
        valid_folds = skip_folds = 0
    else:
        from model_trainer import walk_forward_split_by_trade_date

        valid_folds = 0
        skip_folds = 0
        for fold, _tr, te in walk_forward_split_by_trade_date(lab):
            yt = lab.loc[te, "target"]
            bear = int((yt == 0).sum())
            bull = int((yt == 1).sum())
            if bear > 0 and bull > 0:
                valid_folds += 1
                print(
                    f"  Fold {fold}: BOTH CLASSES (bearish={bear}, bullish={bull}) [+]"
                )
            else:
                skip_folds += 1
                warn_fold = True
                print(
                    f"  Fold {fold}: SINGLE CLASS (bearish={bear}, bullish={bull}) "
                    f"[!] SKIP"
                )

    if "trade_date" in lab.columns:
        if valid_folds + skip_folds == 0:
            print("  (no walk-forward folds produced - too few trade dates)")
        else:
            print(f"  Total: {valid_folds} folds valid, {skip_folds} folds skipped")

    # SUB-CHECK 7C - FUTURE DATA SCAN
    print("\n  SUB-CHECK 7C - FUTURE DATA SCAN")
    if not feat_path.is_file():
        print(f"  SKIP - {feat_path.name} not found")
    else:
        fdf = pd.read_csv(feat_path, parse_dates=["date"])
        ohlcv = ("open", "high", "low", "close", "volume")
        if not all(c in fdf.columns for c in ohlcv):
            print("  SKIP - features file missing OHLCV columns")
        else:
            n = len(fdf)
            if n < 3:
                print("  SKIP - not enough rows to sample")
            else:
                rng = np.random.default_rng(42)
                max_i = n - 2
                k = min(100, max_i + 1)
                sample_idx = rng.choice(np.arange(0, max_i + 1), size=k, replace=False)
                bad_cols: set[str] = set()
                atol = 1e-6
                skip_cols = {
                    "date",
                    "trade_date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "pivot",
                    "r1",
                    "r2",
                    "r3",
                    "s1",
                    "s2",
                    "s3",
                    "tc",
                    "bc",
                    "cpr_width_pct",
                }
                for N in sample_idx:
                    next_ohlcv = fdf.iloc[N + 1]
                    next_vals = np.array(
                        [
                            float(next_ohlcv["open"]),
                            float(next_ohlcv["high"]),
                            float(next_ohlcv["low"]),
                            float(next_ohlcv["close"]),
                            float(next_ohlcv["volume"]),
                        ],
                        dtype=np.float64,
                    )
                    for col in fdf.columns:
                        if col in skip_cols:
                            continue
                        v = fdf.iloc[N][col]
                        if pd.isna(v):
                            continue
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            continue
                        if np.any(np.isclose(fv, next_vals, rtol=0.0, atol=atol)):
                            bad_cols.add(str(col))

                if bad_cols:
                    fail_future = True
                    for c in sorted(bad_cols):
                        print(f"  [!] FUTURE LEAK DETECTED in {c}")
                else:
                    print("  [+] No future data detected in sample")

    # SUB-CHECK 7D - FEATURE IMPORTANCE CONCENTRATION
    print("\n  SUB-CHECK 7D - FEATURE IMPORTANCE CONCENTRATION")
    if not imp_path.is_file():
        print(f"  SKIP - {imp_path.name} not found")
    else:
        imp_df = pd.read_csv(imp_path, index_col=0)
        s = imp_df.squeeze("columns")
        s = s[s.index.notna() & (s.index.astype(str).str.strip() != "")]
        if s.empty:
            print("  SKIP - importance file empty")
        else:
            s = s.sort_values(ascending=False)
            total_imp = float(s.sum())
            if total_imp <= 0:
                print("  SKIP - zero total importance")
            else:
                top3 = s.head(3)
                top3_sum = float(top3.sum())
                pct = 100.0 * top3_sum / total_imp
                names = ", ".join(top3.index.astype(str).tolist())
                if pct > 50:
                    fail_concentration = True
                    print(
                        f"  [!] CONCENTRATION RISK: top 3 features = {pct:.0f}% "
                        f"of model weight. Likely leakage or proxy signal."
                    )
                    print(f"    Top features: {names}")
                elif pct < 30:
                    print("  [+] Importance well distributed across features")
                else:
                    print(
                        f"  (top 3 = {pct:.0f}% of total — between 30% and 50%)"
                    )

    # FINAL STATUS
    print("\n  CHECK 7 STATUS:")
    if fail_high_corr or fail_concentration:
        print(
            "  STATUS: FAIL - HIGH correlation and/or importance concentration > 50%"
        )
        return "FAIL — intraday leakage scan (7A/7D)"
    if fail_future:
        print("  STATUS: FAIL - possible future data leak (7C)")
        return "FAIL — intraday leakage scan (7C)"
    if medium_corr_count > 0 and warn_fold:
        print(
            "  STATUS: WARN - MEDIUM RISK correlations and/or single-class folds"
        )
        return "WARN — intraday leakage scan (7A/7B)"
    if medium_corr_count > 0:
        print("  STATUS: WARN - only MEDIUM RISK correlations")
        return "WARN — intraday leakage scan (7A medium only)"
    if warn_fold:
        print("  STATUS: WARN - single-class walk-forward folds (7B)")
        return "WARN — intraday leakage scan (7B)"
    print("  STATUS: PASS - all sub-checks clean")
    return "PASS"


def _next_step(results: dict[int, str]) -> str:
    if not results.get(1, "").startswith("PASS"):
        if "TOKEN EXPIRED" in results.get(1, ""):
            return "python kite_auth.py"
        return "Edit .env (see CHECK 1 details above)"
    if not results.get(2, "").startswith("PASS"):
        return (
            "python data_collector.py && python feature_engineer.py && "
            "python label_creator.py"
        )
    if not results.get(3, "").startswith("PASS"):
        return "python model_trainer.py"
    if not results.get(4, "").startswith("PASS"):
        return "python label_creator.py or regenerate pipeline from raw data"
    if not results.get(5, "").startswith("PASS"):
        return "Fix CHECK 5 errors (features CSV vs trained models)"
    if not results.get(6, "").startswith("PASS"):
        return "Fix OpenAI API key or network (see CHECK 6)"
    if not results.get(7, "").startswith(("PASS", "SKIP")):
        return "Review intraday leakage scan (see CHECK 7)"
    return "python run_daily.py"


def main() -> None:
    parser = argparse.ArgumentParser(description="TradePre pipeline diagnostics")
    parser.add_argument(
        "--check",
        type=int,
        choices=range(1, 8),
        metavar="N",
        help="Run only check N (1–7)",
    )
    args = parser.parse_args()

    checks = [args.check] if args.check else [1, 2, 3, 4, 5, 6, 7]

    runners = {
        1: check_1_env,
        2: check_2_data,
        3: check_3_models,
        4: check_4_features,
        5: check_5_pipeline,
        6: check_6_openai,
        7: check_7_intraday_leakage,
    }

    results: dict[int, str] = {}
    for n in checks:
        results[n] = runners[n]()

    if len(checks) == 7:
        print("\n" + "=" * 60)
        print("FINAL SUMMARY")
        print("=" * 60)

        lines = [
            ("1", "ENV & CREDENTIALS", results.get(1, "?")),
            ("2", "DATA FILES", results.get(2, "?")),
            ("3", "TRAINED MODELS", results.get(3, "?")),
            ("4", "FEATURE INTEGRITY", results.get(4, "?")),
            ("5", "PIPELINE DRY RUN", results.get(5, "?")),
            ("6", "OPENAI API", results.get(6, "?")),
            ("7", "INTRADAY LEAKAGE SCAN", results.get(7, "?")),
        ]
        for cid, name, status in lines:
            print(f"  CHECK {cid}  {name:24s} {status}")

        def _ok_for_ready(s: str) -> bool:
            return s.startswith("PASS") or s.startswith("SKIP")

        ready = all(_ok_for_ready(results.get(i, "")) for i in range(1, 8))
        status_word = "READY" if ready else "NOT READY"
        print(f"\n  Pipeline status: {status_word}")
        print(f"  Next step: {_next_step(results)}")


if __name__ == "__main__":
    main()
    sys.exit(0)
