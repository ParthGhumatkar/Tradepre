"""
Backtester — Out-of-sample ensemble evaluation
Holds out the last N rows, trains fresh models only on earlier data,
then scores the ensemble on the holdout (no disk models used).

Run after label_creator.py: python backtester.py
"""

import json
import sys
from datetime import datetime

import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

import config
from model_trainer import get_feature_columns, get_intraday_feature_columns
from predictor import predict_single_row
from utils import ensure_dirs, load_csv, setup_logger

logger = setup_logger("backtester")


def _train_oos_models(train_df: pd.DataFrame, feature_cols: list):
    """Fit XGBoost, RF, and LR on train_df only; scaler fit on train only."""
    X_train = train_df[feature_cols].values
    y_train = train_df["target"].values.astype(int)

    xgb_model = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
    xgb_model.fit(X_train, y_train, verbose=False)

    rf_model = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
    rf_model.fit(X_train, y_train)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    lr_model = LogisticRegression(
        max_iter=1000, C=0.5, random_state=42, solver="lbfgs"
    )
    lr_model.fit(X_train_scaled, y_train)

    return {
        "xgboost": xgb_model,
        "random_forest": rf_model,
        "logistic": lr_model,
    }, scaler


def run_backtest(input_file: str = None, test_days: int = None):
    """
    True out-of-sample backtest: train only on rows before the holdout window,
    then predict the last ``test_days`` rows. Does not load or write models/.
    """
    ensure_dirs()
    input_file = input_file or config.LABELED_FILE
    test_days = test_days or config.TEST_SPLIT_DAYS

    logger.info(f"Loading data from {input_file}")
    df = load_csv(input_file)
    n = len(df)
    logger.info(
        "Loaded %s rows; holdout test window: last %s rows (not used in training)",
        n,
        test_days,
    )

    if n <= test_days:
        logger.error(
            "Need more than test_days=%s rows (got %s). Cannot backtest.",
            test_days,
            n,
        )
        return pd.DataFrame()

    train_df = df.iloc[:-test_days].copy()
    test_df = df.iloc[-test_days:].copy()
    min_train = 100
    if len(train_df) < min_train:
        logger.error(
            "Train split has only %s rows (need >= %s).",
            len(train_df),
            min_train,
        )
        return pd.DataFrame()

    feature_cols = get_feature_columns(df)
    models, scaler = _train_oos_models(train_df, feature_cols)

    logger.info(
        "\nNOTE: These are TRUE out-of-sample results.\n"
        "Models tested here were never trained on the test period."
    )

    results = []
    for _, row in test_df.iterrows():
        prediction = predict_single_row(row, models, scaler, feature_cols)
        actual = int(row["target"])

        ensemble_pred = prediction["ensemble"]["prediction"]
        signal = prediction["ensemble"]["signal"]
        confidence = prediction["ensemble"]["confidence"]
        avg_prob = prediction["ensemble"]["avg_probability"]

        date_str = (
            str(row["date"].date())
            if hasattr(row["date"], "date")
            else str(row["date"])
        )
        results.append({
            "date": date_str,
            "actual": actual,
            "ensemble_pred": ensemble_pred,
            "signal": signal,
            "confidence": confidence,
            "avg_probability": avg_prob,
            "xgb_pred": prediction["xgboost"]["prediction"],
            "rf_pred": prediction["random_forest"]["prediction"],
            "lr_pred": prediction["logistic"]["prediction"],
            "correct": int(ensemble_pred == actual) if ensemble_pred != -1 else None,
        })

    results_df = pd.DataFrame(results)

    logger.info("\n%s", "=" * 60)
    logger.info(
        "BACKTEST RESULTS — Last %s rows (out-of-sample, temp models)",
        test_days,
    )
    logger.info("%s", "=" * 60)

    total = len(results_df)
    traded = results_df[results_df["ensemble_pred"] != -1]
    no_trade = results_df[results_df["ensemble_pred"] == -1]

    logger.info("\nTotal days:     %s", total)
    logger.info(
        "Traded days:    %s (%.1f%%)",
        len(traded), len(traded) / total * 100 if total else 0.0,
    )
    logger.info(
        "No-trade days:  %s (%.1f%%)",
        len(no_trade), len(no_trade) / total * 100 if total else 0.0,
    )

    accuracy = precision = recall = f1 = None

    if len(traded) > 0:
        y_true = traded["actual"].values
        y_pred = traded["ensemble_pred"].values

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        logger.info("\n--- Traded days (ensemble vs actual, holdout only) ---")
        logger.info("Accuracy:   %.4f (%.1f%%)", accuracy, accuracy * 100)
        logger.info("Precision:  %.4f", precision)
        logger.info("Recall:     %.4f", recall)
        logger.info("F1 Score:   %.4f", f1)

        for conf in ["HIGH", "MEDIUM", "LOW"]:
            subset = traded[traded["confidence"] == conf]
            if len(subset) > 0:
                acc = accuracy_score(subset["actual"], subset["ensemble_pred"])
                logger.info(
                    "\n  %s confidence: %s trades, accuracy %.4f",
                    conf, len(subset), acc,
                )

        logger.info("\n--- Individual model accuracy (holdout, traded days) ---")
        for model_name, col in [
            ("XGBoost", "xgb_pred"),
            ("Random Forest", "rf_pred"),
            ("Logistic", "lr_pred"),
        ]:
            acc = accuracy_score(y_true, traded[col].values)
            logger.info("  %-20s  %.4f", model_name, acc)

        logger.info("\n--- Agreement analysis ---")
        unanimous = traded[
            (traded["xgb_pred"] == traded["rf_pred"]) &
            (traded["rf_pred"] == traded["lr_pred"])
        ]
        if len(unanimous) > 0:
            unan_acc = accuracy_score(unanimous["actual"], unanimous["ensemble_pred"])
            logger.info(
                "  All 3 agree:   %s days, accuracy %.4f",
                len(unanimous), unan_acc,
            )

        split = traded[
            ~((traded["xgb_pred"] == traded["rf_pred"]) &
              (traded["rf_pred"] == traded["lr_pred"]))
        ]
        if len(split) > 0:
            split_acc = accuracy_score(split["actual"], split["ensemble_pred"])
            logger.info(
                "  2-1 split:     %s days, accuracy %.4f",
                len(split), split_acc,
            )

    results_df.to_csv(config.BACKTEST_RESULTS_CSV, index=False)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "out_of_sample": True,
        "train_rows": int(len(train_df)),
        "test_days": test_days,
        "total_days": total,
        "traded_days": len(traded),
        "no_trade_days": len(no_trade),
        "accuracy": round(accuracy, 4) if len(traded) > 0 else None,
        "precision": round(precision, 4) if len(traded) > 0 else None,
        "recall": round(recall, 4) if len(traded) > 0 else None,
        "f1": round(f1, 4) if len(traded) > 0 else None,
    }
    with open(config.BACKTEST_SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("\nResults saved to %s/", config.OUTPUTS_DIR)

    if len(traded) > 0 and accuracy is not None:
        if accuracy >= config.ACCURACY_DEGRADED_THRESHOLD:
            logger.info(
                "\n✅ %.1f%% holdout accuracy — in line with walk-forward expectations",
                accuracy * 100,
            )
        elif accuracy >= config.ACCURACY_PAUSED_THRESHOLD:
            logger.info(
                "\n⚠️  %.1f%% holdout accuracy — marginal",
                accuracy * 100,
            )
        else:
            logger.info(
                "\n❌ %.1f%% holdout accuracy — weak on this split",
                accuracy * 100,
            )

    return results_df


def run_backtest_intraday(input_file: str | None = None, test_days: int | None = None):
    """
    Out-of-sample backtest on 5-minute labeled data.
    Hold out the last ``test_days`` distinct trade_date values (full days only).
    """
    ensure_dirs()
    input_file = input_file or config.LABELED_INTRADAY_FILE
    test_days = test_days or config.TEST_SPLIT_DAYS

    logger.info("Loading intraday data from %s", input_file)
    df = load_csv(input_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()

    dates = sorted(df["trade_date"].unique())
    n_dates = len(dates)
    if n_dates < 3:
        logger.error("Need at least 3 distinct trade dates (got %s).", n_dates)
        return pd.DataFrame()

    eff_test = min(test_days, max(1, n_dates - 2))
    if eff_test < test_days:
        logger.info(
            "Capping holdout to %s trading days (dataset has %s distinct trade dates).",
            eff_test,
            n_dates,
        )

    min_train = 100
    while eff_test >= 1:
        train_date_set = set(dates[:-eff_test])
        train_rows = int(df["trade_date"].isin(train_date_set).sum())
        if train_rows >= min_train or eff_test == 1:
            break
        eff_test -= 1

    test_date_set = set(dates[-eff_test:])
    train_date_set = set(dates[:-eff_test])

    train_df = df.loc[df["trade_date"].isin(train_date_set)].copy()
    test_df = df.loc[df["trade_date"].isin(test_date_set)].copy()
    if len(train_df) < min_train:
        logger.error(
            "Train split has only %s rows (need >= %s); try more intraday history.",
            len(train_df),
            min_train,
        )
        return pd.DataFrame()

    feature_cols = get_intraday_feature_columns(df)
    models, scaler = _train_oos_models(train_df, feature_cols)

    logger.info(
        "\nINTRADAY BACKTEST - hold out last %s trading days (%s rows)",
        eff_test,
        len(test_df),
    )

    results = []
    for _, row in test_df.iterrows():
        prediction = predict_single_row(row, models, scaler, feature_cols)
        actual = int(row["target"])

        ensemble_pred = prediction["ensemble"]["prediction"]
        signal = prediction["ensemble"]["signal"]
        confidence = prediction["ensemble"]["confidence"]
        avg_prob = prediction["ensemble"]["avg_probability"]

        ts = row["date"]
        date_str = str(ts) if pd.notna(ts) else ""

        results.append({
            "date": date_str,
            "trade_date": str(row["trade_date"].date()),
            "actual": actual,
            "ensemble_pred": ensemble_pred,
            "signal": signal,
            "confidence": confidence,
            "avg_probability": avg_prob,
            "xgb_pred": prediction["xgboost"]["prediction"],
            "rf_pred": prediction["random_forest"]["prediction"],
            "lr_pred": prediction["logistic"]["prediction"],
            "correct": int(ensemble_pred == actual) if ensemble_pred != -1 else None,
        })

    results_df = pd.DataFrame(results)

    total = len(results_df)
    traded = results_df[results_df["ensemble_pred"] != -1]
    no_trade = results_df[results_df["ensemble_pred"] == -1]

    logger.info("\nTotal 5-min bars (holdout days): %s", total)
    logger.info(
        "Traded bars: %s (%.1f%%)",
        len(traded),
        len(traded) / total * 100 if total else 0.0,
    )
    logger.info(
        "No-trade bars: %s (%.1f%%)",
        len(no_trade),
        len(no_trade) / total * 100 if total else 0.0,
    )

    accuracy = precision = recall = f1 = None
    if len(traded) > 0:
        y_true = traded["actual"].values
        y_pred = traded["ensemble_pred"].values
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        logger.info(
            "\nHoldout accuracy (traded bars): %.4f", accuracy,
        )

    results_df.to_csv(config.BACKTEST_RESULTS_5MIN_CSV, index=False)

    summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "intraday_5min",
        "out_of_sample": True,
        "train_rows": int(len(train_df)),
        "test_trading_days": eff_test,
        "total_bars": total,
        "traded_bars": len(traded),
        "no_trade_bars": len(no_trade),
        "accuracy": round(accuracy, 4) if accuracy is not None else None,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }
    with open(config.BACKTEST_SUMMARY_5MIN_JSON, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "\nIntraday backtest saved to %s and %s",
        config.BACKTEST_RESULTS_5MIN_CSV,
        config.BACKTEST_SUMMARY_5MIN_JSON,
    )
    return results_df


if __name__ == "__main__":
    if "--intraday" in sys.argv:
        run_backtest_intraday()
    else:
        run_backtest()
