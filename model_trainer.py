"""
Step 4 — Model Training
Trains the ensemble: XGBoost, Random Forest, Logistic Regression.
Uses walk-forward validation (NOT random split — no future leakage).

Run after label_creator.py: python model_trainer.py
"""

import sys

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

import config
from utils import ensure_dirs, load_csv, setup_logger

logger = setup_logger("model_trainer")


# above_r1 / below_s1 excluded: economically correlated
# with the pivot-based label even though not the same
# S1/R1 instance (see leakage audit Type 2 SUSPECTED).
EXCLUDE_COLS = [
    "date", "target",
    "open", "high", "low", "close", "volume",
    "ema_9", "ema_20", "ema_50",
    "bb_upper", "bb_lower",
    "pivot", "tc", "bc",
    "r1", "r2", "r3",
    "s1", "s2", "s3",
    "obv",
    "volume_ma20",
    "above_r1",
    "below_s1",
    "cpr_source",
]


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature column names."""
    return [c for c in df.columns if c not in EXCLUDE_COLS]


def get_intraday_feature_columns(df: pd.DataFrame) -> list:
    """Feature columns for 5-min training (excludes trade_date in addition to daily logic)."""
    # Confirmed leakage via debug_tool CHECK 7 (r=0.87, 0.64, 0.73):
    # All three use same-day S1/R1/pivot as the label definition.
    # Removed after correlation audit. dist_from_vwap_pct kept
    # as it is a legitimate intraday momentum signal (r=0.54).
    _intraday_leakage_cols = (
        "dist_from_s1_pct",
        "dist_from_r1_pct",
        "dist_from_pivot_pct",
    )
    return [
        c
        for c in get_feature_columns(df)
        if c != "trade_date" and c not in _intraday_leakage_cols
    ]


def walk_forward_split(df: pd.DataFrame, n_folds: int = None, test_days: int = None):
    """
    Walk-forward validation: train on past, test on future.
    Yields (train_idx, test_idx) tuples.

    Example with 600 rows, 5 folds, 60-day test:
      Fold 1: Train[0:300],   Test[300:360]
      Fold 2: Train[0:360],   Test[360:420]
      Fold 3: Train[0:420],   Test[420:480]
      Fold 4: Train[0:480],   Test[480:540]
      Fold 5: Train[0:540],   Test[540:600]
    """
    n_folds = n_folds or config.WALK_FORWARD_FOLDS
    test_days = test_days or config.TEST_SPLIT_DAYS
    n = len(df)

    for fold in range(n_folds):
        test_end = n - (n_folds - fold - 1) * test_days
        test_start = test_end - test_days
        train_end = test_start

        if train_end < 100:
            continue

        train_idx = list(range(0, train_end))
        test_idx = list(range(test_start, min(test_end, n)))

        yield fold + 1, train_idx, test_idx


def walk_forward_split_by_trade_date(
    df: pd.DataFrame,
    n_folds: int | None = None,
    test_days: int | None = None,
    min_train_rows: int = 100,
):
    """
    Walk-forward folds on full trading days only (no day split across train/test).
    test_days = number of distinct trade_date values in each test window.
    """
    n_folds = n_folds or config.WALK_FORWARD_FOLDS_INTRADAY
    test_days = test_days or config.TEST_SPLIT_DAYS

    dates = sorted(pd.to_datetime(df["trade_date"]).dt.normalize().unique())
    n_dates = len(dates)
    if n_dates < 3:
        return

    eff_test = min(test_days, max(1, n_dates // (n_folds + 2)))

    for fold in range(n_folds):
        test_end_idx = n_dates - (n_folds - fold - 1) * eff_test
        test_start_idx = test_end_idx - eff_test
        train_end_idx = test_start_idx

        if train_end_idx <= 0 or test_start_idx >= test_end_idx or test_end_idx > n_dates:
            continue

        train_dates = dates[:train_end_idx]
        test_dates = dates[test_start_idx:test_end_idx]

        train_idx = df.index[df["trade_date"].isin(train_dates)].tolist()
        test_idx = df.index[df["trade_date"].isin(test_dates)].tolist()

        if len(train_idx) < min_train_rows or not test_idx:
            continue

        y_test = df.loc[test_idx, "target"].values
        unique_classes = len(np.unique(y_test))
        fold_num = fold + 1
        if unique_classes < 2:
            logger.warning(
                "Fold %s: skipping - single class in test set (%s rows)",
                fold_num,
                len(test_idx),
            )
            continue

        yield fold_num, train_idx, test_idx


def train_xgboost(X_train, y_train):
    """Train XGBoost and return the fitted model."""
    model = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
    # eval_set intentionally omitted: passing the test fold
    # would enable early_stopping_rounds to use holdout data.
    # Monitor training loss via cross-validation instead.
    model.fit(X_train, y_train, verbose=False)
    return model


def train_random_forest(X_train, y_train):
    """Train Random Forest and return model."""
    model = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
    model.fit(X_train, y_train)
    return model


def train_logistic_regression(X_train, y_train, scaler=None):
    """Train Logistic Regression (needs scaled features)."""
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
    else:
        X_scaled = scaler.transform(X_train)

    model = LogisticRegression(
        max_iter=1000, C=0.5, random_state=42, solver="lbfgs"
    )
    model.fit(X_scaled, y_train)
    return model, scaler


def evaluate_model(name: str, y_true, y_pred, y_proba):
    """Log classification metrics for one model on a validation fold."""
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    logger.info("\n  %s:", name)
    logger.info("    Accuracy: %.4f  |  AUC: %.4f", acc, auc)
    logger.info("    Confusion Matrix:\n%s", cm)

    return {"name": name, "accuracy": acc, "auc": auc}


def train_all_models(input_file: str = None, symbol: str | None = None):
    """
    Main training pipeline with walk-forward validation.
    """
    if symbol:
        config.apply_symbol_context(symbol)
    ensure_dirs()
    input_file = input_file or config.LABELED_FILE

    logger.info(f"Loading labeled data from {input_file}")
    df = load_csv(input_file)
    logger.info(f"Loaded {len(df)} labeled rows")

    feature_cols = get_feature_columns(df)
    logger.info(f"Using {len(feature_cols)} features: {feature_cols}")

    all_results = {"xgboost": [], "random_forest": [], "logistic": []}

    logger.info("\n%s", "=" * 60)
    logger.info("WALK-FORWARD VALIDATION")
    logger.info("%s", "=" * 60)

    for fold, train_idx, test_idx in walk_forward_split(df):
        logger.info("\n--- Fold %s ---", fold)
        logger.info(
            "  Train: rows %s-%s (%s rows)",
            train_idx[0], train_idx[-1], len(train_idx),
        )
        logger.info(
            "  Test:  rows %s-%s (%s rows)",
            test_idx[0], test_idx[-1], len(test_idx),
        )

        X_train = df.loc[train_idx, feature_cols].values
        y_train = df.loc[train_idx, "target"].values
        X_test = df.loc[test_idx, feature_cols].values
        y_test = df.loc[test_idx, "target"].values

        xgb_model = train_xgboost(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        result = evaluate_model("XGBoost", y_test, xgb_pred, xgb_proba)
        all_results["xgboost"].append(result)

        rf_model = train_random_forest(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_proba = rf_model.predict_proba(X_test)[:, 1]
        result = evaluate_model("Random Forest", y_test, rf_pred, rf_proba)
        all_results["random_forest"].append(result)

        lr_model, scaler = train_logistic_regression(X_train, y_train)
        X_test_scaled = scaler.transform(X_test)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
        result = evaluate_model("Logistic Regression", y_test, lr_pred, lr_proba)
        all_results["logistic"].append(result)

    logger.info("\n%s", "=" * 60)
    logger.info("AVERAGE RESULTS ACROSS FOLDS")
    logger.info("%s", "=" * 60)

    for model_name, results in all_results.items():
        avg_acc = np.mean([r["accuracy"] for r in results])
        avg_auc = np.mean([r["auc"] for r in results])
        logger.info("  %-20s  Acc: %.4f  AUC: %.4f", model_name, avg_acc, avg_auc)

    logger.info("\n--- Training final models on full dataset ---")

    X_all = df[feature_cols].values
    y_all = df["target"].values

    final_xgb = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
    final_xgb.fit(X_all, y_all, verbose=False)

    final_rf = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
    final_rf.fit(X_all, y_all)

    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X_all)
    final_lr = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    final_lr.fit(X_all_scaled, y_all)

    joblib.dump(final_xgb, config.XGBOOST_MODEL_FILE)
    joblib.dump(final_rf, config.RANDOM_FOREST_MODEL_FILE)
    joblib.dump(final_lr, config.LOGISTIC_MODEL_FILE)
    joblib.dump(final_scaler, config.SCALER_MODEL_FILE)
    joblib.dump(feature_cols, config.FEATURE_COLS_MODEL_FILE)

    importance = pd.Series(
        final_xgb.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    logger.info("\n--- Top 15 Features (XGBoost Importance) ---")
    for feat, imp in importance.head(15).items():
        logger.info("  %-30s  %.4f", feat, imp)

    importance.to_csv(config.FEATURE_IMPORTANCE_CSV)

    results_summary = {
        "timestamp": datetime.now().isoformat(),
        "rows": len(df),
        "features": len(feature_cols),
        "results": all_results,
    }
    with open(config.VALIDATION_RESULTS_JSON, "w") as f:
        json.dump(results_summary, f, indent=2)

    logger.info("\nModels saved to %s/", config.MODELS_DIR)
    logger.info("Done.")


def train_intraday_models(input_file: str | None = None, symbol: str | None = None):
    """Train 5-minute ensemble; walk-forward by trade_date; separate model files."""
    if symbol:
        config.apply_symbol_context(symbol)
    ensure_dirs()
    input_file = input_file or config.LABELED_INTRADAY_FILE

    logger.info("Loading intraday labeled data from %s", input_file)
    df = load_csv(input_file)
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
    logger.info("Loaded %s labeled rows", len(df))

    feature_cols = get_intraday_feature_columns(df)
    logger.info("Using %s intraday features", len(feature_cols))

    all_results = {"xgboost": [], "random_forest": [], "logistic": []}

    logger.info("\n%s", "=" * 60)
    logger.info("INTRADAY WALK-FORWARD (BY TRADE DATE)")
    logger.info("%s", "=" * 60)

    for fold, train_idx, test_idx in walk_forward_split_by_trade_date(df):
        logger.info("\n--- Fold %s ---", fold)
        logger.info(
            "  Train: %s rows | Test: %s rows",
            len(train_idx),
            len(test_idx),
        )

        X_train = df.loc[train_idx, feature_cols].values
        y_train = df.loc[train_idx, "target"].values
        X_test = df.loc[test_idx, feature_cols].values
        y_test = df.loc[test_idx, "target"].values

        xgb_model = train_xgboost(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
        all_results["xgboost"].append(
            evaluate_model("XGBoost", y_test, xgb_pred, xgb_proba)
        )

        rf_model = train_random_forest(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_proba = rf_model.predict_proba(X_test)[:, 1]
        all_results["random_forest"].append(
            evaluate_model("Random Forest", y_test, rf_pred, rf_proba)
        )

        lr_model, scaler = train_logistic_regression(X_train, y_train)
        X_test_scaled = scaler.transform(X_test)
        lr_pred = lr_model.predict(X_test_scaled)
        lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
        all_results["logistic"].append(
            evaluate_model("Logistic Regression", y_test, lr_pred, lr_proba)
        )

    logger.info("\n%s", "=" * 60)
    logger.info("INTRADAY AVERAGE RESULTS ACROSS FOLDS")
    logger.info("%s", "=" * 60)

    for model_name, results in all_results.items():
        if not results:
            logger.warning("No folds completed for %s", model_name)
            continue
        avg_acc = np.mean([r["accuracy"] for r in results])
        avg_auc = np.mean([r["auc"] for r in results])
        logger.info("  %-20s  Acc: %.4f  AUC: %.4f", model_name, avg_acc, avg_auc)

    logger.info("\n--- Training final intraday models on full dataset ---")

    X_all = df[feature_cols].values
    y_all = df["target"].values

    final_xgb = xgb.XGBClassifier(**config.XGBOOST_PARAMS)
    final_xgb.fit(X_all, y_all, verbose=False)

    final_rf = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
    final_rf.fit(X_all, y_all)

    final_scaler = StandardScaler()
    X_all_scaled = final_scaler.fit_transform(X_all)
    final_lr = LogisticRegression(max_iter=1000, C=0.5, random_state=42)
    final_lr.fit(X_all_scaled, y_all)

    joblib.dump(final_xgb, config.XGBOOST_MODEL_5MIN_FILE)
    joblib.dump(final_rf, config.RANDOM_FOREST_MODEL_5MIN_FILE)
    joblib.dump(final_lr, config.LOGISTIC_MODEL_5MIN_FILE)
    joblib.dump(final_scaler, config.SCALER_MODEL_5MIN_FILE)
    joblib.dump(feature_cols, config.FEATURE_COLS_MODEL_5MIN_FILE)

    importance = pd.Series(
        final_xgb.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    logger.info("\n--- Top 15 Intraday Features (XGBoost) ---")
    for feat, imp in importance.head(15).items():
        logger.info("  %-30s  %.4f", feat, imp)

    importance.to_csv(config.FEATURE_IMPORTANCE_5MIN_CSV)

    results_summary = {
        "timestamp": datetime.now().isoformat(),
        "mode": "intraday_5min",
        "rows": len(df),
        "features": len(feature_cols),
        "results": all_results,
    }
    with open(config.VALIDATION_RESULTS_5MIN_JSON, "w") as f:
        json.dump(results_summary, f, indent=2, default=str)

    logger.info("\nIntraday models saved under %s/", config.MODELS_DIR)
    logger.info("Done (intraday).")


if __name__ == "__main__":
    _sym = config.cli_symbol_from_argv()
    if _sym:
        config.apply_symbol_context(_sym)
    if "--intraday" in sys.argv:
        train_intraday_models(symbol=_sym)
    else:
        train_all_models(symbol=_sym)
