"""
Train Entry Classifier — Walk-forward LightGBM training with per-strategy
threshold optimization.

Usage:
    python scripts/train_entry_classifier.py                    # Train and save model
    python scripts/train_entry_classifier.py --validate-only    # Walk-forward validation only
    python scripts/train_entry_classifier.py --data path/to/features.csv
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ml.entry_classifier import (
    EntryClassifier, FEATURE_COLUMNS, CATEGORICAL_FEATURES,
    DEFAULT_STRATEGY_THRESHOLDS, LEAPS_THRESHOLD_CAP,
    walk_forward_train,
)
from src.ml.feature_extractor import STRATEGY_MAP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Reverse map: strategy code → strategy name
STRATEGY_NAME_MAP = {v: k for k, v in STRATEGY_MAP.items()}


def load_training_data(path: str = "data/ml/entry_features.csv"):
    """Load and prepare labeled training data."""
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows from {path}")

    # Keep only labeled rows (entries that were executed and closed)
    labeled = df[df["_label"].notna()].copy()
    labeled["_label"] = labeled["_label"].astype(int)
    logger.info(f"Labeled rows: {len(labeled)} ({labeled['_label'].mean():.1%} positive)")

    # Parse dates
    labeled["_date"] = pd.to_datetime(labeled["_date"])

    # Check for v8.0 features (backward compat)
    available = [c for c in FEATURE_COLUMNS if c in labeled.columns]
    missing = [c for c in FEATURE_COLUMNS if c not in labeled.columns]
    if missing:
        logger.warning(f"Missing {len(missing)} features (will use defaults): {missing[:5]}...")
        for col in missing:
            labeled[col] = 0

    # Per-strategy summary
    if "_strategy" in labeled.columns:
        print("\n  PER-STRATEGY DATA SUMMARY")
        print("  " + "-" * 60)
        print(f"  {'Strategy':<22s} {'Count':>7s} {'WinRate':>8s} {'AvgP&L':>10s}")
        print("  " + "-" * 60)
        for strat, grp in labeled.groupby("_strategy"):
            wr = grp["_label"].mean()
            avg_pnl = grp["_pnl"].mean() if "_pnl" in grp.columns else 0
            print(f"  {strat:<22s} {len(grp):>7d} {wr:>7.1%} ${avg_pnl:>9.2f}")
        print()

    return labeled[FEATURE_COLUMNS], labeled["_label"].values, labeled["_date"], labeled


def optimize_per_strategy_thresholds(
    clf: EntryClassifier,
    val_features: pd.DataFrame,
    val_labels: np.ndarray,
    val_strategies: pd.Series,
    val_pnl: pd.Series,
) -> dict:
    """
    Find optimal probability threshold per strategy on validation data.

    For each strategy, search thresholds [0.40, 0.75] and pick the one
    that maximizes net P&L on validation trades.
    """
    X_val = clf._prepare_features(val_features)
    probas = clf.model.predict_proba(X_val)[:, 1]

    thresholds = {}
    candidates = np.arange(0.40, 0.76, 0.05)

    print("\n  PER-STRATEGY THRESHOLD OPTIMIZATION")
    print("  " + "-" * 75)
    print(f"  {'Strategy':<22s} {'Best':>5s} {'Trades':>7s} {'WR':>6s} {'NetP&L':>10s} {'Default':>8s}")
    print("  " + "-" * 75)

    for strat_code, strat_name in STRATEGY_NAME_MAP.items():
        mask = val_strategies == strat_name
        if mask.sum() < 10:
            # Too few trades to optimize — use default
            thresholds[strat_name] = DEFAULT_STRATEGY_THRESHOLDS.get(strat_name, 0.55)
            print(f"  {strat_name:<22s}  (< 10 trades, using default {thresholds[strat_name]:.2f})")
            continue

        strat_probas = probas[mask]
        strat_labels = val_labels[mask]
        strat_pnl_vals = val_pnl.values[mask] if val_pnl is not None else strat_labels

        best_threshold = DEFAULT_STRATEGY_THRESHOLDS.get(strat_name, 0.55)
        best_net_pnl = -np.inf
        best_trades = 0
        best_wr = 0

        for t in candidates:
            taken = strat_probas >= t
            if taken.sum() < 5:
                continue
            net_pnl = strat_pnl_vals[taken].sum()
            wr = strat_labels[taken].mean()
            if net_pnl > best_net_pnl:
                best_net_pnl = net_pnl
                best_threshold = round(float(t), 2)
                best_trades = int(taken.sum())
                best_wr = wr

        # Safety: cap leaps_momentum threshold
        if strat_name == "leaps_momentum":
            best_threshold = min(best_threshold, LEAPS_THRESHOLD_CAP)

        # If no threshold produced positive P&L, use high threshold to
        # heavily filter (strategy is likely structurally unprofitable)
        if best_net_pnl < 0:
            best_threshold = max(best_threshold, 0.70)

        default_t = DEFAULT_STRATEGY_THRESHOLDS.get(strat_name, 0.55)
        thresholds[strat_name] = best_threshold
        print(
            f"  {strat_name:<22s} {best_threshold:>5.2f} {best_trades:>7d} "
            f"{best_wr:>5.1%} ${best_net_pnl:>9.0f}  ({default_t:.2f})"
        )

    return thresholds


def train_final_model(
    features: pd.DataFrame, labels: np.ndarray, full_df: pd.DataFrame,
):
    """Train final model on ALL data, optimize thresholds, and save."""
    # 80/20 temporal split for final training + threshold optimization
    n = len(features)
    split = int(n * 0.8)

    X_train = features.iloc[:split]
    y_train = labels[:split]
    X_val = features.iloc[split:]
    y_val = labels[split:]

    clf = EntryClassifier()
    metrics = clf.train(X_train, y_train, X_val, y_val)

    print("\n" + "=" * 60)
    print("  FINAL MODEL — TRAINING METRICS")
    print("=" * 60)
    print(f"  Train samples:    {metrics['train_samples']}")
    print(f"  Train accuracy:   {metrics['train_accuracy']:.3f}")
    print(f"  Train precision:  {metrics['train_precision']:.3f}")
    print(f"  Train recall:     {metrics['train_recall']:.3f}")
    print(f"  Train F1:         {metrics['train_f1']:.3f}")
    print()
    print(f"  Val samples:      {metrics.get('val_samples', 0)}")
    print(f"  Val accuracy:     {metrics.get('val_accuracy', 0):.3f}")
    print(f"  Val precision:    {metrics.get('val_precision', 0):.3f}")
    print(f"  Val recall:       {metrics.get('val_recall', 0):.3f}")
    print(f"  Val F1:           {metrics.get('val_f1', 0):.3f}")
    print(f"  Val avg P(pos):   {metrics.get('val_avg_proba_positive', 0):.3f}")
    print(f"  Val avg P(neg):   {metrics.get('val_avg_proba_negative', 0):.3f}")

    # Feature importance
    if clf.feature_importance is not None:
        print("\n  TOP 15 FEATURES")
        print("  " + "-" * 50)
        for _, row in clf.feature_importance.head(15).iterrows():
            print(f"  {row['feature']:<30s} {row['importance']:>6.0f}")

    # Per-strategy threshold optimization on validation set
    val_df = full_df.iloc[split:]
    val_strategies = val_df["_strategy"] if "_strategy" in val_df.columns else pd.Series([""] * len(val_df))
    val_pnl = val_df["_pnl"] if "_pnl" in val_df.columns else pd.Series([0.0] * len(val_df))

    optimized_thresholds = optimize_per_strategy_thresholds(
        clf, X_val, y_val, val_strategies, val_pnl
    )
    clf.strategy_thresholds = optimized_thresholds

    # Save model + optimized thresholds
    clf.save()
    print(f"\n  Model saved to {clf.model_path}")
    print(f"  Thresholds: {json.dumps(optimized_thresholds, indent=4)}")

    return clf, metrics


def run_walk_forward(features: pd.DataFrame, labels: np.ndarray, dates: pd.Series):
    """Run walk-forward cross-validation."""
    print("\n" + "=" * 60)
    print("  WALK-FORWARD CROSS-VALIDATION")
    print("=" * 60)

    fold_results = walk_forward_train(
        features, labels, dates,
        train_months=6,  # 6 month initial training window
        val_months=3,    # 3 month validation window
    )

    if not fold_results:
        print("  No valid folds (insufficient data)")
        return fold_results

    print(f"\n  {'Fold':<6s} {'Period':<26s} {'Accuracy':>9s} {'F1':>6s} {'Coverage':>9s}")
    print("  " + "-" * 60)
    for r in fold_results:
        period = f"{r['val_start']} → {r['val_end']}"
        print(
            f"  {r['fold']:<6d} {period:<26s} "
            f"{r.get('val_accuracy', 0):>8.3f} "
            f"{r.get('val_f1', 0):>6.3f} "
            f"{r.get('coverage', 0):>8.1%}"
        )

    # Averages
    avg_acc = np.mean([r.get("val_accuracy", 0) for r in fold_results])
    avg_f1 = np.mean([r.get("val_f1", 0) for r in fold_results])
    avg_cov = np.mean([r.get("coverage", 0) for r in fold_results])
    print("  " + "-" * 60)
    print(f"  {'AVG':<6s} {'':<26s} {avg_acc:>8.3f} {avg_f1:>6.3f} {avg_cov:>8.1%}")

    # Save results
    output = Path("data/ml/walk_forward_results.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(fold_results, f, indent=2, default=str)
    logger.info(f"Walk-forward results saved to {output}")

    return fold_results


def main():
    parser = argparse.ArgumentParser(description="Train Entry Classifier")
    parser.add_argument("--data", default="data/ml/entry_features.csv", help="Training data path")
    parser.add_argument("--validate-only", action="store_true", help="Only run walk-forward validation")
    parser.add_argument("--output", default="models/entry_classifier.pkl", help="Model output path")
    args = parser.parse_args()

    features, labels, dates, full_df = load_training_data(args.data)
    if features is None:
        return

    # Walk-forward validation
    fold_results = run_walk_forward(features, labels, dates)

    # Train and save final model (unless validate-only)
    if not args.validate_only:
        clf, metrics = train_final_model(features, labels, full_df)


if __name__ == "__main__":
    main()
