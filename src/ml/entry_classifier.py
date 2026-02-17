"""
Entry Classifier — LightGBM binary classifier for trade entry decisions.

Trains on historical trade features + outcomes to predict P(profitable).
Replaces hard-coded microstructure/timing gates with learned probabilistic
entry decisions. Supports walk-forward validation, per-strategy thresholds,
and confidence-weighted position sizing.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report,
)

logger = logging.getLogger(__name__)

# Features used by the model (must match EntryFeatureExtractor output)
FEATURE_COLUMNS = [
    # Squeeze (7)
    "sq_on", "sq_level", "sq_bars", "sq_fire", "sq_momentum",
    "sq_mom_rising", "sq_mom_norm",
    # Regime (8)
    "regime", "regime_conf", "regime_days", "regime_transitions_30d",
    "vix", "vix_bucket", "is_bull_regime", "is_bear_regime",
    # Price Action (7)
    "rsi_14", "price_vs_20sma", "price_vs_50sma", "rv_10d", "rv_21d",
    "adx", "volume_ratio",
    # Strategy (5)
    "strategy", "is_debit", "is_credit", "is_index_etf", "sector_rank",
    # Microstructure (4)
    "iv_rank", "flow_score", "gamma_score", "iv_hv_ratio",
    # Portfolio (4)
    "portfolio_heat", "open_positions", "same_underlying_count",
    "equity_vs_initial",
    # GEX (5) — v8.0
    "gex_ratio", "gex_regime_num", "hiro_signal_num",
    "price_vs_zero_gamma", "price_vs_call_wall",
    # Chain Quality (6) — v8.0
    "underlying_return_5d", "underlying_return_21d", "dte_at_entry",
    "days_since_regime_change", "put_call_vol_ratio", "atm_iv_level",
]

# Categorical features for LightGBM
CATEGORICAL_FEATURES = [
    "regime", "strategy", "vix_bucket", "sq_level", "gex_regime_num",
]

# v8.0: Per-strategy probability thresholds
# Higher threshold = more selective (only highest-conviction entries)
# Lower threshold = more permissive (allows more entries through)
DEFAULT_STRATEGY_THRESHOLDS = {
    "leaps_momentum": 0.45,       # Dominant profit engine — keep permissive
    "bear_put_spreads": 0.50,     # Already profitable
    "vix_call_spreads": 0.50,     # Already profitable
    "atm_straddles": 0.50,        # Already profitable
    "short_premium": 0.55,        # Moderate confidence needed
    "value_call_spreads": 0.55,   # Moderate
    "protective_puts": 0.55,      # Moderate
    "risk_reversals": 0.60,       # Was -$12.5K — need high confidence
    "bull_call_spreads": 0.60,    # Was -$11K — need high confidence
    "iron_condors": 0.65,         # Was 16.8% WR — very high confidence
    "bull_put_spreads": 0.65,     # Was net negative — very high confidence
}

# Safety cap: never set leaps_momentum threshold above this
LEAPS_THRESHOLD_CAP = 0.55


class EntryClassifier:
    """
    LightGBM binary classifier: P(trade is profitable).

    Usage:
        clf = EntryClassifier()
        clf.train(features_df, labels)
        prob = clf.predict_proba(features_dict)
        should_enter = prob > threshold
    """

    def __init__(self, model_path: str = "models/entry_classifier.pkl"):
        self.model_path = Path(model_path)
        self.model: Optional[lgb.LGBMClassifier] = None
        self.is_trained = False
        self.feature_importance: Optional[pd.DataFrame] = None
        self.strategy_thresholds: Dict[str, float] = dict(DEFAULT_STRATEGY_THRESHOLDS)

    def train(
        self,
        features_df: pd.DataFrame,
        labels: np.ndarray,
        val_features: Optional[pd.DataFrame] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Train the classifier on labeled feature data.

        Args:
            features_df: DataFrame with FEATURE_COLUMNS
            labels: Binary array (1=take, 0=skip)
            val_features: Optional validation set
            val_labels: Optional validation labels

        Returns:
            Training metrics dict
        """
        # Use only columns that exist in the data (backward compat)
        available_cols = [c for c in FEATURE_COLUMNS if c in features_df.columns]
        X = features_df[available_cols].copy()

        # Fill missing columns with defaults
        for col in FEATURE_COLUMNS:
            if col not in X.columns:
                X[col] = 0

        X = X[FEATURE_COLUMNS]

        # Handle categorical features
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")

        self.model = lgb.LGBMClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )

        fit_params = {}
        if val_features is not None and val_labels is not None:
            X_val = self._prepare_features(val_features)
            fit_params["eval_set"] = [(X_val, val_labels)]
            fit_params["callbacks"] = [lgb.early_stopping(50, verbose=False)]

        self.model.fit(X, labels, **fit_params)
        self.is_trained = True

        # Feature importance
        importance = self.model.feature_importances_
        self.feature_importance = pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": importance,
        }).sort_values("importance", ascending=False)

        # Training metrics
        train_pred = self.model.predict(X)
        metrics = {
            "train_accuracy": accuracy_score(labels, train_pred),
            "train_precision": precision_score(labels, train_pred, zero_division=0),
            "train_recall": recall_score(labels, train_pred, zero_division=0),
            "train_f1": f1_score(labels, train_pred, zero_division=0),
            "train_samples": len(labels),
            "train_positive_rate": float(np.mean(labels)),
        }

        if val_features is not None and val_labels is not None:
            val_pred = self.model.predict(X_val)
            val_proba = self.model.predict_proba(X_val)[:, 1]
            metrics.update({
                "val_accuracy": accuracy_score(val_labels, val_pred),
                "val_precision": precision_score(val_labels, val_pred, zero_division=0),
                "val_recall": recall_score(val_labels, val_pred, zero_division=0),
                "val_f1": f1_score(val_labels, val_pred, zero_division=0),
                "val_samples": len(val_labels),
                "val_avg_proba_positive": float(np.mean(val_proba[val_labels == 1])) if sum(val_labels == 1) > 0 else 0,
                "val_avg_proba_negative": float(np.mean(val_proba[val_labels == 0])) if sum(val_labels == 0) > 0 else 0,
            })

        return metrics

    def _prepare_features(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare a DataFrame for prediction (handle missing cols, cast types)."""
        available_cols = [c for c in FEATURE_COLUMNS if c in features_df.columns]
        X = features_df[available_cols].copy()
        for col in FEATURE_COLUMNS:
            if col not in X.columns:
                X[col] = 0
        X = X[FEATURE_COLUMNS]
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")
        return X

    def predict_proba(self, features: Dict) -> float:
        """
        Predict P(profitable) for a single candidate entry.

        Args:
            features: Dict from EntryFeatureExtractor.compute_features()

        Returns:
            Probability [0, 1] that this trade will be profitable.
        """
        if not self.is_trained or self.model is None:
            return 0.5  # Neutral when untrained

        row = {col: features.get(col, 0) for col in FEATURE_COLUMNS}
        X = pd.DataFrame([row])[FEATURE_COLUMNS]
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")

        proba = self.model.predict_proba(X)[0][1]
        return float(proba)

    def should_enter(
        self,
        features: Dict,
        regime: str,
        vix: float,
        strategy_name: str = "",
    ) -> Tuple[bool, float, str]:
        """
        ML-based entry decision with per-strategy thresholds.

        Returns:
            (approved, probability, reason)
        """
        prob = self.predict_proba(features)

        # v8.0: Per-strategy threshold (falls back to regime-adaptive)
        threshold = self.strategy_thresholds.get(strategy_name, None)

        if threshold is None:
            # Fallback: regime-adaptive thresholds for unknown strategies
            if regime in ("Bull", "Recovery"):
                threshold = 0.50
            elif regime in ("Bull_Volatile",):
                threshold = 0.55
            elif regime in ("Bear_Mild", "Sideways"):
                threshold = 0.55
            elif regime in ("Bear", "Volatile"):
                threshold = 0.60
            else:
                threshold = 0.55

        # VIX adjustment: tighten in high-vol
        if vix > 30:
            threshold += 0.05
        elif vix > 25:
            threshold += 0.02

        if prob >= threshold:
            return True, prob, f"ML approved (P={prob:.3f} >= {threshold:.2f})"
        else:
            return False, prob, f"ML rejected (P={prob:.3f} < {threshold:.2f})"

    def save(self):
        """Save trained model + thresholds to disk."""
        if not self.is_trained:
            logger.warning("Cannot save untrained model")
            return

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "feature_columns": FEATURE_COLUMNS,
                "feature_importance": self.feature_importance,
                "strategy_thresholds": self.strategy_thresholds,
            }, f)
        logger.info(f"Model saved to {self.model_path}")

    def load(self) -> bool:
        """Load model + thresholds from disk. Returns True if successful."""
        if not self.model_path.exists():
            return False
        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            self.model = data["model"]
            self.feature_importance = data.get("feature_importance")
            self.strategy_thresholds = data.get(
                "strategy_thresholds", dict(DEFAULT_STRATEGY_THRESHOLDS)
            )
            self.is_trained = True
            logger.info(f"Model loaded from {self.model_path}")
            return True
        except Exception as e:
            logger.warning(f"Failed to load model: {e}")
            return False


def walk_forward_train(
    all_features: pd.DataFrame,
    all_labels: np.ndarray,
    all_dates: pd.Series,
    train_months: int = 12,
    val_months: int = 3,
) -> List[Dict]:
    """
    Walk-forward cross-validation.

    Rolls forward by val_months, training on expanding window,
    validating on the next val_months.

    Returns list of per-fold metrics.
    """
    all_dates = pd.to_datetime(all_dates)
    min_date = all_dates.min()
    max_date = all_dates.max()

    fold_results = []
    fold_num = 0

    # Start validation after train_months
    val_start = min_date + pd.DateOffset(months=train_months)

    while val_start < max_date:
        val_end = val_start + pd.DateOffset(months=val_months)

        train_mask = all_dates < val_start
        val_mask = (all_dates >= val_start) & (all_dates < val_end)

        if train_mask.sum() < 100 or val_mask.sum() < 20:
            val_start = val_end
            continue

        X_train = all_features[train_mask]
        y_train = all_labels[train_mask]
        X_val = all_features[val_mask]
        y_val = all_labels[val_mask]

        clf = EntryClassifier()
        metrics = clf.train(X_train, y_train, X_val, y_val)

        # Additional metrics
        X_val_prep = clf._prepare_features(X_val)
        val_proba = clf.model.predict_proba(X_val_prep)[:, 1]

        # Simulate: take trades where proba > 0.55
        taken_mask = val_proba >= 0.55
        coverage = taken_mask.mean()

        metrics.update({
            "fold": fold_num,
            "train_start": str(min_date.date()),
            "train_end": str(val_start.date()),
            "val_start": str(val_start.date()),
            "val_end": str(val_end.date()),
            "coverage": coverage,
            "top_features": clf.feature_importance.head(10).to_dict("records"),
        })

        fold_results.append(metrics)
        logger.info(
            f"Fold {fold_num}: val_acc={metrics.get('val_accuracy', 0):.3f}, "
            f"val_f1={metrics.get('val_f1', 0):.3f}, coverage={coverage:.1%}"
        )

        fold_num += 1
        val_start = val_end

    return fold_results
