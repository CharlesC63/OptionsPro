"""
Stock Ranker — LightGBM LambdaMART ranking model.

Learns to rank stocks within each day by expected forward return quality.
Uses triple-barrier labels (0=negative, 1=weak positive, 2=strong positive)
as relevance grades for the LambdaMART objective.

Key features:
  - LGBMRanker with LambdaMART objective (NDCG optimization)
  - Feature importance tracking (gain-based)
  - Model persistence (save/load)
  - Top-K stock selection with scores
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class StockRanker:
    """LightGBM LambdaMART ranking model for stock selection."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        hp = cfg.get("hyperparameters", {})

        self.model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=hp.get("n_estimators", 300),
            num_leaves=hp.get("num_leaves", 31),
            learning_rate=hp.get("learning_rate", 0.05),
            max_depth=hp.get("max_depth", 6),
            min_child_samples=hp.get("min_child_samples", 20),
            reg_alpha=hp.get("lambda_l1", 1.0),
            reg_lambda=hp.get("lambda_l2", 1.0),
            subsample=hp.get("subsample", 0.8),
            colsample_bytree=hp.get("colsample_bytree", 0.8),
            n_jobs=-1,
            random_state=42,
            importance_type="gain",
            verbose=-1,
        )

        self.top_k = cfg.get("selection", {}).get("top_k", 10)
        self.min_score = cfg.get("selection", {}).get("min_score_threshold", 0.0)
        self.ndcg_eval_at = cfg.get("training", {}).get("ndcg_eval_at", [5, 10, 20])
        self.early_stopping = cfg.get("training", {}).get("early_stopping_rounds", 25)

        self.feature_names: Optional[List[str]] = None
        self.feature_importance: Optional[pd.DataFrame] = None
        self.is_trained = False

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        groups_train: List[int],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        groups_val: Optional[List[int]] = None,
        feature_names: Optional[List[str]] = None,
    ) -> Dict:
        """Train the ranking model.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training labels (n_samples,) values in {0, 1, 2}
            groups_train: Number of stocks per date in training set
            X_val: Optional validation features
            y_val: Optional validation labels
            groups_val: Optional validation group sizes
            feature_names: Optional feature names

        Returns:
            Dict with training metrics.
        """
        self.feature_names = feature_names or [
            f"f_{i}" for i in range(X_train.shape[1])
        ]

        fit_kwargs = {
            "X": X_train,
            "y": y_train,
            "group": groups_train,
        }

        callbacks = [lgb.log_evaluation(50)]

        if X_val is not None and y_val is not None and groups_val is not None:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_group"] = [groups_val]
            fit_kwargs["eval_at"] = self.ndcg_eval_at
            callbacks.append(lgb.early_stopping(self.early_stopping))

        fit_kwargs["callbacks"] = callbacks

        logger.info(
            f"Training ranker: {X_train.shape[0]} samples, "
            f"{X_train.shape[1]} features, {len(groups_train)} groups"
        )

        self.model.fit(**fit_kwargs)
        self.is_trained = True

        # Compute feature importance
        importances = self.model.feature_importances_
        self.feature_importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

        # Training metrics
        metrics = {
            "n_samples": X_train.shape[0],
            "n_features": X_train.shape[1],
            "n_groups": len(groups_train),
            "best_iteration": self.model.best_iteration_
            if hasattr(self.model, "best_iteration_") and self.model.best_iteration_
            else self.model.n_estimators,
            "top_features": self.feature_importance.head(10).to_dict("records"),
        }

        if X_val is not None:
            val_scores = self.rank(X_val)
            metrics["val_mean_score"] = float(np.mean(val_scores))

        logger.info(
            f"Training complete: best_iter={metrics['best_iteration']}, "
            f"top features: {', '.join(self.feature_importance['feature'].head(5))}"
        )

        return metrics

    def rank(self, X: np.ndarray) -> np.ndarray:
        """Predict relevance scores for feature matrix.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Array of relevance scores (higher = better stock).
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def get_top_k(
        self,
        features_df: pd.DataFrame,
        k: Optional[int] = None,
    ) -> pd.DataFrame:
        """Select top-K ranked stocks from a features DataFrame.

        Args:
            features_df: DataFrame with index=ticker, columns=features
            k: Number of top stocks to return (default: self.top_k)

        Returns:
            DataFrame of top-K stocks with 'rank_score' column added.
        """
        k = k or self.top_k

        scores = self.rank(features_df.values)
        result = features_df.copy()
        result["rank_score"] = scores

        # Filter by minimum score
        if self.min_score is not None:
            result = result[result["rank_score"] >= self.min_score]

        return result.nlargest(k, "rank_score")

    def save(self, path: str):
        """Save model and metadata to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save model
        self.model.booster_.save_model(str(path / "model.lgb"))

        # Save metadata
        meta = {
            "feature_names": self.feature_names,
            "top_k": self.top_k,
            "min_score": self.min_score,
            "is_trained": self.is_trained,
        }
        with open(path / "config.json", "w") as f:
            json.dump(meta, f, indent=2)

        # Save feature importance
        if self.feature_importance is not None:
            self.feature_importance.to_csv(
                path / "feature_importance.csv", index=False
            )

        logger.info(f"Model saved to {path}")

    def load(self, path: str):
        """Load model and metadata from disk."""
        path = Path(path)

        # Load model
        booster = lgb.Booster(model_file=str(path / "model.lgb"))
        self.model._Booster = booster
        self.model.fitted_ = True

        # Load metadata
        with open(path / "config.json") as f:
            meta = json.load(f)

        self.feature_names = meta["feature_names"]
        self.top_k = meta["top_k"]
        self.min_score = meta["min_score"]
        self.is_trained = True

        # Load feature importance
        fi_path = path / "feature_importance.csv"
        if fi_path.exists():
            self.feature_importance = pd.read_csv(fi_path)

        logger.info(f"Model loaded from {path}")
