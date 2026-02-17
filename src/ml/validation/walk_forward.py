"""
Walk-Forward Validation Framework — Rolling train/validate/test for the ML ranker.

Implements time-series-aware validation where:
  - Train on 24 months of historical data
  - Validate on 3 months (for early stopping)
  - Test on 1 month (out-of-sample evaluation)
  - Retrain monthly with expanding or sliding window

Metrics tracked per fold:
  - NDCG@5, NDCG@10 (ranking quality)
  - Top-K return spread (top-K avg return - bottom-K avg return)
  - Feature importance stability across folds
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from src.features.feature_pipeline import FeaturePipeline
from src.ml.labeling.triple_barrier import TripleBarrierLabeler
from src.ml.data.dataset_builder import RankingDatasetBuilder
from src.ml.models.ranker import StockRanker

logger = logging.getLogger(__name__)


def _ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Compute NDCG@K for a single query group."""
    if len(scores) == 0 or k <= 0:
        return 0.0

    # Sort by predicted scores (descending)
    order = np.argsort(-scores)
    sorted_labels = labels[order][:k]

    # DCG
    gains = (2 ** sorted_labels) - 1
    discounts = np.log2(np.arange(len(sorted_labels)) + 2)
    dcg = np.sum(gains / discounts)

    # Ideal DCG
    ideal_order = np.argsort(-labels)
    ideal_labels = labels[ideal_order][:k]
    ideal_gains = (2 ** ideal_labels) - 1
    ideal_discounts = np.log2(np.arange(len(ideal_labels)) + 2)
    idcg = np.sum(ideal_gains / ideal_discounts)

    if idcg == 0:
        return 0.0

    return dcg / idcg


@dataclass
class FoldResult:
    """Results from a single walk-forward fold."""
    fold_idx: int
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    n_train_samples: int = 0
    n_val_samples: int = 0
    n_test_groups: int = 0
    ndcg_5: float = 0.0
    ndcg_10: float = 0.0
    top_k_avg_return: float = 0.0
    bottom_k_avg_return: float = 0.0
    return_spread: float = 0.0
    best_iteration: int = 0
    top_features: List[Dict] = field(default_factory=list)


@dataclass
class WalkForwardReport:
    """Aggregated results from all walk-forward folds."""
    folds: List[FoldResult]

    @property
    def mean_ndcg_5(self) -> float:
        vals = [f.ndcg_5 for f in self.folds if f.ndcg_5 > 0]
        return np.mean(vals) if vals else 0.0

    @property
    def mean_ndcg_10(self) -> float:
        vals = [f.ndcg_10 for f in self.folds if f.ndcg_10 > 0]
        return np.mean(vals) if vals else 0.0

    @property
    def mean_return_spread(self) -> float:
        vals = [f.return_spread for f in self.folds]
        return np.mean(vals) if vals else 0.0

    def summary(self) -> str:
        lines = [
            f"Walk-Forward Validation: {len(self.folds)} folds",
            f"  Mean NDCG@5:  {self.mean_ndcg_5:.4f}",
            f"  Mean NDCG@10: {self.mean_ndcg_10:.4f}",
            f"  Mean return spread (top-K vs bottom-K): {self.mean_return_spread:.4f}",
        ]
        for f in self.folds:
            lines.append(
                f"  Fold {f.fold_idx}: train [{f.train_start} → {f.train_end}], "
                f"test [{f.test_start} → {f.test_end}] | "
                f"NDCG@5={f.ndcg_5:.3f}, NDCG@10={f.ndcg_10:.3f}, "
                f"spread={f.return_spread:+.4f}"
            )
        return "\n".join(lines)


class WalkForwardValidator:
    """Rolling walk-forward validation for the stock ranking model."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.train_months = cfg.get("train_months", 24)
        self.val_months = cfg.get("val_months", 3)
        self.test_months = cfg.get("test_months", 1)
        self.retrain_every_months = cfg.get("retrain_every_months", 1)
        self.top_k = cfg.get("top_k", 5)
        self.ranker_config = cfg.get("ranker", {})
        self.labeler_config = cfg.get("labeler", {})

    def run(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        feature_pipeline: Optional[FeaturePipeline] = None,
    ) -> WalkForwardReport:
        """Run full walk-forward validation.

        Args:
            ohlcv_dict: {ticker: ohlcv_df} with full history
            start_date: Earliest date for training data
            end_date: Latest date for test data
            feature_pipeline: Optional pre-configured pipeline

        Returns:
            WalkForwardReport with per-fold results.
        """
        if feature_pipeline is None:
            feature_pipeline = FeaturePipeline()

        labeler = TripleBarrierLabeler(self.labeler_config)
        builder = RankingDatasetBuilder(feature_pipeline, labeler)

        # Generate fold date boundaries
        folds = self._generate_folds(start_date, end_date)

        logger.info(
            f"Walk-forward: {len(folds)} folds, "
            f"train={self.train_months}mo, val={self.val_months}mo, "
            f"test={self.test_months}mo"
        )

        results = []

        for fold_idx, fold_dates in enumerate(folds):
            logger.info(
                f"\n--- Fold {fold_idx + 1}/{len(folds)} ---\n"
                f"  Train: {fold_dates['train_start']} → {fold_dates['train_end']}\n"
                f"  Val:   {fold_dates['val_start']} → {fold_dates['val_end']}\n"
                f"  Test:  {fold_dates['test_start']} → {fold_dates['test_end']}"
            )

            result = FoldResult(
                fold_idx=fold_idx,
                **fold_dates,
            )

            # Build training dataset
            split = builder.build_split(
                ohlcv_dict,
                fold_dates["train_start"], fold_dates["train_end"],
                fold_dates["val_start"], fold_dates["val_end"],
            )

            if split["X_train"].size == 0 or split["X_val"].size == 0:
                logger.warning(f"Fold {fold_idx}: insufficient data, skipping")
                results.append(result)
                continue

            result.n_train_samples = split["X_train"].shape[0]
            result.n_val_samples = split["X_val"].shape[0]

            # Train ranker
            ranker = StockRanker(self.ranker_config)
            metrics = ranker.train(
                split["X_train"], split["y_train"], split["groups_train"],
                split["X_val"], split["y_val"], split["groups_val"],
                feature_names=split["feature_names"],
            )
            result.best_iteration = metrics.get("best_iteration", 0)
            result.top_features = metrics.get("top_features", [])

            # Evaluate on test period
            X_test, y_test, g_test, _, _ = builder.build(
                ohlcv_dict,
                fold_dates["test_start"],
                fold_dates["test_end"],
            )

            if X_test.size == 0:
                logger.warning(f"Fold {fold_idx}: no test data, skipping eval")
                results.append(result)
                continue

            result.n_test_groups = len(g_test)

            # Compute NDCG per test group and average
            scores = ranker.rank(X_test)
            ndcg_5_list = []
            ndcg_10_list = []
            offset = 0

            for g_size in g_test:
                g_scores = scores[offset : offset + g_size]
                g_labels = y_test[offset : offset + g_size]

                ndcg_5_list.append(_ndcg_at_k(g_scores, g_labels, 5))
                ndcg_10_list.append(_ndcg_at_k(g_scores, g_labels, 10))

                offset += g_size

            result.ndcg_5 = float(np.mean(ndcg_5_list)) if ndcg_5_list else 0.0
            result.ndcg_10 = float(np.mean(ndcg_10_list)) if ndcg_10_list else 0.0

            # Compute return spread (top-K avg label vs bottom-K)
            if len(scores) >= 2 * self.top_k:
                order = np.argsort(-scores)
                top_labels = y_test[order[: self.top_k]]
                bottom_labels = y_test[order[-self.top_k :]]
                result.top_k_avg_return = float(np.mean(top_labels))
                result.bottom_k_avg_return = float(np.mean(bottom_labels))
                result.return_spread = (
                    result.top_k_avg_return - result.bottom_k_avg_return
                )

            logger.info(
                f"Fold {fold_idx}: NDCG@5={result.ndcg_5:.3f}, "
                f"NDCG@10={result.ndcg_10:.3f}, "
                f"spread={result.return_spread:+.3f}"
            )

            results.append(result)

        report = WalkForwardReport(folds=results)
        logger.info(f"\n{report.summary()}")

        return report

    def _generate_folds(
        self, start_date: str, end_date: str
    ) -> List[Dict[str, str]]:
        """Generate fold date boundaries."""
        start_dt = pd.Timestamp(start_date)
        end_dt = pd.Timestamp(end_date)

        total_needed = self.train_months + self.val_months + self.test_months
        folds = []

        # First fold starts train_months + val_months from the beginning
        test_start_dt = start_dt + relativedelta(
            months=self.train_months + self.val_months
        )

        while test_start_dt + relativedelta(months=self.test_months) <= end_dt:
            test_end_dt = test_start_dt + relativedelta(months=self.test_months) - pd.Timedelta(days=1)
            val_start_dt = test_start_dt - relativedelta(months=self.val_months)
            val_end_dt = test_start_dt - pd.Timedelta(days=1)
            train_start_dt = val_start_dt - relativedelta(months=self.train_months)
            train_end_dt = val_start_dt - pd.Timedelta(days=1)

            folds.append({
                "train_start": train_start_dt.strftime("%Y-%m-%d"),
                "train_end": train_end_dt.strftime("%Y-%m-%d"),
                "val_start": val_start_dt.strftime("%Y-%m-%d"),
                "val_end": val_end_dt.strftime("%Y-%m-%d"),
                "test_start": test_start_dt.strftime("%Y-%m-%d"),
                "test_end": test_end_dt.strftime("%Y-%m-%d"),
            })

            test_start_dt += relativedelta(months=self.retrain_every_months)

        return folds
