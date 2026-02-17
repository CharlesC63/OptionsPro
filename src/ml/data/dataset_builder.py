"""
Ranking Dataset Builder — Constructs cross-sectional training data for LambdaMART.

Combines features from FeaturePipeline with labels from TripleBarrierLabeler
into the format required by LightGBM's LGBMRanker:
  - X: (n_samples, n_features) — features matrix
  - y: (n_samples,) — relevance labels (0, 1, 2)
  - groups: list of group sizes (stocks per date)

Each "group" is one trading day's universe. The ranker learns to order
stocks within each day by expected forward return quality.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional, Tuple

from src.features.feature_pipeline import FeaturePipeline
from src.ml.labeling.triple_barrier import TripleBarrierLabeler

logger = logging.getLogger(__name__)


class RankingDatasetBuilder:
    """Builds cross-sectional ranking datasets from OHLCV data."""

    def __init__(
        self,
        feature_pipeline: FeaturePipeline,
        labeler: TripleBarrierLabeler,
        min_stocks_per_date: int = 3,
    ):
        self.feature_pipeline = feature_pipeline
        self.labeler = labeler
        self.min_stocks_per_date = min_stocks_per_date

    def build(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
    ) -> Tuple[np.ndarray, np.ndarray, List[int], List[str], List[str]]:
        """Build training dataset from OHLCV data.

        Args:
            ohlcv_dict: {ticker: ohlcv_df} with full history
            start_date: First training date "YYYY-MM-DD"
            end_date: Last training date "YYYY-MM-DD"

        Returns:
            X: (n_samples, n_features) feature matrix
            y: (n_samples,) label array
            groups: list of group sizes (stocks per date)
            feature_names: list of feature column names
            dates: list of date strings corresponding to each group
        """
        logger.info(
            f"Building dataset: {len(ohlcv_dict)} tickers, "
            f"{start_date} to {end_date}"
        )

        # Step 1: Compute features for all tickers (vectorized)
        ticker_features = {}
        for ticker, ohlcv in ohlcv_dict.items():
            ohlcv = self._normalize_columns(ohlcv)
            if len(ohlcv) < 50:
                continue
            feats = self.feature_pipeline.compute(ohlcv)
            if not feats.empty:
                ticker_features[ticker] = feats

        if not ticker_features:
            logger.warning("No features computed for any ticker")
            return np.array([]), np.array([]), [], [], []

        # Step 2: Compute labels for all tickers
        ticker_labels = {}
        for ticker, ohlcv in ohlcv_dict.items():
            ohlcv = self._normalize_columns(ohlcv)
            if len(ohlcv) < 30:
                continue
            labels = self.labeler.label(ohlcv)
            valid = labels.notna()
            if valid.sum() > 0:
                ticker_labels[ticker] = labels

        if not ticker_labels:
            logger.warning("No labels computed for any ticker")
            return np.array([]), np.array([]), [], [], []

        # Step 3: Find common tickers
        common_tickers = set(ticker_features.keys()) & set(ticker_labels.keys())
        if not common_tickers:
            logger.warning("No common tickers between features and labels")
            return np.array([]), np.array([]), [], [], []

        # Step 4: Determine trading dates from a reference ticker
        ref_ticker = next(iter(ticker_features))
        ref_feats = ticker_features[ref_ticker]
        start_dt = pd.Timestamp(start_date)
        end_dt = pd.Timestamp(end_date)
        mask = (ref_feats.index >= start_dt) & (ref_feats.index <= end_dt)
        trading_dates = ref_feats.index[mask]

        # Step 5: Build cross-sectional groups
        X_all = []
        y_all = []
        groups = []
        date_list = []
        feature_names = self.feature_pipeline.feature_names

        for dt in trading_dates:
            dt_str = dt.strftime("%Y-%m-%d")
            date_features = []
            date_labels = []

            for ticker in sorted(common_tickers):
                feats = ticker_features[ticker]
                labels = ticker_labels[ticker]

                if dt not in feats.index or dt not in labels.index:
                    continue
                if np.isnan(labels.loc[dt]):
                    continue

                row = feats.loc[dt].values
                if np.all(np.isnan(row)):
                    continue

                date_features.append(row)
                date_labels.append(int(labels.loc[dt]))

            # Only include dates with enough stocks
            if len(date_features) >= self.min_stocks_per_date:
                date_X = np.array(date_features)

                # Cross-sectional rank transform (within this date)
                if date_X.shape[0] > 1:
                    # Rank each column (feature) across stocks for this date
                    for col in range(date_X.shape[1]):
                        col_vals = date_X[:, col]
                        valid_mask = ~np.isnan(col_vals)
                        if valid_mask.sum() > 1:
                            ranks = pd.Series(col_vals[valid_mask]).rank(pct=True).values
                            col_vals[valid_mask] = ranks
                            date_X[:, col] = col_vals

                X_all.append(date_X)
                y_all.extend(date_labels)
                groups.append(len(date_features))
                date_list.append(dt_str)

        if not X_all:
            logger.warning("No valid date groups found")
            return np.array([]), np.array([]), [], [], []

        X = np.vstack(X_all)
        y = np.array(y_all)

        # Replace remaining NaNs with 0.5 (median rank)
        X = np.nan_to_num(X, nan=0.5)

        logger.info(
            f"Dataset built: {X.shape[0]} samples, {X.shape[1]} features, "
            f"{len(groups)} date groups, label dist: "
            f"0={np.sum(y==0)}, 1={np.sum(y==1)}, 2={np.sum(y==2)}"
        )

        return X, y, groups, feature_names, date_list

    def build_split(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
        train_start: str,
        train_end: str,
        val_start: str,
        val_end: str,
    ) -> Dict:
        """Build train/validation split.

        Returns:
            Dict with keys: X_train, y_train, groups_train,
                           X_val, y_val, groups_val, feature_names
        """
        X_train, y_train, g_train, fnames, _ = self.build(
            ohlcv_dict, train_start, train_end
        )
        X_val, y_val, g_val, _, _ = self.build(
            ohlcv_dict, val_start, val_end
        )

        return {
            "X_train": X_train,
            "y_train": y_train,
            "groups_train": g_train,
            "X_val": X_val,
            "y_val": y_val,
            "groups_val": g_val,
            "feature_names": fnames,
        }

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        if any(c[0].isupper() for c in df.columns if isinstance(c, str)):
            df = df.copy()
            df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
        return df
