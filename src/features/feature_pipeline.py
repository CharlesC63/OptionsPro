"""
Feature Pipeline Orchestrator — Combines all feature engines into a unified pipeline.

Computes ~60 features per ticker per day from OHLCV data:
  - TTM Squeeze (27 features: 9 per scale × 3 scales)
  - MACD (13 features: standard + multi-TF)
  - ATR & Volatility (8-12 features)
  - Momentum & Cross-Sectional (15 features)

Supports:
  - Single-ticker computation: compute(ohlcv) -> DataFrame
  - Cross-sectional computation: compute_universe(date, ohlcv_dict) -> DataFrame
  - Bulk historical backfill: compute_bulk(start, end, ohlcv_dict) -> DataFrame
"""

import numpy as np
import pandas as pd
import logging
import yaml
from typing import Dict, List, Optional

from src.features.squeeze_features import SqueezeFeatureEngine
from src.features.macd_features import MACDFeatureEngine
from src.features.atr_features import ATRFeatureEngine
from src.features.momentum_features import MomentumFeatureEngine

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Unified feature computation pipeline for ML ranking."""

    def __init__(self, config_path: str = "config/ml_features_config.yaml"):
        try:
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
            pipeline_cfg = config.get("feature_pipeline", {})
        except FileNotFoundError:
            logger.warning(f"Config {config_path} not found, using defaults")
            pipeline_cfg = {}

        # Initialize engines with their sub-configs
        sq_cfg = pipeline_cfg.get("squeeze", {})
        macd_cfg = pipeline_cfg.get("macd", {})
        atr_cfg = pipeline_cfg.get("atr", {})
        mom_cfg = pipeline_cfg.get("momentum", {})

        self.squeeze = SqueezeFeatureEngine(sq_cfg) if sq_cfg.get("enabled", True) else None
        self.macd = MACDFeatureEngine(macd_cfg) if macd_cfg.get("enabled", True) else None
        self.atr = ATRFeatureEngine(atr_cfg) if atr_cfg.get("enabled", True) else None
        self.momentum = MomentumFeatureEngine(mom_cfg) if mom_cfg.get("enabled", True) else None

        self.rank_features = pipeline_cfg.get("cross_sectional", {}).get("rank_features", True)
        self.zscore_features = pipeline_cfg.get("cross_sectional", {}).get("zscore_features", False)
        self.min_history = pipeline_cfg.get("min_history_days", 300)

        engines = [self.squeeze, self.macd, self.atr, self.momentum]
        self._engines = [e for e in engines if e is not None]

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute all features for a single ticker's OHLCV data.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]
                   and DatetimeIndex. Should have at least 300 rows for
                   reliable long-window features.

        Returns:
            DataFrame with all feature columns, same index as input.
        """
        # Normalize column names to lowercase
        ohlcv = self._normalize_columns(ohlcv)

        if len(ohlcv) < 50:
            logger.warning(f"OHLCV too short ({len(ohlcv)} rows), need 50+")
            return pd.DataFrame(index=ohlcv.index)

        all_features = []

        for engine in self._engines:
            try:
                feats = engine.compute(ohlcv)
                all_features.append(feats)
            except Exception as e:
                logger.error(f"{engine.__class__.__name__} failed: {e}")
                continue

        if not all_features:
            return pd.DataFrame(index=ohlcv.index)

        result = pd.concat(all_features, axis=1)

        # Replace infinities with NaN
        result = result.replace([np.inf, -np.inf], np.nan)

        return result

    def compute_universe(
        self,
        date: str,
        ohlcv_dict: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Compute features for all tickers on a specific date.

        Args:
            date: Target date "YYYY-MM-DD"
            ohlcv_dict: {ticker: ohlcv_df} with sufficient history

        Returns:
            DataFrame with index=ticker, columns=all features.
            If rank_features=True, features are cross-sectionally rank-transformed.
        """
        dt = pd.Timestamp(date)
        rows = {}

        for ticker, ohlcv in ohlcv_dict.items():
            ohlcv = self._normalize_columns(ohlcv)
            # Slice to date
            hist = ohlcv.loc[:dt]
            if len(hist) < 50:
                continue

            features = self.compute(hist)
            if features.empty:
                continue

            # Take last row (the target date)
            last_idx = features.index[-1]
            if (dt - last_idx).days > 5:
                continue  # Data too stale

            rows[ticker] = features.iloc[-1]

        if not rows:
            return pd.DataFrame()

        result = pd.DataFrame(rows).T
        result.index.name = "ticker"

        # Cross-sectional transformations
        if self.rank_features and len(result) > 1:
            # Rank transform: converts absolute values to percentile ranks
            # Makes features comparable across different price levels / vol regimes
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            result[numeric_cols] = result[numeric_cols].rank(pct=True)

        return result

    def compute_bulk(
        self,
        start: str,
        end: str,
        ohlcv_dict: Dict[str, pd.DataFrame],
        trading_dates: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute features for all tickers across a date range.

        Used for backfilling training data for the ML ranker.

        Args:
            start: Start date "YYYY-MM-DD"
            end: End date "YYYY-MM-DD"
            ohlcv_dict: {ticker: full_ohlcv_df}
            trading_dates: Optional list of specific dates to compute.
                          If None, uses all dates from SPY OHLCV.

        Returns:
            DataFrame with MultiIndex (date, ticker) and feature columns.
        """
        # Pre-compute features for each ticker (vectorized over full history)
        ticker_features = {}
        for ticker, ohlcv in ohlcv_dict.items():
            ohlcv = self._normalize_columns(ohlcv)
            if len(ohlcv) < 50:
                continue
            features = self.compute(ohlcv)
            if not features.empty:
                ticker_features[ticker] = features

        if not ticker_features:
            return pd.DataFrame()

        # Determine trading dates
        if trading_dates is None:
            # Use first ticker's dates as reference
            ref = next(iter(ticker_features.values()))
            mask = (ref.index >= pd.Timestamp(start)) & (ref.index <= pd.Timestamp(end))
            dates = ref.index[mask]
        else:
            dates = [pd.Timestamp(d) for d in trading_dates]

        # Extract per-date cross-sections
        all_rows = []
        for dt in dates:
            dt_str = dt.strftime("%Y-%m-%d")
            for ticker, features in ticker_features.items():
                if dt not in features.index:
                    continue
                row = features.loc[dt].copy()
                row["date"] = dt_str
                row["ticker"] = ticker
                all_rows.append(row)

        if not all_rows:
            return pd.DataFrame()

        result = pd.DataFrame(all_rows)
        result = result.set_index(["date", "ticker"])

        # Cross-sectional rank transform per date
        if self.rank_features:
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            result[numeric_cols] = result.groupby(level="date")[numeric_cols].rank(pct=True)

        logger.info(
            f"Bulk features: {len(dates)} dates × "
            f"{len(ticker_features)} tickers = {len(result)} rows × "
            f"{len(result.columns)} features"
        )

        return result

    @property
    def feature_names(self) -> List[str]:
        """Return list of all feature names across all engines."""
        names = []
        for engine in self._engines:
            names.extend(engine.feature_names)
        return names

    @property
    def n_features(self) -> int:
        """Total number of features."""
        return len(self.feature_names)

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize column names to lowercase."""
        if any(c[0].isupper() for c in df.columns if isinstance(c, str)):
            df = df.copy()
            df.columns = [c.lower() if isinstance(c, str) else c for c in df.columns]
        return df
