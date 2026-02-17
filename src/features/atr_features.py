"""
ATR & Volatility Feature Engine — Volatility regime features for ML ranking.

Computes 8 features capturing volatility state, compression, and regime.

Features:
  1. atr_14           — raw 14-period ATR
  2. atr_pct          — ATR as % of price (cross-sectional comparable)
  3. atr_zscore       — z-score of ATR vs 63-day history (regime detection)
  4. atr_ratio_7_21   — short-term vs long-term vol ratio (vol expansion/contraction)
  5. range_compression— intraday range / ATR (how compressed today is)
  6. atr_percentile   — 252-day rolling percentile rank of ATR
  7. vol_regime       — discretized regime: 0=low, 1=mid, 2=high
  8. garman_klass_vol — GK efficient volatility estimator (21-day)
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Compute True Range."""
    prev_close = close.shift(1)
    return pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)


def _garman_klass(ohlcv: pd.DataFrame, window: int = 21) -> pd.Series:
    """Garman-Klass volatility estimator — more efficient than close-to-close.

    Uses OHLC data for better precision: incorporates intraday range info.
    GK = sqrt(252/n * sum[ 0.5*(ln(H/L))^2 - (2*ln(2)-1)*(ln(C/O))^2 ])
    """
    log_hl = np.log(ohlcv["high"] / ohlcv["low"])
    log_co = np.log(ohlcv["close"] / ohlcv["open"])
    gk_term = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    gk_var = gk_term.rolling(window, min_periods=window).mean()
    return np.sqrt(gk_var * 252).clip(0)


class ATRFeatureEngine:
    """Computes ATR and volatility regime features."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.periods = cfg.get("periods", [7, 14, 21])
        self.zscore_window = cfg.get("zscore_window", 63)
        self.percentile_window = cfg.get("percentile_window", 252)
        self.gk_window = cfg.get("gk_window", 21)

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute ATR and volatility features.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]

        Returns:
            DataFrame with ATR feature columns, same index as input.
        """
        features = pd.DataFrame(index=ohlcv.index)

        high = ohlcv["high"].astype(float)
        low = ohlcv["low"].astype(float)
        close = ohlcv["close"].astype(float)
        open_ = ohlcv["open"].astype(float)

        tr = _true_range(high, low, close)

        # Feature 1: ATR-14 (standard)
        atr_14 = tr.rolling(14, min_periods=14).mean()
        features["atr_14"] = atr_14

        # Feature 2: ATR as % of price (cross-sectionally comparable)
        features["atr_pct"] = atr_14 / close.replace(0, np.nan) * 100

        # Feature 3: ATR z-score (regime detection)
        atr_mean = atr_14.rolling(self.zscore_window, min_periods=20).mean()
        atr_std = atr_14.rolling(self.zscore_window, min_periods=20).std()
        features["atr_zscore"] = (atr_14 - atr_mean) / atr_std.replace(0, np.nan)

        # Feature 4: short/long ATR ratio (vol expansion/contraction)
        atr_7 = tr.rolling(7, min_periods=7).mean()
        atr_21 = tr.rolling(21, min_periods=21).mean()
        features["atr_ratio_7_21"] = atr_7 / atr_21.replace(0, np.nan)

        # Feature 5: range compression (today's range vs expected)
        intraday_range = high - low
        features["range_compression"] = intraday_range / atr_14.replace(0, np.nan)

        # Feature 6: ATR percentile rank (252-day rolling)
        features["atr_percentile"] = atr_14.rolling(
            self.percentile_window, min_periods=60
        ).rank(pct=True)

        # Feature 7: vol regime (discretized: 0=low, 1=mid, 2=high)
        atr_zs = features["atr_zscore"]
        vol_regime = pd.Series(1, index=ohlcv.index, dtype=int)  # default=mid
        vol_regime[atr_zs < -0.5] = 0  # low vol
        vol_regime[atr_zs > 0.5] = 2   # high vol
        features["vol_regime"] = vol_regime

        # Feature 8: Garman-Klass volatility (21-day)
        features["gk_vol"] = _garman_klass(ohlcv, self.gk_window)

        # Additional multi-period ATR features
        for period in self.periods:
            if period != 14:  # 14 already computed
                atr_p = tr.rolling(period, min_periods=period).mean()
                features[f"atr_{period}"] = atr_p
                features[f"atr_{period}_pct"] = atr_p / close.replace(0, np.nan) * 100

        return features

    @property
    def feature_names(self) -> List[str]:
        """Return list of all feature names this engine produces."""
        names = [
            "atr_14", "atr_pct", "atr_zscore", "atr_ratio_7_21",
            "range_compression", "atr_percentile", "vol_regime", "gk_vol",
        ]
        for period in self.periods:
            if period != 14:
                names.extend([f"atr_{period}", f"atr_{period}_pct"])
        return names
