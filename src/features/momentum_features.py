"""
Momentum & Cross-Sectional Feature Engine — Price momentum, RSI, relative volume.

Computes ~15 features covering momentum returns (multi-horizon), RSI,
relative volume, and 52-week high proximity.

Features:
  1-5. ret_{k}d         — raw returns at 5, 21, 63, 126, 252 day horizons
  6-10. ret_norm_{k}d   — vol-adjusted returns (Sharpe-like)
  11. rsi_14            — 14-period RSI
  12. rvol              — relative volume (today vs 20-day avg)
  13. dollar_vol_20d    — 20-day avg dollar volume (liquidity)
  14. high_52w_pct      — price as % of 52-week high
  15. low_52w_pct       — price as % of 52-week low
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI using exponential moving average (Wilder's method)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


class MomentumFeatureEngine:
    """Computes momentum, RSI, volume, and mean-reversion features."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.windows = cfg.get("windows", [5, 21, 63, 126, 252])
        self.rsi_period = cfg.get("rsi_period", 14)
        self.volume_avg_period = cfg.get("volume_avg_period", 20)

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute momentum features for a single ticker's OHLCV data.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]

        Returns:
            DataFrame with momentum feature columns, same index as input.
        """
        features = pd.DataFrame(index=ohlcv.index)

        close = ohlcv["close"].astype(float)
        volume = ohlcv["volume"].astype(float)
        log_returns = np.log(close / close.shift(1))

        # Features 1-5: raw returns at multiple horizons
        for w in self.windows:
            ret = close.pct_change(w)
            features[f"ret_{w}d"] = ret

        # Features 6-10: vol-adjusted returns (momentum / sqrt(vol))
        for w in self.windows:
            ret = close.pct_change(w)
            vol = log_returns.rolling(w, min_periods=max(w // 2, 5)).std()
            # Normalize: ret / (vol * sqrt(w)) — similar to t-stat of return
            features[f"ret_norm_{w}d"] = ret / (vol * np.sqrt(w)).replace(0, np.nan)

        # Feature 11: RSI-14
        features["rsi_14"] = _rsi(close, self.rsi_period)

        # Feature 12: relative volume (today vs 20-day SMA)
        vol_sma = volume.rolling(self.volume_avg_period, min_periods=10).mean()
        features["rvol"] = volume / vol_sma.replace(0, np.nan)

        # Feature 13: 20-day average dollar volume (liquidity proxy)
        dollar_vol = close * volume
        features["dollar_vol_20d"] = dollar_vol.rolling(
            self.volume_avg_period, min_periods=10
        ).mean()

        # Feature 14: proximity to 52-week high
        high_252 = close.rolling(252, min_periods=60).max()
        features["high_52w_pct"] = close / high_252.replace(0, np.nan)

        # Feature 15: proximity to 52-week low
        low_252 = close.rolling(252, min_periods=60).min()
        features["low_52w_pct"] = close / low_252.replace(0, np.nan)

        return features

    @property
    def feature_names(self) -> List[str]:
        """Return list of all feature names this engine produces."""
        names = []
        for w in self.windows:
            names.append(f"ret_{w}d")
        for w in self.windows:
            names.append(f"ret_norm_{w}d")
        names.extend([
            "rsi_14", "rvol", "dollar_vol_20d",
            "high_52w_pct", "low_52w_pct",
        ])
        return names
