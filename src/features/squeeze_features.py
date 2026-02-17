"""
TTM Squeeze Feature Engine — ML features from Bollinger/Keltner compression.

Computes 9 features per scale × 3 scales (10, 20, 40) = 27 total squeeze features.
These feed into the LightGBM LambdaMART ranker for stock selection.

Features per scale:
  1. squeeze_on         — bool: BB inside KC
  2. squeeze_bars       — int: consecutive bars in squeeze (0-100)
  3. squeeze_fired      — bool: squeeze just released
  4. squeeze_fired_bars — int: bars since last fire (0-100)
  5. momentum_linreg    — float: linear regression of price-midline delta
  6. momentum_slope     — float: 3-bar acceleration of linreg momentum
  7. squeeze_width_ratio— float: BB width / KC width (<1 = in squeeze)
  8. squeeze_width_zscore — float: z-score of width ratio (how unusual)
  9. squeeze_level      — int: 0=none, 1=low(KC2.0), 2=mid(KC1.5), 3=high(KC1.0)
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


def _rolling_linreg(series: pd.Series, length: int) -> pd.Series:
    """Rolling linear regression value (endpoint of best-fit line)."""
    def _linreg_val(window):
        n = len(window)
        if n < 2:
            return np.nan
        x = np.arange(n, dtype=float)
        y = window
        mask = ~np.isnan(y)
        if mask.sum() < 2:
            return np.nan
        x_m, y_m = x[mask], y[mask]
        x_mean = x_m.mean()
        y_mean = y_m.mean()
        denom = ((x_m - x_mean) ** 2).sum()
        if denom == 0:
            return y_mean
        slope = ((x_m - x_mean) * (y_m - y_mean)).sum() / denom
        return y_mean + slope * (x_m[-1] - x_mean)

    return series.rolling(length, min_periods=length).apply(_linreg_val, raw=True)


def _consecutive_count(condition: pd.Series) -> pd.Series:
    """Count consecutive True values (resets on False)."""
    groups = (~condition).cumsum()
    counts = condition.groupby(groups).cumcount()
    counts[~condition] = 0
    return counts


def _bars_since(condition: pd.Series) -> pd.Series:
    """Count bars since last True occurrence."""
    result = pd.Series(np.nan, index=condition.index)
    last_true = -1
    for i, val in enumerate(condition.values):
        if val:
            last_true = i
        if last_true >= 0:
            result.iloc[i] = i - last_true
    return result


class SqueezeFeatureEngine:
    """Computes TTM Squeeze ML features at multiple scales."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.scales = cfg.get("multi_scale", [10, 20, 40])
        self.bb_mult = cfg.get("bb_mult", 2.0)
        self.kc_mults = cfg.get("kc_mults", [1.0, 1.5, 2.0])
        self.linreg_length = cfg.get("linreg_length", 20)
        self.zscore_window = cfg.get("zscore_window", 60)

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute squeeze features for a single ticker's OHLCV data.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]

        Returns:
            DataFrame with squeeze feature columns, same index as input.
        """
        features = pd.DataFrame(index=ohlcv.index)

        high = ohlcv["high"].astype(float)
        low = ohlcv["low"].astype(float)
        close = ohlcv["close"].astype(float)

        for scale in self.scales:
            prefix = f"sq_{scale}_"

            # Bollinger Bands
            sma = close.rolling(scale, min_periods=scale).mean()
            std = close.rolling(scale, min_periods=scale).std()
            bb_upper = sma + self.bb_mult * std
            bb_lower = sma - self.bb_mult * std

            # True Range & ATR
            tr = _true_range(high, low, close)
            atr = tr.rolling(scale, min_periods=scale).mean()

            # Keltner Channels at 3 multipliers (1.0=tight, 1.5=mid, 2.0=wide)
            kc_hi_mult = min(self.kc_mults)   # 1.0 — tightest
            kc_mid_mult = sorted(self.kc_mults)[1] if len(self.kc_mults) > 1 else 1.5
            kc_lo_mult = max(self.kc_mults)   # 2.0 — widest

            kc_upper_hi = sma + kc_hi_mult * atr
            kc_lower_hi = sma - kc_hi_mult * atr
            kc_upper_mid = sma + kc_mid_mult * atr
            kc_lower_mid = sma - kc_mid_mult * atr
            kc_upper_lo = sma + kc_lo_mult * atr
            kc_lower_lo = sma - kc_lo_mult * atr

            # Squeeze detection at each level
            sq_hi = (bb_lower > kc_lower_hi) & (bb_upper < kc_upper_hi)
            sq_mid = (bb_lower > kc_lower_mid) & (bb_upper < kc_upper_mid)
            sq_lo = (bb_lower > kc_lower_lo) & (bb_upper < kc_upper_lo)

            # Feature 1: squeeze_on (any level)
            squeeze_on = sq_lo
            features[prefix + "on"] = squeeze_on.astype(int)

            # Feature 2: squeeze_bars (consecutive bars in squeeze, capped at 100)
            features[prefix + "bars"] = _consecutive_count(squeeze_on).clip(0, 100)

            # Feature 3: squeeze_fired (transition ON → OFF)
            squeeze_fired = squeeze_on.shift(1).fillna(False) & ~squeeze_on
            features[prefix + "fired"] = squeeze_fired.astype(int)

            # Feature 4: bars since last fire (capped at 100)
            features[prefix + "fired_bars"] = _bars_since(squeeze_fired).clip(0, 100)

            # Feature 5: momentum_linreg
            highest_high = high.rolling(scale, min_periods=scale).max()
            lowest_low = low.rolling(scale, min_periods=scale).min()
            midline = (highest_high + lowest_low + sma) / 3
            delta = close - midline
            lr_len = min(self.linreg_length, scale)
            features[prefix + "mom_lr"] = _rolling_linreg(delta, lr_len)

            # Feature 6: momentum_slope (3-bar acceleration)
            mom_lr = features[prefix + "mom_lr"]
            features[prefix + "mom_slope"] = mom_lr.diff(3) / 3

            # Feature 7: squeeze_width_ratio (BB width / KC width; <1 = in squeeze)
            bb_width = bb_upper - bb_lower
            kc_width = kc_upper_mid - kc_lower_mid
            width_ratio = bb_width / kc_width.replace(0, np.nan)
            features[prefix + "width_ratio"] = width_ratio

            # Feature 8: squeeze_width_zscore
            wr_mean = width_ratio.rolling(self.zscore_window, min_periods=20).mean()
            wr_std = width_ratio.rolling(self.zscore_window, min_periods=20).std()
            features[prefix + "width_zs"] = (width_ratio - wr_mean) / wr_std.replace(0, np.nan)

            # Feature 9: squeeze_level (0=none, 1=low, 2=mid, 3=high)
            level = pd.Series(0, index=ohlcv.index)
            level[sq_lo] = 1
            level[sq_mid] = 2
            level[sq_hi] = 3
            features[prefix + "level"] = level

        return features

    @property
    def feature_names(self) -> List[str]:
        """Return list of all feature names this engine produces."""
        suffixes = [
            "on", "bars", "fired", "fired_bars",
            "mom_lr", "mom_slope", "width_ratio", "width_zs", "level",
        ]
        names = []
        for scale in self.scales:
            for suffix in suffixes:
                names.append(f"sq_{scale}_{suffix}")
        return names
