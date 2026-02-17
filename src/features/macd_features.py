"""
MACD Feature Engine — Multi-timeframe MACD features for ML ranking.

Computes 9 standard features + 3 multi-timeframe MACD + 1 composite = 13 features.
Based on Baz et al. (2015) multi-horizon trend-following approach.

Features:
  1. macd_hist_norm     — vol-normalized MACD histogram
  2. macd_hist_slope    — 5-bar acceleration of histogram
  3. macd_cross_days    — bars since last signal-line crossover
  4. macd_cross_dir     — +1 bullish, -1 bearish current side
  5. macd_divergence    — price-MACD disagreement (bearish divergence)
  6. macd_bull_div      — bullish divergence (price lower low, MACD higher low)
  7-9. macd_multi_{f}_{s} — vol-normalized multi-TF MACD (8/24, 16/48, 32/96)
  10. macd_composite    — blended multi-horizon signal
  11. macd_line_norm    — vol-normalized MACD line
  12. macd_signal_dist  — distance from signal line (normalized)
  13. macd_zero_cross   — bars since last zero-line cross
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def _ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _bars_since_condition(condition: pd.Series) -> pd.Series:
    """Count bars since last True occurrence."""
    result = pd.Series(np.nan, index=condition.index)
    last_true = -1
    for i, val in enumerate(condition.values):
        if val:
            last_true = i
        if last_true >= 0:
            result.iloc[i] = i - last_true
    return result


class MACDFeatureEngine:
    """Computes MACD-based ML features at multiple timeframes."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        self.timeframes = cfg.get("timeframes", [[8, 24], [12, 26], [16, 48], [32, 96]])
        self.signal_period = cfg.get("signal_period", 9)
        self.vol_window = cfg.get("vol_window", 63)
        self.divergence_window = cfg.get("divergence_window", 20)

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute MACD features for a single ticker's OHLCV data.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]

        Returns:
            DataFrame with MACD feature columns, same index as input.
        """
        features = pd.DataFrame(index=ohlcv.index)
        close = ohlcv["close"].astype(float)

        # Volatility for normalization
        returns = close.pct_change()
        vol_63 = returns.rolling(self.vol_window, min_periods=20).std()
        norm_factor = (vol_63 * close).replace(0, np.nan)

        # Standard MACD (12, 26, 9)
        ema_fast = _ema(close, 12)
        ema_slow = _ema(close, 26)
        macd_line = ema_fast - ema_slow
        signal = _ema(macd_line, self.signal_period)
        histogram = macd_line - signal

        # Feature 1: vol-normalized histogram
        features["macd_hist_norm"] = histogram / norm_factor

        # Feature 2: histogram slope (5-bar acceleration)
        features["macd_hist_slope"] = histogram.diff(5) / 5 / norm_factor

        # Feature 3: bars since last signal crossover
        cross_up = (macd_line > signal) & (macd_line.shift(1) <= signal.shift(1))
        cross_dn = (macd_line < signal) & (macd_line.shift(1) >= signal.shift(1))
        any_cross = cross_up | cross_dn
        features["macd_cross_days"] = _bars_since_condition(any_cross).clip(0, 100)

        # Feature 4: current side of signal line (+1 bullish, -1 bearish)
        features["macd_cross_dir"] = np.where(macd_line > signal, 1, -1).astype(float)

        # Feature 5: bearish divergence (price higher high, MACD lower high)
        w = self.divergence_window
        price_hh = close > close.rolling(w, min_periods=w).max().shift(1)
        macd_lh = macd_line < macd_line.rolling(w, min_periods=w).max().shift(1)
        features["macd_bear_div"] = (price_hh & macd_lh).astype(int)

        # Feature 6: bullish divergence (price lower low, MACD higher low)
        price_ll = close < close.rolling(w, min_periods=w).min().shift(1)
        macd_hl = macd_line > macd_line.rolling(w, min_periods=w).min().shift(1)
        features["macd_bull_div"] = (price_ll & macd_hl).astype(int)

        # Features 7-9: multi-timeframe MACD (vol-normalized)
        multi_signals = []
        for fast, slow in self.timeframes:
            macd_k = _ema(close, fast) - _ema(close, slow)
            normalized = macd_k / norm_factor
            features[f"macd_multi_{fast}_{slow}"] = normalized
            multi_signals.append(normalized)

        # Feature 10: composite (mean of all normalized multi-TF signals)
        if multi_signals:
            stacked = pd.concat(multi_signals, axis=1)
            features["macd_composite"] = stacked.mean(axis=1)

        # Feature 11: vol-normalized MACD line
        features["macd_line_norm"] = macd_line / norm_factor

        # Feature 12: distance from signal line (normalized)
        features["macd_signal_dist"] = (macd_line - signal) / norm_factor

        # Feature 13: bars since last zero-line cross
        zero_cross_up = (macd_line > 0) & (macd_line.shift(1) <= 0)
        zero_cross_dn = (macd_line < 0) & (macd_line.shift(1) >= 0)
        features["macd_zero_cross"] = _bars_since_condition(
            zero_cross_up | zero_cross_dn
        ).clip(0, 100)

        return features

    @property
    def feature_names(self) -> List[str]:
        """Return list of all feature names this engine produces."""
        names = [
            "macd_hist_norm", "macd_hist_slope",
            "macd_cross_days", "macd_cross_dir",
            "macd_bear_div", "macd_bull_div",
        ]
        for fast, slow in self.timeframes:
            names.append(f"macd_multi_{fast}_{slow}")
        names.extend([
            "macd_composite", "macd_line_norm",
            "macd_signal_dist", "macd_zero_cross",
        ])
        return names
