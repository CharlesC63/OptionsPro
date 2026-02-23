"""
Squeeze Ultra — Ideal Squeeze Detection Engine (v9)

Identifies high-conviction "ideal squeeze" setups by combining
BB/KC compression (existing TTM Squeeze logic) with EMA stacking
and momentum slope confirmation.

Ideal Squeeze (Bullish):
    - squeeze_type == MID (BB inside KC at 1.5x ATR)
    - EMA8 > EMA13 > EMA21 (bullish stack)
    - EMA13 and EMA21 both sloping up
    - Momentum proxy >= 0
    - Momentum slope >= 0

Ideal Squeeze (Bearish):
    Mirror of bullish with reversed conditions.

This module is additive — it does NOT replace TTMSqueeze or
SqueezeFeatureEngine. It layers ideal classification on top.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Optional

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


class SqueezeUltra:
    """
    Computes 'ideal squeeze' states from daily OHLCV.

    Reuses BB/KC/momentum math from SqueezeFeatureEngine but adds
    EMA stacking and directional ideal classification.
    """

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.length = cfg.get("length_daily", 21)
        self.bb_mult = cfg.get("bb_mult", 2.0)
        self.kc_mults = cfg.get("kc_mults", [1.0, 1.5, 2.0])
        ema_periods = cfg.get("ema_periods", [8, 13, 21])
        self.ema_fast = ema_periods[0]   # 8
        self.ema_mid = ema_periods[1]    # 13
        self.ema_slow = ema_periods[2]   # 21
        self.ideal_requires_mid = cfg.get("ideal_requires_mid", True)
        self.linreg_length = cfg.get("momentum_linreg_length", 20)
        self.momentum_slope_bars = cfg.get("momentum_slope_bars", 3)

        # Pre-computed cache: {ticker: DataFrame with Ultra columns}
        self._cache: Dict[str, pd.DataFrame] = {}

    def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Vectorized computation over full history.

        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]

        Returns:
            DataFrame with Ultra columns appended.
        """
        df = ohlcv.copy()

        # Normalize column names
        col_map = {c: c.lower() for c in df.columns if isinstance(c, str)}
        df.columns = [col_map.get(c, c) for c in df.columns]

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        n = self.length

        # --- Bollinger Bands (SMA center + std dev) ---
        sma = close.rolling(n, min_periods=n).mean()
        std = close.rolling(n, min_periods=n).std()
        bb_upper = sma + self.bb_mult * std
        bb_lower = sma - self.bb_mult * std

        # --- Keltner Channels (SMA center + SMA of True Range) ---
        tr = _true_range(high, low, close)
        atr = tr.rolling(n, min_periods=n).mean()

        kc_hi_mult = min(self.kc_mults)       # 1.0 — tightest
        kc_mid_mult = sorted(self.kc_mults)[1] if len(self.kc_mults) > 1 else 1.5
        kc_lo_mult = max(self.kc_mults)       # 2.0 — widest

        kc_upper_hi = sma + kc_hi_mult * atr
        kc_lower_hi = sma - kc_hi_mult * atr
        kc_upper_mid = sma + kc_mid_mult * atr
        kc_lower_mid = sma - kc_mid_mult * atr
        kc_upper_lo = sma + kc_lo_mult * atr
        kc_lower_lo = sma - kc_lo_mult * atr

        # --- Squeeze detection at each level ---
        sq_hi = (bb_lower > kc_lower_hi) & (bb_upper < kc_upper_hi)
        sq_mid = (bb_lower > kc_lower_mid) & (bb_upper < kc_upper_mid)
        sq_lo = (bb_lower > kc_lower_lo) & (bb_upper < kc_upper_lo)

        # Squeeze type: 0=none, 1=low, 2=mid, 3=high
        squeeze_type = pd.Series(0, index=df.index, dtype=int)
        squeeze_type[sq_lo] = 1
        squeeze_type[sq_mid] = 2
        squeeze_type[sq_hi] = 3

        df["ultra_squeeze_type"] = squeeze_type
        df["ultra_squeeze_on"] = sq_lo  # any level

        # --- Squeeze bars (consecutive) ---
        df["ultra_squeeze_bars"] = _consecutive_count(sq_lo).clip(0, 200)

        # --- Squeeze fired (ON → OFF transition) ---
        df["ultra_fired"] = sq_lo.shift(1).fillna(False) & ~sq_lo

        # --- Momentum (linear regression of price - midline delta) ---
        highest_high = high.rolling(n, min_periods=n).max()
        lowest_low = low.rolling(n, min_periods=n).min()
        midline = (highest_high + lowest_low + sma) / 3
        delta = close - midline

        lr_len = min(self.linreg_length, n)
        mom_lr = _rolling_linreg(delta, lr_len)
        df["ultra_momentum"] = mom_lr

        # Momentum slope (3-bar acceleration)
        mom_slope = mom_lr.diff(self.momentum_slope_bars) / self.momentum_slope_bars
        df["ultra_momentum_slope"] = mom_slope

        # --- EMA Stack ---
        ema8 = close.ewm(span=self.ema_fast, adjust=False).mean()
        ema13 = close.ewm(span=self.ema_mid, adjust=False).mean()
        ema21 = close.ewm(span=self.ema_slow, adjust=False).mean()

        df["ultra_ema8"] = ema8
        df["ultra_ema13"] = ema13
        df["ultra_ema21"] = ema21

        # --- Ideal Squeeze — Bullish ---
        is_bullish_stack = (ema8 > ema13) & (ema13 > ema21)
        is_sloping_up = (ema13 > ema13.shift(1)) & (ema21 > ema21.shift(1))
        mom_nonneg = mom_lr.fillna(-1) >= 0
        slope_nonneg = mom_slope.fillna(-1) >= 0

        if self.ideal_requires_mid:
            squeeze_gate = sq_mid
        else:
            squeeze_gate = sq_lo  # any squeeze level

        ideal_bull = (
            squeeze_gate
            & is_bullish_stack
            & is_sloping_up
            & mom_nonneg
            & slope_nonneg
        )
        df["ultra_ideal_bull"] = ideal_bull

        # --- Ideal Squeeze — Bearish ---
        is_bearish_stack = (ema8 < ema13) & (ema13 < ema21)
        is_sloping_down = (ema13 < ema13.shift(1)) & (ema21 < ema21.shift(1))
        mom_nonpos = mom_lr.fillna(1) <= 0
        slope_nonpos = mom_slope.fillna(1) <= 0

        ideal_bear = (
            squeeze_gate
            & is_bearish_stack
            & is_sloping_down
            & mom_nonpos
            & slope_nonpos
        )
        df["ultra_ideal_bear"] = ideal_bear

        # --- Consecutive ideal bars ---
        df["ultra_ideal_bull_bars"] = _consecutive_count(ideal_bull).clip(0, 100)
        df["ultra_ideal_bear_bars"] = _consecutive_count(ideal_bear).clip(0, 100)

        return df

    def precompute(self, all_ohlcv: Dict[str, pd.DataFrame]) -> None:
        """
        Pre-compute Ultra signals for all tickers at backtest init.
        Stores results in _cache for O(1) daily lookups.
        """
        total = len(all_ohlcv)
        computed = 0
        for ticker, ohlcv in all_ohlcv.items():
            if ohlcv is None or ohlcv.empty:
                continue
            if len(ohlcv) < max(self.length, self.ema_slow) + 10:
                continue
            try:
                result = self.compute(ohlcv)
                # Store only Ultra columns to save memory
                ultra_cols = [c for c in result.columns if c.startswith("ultra_")]
                self._cache[ticker] = result[ultra_cols]
                computed += 1
            except Exception as e:
                logger.debug(f"Ultra precompute failed for {ticker}: {e}")

        logger.info(f"Squeeze Ultra pre-computed for {computed}/{total} tickers")

    def get_signal(self, ticker: str, date: str) -> Optional[dict]:
        """
        Get pre-computed Ultra signal for a ticker on a specific date.

        Returns dict with all Ultra fields, or None if not available.
        """
        df = self._cache.get(ticker)
        if df is None:
            return None

        dt = pd.Timestamp(date)
        # Defensive tz strip
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
            self._cache[ticker] = df

        mask = df.index <= dt
        if not mask.any():
            return None

        row = df.loc[mask].iloc[-1]

        return {
            "ultra_squeeze_type": int(row.get("ultra_squeeze_type", 0)),
            "ultra_squeeze_on": bool(row.get("ultra_squeeze_on", False)),
            "ultra_ideal_bull": bool(row.get("ultra_ideal_bull", False)),
            "ultra_ideal_bear": bool(row.get("ultra_ideal_bear", False)),
            "ultra_momentum": float(row.get("ultra_momentum", 0.0)) if not pd.isna(row.get("ultra_momentum", 0.0)) else 0.0,
            "ultra_momentum_slope": float(row.get("ultra_momentum_slope", 0.0)) if not pd.isna(row.get("ultra_momentum_slope", 0.0)) else 0.0,
            "ultra_squeeze_bars": int(row.get("ultra_squeeze_bars", 0)),
            "ultra_fired": bool(row.get("ultra_fired", False)),
            "ultra_ema8": float(row.get("ultra_ema8", 0.0)) if not pd.isna(row.get("ultra_ema8", 0.0)) else 0.0,
            "ultra_ema13": float(row.get("ultra_ema13", 0.0)) if not pd.isna(row.get("ultra_ema13", 0.0)) else 0.0,
            "ultra_ema21": float(row.get("ultra_ema21", 0.0)) if not pd.isna(row.get("ultra_ema21", 0.0)) else 0.0,
            "ultra_ideal_bull_bars": int(row.get("ultra_ideal_bull_bars", 0)),
            "ultra_ideal_bear_bars": int(row.get("ultra_ideal_bear_bars", 0)),
        }

    def get_signal_from_ohlcv(self, ohlcv: pd.DataFrame) -> Optional[dict]:
        """
        Compute Ultra signal directly from OHLCV (no cache).
        Used for live bot where data isn't pre-computed.
        """
        if ohlcv is None or ohlcv.empty or len(ohlcv) < self.length + 10:
            return None

        try:
            result = self.compute(ohlcv)
            row = result.iloc[-1]
            return {
                "ultra_squeeze_type": int(row.get("ultra_squeeze_type", 0)),
                "ultra_squeeze_on": bool(row.get("ultra_squeeze_on", False)),
                "ultra_ideal_bull": bool(row.get("ultra_ideal_bull", False)),
                "ultra_ideal_bear": bool(row.get("ultra_ideal_bear", False)),
                "ultra_momentum": float(row.get("ultra_momentum", 0.0)) if not pd.isna(row.get("ultra_momentum", 0.0)) else 0.0,
                "ultra_momentum_slope": float(row.get("ultra_momentum_slope", 0.0)) if not pd.isna(row.get("ultra_momentum_slope", 0.0)) else 0.0,
                "ultra_squeeze_bars": int(row.get("ultra_squeeze_bars", 0)),
                "ultra_fired": bool(row.get("ultra_fired", False)),
                "ultra_ema8": float(row.get("ultra_ema8", 0.0)) if not pd.isna(row.get("ultra_ema8", 0.0)) else 0.0,
                "ultra_ema13": float(row.get("ultra_ema13", 0.0)) if not pd.isna(row.get("ultra_ema13", 0.0)) else 0.0,
                "ultra_ema21": float(row.get("ultra_ema21", 0.0)) if not pd.isna(row.get("ultra_ema21", 0.0)) else 0.0,
                "ultra_ideal_bull_bars": int(row.get("ultra_ideal_bull_bars", 0)),
                "ultra_ideal_bear_bars": int(row.get("ultra_ideal_bear_bars", 0)),
            }
        except Exception as e:
            logger.debug(f"Ultra compute from OHLCV failed: {e}")
            return None

    @staticmethod
    def default_signal() -> dict:
        """Return a neutral default signal (no squeeze, no ideal)."""
        return {
            "ultra_squeeze_type": 0,
            "ultra_squeeze_on": False,
            "ultra_ideal_bull": False,
            "ultra_ideal_bear": False,
            "ultra_momentum": 0.0,
            "ultra_momentum_slope": 0.0,
            "ultra_squeeze_bars": 0,
            "ultra_fired": False,
            "ultra_ema8": 0.0,
            "ultra_ema13": 0.0,
            "ultra_ema21": 0.0,
            "ultra_ideal_bull_bars": 0,
            "ultra_ideal_bear_bars": 0,
        }
