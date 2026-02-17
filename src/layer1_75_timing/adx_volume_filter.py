"""
ADX + Volume Filter — Trend Strength & Institutional Activity

Uses ADX (Average Directional Index) for trend strength measurement
and volume analysis (10x rule) for institutional activity detection.

ADX > 20 = trending market
ADX > 25 = strong trend
Volume > 50% above 20-SMA = institutional activity (10x confirmation)
"""

import numpy as np
import pandas as pd
import yaml
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class ADXVolumeFilter:
    """ADX trend strength + volume confirmation filter."""

    def __init__(self, config_path: str = "config/timing_indicators_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        cfg = config["adx_volume"]
        self.dmi_length = cfg["dmi_length"]
        self.adx_threshold = cfg["adx_threshold"]
        self.adx_strong = cfg["adx_strong_trend"]
        self.vol_length = cfg["volume_length"]
        self.vol_threshold_pct = cfg["volume_threshold_pct"]

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate ADX, +DI, -DI, and volume indicators.

        Expects columns: high, low, close, volume
        Adds columns: plus_di, minus_di, adx, vol_sma, vol_ratio, vol_surge
        """
        df = df.copy()
        n = self.dmi_length

        # --- Directional Movement ---
        high_diff = df["high"] - df["high"].shift(1)
        low_diff = df["low"].shift(1) - df["low"]

        plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
        minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)

        # True Range
        tr = pd.concat([
            df["high"] - df["low"],
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1)),
        ], axis=1).max(axis=1)

        # Smoothed TR and DMs (Wilder's smoothing)
        # NOTE: Must pass index=df.index because np.where returns a plain
        # numpy array.  Without the index the resulting Series would have a
        # default integer index that mis-aligns with `atr` (DatetimeIndex),
        # causing all downstream values (plus_di, minus_di, adx) to be NaN.
        atr = tr.ewm(span=n, adjust=False).mean()
        plus_dm_smooth = pd.Series(plus_dm, index=df.index).ewm(span=n, adjust=False).mean()
        minus_dm_smooth = pd.Series(minus_dm, index=df.index).ewm(span=n, adjust=False).mean()

        # Directional Indicators
        df["plus_di"] = 100 * plus_dm_smooth / atr.clip(lower=0.001)
        df["minus_di"] = 100 * minus_dm_smooth / atr.clip(lower=0.001)

        # DX and ADX
        di_sum = df["plus_di"] + df["minus_di"]
        di_diff = abs(df["plus_di"] - df["minus_di"])
        dx = 100 * di_diff / di_sum.clip(lower=0.001)
        df["adx"] = dx.ewm(span=n, adjust=False).mean()

        # --- Volume Analysis ---
        df["vol_sma"] = df["volume"].rolling(self.vol_length).mean()
        df["vol_ratio"] = df["volume"] / df["vol_sma"].clip(lower=1)
        df["vol_surge"] = df["vol_ratio"] > (1 + self.vol_threshold_pct / 100)

        # --- Trend direction ---
        df["trend_direction"] = np.where(
            df["plus_di"] > df["minus_di"], "bullish", "bearish"
        )

        logger.info(
            f"ADX/Volume calculated: ADX={df['adx'].iloc[-1]:.1f}, "
            f"Vol ratio={df['vol_ratio'].iloc[-1]:.2f}"
        )
        return df

    def get_signal(self, df: pd.DataFrame) -> Dict:
        """
        Get current ADX + Volume signal from the last row.

        Returns:
            adx: float
            trending: bool (ADX > threshold)
            strong_trend: bool (ADX > strong threshold)
            trend_direction: bullish/bearish
            plus_di: float
            minus_di: float
            vol_ratio: float
            vol_surge: bool (institutional volume)
            ten_x_confirmation: bool (strong trend + volume surge)
        """
        if "adx" not in df.columns:
            df = self.calculate(df)

        latest = df.iloc[-1]

        adx = float(latest["adx"])
        trending = adx > self.adx_threshold
        strong_trend = adx > self.adx_strong
        plus_di = float(latest["plus_di"])
        minus_di = float(latest["minus_di"])
        trend_dir = "bullish" if plus_di > minus_di else "bearish"
        vol_ratio = float(latest["vol_ratio"])
        vol_surge = bool(latest["vol_surge"])

        # 10x Confirmation: strong trend + volume surge
        ten_x = strong_trend and vol_surge

        return {
            "adx": adx,
            "trending": trending,
            "strong_trend": strong_trend,
            "trend_direction": trend_dir,
            "plus_di": plus_di,
            "minus_di": minus_di,
            "vol_ratio": vol_ratio,
            "vol_surge": vol_surge,
            "ten_x_confirmation": ten_x,
        }
