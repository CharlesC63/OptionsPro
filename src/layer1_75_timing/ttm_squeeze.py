"""
TTM Squeeze Pro — Volatility Compression/Expansion Detector

Identifies when Bollinger Bands contract inside Keltner Channels
(squeeze) and when they expand (fire). The squeeze fire direction
and momentum determine entry timing for options strategies.

Three squeeze levels:
    - Low: BB inside KC(2.0) — mild compression
    - Mid: BB inside KC(1.5) — moderate compression
    - High: BB inside KC(1.0) — extreme compression (highest conviction)
"""

import numpy as np
import pandas as pd
import yaml
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class TTMSqueeze:
    """TTM Squeeze Pro indicator with three compression levels."""

    def __init__(self, config_path: str = "config/timing_indicators_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        cfg = config["ttm_squeeze"]
        self.length = cfg["length"]
        self.nBB = cfg["nBB"]
        self.nK_high = cfg["nK_high"]
        self.nK_mid = cfg["nK_mid"]
        self.nK_low = cfg["nK_low"]
        self.min_squeeze_bars = cfg["min_squeeze_bars"]
        self.mom_bull = cfg["momentum_threshold_bullish"]
        self.mom_bear = cfg["momentum_threshold_bearish"]

    def calculate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate TTM Squeeze Pro indicators on a price DataFrame.

        Expects columns: high, low, close
        Adds columns: squeeze_on, squeeze_level, momentum, squeeze_bars
        """
        df = df.copy()
        n = self.length

        # --- Bollinger Bands ---
        sma = df["close"].rolling(n).mean()
        std = df["close"].rolling(n).std()
        bb_upper = sma + self.nBB * std
        bb_lower = sma - self.nBB * std

        # --- Keltner Channels (using True Range) ---
        tr = pd.concat([
            df["high"] - df["low"],
            abs(df["high"] - df["close"].shift(1)),
            abs(df["low"] - df["close"].shift(1)),
        ], axis=1).max(axis=1)
        atr = tr.rolling(n).mean()

        kc_upper_high = sma + self.nK_high * atr
        kc_lower_high = sma - self.nK_high * atr
        kc_upper_mid = sma + self.nK_mid * atr
        kc_lower_mid = sma - self.nK_mid * atr
        kc_upper_low = sma + self.nK_low * atr
        kc_lower_low = sma - self.nK_low * atr

        # --- Squeeze detection ---
        # Squeeze ON = BB is inside KC
        squeeze_high = (bb_lower > kc_lower_high) & (bb_upper < kc_upper_high)
        squeeze_mid = (bb_lower > kc_lower_mid) & (bb_upper < kc_upper_mid)
        squeeze_low = (bb_lower > kc_lower_low) & (bb_upper < kc_upper_low)

        df["squeeze_on"] = squeeze_low  # Any level of squeeze
        df["squeeze_high"] = squeeze_high
        df["squeeze_mid"] = squeeze_mid
        df["squeeze_low"] = squeeze_low

        # Squeeze level: highest compression wins
        df["squeeze_level"] = "none"
        df.loc[squeeze_low, "squeeze_level"] = "low"
        df.loc[squeeze_mid, "squeeze_level"] = "mid"
        df.loc[squeeze_high, "squeeze_level"] = "high"

        # --- Momentum (linear regression value of midline) ---
        # Simplified: use close - SMA as momentum proxy
        highest_high = df["high"].rolling(n).max()
        lowest_low = df["low"].rolling(n).min()
        midline = (highest_high + lowest_low) / 2
        df["momentum"] = df["close"] - (midline + sma) / 2

        # Normalize momentum to [-1, 1] range
        mom_max = df["momentum"].rolling(100, min_periods=20).apply(
            lambda x: max(abs(x.max()), abs(x.min())), raw=True
        )
        df["momentum_norm"] = df["momentum"] / mom_max.clip(lower=0.01)

        # --- Count consecutive squeeze bars ---
        squeeze_groups = (~df["squeeze_on"]).cumsum()
        df["squeeze_bars"] = df.groupby(squeeze_groups).cumcount()
        df.loc[~df["squeeze_on"], "squeeze_bars"] = 0

        # --- Squeeze fire detection ---
        # Fire = squeeze was ON and just turned OFF
        df["squeeze_fire"] = df["squeeze_on"].shift(1).fillna(False) & ~df["squeeze_on"]

        logger.info(
            f"TTM Squeeze calculated: "
            f"{df['squeeze_on'].sum()} bars in squeeze, "
            f"{df['squeeze_fire'].sum()} fires"
        )
        return df

    def get_signal(self, df: pd.DataFrame) -> Dict:
        """
        Get current TTM Squeeze signal from the last row.

        Returns:
            squeeze_on: bool
            squeeze_level: none/low/mid/high
            squeeze_bars: int (duration of current squeeze)
            momentum: float
            momentum_direction: bullish/bearish/neutral
            squeeze_fire: bool
            fire_direction: bullish/bearish/none
            ready_for_entry: bool
        """
        if "squeeze_on" not in df.columns:
            df = self.calculate(df)

        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest

        squeeze_on = bool(latest["squeeze_on"])
        squeeze_level = latest["squeeze_level"]
        squeeze_bars = int(latest["squeeze_bars"])
        momentum = float(latest["momentum_norm"])
        squeeze_fire = bool(latest["squeeze_fire"])

        # Momentum direction
        if momentum > self.mom_bull:
            mom_dir = "bullish"
        elif momentum < self.mom_bear:
            mom_dir = "bearish"
        else:
            mom_dir = "neutral"

        # Fire direction
        if squeeze_fire:
            fire_dir = "bullish" if momentum > 0 else "bearish"
        else:
            fire_dir = "none"

        # Ready = in squeeze long enough OR just fired
        ready = (squeeze_on and squeeze_bars >= self.min_squeeze_bars) or squeeze_fire

        return {
            "squeeze_on": squeeze_on,
            "squeeze_level": squeeze_level,
            "squeeze_bars": squeeze_bars,
            "momentum": momentum,
            "momentum_direction": mom_dir,
            "squeeze_fire": squeeze_fire,
            "fire_direction": fire_dir,
            "ready_for_entry": ready,
        }
