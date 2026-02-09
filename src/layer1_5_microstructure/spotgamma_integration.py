"""
SpotGamma Integration — Dealer Gamma Exposure Analysis

Ingests SpotGamma data (CSV/manual) to determine dealer gamma positioning,
key support/resistance levels (call wall, put wall), and HIRO signals.
"""

import pandas as pd
import numpy as np
import os
import yaml
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class SpotGammaAnalyzer:
    """
    Analyzes SpotGamma dealer gamma exposure data.

    SpotGamma data is typically delivered as CSV files or via
    their dashboard. This module reads the latest data file
    and interprets the gamma regime.
    """

    def __init__(self, config_path: str = "config/api_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        self.data_path = Path(config["spotgamma"]["data_path"])
        self.data_path.mkdir(parents=True, exist_ok=True)

    def load_daily_levels(self, date: str = None) -> dict:
        """
        Load SpotGamma daily levels from the latest data file.

        Expected file: data/spotgamma/YYYY-MM-DD.csv
        If no file exists, returns default neutral levels.
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        file_path = self.data_path / f"{date}.csv"

        if not file_path.exists():
            logger.warning(f"No SpotGamma data for {date}, using defaults")
            return self._default_levels()

        try:
            df = pd.read_csv(file_path)
            levels = {
                "call_wall": float(df["call_wall"].iloc[0]),
                "put_wall": float(df["put_wall"].iloc[0]),
                "absolute_gamma": float(df["absolute_gamma"].iloc[0]),
                "zero_gamma": float(df["zero_gamma"].iloc[0]),
                "gamma_exposure": float(df["gamma_exposure"].iloc[0]),
                "hiro": float(df.get("hiro", pd.Series([0])).iloc[0]),
                "date": date,
            }
            logger.info(
                f"SpotGamma levels loaded: call_wall={levels['call_wall']}, "
                f"put_wall={levels['put_wall']}, GEX={levels['gamma_exposure']:.0f}"
            )
            return levels
        except Exception as e:
            logger.error(f"Failed to parse SpotGamma data: {e}")
            return self._default_levels()

    def interpret_gamma_regime(
        self, levels: dict, current_price: float
    ) -> dict:
        """
        Interpret the gamma regime based on SpotGamma levels.

        Positive gamma (price above zero_gamma):
            - Dealers are long gamma → they sell into rallies, buy dips
            - Market is "pinned" between call/put walls
            - Favorable for: iron condors, credit spreads

        Negative gamma (price below zero_gamma):
            - Dealers are short gamma → they amplify moves
            - Market can gap aggressively
            - Favorable for: directional plays, straddles
        """
        zero_gamma = levels.get("zero_gamma", current_price)
        call_wall = levels.get("call_wall", current_price * 1.02)
        put_wall = levels.get("put_wall", current_price * 0.98)
        gex = levels.get("gamma_exposure", 0)

        if current_price > zero_gamma and gex > 0:
            gamma_regime = "POSITIVE_GAMMA"
            description = "Dealers long gamma — mean-reverting, range-bound"
            support = put_wall
            resistance = call_wall
        elif current_price < zero_gamma or gex < 0:
            gamma_regime = "NEGATIVE_GAMMA"
            description = "Dealers short gamma — trend-amplifying, volatile"
            support = put_wall * 0.99  # Weaker support in neg gamma
            resistance = call_wall
        else:
            gamma_regime = "NEUTRAL_GAMMA"
            description = "Near zero-gamma flip zone — transition area"
            support = put_wall
            resistance = call_wall

        return {
            "gamma_regime": gamma_regime,
            "description": description,
            "current_price": current_price,
            "zero_gamma": zero_gamma,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "gex": gex,
            "support": support,
            "resistance": resistance,
            "range_width_pct": (call_wall - put_wall) / current_price,
        }

    def get_hiro_signal(self, levels: dict) -> dict:
        """
        Interpret HIRO (Hedging Impact Real-time Orderflow).

        HIRO > 0: net hedging flow is buying → bullish
        HIRO < 0: net hedging flow is selling → bearish
        """
        hiro = levels.get("hiro", 0)

        if hiro > 50:
            signal = "STRONG_BUY"
        elif hiro > 0:
            signal = "MILD_BUY"
        elif hiro < -50:
            signal = "STRONG_SELL"
        elif hiro < 0:
            signal = "MILD_SELL"
        else:
            signal = "NEUTRAL"

        return {
            "hiro_value": hiro,
            "signal": signal,
            "description": f"HIRO={hiro:.0f} → {signal}",
        }

    @staticmethod
    def _default_levels() -> dict:
        """Default neutral levels when data is unavailable."""
        return {
            "call_wall": 0,
            "put_wall": 0,
            "absolute_gamma": 0,
            "zero_gamma": 0,
            "gamma_exposure": 0,
            "hiro": 0,
            "date": datetime.now().strftime("%Y-%m-%d"),
        }
