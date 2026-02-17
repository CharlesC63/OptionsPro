"""
Options Data Module — Chain Retrieval and Formatting

Retrieves option chains from Databento (primary) with yfinance fallback,
normalizes the data into a standard schema for downstream consumption.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import logging
from typing import Optional

from src.data.databento_client import DatabentoClient

logger = logging.getLogger(__name__)


class OptionsDataProvider:
    """Provides normalized option chain data."""

    def __init__(self):
        try:
            self.databento = DatabentoClient()
            self._use_databento = True
        except Exception as e:
            logger.warning(f"Databento unavailable ({e}), falling back to yfinance")
            self._use_databento = False

    def get_chain(
        self,
        underlying: str,
        dte_min: int = 7,
        dte_max: int = 60,
    ) -> pd.DataFrame:
        """
        Get option chain filtered by DTE range.

        Returns DataFrame with columns:
            symbol, underlying, strike, expiration, option_type,
            bid, ask, mid, volume, open_interest, iv, delta, gamma,
            theta, vega, dte
        """
        if self._use_databento:
            return self._chain_from_databento(underlying, dte_min, dte_max)
        return self._chain_from_yfinance(underlying, dte_min, dte_max)

    def _chain_from_databento(
        self, underlying: str, dte_min: int, dte_max: int
    ) -> pd.DataFrame:
        """Fetch and normalize chain from Databento OPRA."""
        today = datetime.now()
        start = today.strftime("%Y-%m-%d")
        end = (today + timedelta(days=1)).strftime("%Y-%m-%d")

        df = self.databento.fetch_options_chain(underlying, start, end)
        if df.empty:
            logger.warning(f"No Databento chain for {underlying}, trying yfinance")
            return self._chain_from_yfinance(underlying, dte_min, dte_max)

        # Validate required columns before normalization
        if "expiration" not in df.columns:
            logger.warning(f"No expiration column in Databento chain for {underlying}, trying yfinance")
            return self._chain_from_yfinance(underlying, dte_min, dte_max)

        df["expiration"] = pd.to_datetime(df["expiration"], errors="coerce")
        df = df.dropna(subset=["expiration"])
        df["dte"] = (df["expiration"] - pd.Timestamp(today)).dt.days
        df = df[(df["dte"] >= dte_min) & (df["dte"] <= dte_max)]
        return df

    def _chain_from_yfinance(
        self, underlying: str, dte_min: int, dte_max: int
    ) -> pd.DataFrame:
        """Fetch and normalize chain from yfinance (fallback)."""
        ticker = yf.Ticker(underlying)
        expirations = ticker.options

        today = datetime.now()
        chains = []

        for exp_str in expirations:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
            dte = (exp_date - today).days
            if dte < dte_min or dte > dte_max:
                continue

            try:
                chain = ticker.option_chain(exp_str)
            except Exception as e:
                logger.error(f"Failed to get chain for {underlying} {exp_str}: {e}")
                continue

            for opt_type, df in [("call", chain.calls), ("put", chain.puts)]:
                df = df.copy()
                df["underlying"] = underlying
                df["option_type"] = opt_type
                df["expiration"] = exp_str
                df["dte"] = dte
                df["mid"] = (df["bid"] + df["ask"]) / 2
                df = df.rename(columns={
                    "contractSymbol": "symbol",
                    "impliedVolatility": "iv",
                    "openInterest": "open_interest",
                })
                chains.append(df)

        if not chains:
            logger.warning(f"No options found for {underlying} DTE [{dte_min}-{dte_max}]")
            return pd.DataFrame()

        result = pd.concat(chains, ignore_index=True)
        logger.info(f"Fetched {len(result)} contracts for {underlying}")
        return result

    def find_strike_by_delta(
        self,
        chain: pd.DataFrame,
        target_delta: float,
        option_type: str = "call",
        tolerance: float = 0.05,
    ) -> Optional[pd.Series]:
        """Find the contract closest to a target delta."""
        subset = chain[chain["option_type"] == option_type].copy()
        if "delta" not in subset.columns or subset.empty:
            return None

        subset["delta_diff"] = abs(subset["delta"] - target_delta)
        best = subset.loc[subset["delta_diff"].idxmin()]

        if best["delta_diff"] > tolerance:
            return None
        return best

    def find_strike_by_moneyness(
        self,
        chain: pd.DataFrame,
        underlying_price: float,
        otm_pct: float,
        option_type: str = "call",
    ) -> Optional[pd.Series]:
        """Find the contract closest to a target moneyness level."""
        subset = chain[chain["option_type"] == option_type].copy()
        if subset.empty:
            return None

        if option_type == "call":
            target_strike = underlying_price * (1 + otm_pct)
        else:
            target_strike = underlying_price * (1 - otm_pct)

        subset["strike_diff"] = abs(subset["strike"] - target_strike)
        return subset.loc[subset["strike_diff"].idxmin()]
