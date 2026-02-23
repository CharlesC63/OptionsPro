"""
Options Data Module — Chain Retrieval and Formatting

Primary:  Polygon.io snapshot (real-time Greeks, IV, bid/ask)
Fallback: yfinance option_chain (delayed, but still functional)

Chain data is cached intraday and refreshed every 15 minutes to reduce
API calls while keeping pricing reasonably fresh.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import logging
import time
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Intraday cache: (timestamp, DataFrame) per underlying
_chain_cache: Dict[str, tuple] = {}
_CACHE_TTL_SECONDS = 900  # 15 minutes


class OptionsDataProvider:
    """Provides normalized option chain data from Polygon (primary) or yfinance (fallback)."""

    def __init__(self):
        self._use_polygon = False
        self._polygon = None

        try:
            from src.data.polygon_client import PolygonClient
            self._polygon = PolygonClient()
            self._use_polygon = True
            logger.info("OptionsDataProvider: Polygon initialized (primary)")
        except Exception as e:
            logger.warning(f"Polygon unavailable ({e}), using yfinance only")

    def get_chain(
        self,
        underlying: str,
        dte_min: int = 7,
        dte_max: int = 60,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """
        Get option chain filtered by DTE range.

        Returns DataFrame with columns:
            symbol, underlying, strike, expiration, option_type,
            bid, ask, mid, volume, open_interest, iv, delta, gamma,
            theta, vega, dte
        """
        cache_key = f"{underlying}_{dte_min}_{dte_max}"

        # Check intraday cache
        if not force_refresh and cache_key in _chain_cache:
            cached_time, cached_df = _chain_cache[cache_key]
            age = time.time() - cached_time
            if age < _CACHE_TTL_SECONDS and not cached_df.empty:
                logger.debug(f"Chain cache hit for {underlying} (age {age:.0f}s)")
                return cached_df

        # Try Polygon first
        chain = pd.DataFrame()
        if self._use_polygon:
            try:
                chain = self._chain_from_polygon(underlying, dte_min, dte_max)
            except Exception as e:
                logger.warning(f"Polygon chain failed for {underlying}: {e}")

        # Fallback to yfinance
        if chain.empty:
            try:
                chain = self._chain_from_yfinance(underlying, dte_min, dte_max)
            except Exception as e:
                logger.error(f"yfinance chain also failed for {underlying}: {e}")
                return pd.DataFrame()

        # Cache result
        if not chain.empty:
            _chain_cache[cache_key] = (time.time(), chain)

        return chain

    def get_iv_rank(self, underlying: str, current_iv: float = None) -> float:
        """
        Get IV rank for underlying (percentile of current IV vs 252-day history).

        Uses Polygon chain ATM IV if available, falls back to provided current_iv.
        """
        if current_iv is None and self._use_polygon:
            # Get current ATM IV from snapshot
            chain = self.get_chain(underlying, dte_min=20, dte_max=50)
            if not chain.empty:
                # ATM calls with reasonable IV
                atm = chain[
                    (chain["option_type"] == "call")
                    & (chain["iv"] > 0.01)
                ]
                if not atm.empty:
                    # Find nearest to ATM
                    spot = atm["strike"].median()  # Rough ATM estimate
                    atm["moneyness"] = abs(atm["strike"] / spot - 1)
                    closest = atm.nsmallest(3, "moneyness")
                    current_iv = closest["iv"].mean()

        if current_iv is None:
            return 50.0  # Default if no data

        # 252-day historical IV would need a stored history
        # For now, return a rough percentile based on typical ranges
        # This will be replaced by proper rolling percentile in Phase 6.3 drift detection
        return min(max(current_iv * 100, 0), 100)

    def _chain_from_polygon(
        self, underlying: str, dte_min: int, dte_max: int
    ) -> pd.DataFrame:
        """Fetch real-time chain from Polygon snapshot endpoint."""
        today = datetime.now()
        exp_min = (today + timedelta(days=dte_min)).strftime("%Y-%m-%d")
        exp_max = (today + timedelta(days=dte_max)).strftime("%Y-%m-%d")

        df = self._polygon.get_option_chain_snapshot(
            underlying,
            expiration_gte=exp_min,
            expiration_lte=exp_max,
        )

        if df.empty:
            return df

        # Filter: remove contracts with zero bid AND zero ask (illiquid)
        df = df[(df["bid"] > 0) | (df["ask"] > 0)]

        # Filter: remove unreasonable IV
        df = df[df["iv"] >= 0]

        logger.info(
            f"Polygon chain: {underlying} — {len(df)} contracts "
            f"[DTE {dte_min}-{dte_max}]"
        )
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
        logger.info(f"yfinance chain: {underlying} — {len(result)} contracts")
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
