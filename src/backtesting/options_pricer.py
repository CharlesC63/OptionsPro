"""
Options Pricer — Mark-to-Market & Realistic Fill Pricing

Provides mark-to-market valuation for open positions and realistic
entry/exit fill pricing using historical option chain data.
Uses Black-Scholes as fallback when exact contracts are missing.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import Optional
from scipy.stats import norm

logger = logging.getLogger(__name__)


class OptionsPricer:
    """Mark-to-market and fill pricing from historical option chains."""

    def __init__(self, spread_pct: float = 0.02):
        """
        Args:
            spread_pct: Default bid-ask spread as fraction of mid price.
                        Used when chain data lacks separate bid/ask columns.
        """
        self.spread_pct = spread_pct

    def get_entry_price(self, order, chain: pd.DataFrame) -> Optional[float]:
        """
        Calculate realistic entry price from the option chain.

        BUY legs fill at the ask price.
        SELL legs fill at the bid price.

        Returns net debit (positive) or net credit (negative), or None if
        contracts not found in the chain.
        """
        if chain.empty:
            return None

        total_cost = 0.0
        for leg in order.legs:
            contract = self._find_contract(
                chain,
                strike=leg["strike"],
                expiration=leg.get("expiration"),
                option_type=leg["option_type"],
            )
            if contract is None:
                return None

            qty = leg.get("quantity", 1)
            if leg["action"] == "BUY":
                price = self._get_ask(contract)
                total_cost += price * qty * 100
            else:  # SELL
                price = self._get_bid(contract)
                total_cost -= price * qty * 100

        return round(total_cost, 2)

    def get_exit_price(self, position, chain: pd.DataFrame) -> float:
        """
        Calculate exit price for closing a position.
        Uses realistic fill prices: sell-to-close at bid, buy-to-close at ask.

        Returns the net value received when closing.
        """
        if chain.empty:
            return position.entry_price  # Flat if no chain data

        total_value = 0.0
        for leg in position.legs:
            contract = self._find_contract(
                chain,
                strike=leg["strike"],
                expiration=leg.get("expiration"),
                option_type=leg["option_type"],
            )
            if contract is None:
                # Fall back to Black-Scholes (use mid equivalent)
                underlying_price = self._get_underlying_price(chain)
                iv = self._get_nearest_iv(chain, leg["strike"], leg["option_type"])
                bs_price = self._black_scholes(
                    strike=leg["strike"],
                    underlying_price=underlying_price,
                    iv=iv,
                    dte_days=position.dte_remaining,
                    option_type=leg["option_type"],
                )
                # Apply spread to B-S price for realism
                if leg["action"] == "BUY":
                    # Sell-to-close: receive bid (below mid)
                    fill_price = bs_price * (1 - self.spread_pct / 2)
                else:
                    # Buy-to-close: pay ask (above mid)
                    fill_price = bs_price * (1 + self.spread_pct / 2)
            else:
                if leg["action"] == "BUY":
                    # We're long this leg — sell to close at bid
                    fill_price = self._get_bid(contract)
                else:
                    # We're short this leg — buy to close at ask
                    fill_price = self._get_ask(contract)

            qty = leg.get("quantity", 1)
            # Reverse the original action to close
            if leg["action"] == "BUY":
                total_value += fill_price * qty * 100
            else:
                total_value -= fill_price * qty * 100

        return round(total_value, 2)

    def mark_to_market(
        self, position, chain: pd.DataFrame, current_date: str
    ) -> float:
        """
        Mark an open position to market using today's chain.
        Returns the current net value of all legs.
        """
        if chain.empty:
            return position.entry_price

        total_value = 0.0
        underlying_price = self._get_underlying_price(chain)

        for leg in position.legs:
            contract = self._find_contract(
                chain,
                strike=leg["strike"],
                expiration=leg.get("expiration"),
                option_type=leg["option_type"],
            )

            if contract is not None:
                price = self._get_mid(contract)
            else:
                # Black-Scholes fallback
                iv = self._get_nearest_iv(chain, leg["strike"], leg["option_type"])
                exp_date = leg.get("expiration")
                if exp_date:
                    dte = (pd.Timestamp(exp_date) - pd.Timestamp(current_date)).days
                else:
                    dte = max(position.dte_remaining, 1)
                price = self._black_scholes(
                    strike=leg["strike"],
                    underlying_price=underlying_price,
                    iv=iv,
                    dte_days=max(dte, 0),
                    option_type=leg["option_type"],
                )

            qty = leg.get("quantity", 1)
            if leg["action"] == "BUY":
                total_value += price * qty * 100
            else:
                total_value -= price * qty * 100

        return round(total_value, 2)

    # ------------------------------------------------------------------
    # Contract lookup
    # ------------------------------------------------------------------

    def _find_contract(
        self,
        chain: pd.DataFrame,
        strike: float,
        expiration: Optional[str],
        option_type: str,
    ) -> Optional[pd.Series]:
        """Find a specific contract in the chain. Tolerates small strike rounding."""
        if chain.empty:
            return None

        mask = chain["option_type"] == option_type
        if expiration:
            mask &= chain["expiration"] == expiration

        filtered = chain[mask]
        if filtered.empty:
            return None

        # Find closest strike within $0.50 tolerance
        strike_diff = (filtered["strike"] - strike).abs()
        closest_idx = strike_diff.idxmin()
        if strike_diff[closest_idx] > 0.50:
            return None

        return filtered.loc[closest_idx]

    # ------------------------------------------------------------------
    # Price helpers
    # ------------------------------------------------------------------

    def _get_bid(self, contract: pd.Series) -> float:
        if "bid" in contract.index and pd.notna(contract["bid"]) and contract["bid"] > 0:
            return float(contract["bid"])
        mid = self._get_mid(contract)
        return mid * (1 - self.spread_pct / 2)

    def _get_ask(self, contract: pd.Series) -> float:
        if "ask" in contract.index and pd.notna(contract["ask"]) and contract["ask"] > 0:
            return float(contract["ask"])
        mid = self._get_mid(contract)
        return mid * (1 + self.spread_pct / 2)

    def _get_mid(self, contract: pd.Series) -> float:
        if "mid" in contract.index and pd.notna(contract["mid"]) and contract["mid"] > 0:
            return float(contract["mid"])
        if "close" in contract.index and pd.notna(contract["close"]):
            return float(contract["close"])
        return 0.0

    def _get_underlying_price(self, chain: pd.DataFrame) -> float:
        """Estimate underlying price from the chain (ATM strike midpoint)."""
        if "underlying_price" in chain.columns:
            return float(chain["underlying_price"].iloc[0])
        # Use the strike closest to where put and call prices cross
        calls = chain[chain["option_type"] == "call"]
        if not calls.empty and "mid" in calls.columns:
            # The ATM call is where mid is closest to intrinsic value
            return float(calls["strike"].median())
        return 0.0

    def _get_nearest_iv(
        self, chain: pd.DataFrame, strike: float, option_type: str
    ) -> float:
        """Get IV from the nearest contract in the chain."""
        if "iv" not in chain.columns:
            return 0.20  # Default 20% IV

        filtered = chain[chain["option_type"] == option_type]
        if filtered.empty:
            filtered = chain

        valid = filtered[filtered["iv"].notna() & (filtered["iv"] > 0)]
        if valid.empty:
            return 0.20

        closest = valid.iloc[(valid["strike"] - strike).abs().argsort().iloc[0]]
        return float(closest["iv"])

    # ------------------------------------------------------------------
    # Black-Scholes fallback
    # ------------------------------------------------------------------

    @staticmethod
    def _black_scholes(
        strike: float,
        underlying_price: float,
        iv: float,
        dte_days: int,
        option_type: str = "call",
        risk_free_rate: float = 0.05,
    ) -> float:
        """
        Black-Scholes option pricing.
        Returns the theoretical option price.
        """
        if underlying_price <= 0 or strike <= 0 or iv <= 0 or dte_days <= 0:
            return 0.0

        t = dte_days / 365.0
        d1 = (np.log(underlying_price / strike) + (risk_free_rate + 0.5 * iv**2) * t) / (iv * np.sqrt(t))
        d2 = d1 - iv * np.sqrt(t)

        if option_type == "call":
            price = (
                underlying_price * norm.cdf(d1)
                - strike * np.exp(-risk_free_rate * t) * norm.cdf(d2)
            )
        else:
            price = (
                strike * np.exp(-risk_free_rate * t) * norm.cdf(-d2)
                - underlying_price * norm.cdf(-d1)
            )

        return max(price, 0.0)

    # ------------------------------------------------------------------
    # IV Inversion (for Polygon real chain data)
    # ------------------------------------------------------------------

    @staticmethod
    def implied_vol(
        market_price: float,
        underlying_price: float,
        strike: float,
        dte_days: float,
        option_type: str = "call",
        risk_free_rate: float = 0.05,
    ) -> float:
        """Invert Black-Scholes to find implied volatility from market price.

        Uses Brent's method for root finding in [1%, 500%] IV range.
        Returns NaN if inversion fails (deep ITM/OTM, negative time value).
        """
        from scipy.optimize import brentq

        if market_price <= 0 or underlying_price <= 0 or strike <= 0 or dte_days <= 0:
            return np.nan

        t = dte_days / 365.0

        # Check intrinsic value
        if option_type == "call":
            intrinsic = max(underlying_price - strike * np.exp(-risk_free_rate * t), 0)
        else:
            intrinsic = max(strike * np.exp(-risk_free_rate * t) - underlying_price, 0)

        # Market price below intrinsic → no valid IV
        if market_price < intrinsic * 0.95:
            return np.nan

        def objective(sigma):
            d1 = (np.log(underlying_price / strike) + (risk_free_rate + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
            d2 = d1 - sigma * np.sqrt(t)
            if option_type == "call":
                bs = underlying_price * norm.cdf(d1) - strike * np.exp(-risk_free_rate * t) * norm.cdf(d2)
            else:
                bs = strike * np.exp(-risk_free_rate * t) * norm.cdf(-d2) - underlying_price * norm.cdf(-d1)
            return bs - market_price

        try:
            return brentq(objective, 0.01, 5.0, xtol=1e-6, maxiter=100)
        except (ValueError, RuntimeError):
            return np.nan

    @staticmethod
    def compute_greeks(
        underlying_price: float,
        strike: float,
        dte_days: float,
        iv: float,
        option_type: str = "call",
        risk_free_rate: float = 0.05,
    ) -> dict:
        """Compute Black-Scholes Greeks from implied volatility.

        Returns dict with delta, gamma, theta (per day), vega (per 1% IV move).
        """
        if underlying_price <= 0 or strike <= 0 or iv <= 0 or dte_days <= 0:
            return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

        t = dte_days / 365.0
        sqrt_t = np.sqrt(t)
        d1 = (np.log(underlying_price / strike) + (risk_free_rate + 0.5 * iv**2) * t) / (iv * sqrt_t)
        d2 = d1 - iv * sqrt_t

        # PDF of standard normal at d1
        n_d1 = norm.pdf(d1)

        if option_type == "call":
            delta = norm.cdf(d1)
        else:
            delta = norm.cdf(d1) - 1.0

        gamma = n_d1 / (underlying_price * iv * sqrt_t)
        theta = (-(underlying_price * n_d1 * iv) / (2 * sqrt_t)
                 - risk_free_rate * strike * np.exp(-risk_free_rate * t)
                 * norm.cdf(d2 if option_type == "call" else -d2)
                 * (1 if option_type == "call" else -1)) / 365.0
        vega = underlying_price * n_d1 * sqrt_t / 100.0  # Per 1% IV move

        return {
            "delta": round(delta, 6),
            "gamma": round(gamma, 6),
            "theta": round(theta, 6),
            "vega": round(vega, 6),
        }
