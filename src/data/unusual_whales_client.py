"""
Unusual Whales API Client — Options Flow & Dark Pool

Tracks institutional options flow, sweep orders, dark pool
volume, and net premium sentiment for trade confirmation.
"""

import requests
import pandas as pd
import os
import logging
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class UnusualWhalesFlow:
    """Unusual Whales client for options flow and dark pool data."""

    def __init__(self):
        self.base_url = "https://api.unusualwhales.com"
        self.token = os.getenv("UW_API_TOKEN")
        if not self.token:
            raise ValueError("UW_API_TOKEN not set in environment")
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json",
        }

    def _get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Make authenticated GET request."""
        url = f"{self.base_url}{endpoint}"
        resp = requests.get(url, headers=self.headers, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_flow_sentiment(self, ticker: str) -> dict:
        """
        Get net options flow sentiment for a ticker.

        Returns:
            net_premium_score: -1 to +1 (bearish to bullish)
            total_call_premium: total $ in calls
            total_put_premium: total $ in puts
            sweep_count: number of sweep orders (urgency indicator)
            recommendation: flow-based trading bias
        """
        try:
            data = self._get(
                f"/api/stock/{ticker}/option-contracts",
                params={"date": pd.Timestamp.now().strftime("%Y-%m-%d")},
            )
        except Exception as e:
            logger.error(f"UW flow fetch failed for {ticker}: {e}")
            return self._empty_flow(ticker)

        contracts = data.get("data", [])
        if not contracts:
            return self._empty_flow(ticker)

        total_call_premium = sum(
            float(c.get("premium", 0))
            for c in contracts
            if c.get("option_type", "").lower() == "call"
        )
        total_put_premium = sum(
            float(c.get("premium", 0))
            for c in contracts
            if c.get("option_type", "").lower() == "put"
        )

        total = total_call_premium + total_put_premium
        net_premium_score = (
            (total_call_premium - total_put_premium) / total if total > 0 else 0
        )

        sweep_count = sum(
            1 for c in contracts if c.get("is_sweep", False)
        )

        if net_premium_score > 0.5:
            recommendation = "BULLISH_FLOW"
        elif net_premium_score < -0.5:
            recommendation = "BEARISH_FLOW"
        else:
            recommendation = "NEUTRAL_FLOW"

        return {
            "ticker": ticker,
            "net_premium_score": net_premium_score,
            "total_call_premium": total_call_premium,
            "total_put_premium": total_put_premium,
            "sweep_count": sweep_count,
            "recommendation": recommendation,
        }

    def get_dark_pool_levels(self, ticker: str) -> dict:
        """Get dark pool volume by price level (support/resistance)."""
        try:
            data = self._get(
                f"/api/stock/{ticker}/volume-by-price-level",
                params={"date": pd.Timestamp.now().strftime("%Y-%m-%d")},
            )
        except Exception as e:
            logger.error(f"UW dark pool fetch failed for {ticker}: {e}")
            return {"ticker": ticker, "levels": []}

        levels = []
        for rec in data.get("data", []):
            levels.append({
                "price": float(rec.get("price", 0)),
                "lit_volume": int(rec.get("lit_vol", 0)),
                "dark_volume": int(rec.get("off_vol", 0)),
            })

        return {
            "ticker": ticker,
            "levels": sorted(levels, key=lambda x: x["dark_volume"], reverse=True)[:10],
        }

    def get_market_tide(self) -> dict:
        """Get broad market flow sentiment (calls vs puts market-wide)."""
        try:
            data = self._get("/api/market/market-tide")
            return data.get("data", {})
        except Exception as e:
            logger.error(f"UW market tide fetch failed: {e}")
            return {}

    def get_sector_flow(self) -> dict:
        """Get options flow aggregated by sector."""
        try:
            data = self._get("/api/etf/sectors")
            return data.get("data", {})
        except Exception as e:
            logger.error(f"UW sector flow fetch failed: {e}")
            return {}

    def get_flow_alerts(self, ticker: str, minutes_back: int = 60) -> List[dict]:
        """
        Get real-time unusual options activity alerts for a ticker.

        Uses the flow-alerts endpoint which returns sweep orders, block trades,
        and other unusual activity — much more actionable than contract aggregation.

        Args:
            ticker: Symbol to check
            minutes_back: Look-back window in minutes (default 60)

        Returns:
            List of alert dicts with total_premium, type, has_sweep, strike, expiry
        """
        try:
            newer_than = int(time.time()) - (minutes_back * 60)
            data = self._get(
                "/api/option-trades/flow-alerts",
                params={"newer_than": newer_than, "limit": 200},
            )
        except Exception as e:
            logger.error(f"UW flow alerts fetch failed: {e}")
            return []

        alerts = data.get("data", [])
        # Filter to the requested ticker
        return [
            a for a in alerts
            if a.get("ticker", "").upper() == ticker.upper()
        ]

    def get_flow_alerts_batch(
        self, tickers: List[str], minutes_back: int = 60
    ) -> Dict[str, List[dict]]:
        """
        Fetch flow alerts and partition by ticker.

        Makes a single API call and filters results per ticker,
        avoiding per-ticker rate limit consumption.
        """
        try:
            newer_than = int(time.time()) - (minutes_back * 60)
            data = self._get(
                "/api/option-trades/flow-alerts",
                params={"newer_than": newer_than, "limit": 200},
            )
        except Exception as e:
            logger.error(f"UW batch flow alerts fetch failed: {e}")
            return {t: [] for t in tickers}

        alerts = data.get("data", [])
        ticker_set = {t.upper() for t in tickers}
        result = {t: [] for t in tickers}
        for a in alerts:
            sym = a.get("ticker", "").upper()
            if sym in ticker_set:
                # Map back to original casing
                for t in tickers:
                    if t.upper() == sym:
                        result[t].append(a)
                        break
        return result

    @staticmethod
    def _empty_flow(ticker: str) -> dict:
        """Return neutral flow when data is unavailable."""
        return {
            "ticker": ticker,
            "net_premium_score": 0.0,
            "total_call_premium": 0,
            "total_put_premium": 0,
            "sweep_count": 0,
            "recommendation": "NEUTRAL_FLOW",
        }
