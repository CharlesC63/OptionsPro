"""
ORATS API Client — IV Surfaces, IV Rank, HV Forecasts

Provides institutional-grade implied volatility analytics including
IV rank, IV percentile, HV forecasts, and skew analysis.
"""

import requests
import pandas as pd
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ORATSClient:
    """ORATS API client for IV surfaces, IV rank, and HV forecasts."""

    def __init__(self):
        self.base_url = "https://api.orats.io/datav2"
        self.token = os.getenv("ORATS_API_TOKEN")
        if not self.token:
            raise ValueError("ORATS_API_TOKEN not set in environment")
        self.headers = {"Authorization": self.token}

    def _get(self, endpoint: str, params: Optional[dict] = None) -> dict:
        """Make authenticated GET request to ORATS API."""
        url = f"{self.base_url}{endpoint}"
        resp = requests.get(url, headers=self.headers, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_iv_rank(self, ticker: str) -> dict:
        """
        Get IV rank and related metrics for a ticker.

        Returns:
            iv_rank_1y: IV rank vs 1-year range (0-100)
            iv_pct_1y: IV percentile vs 1-year (0-100)
            iv_mean_30d: Current 30-day ATM implied vol
            hv_forecast_20d: ORATS 20-day HV forecast
            iv_hv_ratio: IV/HV ratio (>1 = overpriced options)
        """
        result = self._get("/cores", params={"ticker": ticker})
        data = result.get("data", [{}])
        if isinstance(data, list):
            data = data[0] if data else {}

        iv_mean = data.get("ivMean30d", 0.20)
        hv_forecast = data.get("orFcst20d", 0.20)

        return {
            "ticker": ticker,
            "iv_rank_1y": data.get("iv30dRnk1y", 50),
            "iv_pct_1y": data.get("iv30dPct1y", 50),
            "iv_mean_30d": iv_mean,
            "hv_forecast_20d": hv_forecast,
            "iv_forecast_20d": data.get("orIvFcst20d", 0.20),
            "forecast_r2": data.get("fcstR2", 0),
            "slope": data.get("slope", 0),
            "slope_inf": data.get("slopeInf", 0),
            "iv_hv_ratio": iv_mean / max(hv_forecast, 0.01),
        }

    def get_iv_surface(self, ticker: str) -> pd.DataFrame:
        """Get full IV surface (moneyness x expiration)."""
        result = self._get("/monies/implied", params={"ticker": ticker})
        return pd.DataFrame(result.get("data", []))

    def get_option_chain(self, ticker: str) -> pd.DataFrame:
        """Get option chain with Greeks from ORATS."""
        result = self._get("/strikes", params={"ticker": ticker})
        return pd.DataFrame(result.get("data", []))

    def get_historical_iv(
        self, ticker: str, start: str, end: str
    ) -> pd.DataFrame:
        """Get historical IV rank and related metrics."""
        result = self._get(
            "/hist/cores",
            params={"ticker": ticker, "tradeDate": f"{start},{end}"},
        )
        return pd.DataFrame(result.get("data", []))

    def is_iv_overpriced(self, ticker: str) -> dict:
        """
        Determine if options are overpriced using ORATS HV forecast.

        Key insight: if IV > HV forecast, options are expensive → sell premium.
        If IV < HV forecast, options are cheap → buy premium.
        """
        metrics = self.get_iv_rank(ticker)

        iv = metrics["iv_mean_30d"]
        hv_forecast = metrics["hv_forecast_20d"]
        overpriced = iv > hv_forecast

        return {
            "overpriced": overpriced,
            "iv": iv,
            "hv_forecast": hv_forecast,
            "iv_rank": metrics["iv_rank_1y"],
            "recommendation": "SELL_PREMIUM" if overpriced else "BUY_PREMIUM",
            "confidence": min(abs(iv - hv_forecast) / max(iv, 0.01), 0.5),
        }
