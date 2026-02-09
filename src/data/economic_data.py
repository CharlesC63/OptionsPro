"""
Economic Data Module — FRED Indicators

Provides yield curves, credit spreads, and macro indicators
from the Federal Reserve Economic Data (FRED) API.
"""

import pandas as pd
from fredapi import Fred
import os
import logging

logger = logging.getLogger(__name__)


# Standard FRED series IDs
FRED_SERIES = {
    "vix": "VIXCLS",
    "yield_10y": "DGS10",
    "yield_3m": "DTB3",
    "yield_2y": "DGS2",
    "credit_hy": "BAMLH0A0HYM2",
    "credit_ig": "BAMLC0A0CM",
    "fed_funds": "FEDFUNDS",
    "unemployment": "UNRATE",
    "cpi": "CPIAUCSL",
    "pce": "PCEPI",
}


class EconomicDataProvider:
    """FRED API client for macroeconomic indicators."""

    def __init__(self):
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise ValueError("FRED_API_KEY not set in environment")
        self.fred = Fred(api_key=api_key)

    def get_series(
        self, series_id: str, start: str, end: str
    ) -> pd.Series:
        """Fetch a single FRED series."""
        data = self.fred.get_series(series_id, start, end)
        return data.dropna()

    def get_yield_curve(self, start: str, end: str) -> pd.DataFrame:
        """
        Get yield curve data: 3M, 2Y, 10Y and derived spreads.

        Returns:
            DataFrame with yield levels and spreads
        """
        y3m = self.get_series("DTB3", start, end).rename("yield_3m")
        y2y = self.get_series("DGS2", start, end).rename("yield_2y")
        y10 = self.get_series("DGS10", start, end).rename("yield_10y")

        df = pd.concat([y3m, y2y, y10], axis=1).ffill().dropna()
        df["spread_10y_3m"] = df["yield_10y"] - df["yield_3m"]
        df["spread_10y_2y"] = df["yield_10y"] - df["yield_2y"]

        logger.info(f"Yield curve data: {len(df)} rows")
        return df

    def get_credit_spreads(self, start: str, end: str) -> pd.DataFrame:
        """
        Get credit spreads: HY OAS, IG OAS, and HY-IG differential.

        Widening spreads signal risk-off / stress.
        """
        hy = self.get_series("BAMLH0A0HYM2", start, end).rename("hy_oas")
        ig = self.get_series("BAMLC0A0CM", start, end).rename("ig_oas")

        df = pd.concat([hy, ig], axis=1).ffill().dropna()
        df["hy_ig_spread"] = df["hy_oas"] - df["ig_oas"]

        logger.info(f"Credit spread data: {len(df)} rows")
        return df

    def get_macro_snapshot(self) -> dict:
        """Get latest values for key macro indicators."""
        snapshot = {}
        for name, series_id in FRED_SERIES.items():
            try:
                data = self.fred.get_series_latest_release(series_id)
                snapshot[name] = float(data.iloc[-1])
            except Exception as e:
                logger.error(f"Failed to fetch {name} ({series_id}): {e}")
                snapshot[name] = None

        # Derived metrics
        if snapshot.get("yield_10y") and snapshot.get("yield_3m"):
            snapshot["yield_spread_10y_3m"] = snapshot["yield_10y"] - snapshot["yield_3m"]
        if snapshot.get("credit_hy") and snapshot.get("credit_ig"):
            snapshot["credit_spread_hy_ig"] = snapshot["credit_hy"] - snapshot["credit_ig"]

        return snapshot
