"""
Market Data Module — SPY, VIX, Sector ETFs, Regime Features

Builds the feature matrix consumed by the HMM regime detector
and other analysis layers.
"""

import numpy as np
import pandas as pd
from fredapi import Fred
import yfinance as yf
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)

SECTOR_ETFS = [
    "XLK", "XLV", "XLF", "XLY", "XLC",
    "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB",
]


class MarketDataBuilder:
    """Builds the unified feature matrix for regime detection and analysis."""

    def __init__(self):
        fred_key = os.getenv("FRED_API_KEY")
        if not fred_key:
            raise ValueError("FRED_API_KEY not set in environment")
        self.fred = Fred(api_key=fred_key)

    def build_regime_features(
        self, start: str, end: str
    ) -> pd.DataFrame:
        """
        Build the feature matrix for HMM regime detection.

        Features:
            - vix: CBOE VIX index
            - spy_returns: daily SPY returns
            - realized_vol_21d: 21-day realized volatility
            - yield_spread_10y_3m: 10Y-3M Treasury spread
            - credit_spread_hy_ig: HY-IG credit spread
        """
        logger.info(f"Building regime features [{start} → {end}]")

        # SPY price data via yfinance (reliable for daily bars)
        spy = yf.download("SPY", start=start, end=end, progress=False)
        # yfinance may return MultiIndex columns — flatten
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = spy.columns.get_level_values(0)
        spy = spy[["Close"]].rename(columns={"Close": "spy_close"})
        spy["spy_returns"] = spy["spy_close"].pct_change()
        spy["realized_vol_21d"] = spy["spy_returns"].rolling(21).std() * np.sqrt(252)

        # VIX from FRED
        vix = self.fred.get_series("VIXCLS", start, end)
        vix = vix.to_frame("vix").dropna()

        # Yield spread: 10Y - 3M
        y10 = self.fred.get_series("DGS10", start, end)
        y3m = self.fred.get_series("DTB3", start, end)
        yield_spread = (y10 - y3m).to_frame("yield_spread_10y_3m").dropna()

        # Credit spread: HY - IG
        hy = self.fred.get_series("BAMLH0A0HYM2", start, end)
        ig = self.fred.get_series("BAMLC0A0CM", start, end)
        credit_spread = (hy - ig).to_frame("credit_spread_hy_ig").dropna()

        # Merge all features on date index
        features = spy.join(vix, how="outer")
        features = features.join(yield_spread, how="outer")
        features = features.join(credit_spread, how="outer")
        features = features.ffill().dropna()

        logger.info(f"Built feature matrix: {features.shape}")
        return features

    def fetch_sector_data(
        self, start: str, end: str, etfs: Optional[list[str]] = None
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for all 11 GICS sector ETFs."""
        etfs = etfs or SECTOR_ETFS
        sector_data = {}
        for etf in etfs:
            try:
                df = yf.download(etf, start=start, end=end, progress=False)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df["returns"] = df["Close"].pct_change()
                sector_data[etf] = df
                logger.info(f"Fetched {len(df)} bars for {etf}")
            except Exception as e:
                logger.error(f"Failed to fetch {etf}: {e}")
        return sector_data

    def get_current_vix(self) -> float:
        """Get the latest VIX value."""
        vix = self.fred.get_series_latest_release("VIXCLS")
        return float(vix.iloc[-1])

    def get_current_spy_price(self) -> float:
        """Get current SPY price."""
        spy = yf.Ticker("SPY")
        return float(spy.info.get("regularMarketPrice", spy.fast_info["lastPrice"]))
