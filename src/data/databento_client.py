"""
Databento API Client — Primary Market Data Source

Provides equity OHLCV, options chains (OPRA), and tick-level trades
via the Databento historical and live APIs.
"""

import databento as db
import pandas as pd
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class DatabentoClient:
    """Primary market data client using Databento."""

    def __init__(self):
        api_key = os.getenv("DATABENTO_API_KEY")
        if not api_key:
            raise ValueError("DATABENTO_API_KEY not set in environment")
        self.client = db.Historical(api_key)

    def fetch_equity_ohlcv(
        self,
        symbol: str,
        start: str,
        end: str,
        schema: str = "ohlcv-1d",
    ) -> pd.DataFrame:
        """
        Fetch daily OHLCV for equities from XNAS.ITCH.

        Args:
            symbol: Ticker symbol (e.g., 'SPY')
            start: Start date ISO format
            end: End date ISO format
            schema: Databento schema (default ohlcv-1d)

        Returns:
            DataFrame with OHLCV + returns column
        """
        data = self.client.timeseries.get_range(
            dataset="XNAS.ITCH",
            symbols=symbol,
            schema=schema,
            start=start,
            end=end,
        )
        df = data.to_df()
        if df.empty:
            logger.warning(f"No equity data for {symbol} [{start} → {end}]")
            return df

        df["returns"] = df["close"].pct_change()
        logger.info(f"Fetched {len(df)} bars for {symbol}")
        return df

    def fetch_options_chain(
        self, underlying: str, start: str, end: str
    ) -> pd.DataFrame:
        """
        Fetch options chain data from OPRA.PILLAR using parent symbol.

        Returns all strikes, expirations for the underlying.
        """
        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=underlying,
            schema="ohlcv-1d",
            start=start,
            end=end,
            stype_in="parent",
        )
        df = data.to_df()
        logger.info(f"Fetched {len(df)} options records for {underlying}")
        return df

    def fetch_options_trades(
        self, symbol: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch tick-level options trades for granular analysis."""
        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=symbol,
            schema="trades",
            start=start,
            end=end,
        )
        return data.to_df()

    def fetch_options_definitions(
        self, underlying: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch contract definitions (strike, expiry, type) for an underlying."""
        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=underlying,
            schema="definition",
            start=start,
            end=end,
            stype_in="parent",
        )
        return data.to_df()

    def fetch_multi_equity(
        self, symbols: list[str], start: str, end: str
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV for multiple equities."""
        result = {}
        for sym in symbols:
            try:
                result[sym] = self.fetch_equity_ohlcv(sym, start, end)
            except Exception as e:
                logger.error(f"Failed to fetch {sym}: {e}")
        return result
