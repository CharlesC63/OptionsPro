"""
Polygon.io Client — Market Data Provider for Backtesting

Wraps the official polygon-api-client package to provide:
  - Equity daily OHLCV (replaces Databento + yfinance)
  - Option contract listing (all strikes/expirations for an underlying)
  - Option daily OHLCV bars (replaces Databento OPRA + synthetic B-S)

Rate-limited to stay within Polygon Options tier limits.
"""

import os
import time
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Callable

import numpy as np
import pandas as pd
from polygon import RESTClient

logger = logging.getLogger(__name__)


class RateLimiter:
    """Simple token-bucket rate limiter."""

    def __init__(self, calls_per_minute: int = 2000):
        self.interval = 60.0 / calls_per_minute if calls_per_minute > 0 else 0
        self.last_call = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        elapsed = time.time() - self.last_call
        if elapsed < self.interval:
            time.sleep(self.interval - elapsed)
        self.last_call = time.time()


class PolygonClient:
    """Polygon.io API client for historical market data."""

    def __init__(self, api_key: str = None, calls_per_minute: int = 2000):
        key = api_key or os.getenv("POLYGON_API_KEY")
        if not key:
            # Try loading from .env file
            env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
            if os.path.exists(env_path):
                with open(env_path) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("POLYGON_API_KEY="):
                            key = line.split("=", 1)[1].strip()
                            break
        if not key:
            raise ValueError(
                "Polygon API key not found. Set POLYGON_API_KEY env var or .env file."
            )
        self.client = RESTClient(api_key=key, connect_timeout=30, read_timeout=120)
        self._limiter = RateLimiter(calls_per_minute)

    # ==================================================================
    # EQUITY OHLCV
    # ==================================================================

    def fetch_equity_ohlcv(
        self, ticker: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch daily OHLCV for any stock/ETF/index.

        Args:
            ticker: Stock ticker (e.g. "SPY", "AAPL", "XLK")
            start: Start date "YYYY-MM-DD"
            end: End date "YYYY-MM-DD"

        Returns:
            DataFrame with DatetimeIndex and columns:
            [open, high, low, close, volume, vwap]
        """
        self._limiter.wait()
        try:
            aggs = list(
                self.client.list_aggs(
                    ticker=ticker,
                    multiplier=1,
                    timespan="day",
                    from_=start,
                    to=end,
                    limit=50000,
                )
            )
        except Exception as e:
            logger.error(f"Polygon equity fetch failed for {ticker}: {e}")
            return pd.DataFrame()

        if not aggs:
            logger.warning(f"No equity data for {ticker} [{start} to {end}]")
            return pd.DataFrame()

        rows = []
        for a in aggs:
            rows.append({
                "date": pd.Timestamp(a.timestamp, unit="ms").normalize(),
                "open": a.open,
                "high": a.high,
                "low": a.low,
                "close": a.close,
                "volume": a.volume or 0,
                "vwap": getattr(a, "vwap", None) or a.close,
            })

        df = pd.DataFrame(rows)
        df = df.set_index("date").sort_index()
        df.index.name = None

        # Remove duplicate dates (keep last)
        df = df[~df.index.duplicated(keep="last")]

        logger.info(
            f"Polygon equity: {ticker} — {len(df)} bars "
            f"[{df.index[0].date()} to {df.index[-1].date()}]"
        )
        return df

    # ==================================================================
    # OPTION CONTRACT LISTING
    # ==================================================================

    def list_option_contracts(
        self,
        underlying: str,
        start: str,
        end: str,
        max_dte_days: int = 180,
    ) -> pd.DataFrame:
        """List all option contracts for an underlying within a date range.

        Args:
            underlying: Underlying ticker (e.g. "SPY")
            start: Earliest expiration date "YYYY-MM-DD"
            end: Latest expiration date "YYYY-MM-DD"
            max_dte_days: Extend end date by this many days to capture
                         contracts expiring after the backtest range.

        Returns:
            DataFrame with columns:
            [ticker, underlying, strike, expiration, contract_type]
        """
        end_dt = pd.Timestamp(end) + pd.Timedelta(days=max_dte_days)
        end_extended = end_dt.strftime("%Y-%m-%d")

        self._limiter.wait()
        try:
            contracts = list(
                self.client.list_options_contracts(
                    underlying_ticker=underlying,
                    expiration_date_gte=start,
                    expiration_date_lte=end_extended,
                    expired=True,
                    limit=1000,
                )
            )
        except Exception as e:
            logger.error(f"Polygon contract listing failed for {underlying}: {e}")
            return pd.DataFrame()

        if not contracts:
            logger.warning(f"No option contracts for {underlying} [{start} to {end}]")
            return pd.DataFrame()

        rows = []
        for c in contracts:
            rows.append({
                "ticker": c.ticker,
                "underlying": underlying,
                "strike": c.strike_price,
                "expiration": str(c.expiration_date),
                "contract_type": c.contract_type.lower() if c.contract_type else "call",
            })

        df = pd.DataFrame(rows)
        logger.info(
            f"Polygon contracts: {underlying} — {len(df)} contracts "
            f"[{start} to {end_extended}]"
        )
        return df

    # ==================================================================
    # OPTION DAILY BARS
    # ==================================================================

    # ==================================================================
    # OPTION CHAIN SNAPSHOT (LIVE)
    # ==================================================================

    def get_option_chain_snapshot(
        self,
        underlying: str,
        expiration_gte: str = None,
        expiration_lte: str = None,
        strike_gte: float = None,
        strike_lte: float = None,
    ) -> pd.DataFrame:
        """Get real-time option chain snapshot with Greeks, IV, bid/ask.

        Uses Polygon's snapshot endpoint which returns current market data
        for all contracts matching the filter criteria.

        Args:
            underlying: Underlying ticker (e.g. "SPY")
            expiration_gte: Min expiration date "YYYY-MM-DD"
            expiration_lte: Max expiration date "YYYY-MM-DD"
            strike_gte: Min strike price
            strike_lte: Max strike price

        Returns:
            DataFrame matching the live chain schema:
            [symbol, underlying, strike, expiration, option_type,
             bid, ask, mid, volume, open_interest, iv, delta, gamma,
             theta, vega, dte]
        """
        params = {}
        if expiration_gte:
            params["expiration_date.gte"] = expiration_gte
        if expiration_lte:
            params["expiration_date.lte"] = expiration_lte
        if strike_gte is not None:
            params["strike_price.gte"] = strike_gte
        if strike_lte is not None:
            params["strike_price.lte"] = strike_lte

        self._limiter.wait()
        try:
            snapshots = list(
                self.client.list_snapshot_options_chain(
                    underlying, params=params
                )
            )
        except Exception as e:
            logger.error(f"Polygon snapshot failed for {underlying}: {e}")
            return pd.DataFrame()

        if not snapshots:
            logger.warning(f"No snapshot data for {underlying}")
            return pd.DataFrame()

        today = datetime.now()
        rows = []
        for snap in snapshots:
            details = snap.details
            if not details:
                continue

            quote = snap.last_quote
            greeks = snap.greeks
            day = snap.day

            exp_str = details.expiration_date or ""
            try:
                exp_date = datetime.strptime(exp_str, "%Y-%m-%d")
                dte = (exp_date - today).days
            except (ValueError, TypeError):
                dte = 0

            bid = quote.bid if quote else 0
            ask = quote.ask if quote else 0
            mid = quote.midpoint if (quote and quote.midpoint) else (bid + ask) / 2

            rows.append({
                "symbol": details.ticker or "",
                "underlying": underlying,
                "strike": details.strike_price or 0,
                "expiration": exp_str,
                "option_type": (details.contract_type or "call").lower(),
                "bid": bid or 0,
                "ask": ask or 0,
                "mid": mid or 0,
                "volume": day.volume if day else 0,
                "open_interest": snap.open_interest or 0,
                "iv": snap.implied_volatility or 0,
                "delta": greeks.delta if greeks else 0,
                "gamma": greeks.gamma if greeks else 0,
                "theta": greeks.theta if greeks else 0,
                "vega": greeks.vega if greeks else 0,
                "dte": dte,
            })

        df = pd.DataFrame(rows)
        logger.info(
            f"Polygon snapshot: {underlying} — {len(df)} contracts"
        )
        return df

    # ==================================================================
    # OPTION DAILY BARS (HISTORICAL)
    # ==================================================================

    def fetch_option_bars(
        self, option_ticker: str, start: str, end: str
    ) -> pd.DataFrame:
        """Fetch daily OHLCV bars for a single option contract.

        Args:
            option_ticker: Polygon option ticker (e.g. "O:SPY250117C00600000")
            start: Start date
            end: End date

        Returns:
            DataFrame with columns: [date, open, high, low, close, volume]
        """
        self._limiter.wait()
        try:
            aggs = list(
                self.client.list_aggs(
                    ticker=option_ticker,
                    multiplier=1,
                    timespan="day",
                    from_=start,
                    to=end,
                    limit=50000,
                )
            )
        except Exception as e:
            logger.debug(f"No bars for {option_ticker}: {e}")
            return pd.DataFrame()

        if not aggs:
            return pd.DataFrame()

        rows = []
        for a in aggs:
            rows.append({
                "date": pd.Timestamp(a.timestamp, unit="ms").normalize().strftime("%Y-%m-%d"),
                "open": a.open,
                "high": a.high,
                "low": a.low,
                "close": a.close,
                "volume": int(a.volume or 0),
            })

        return pd.DataFrame(rows)

    def fetch_option_bars_batch(
        self,
        option_tickers: List[str],
        start: str,
        end: str,
        progress_callback: Optional[Callable] = None,
    ) -> pd.DataFrame:
        """Fetch daily bars for many option contracts with rate limiting.

        Args:
            option_tickers: List of Polygon option tickers
            start: Start date
            end: End date
            progress_callback: Called with (completed, total) after each batch

        Returns:
            Concatenated DataFrame with 'symbol' column added.
        """
        all_dfs = []
        total = len(option_tickers)

        for i, ticker in enumerate(option_tickers):
            bars = self.fetch_option_bars(ticker, start, end)
            if not bars.empty:
                bars["symbol"] = ticker
                all_dfs.append(bars)

            if progress_callback and (i + 1) % 50 == 0:
                progress_callback(i + 1, total)

        if progress_callback:
            progress_callback(total, total)

        if not all_dfs:
            return pd.DataFrame()

        result = pd.concat(all_dfs, ignore_index=True)
        logger.info(
            f"Polygon option bars: {total} contracts -> {len(result)} total bars"
        )
        return result


# ==================================================================
# OCC SYMBOL PARSING
# ==================================================================

def parse_polygon_option_ticker(ticker: str) -> dict:
    """Parse Polygon option ticker to extract components.

    Format: O:SPY250117C00600000
    The OCC standard: ROOT (variable length) + YYMMDD + C/P + 8-digit strike

    Returns:
        {underlying, expiration, option_type, strike}
    """
    clean = ticker.replace("O:", "").strip()

    # Last 8 digits = strike (in thousandths of a dollar)
    strike = int(clean[-8:]) / 1000.0
    # Position -9 = C or P
    opt_type = "call" if clean[-9] == "C" else "put"
    # Positions -15 to -9 = YYMMDD
    exp_str = clean[-15:-9]
    expiration = datetime.strptime(exp_str, "%y%m%d").strftime("%Y-%m-%d")
    # Everything before that = underlying root
    underlying = clean[:-15].strip()

    return {
        "underlying": underlying,
        "expiration": expiration,
        "option_type": opt_type,
        "strike": strike,
    }
