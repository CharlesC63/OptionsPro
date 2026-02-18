"""
Backtest Data Loader — Downloads & Caches All Historical Data

Uses Polygon.io for real option chains, yfinance for equity OHLCV,
and FRED/Finnhub for macro data. Caches everything to local parquet
files so API calls are only made once.
"""

import pandas as pd
import numpy as np
import os
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

from src.data.polygon_client import PolygonClient, parse_polygon_option_ticker
from src.data.economic_data import EconomicDataProvider
from src.data.event_calendar import EventCalendar
from src.data.data_cache import DataCache

logger = logging.getLogger(__name__)

SECTOR_ETFS = [
    "XLK", "XLV", "XLF", "XLY", "XLC",
    "XLI", "XLP", "XLE", "XLU", "XLRE", "XLB",
]

BACKTEST_UNDERLYINGS = [
    "QQQ", "IWM",
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA",
]

# 10-year TTL so historical data never expires
BACKTEST_TTL_HOURS = 87600


class BacktestDataLoader:
    """Downloads and caches all historical data for backtesting."""

    def __init__(self, cache_dir: str = "data/cache/backtest"):
        self.cache = DataCache(cache_dir)
        self._polygon = None
        self._fred = None
        self._event_cal = None

        # Loaded data references (populated by load_all)
        self._spy_ohlcv: Optional[pd.DataFrame] = None
        self._vix: Optional[pd.Series] = None
        self._sector_ohlcv: dict = {}
        self._orats_iv: Optional[pd.DataFrame] = None
        self._yield_curve: Optional[pd.DataFrame] = None
        self._credit_spreads: Optional[pd.DataFrame] = None
        self._economic_events: Optional[pd.DataFrame] = None
        self._chain_df: Optional[pd.DataFrame] = None

        # Multi-underlying support
        self._underlying_ohlcv: dict = {}  # QQQ/IWM OHLCV
        self._chain_dfs: dict = {}  # per-underlying option chains

        # Broad universe support (dynamic mode)
        self._broad_ohlcv: dict = {}  # {ticker: DataFrame}
        self._broad_metadata: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Lazy client initialization (only connect when needed)
    # ------------------------------------------------------------------

    @property
    def polygon(self) -> PolygonClient:
        if self._polygon is None:
            self._polygon = PolygonClient()
        return self._polygon

    @property
    def fred(self) -> EconomicDataProvider:
        if self._fred is None:
            self._fred = EconomicDataProvider()
        return self._fred

    @property
    def event_cal(self) -> EventCalendar:
        if self._event_cal is None:
            self._event_cal = EventCalendar()
        return self._event_cal

    # ------------------------------------------------------------------
    # Master load
    # ------------------------------------------------------------------

    def load_all(self, start: str, end: str) -> dict:
        """
        Download / cache all data needed for a backtest.

        Returns dict with keys:
            spy_ohlcv, vix, sector_ohlcv, orats_iv,
            yield_curve, credit_spreads, economic_events
        """
        logger.info(f"Loading backtest data: {start} → {end}")

        # --- Phase 1: Equity OHLCV (all via yfinance) ---
        self._spy_ohlcv = self._load_spy_ohlcv(start, end)
        self._vix = self._load_vix(start, end)
        self._sector_ohlcv = self._load_sector_ohlcv(start, end)

        # Load OHLCV for all underlyings (yfinance)
        for ticker in BACKTEST_UNDERLYINGS:
            try:
                ohlcv = self._load_underlying_ohlcv(ticker, start, end)
                if ohlcv is not None and not ohlcv.empty:
                    self._underlying_ohlcv[ticker] = ohlcv
                    logger.info(f"Loaded {ticker} OHLCV: {len(ohlcv)} bars")
                else:
                    logger.warning(f"{ticker} OHLCV empty — skipping")
            except Exception as e:
                logger.warning(f"{ticker} OHLCV load failed: {e} — skipping")

        # --- Phase 2: Macro data ---
        # IV rank — derived from Polygon chains (see get_orats_for_date)
        self._orats_iv = pd.DataFrame()

        self._yield_curve = self._load_yield_curve(start, end)
        self._credit_spreads = self._load_credit_spreads(start, end)

        # Finnhub — non-fatal (backtester treats all days as normal if unavailable)
        try:
            self._economic_events = self._load_economic_calendar(start, end)
        except Exception as e:
            logger.warning(f"Finnhub calendar unavailable: {e} — skipping event calendar")
            self._economic_events = pd.DataFrame(columns=["date", "event", "impact", "country"])

        # --- Phase 3: Option chains from Polygon.io (ALL underlyings) ---
        all_chain_underlyings = ["SPY"] + BACKTEST_UNDERLYINGS
        for ticker in all_chain_underlyings:
            try:
                self._load_polygon_chains(ticker, start, end)
            except Exception as e:
                logger.error(f"Polygon chains for {ticker} failed: {e}")
                self._chain_dfs[ticker] = pd.DataFrame()

        # SPY chain reference for backward compat
        self._chain_df = self._chain_dfs.get("SPY", pd.DataFrame())

        # --- Phase 4: Derive IV rank from real chains ---
        self._derive_iv_rank_from_chains(start, end)

        logger.info("All backtest data loaded and cached.")
        return {
            "spy_ohlcv": self._spy_ohlcv,
            "vix": self._vix,
            "sector_ohlcv": self._sector_ohlcv,
            "orats_iv": self._orats_iv,
            "yield_curve": self._yield_curve,
            "credit_spreads": self._credit_spreads,
            "economic_events": self._economic_events,
        }

    # ------------------------------------------------------------------
    # Individual loaders (each uses cache.get_or_fetch)
    # ------------------------------------------------------------------

    @staticmethod
    def _tz_normalize(df: pd.DataFrame) -> pd.DataFrame:
        """Strip timezone from DatetimeIndex if present."""
        if df is not None and hasattr(df.index, 'tz') and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df

    def _load_spy_ohlcv(self, start: str, end: str) -> pd.DataFrame:
        key = f"bt_spy_ohlcv_{start}_{end}"

        def fetch():
            import yfinance as yf
            df = yf.download("SPY", start=start, end=end, progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0].lower() for c in df.columns]
                else:
                    df.columns = [c.lower() for c in df.columns]
            return df

        df = self.cache.get_or_fetch(key, fetch, ttl_hours=BACKTEST_TTL_HOURS)
        return self._tz_normalize(df) if df is not None else pd.DataFrame()

    def _load_vix(self, start: str, end: str) -> pd.DataFrame:
        key = f"bt_vix_{start}_{end}"

        def fetch():
            # Try FRED first, fall back to yfinance ^VIX
            fred_key = os.getenv("FRED_API_KEY")
            if fred_key:
                try:
                    series = self.fred.get_series("VIXCLS", start, end)
                    return series.to_frame(name="vix")
                except Exception as e:
                    logger.warning(f"FRED VIX fetch failed: {e} — falling back to yfinance")
            import yfinance as yf
            df = yf.download("^VIX", start=start, end=end, progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0].lower() for c in df.columns]
                else:
                    df.columns = [c.lower() for c in df.columns]
                return df[["close"]].rename(columns={"close": "vix"})
            return pd.DataFrame(columns=["vix"])

        return self.cache.get_or_fetch(key, fetch, ttl_hours=BACKTEST_TTL_HOURS)

    def _load_sector_ohlcv(self, start: str, end: str) -> dict:
        import yfinance as yf

        result = {}
        for etf in SECTOR_ETFS:
            key = f"bt_sector_{etf}_{start}_{end}"

            def fetch(ticker=etf):
                df = yf.download(ticker, start=start, end=end, progress=False)
                if df is not None and not df.empty:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = [c[0].lower() for c in df.columns]
                    else:
                        df.columns = [c.lower() for c in df.columns]
                return df

            df = self.cache.get_or_fetch(key, fetch, ttl_hours=BACKTEST_TTL_HOURS)
            if df is not None and not df.empty:
                result[etf] = self._tz_normalize(df)
        return result

    def _load_yield_curve(self, start: str, end: str) -> pd.DataFrame:
        key = f"bt_yield_curve_{start}_{end}"
        fred_key = os.getenv("FRED_API_KEY")
        if not fred_key:
            logger.warning("FRED_API_KEY not set — skipping yield curve data")
            return pd.DataFrame()
        return self.cache.get_or_fetch(
            key,
            lambda: self.fred.get_yield_curve(start, end),
            ttl_hours=BACKTEST_TTL_HOURS,
        )

    def _load_credit_spreads(self, start: str, end: str) -> pd.DataFrame:
        key = f"bt_credit_spreads_{start}_{end}"
        fred_key = os.getenv("FRED_API_KEY")
        if not fred_key:
            logger.warning("FRED_API_KEY not set — skipping credit spreads data")
            return pd.DataFrame()
        return self.cache.get_or_fetch(
            key,
            lambda: self.fred.get_credit_spreads(start, end),
            ttl_hours=BACKTEST_TTL_HOURS,
        )

    def _load_economic_calendar(self, start: str, end: str) -> pd.DataFrame:
        """Load economic calendar events for the full backtest period."""
        key = f"bt_econ_cal_{start}_{end}"
        cached = self.cache.get(key, ttl_hours=BACKTEST_TTL_HOURS)
        if cached is not None:
            return cached

        # Finnhub calendar endpoint works with short windows.
        # Walk forward in 30-day chunks.
        all_events = []
        current = datetime.strptime(start, "%Y-%m-%d")
        end_dt = datetime.strptime(end, "%Y-%m-%d")

        while current < end_dt:
            chunk_end = min(current + timedelta(days=30), end_dt)
            try:
                import requests
                resp = requests.get(
                    f"{self.event_cal.base_url}/calendar/economic",
                    params={
                        "from": current.strftime("%Y-%m-%d"),
                        "to": chunk_end.strftime("%Y-%m-%d"),
                        "token": self.event_cal.finnhub_key,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                for event in resp.json().get("economicCalendar", []):
                    event_name = event.get("event", "")
                    if any(hi in event_name for hi in self.event_cal.high_impact_events):
                        all_events.append({
                            "date": event["date"],
                            "event": event_name,
                            "impact": event.get("impact", "medium"),
                            "country": event.get("country", "US"),
                        })
            except Exception as e:
                logger.warning(f"Finnhub calendar fetch failed for {current}: {e}")

            current = chunk_end + timedelta(days=1)

        df = pd.DataFrame(all_events) if all_events else pd.DataFrame(
            columns=["date", "event", "impact", "country"]
        )
        self.cache.put(key, df)
        return df

    # ------------------------------------------------------------------
    # Polygon.io option chain loading
    # ------------------------------------------------------------------

    def _load_polygon_chains(self, underlying: str, start: str, end: str) -> None:
        """
        Load real option chains from Polygon.io for any underlying.

        Fetches in monthly chunks with caching. Each month:
        1. Lists all contracts (strikes within ±12% of price range)
        2. Fetches daily OHLCV bars for each contract
        3. Computes IV (B-S inversion) and Greeks from real prices
        4. Caches assembled chain as parquet
        """
        logger.info(f"Loading Polygon chains for {underlying}: {start} → {end}")

        # Get underlying OHLCV for price range + underlying_price mapping
        ohlcv = self._get_underlying_ohlcv(underlying)
        if ohlcv is None or ohlcv.empty:
            logger.warning(f"No OHLCV for {underlying} — cannot load chains")
            self._chain_dfs[underlying] = pd.DataFrame()
            return

        all_chunks = []
        current = pd.Timestamp(start).normalize().to_period("M").to_timestamp()
        end_dt = pd.Timestamp(end).normalize()

        while current <= end_dt:
            month_end = min(current + pd.offsets.MonthEnd(0), end_dt)
            month_key = current.strftime("%Y-%m")
            cache_key = f"bt_polygon_chain_{underlying}_{month_key}"

            # Check cache
            cached = self.cache.get(cache_key, ttl_hours=BACKTEST_TTL_HOURS)
            if cached is not None and not cached.empty:
                all_chunks.append(cached)
                logger.info(f"  {underlying} {month_key}: cached ({len(cached):,} rows)")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # Get price range for strike filtering
            close_col = "close" if "close" in ohlcv.columns else "Close"
            month_prices = ohlcv.loc[current:month_end]
            if month_prices.empty:
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue
            price_min = float(month_prices[close_col].min())
            price_max = float(month_prices[close_col].max())

            # 1. List contracts (extend end for DTE coverage)
            try:
                contracts = self.polygon.list_option_contracts(
                    underlying,
                    current.strftime("%Y-%m-%d"),
                    month_end.strftime("%Y-%m-%d"),
                    max_dte_days=65,
                )
            except Exception as e:
                logger.error(f"  {underlying} {month_key}: contract listing failed — {e}")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            if contracts.empty:
                logger.warning(f"  {underlying} {month_key}: no contracts found")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # 2. Filter: near-money strikes only (±8%)
            strike_low = price_min * 0.92
            strike_high = price_max * 1.08
            contracts = contracts[
                (contracts["strike"] >= strike_low)
                & (contracts["strike"] <= strike_high)
            ]

            # 3. Filter: Friday expirations only (skip Mon/Wed dailies)
            # This dramatically reduces contract count for SPY/QQQ
            if not contracts.empty:
                exp_dates = pd.to_datetime(contracts["expiration"])
                # Keep Fridays (weekday=4) + 3rd Friday monthlies
                friday_mask = exp_dates.dt.weekday == 4
                contracts = contracts[friday_mask]

            if contracts.empty:
                logger.warning(f"  {underlying} {month_key}: no near-money contracts")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            n_contracts = len(contracts)
            est_minutes = n_contracts / 95
            logger.info(
                f"  {underlying} {month_key}: fetching {n_contracts} contracts "
                f"(~{est_minutes:.0f} min)..."
            )

            # 3. Fetch bars for filtered contracts
            def _progress(done, total):
                if done % 200 == 0 or done == total:
                    logger.info(f"    {underlying} {month_key}: {done}/{total} contracts")

            try:
                bars = self.polygon.fetch_option_bars_batch(
                    contracts["ticker"].tolist(),
                    current.strftime("%Y-%m-%d"),
                    month_end.strftime("%Y-%m-%d"),
                    progress_callback=_progress,
                )
            except Exception as e:
                logger.error(f"  {underlying} {month_key}: bar fetch failed — {e}")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            if bars.empty:
                logger.warning(f"  {underlying} {month_key}: no bars returned")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # 4. Assemble into standard chain format
            chain = self._assemble_polygon_chain(bars, contracts, underlying, ohlcv)

            if not chain.empty:
                self.cache.put(cache_key, chain)
                all_chunks.append(chain)
                logger.info(f"  {underlying} {month_key}: {len(chain):,} chain rows")

            current = (month_end + pd.Timedelta(days=1)).normalize()

        if all_chunks:
            self._chain_dfs[underlying] = pd.concat(all_chunks, ignore_index=True)
            total = len(self._chain_dfs[underlying])
            logger.info(f"Polygon chains for {underlying}: {total:,} total rows")
        else:
            self._chain_dfs[underlying] = pd.DataFrame()
            logger.warning(f"No Polygon chain data for {underlying}")

    def _assemble_polygon_chain(
        self,
        bars: pd.DataFrame,
        contracts: pd.DataFrame,
        underlying: str,
        ohlcv: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Assemble Polygon option bars into the standard chain DataFrame format.

        Parses contract details, joins with underlying prices, computes IV
        via B-S inversion, and derives Greeks.
        """
        from src.backtesting.options_pricer import OptionsPricer

        # Build contract info lookup from Polygon tickers
        contract_map = {}
        for _, row in contracts.iterrows():
            try:
                parsed = parse_polygon_option_ticker(row["ticker"])
                contract_map[row["ticker"]] = parsed
            except Exception:
                continue

        # Build underlying price lookup {date_str: close_price}
        close_col = "close" if "close" in ohlcv.columns else "Close"
        underlying_prices = {}
        for dt, r in ohlcv.iterrows():
            underlying_prices[dt.strftime("%Y-%m-%d")] = float(r[close_col])

        rows = []
        for _, bar in bars.iterrows():
            ticker = bar["symbol"]
            if ticker not in contract_map:
                continue

            info = contract_map[ticker]
            trade_date = bar["date"]
            underlying_price = underlying_prices.get(trade_date)
            if underlying_price is None or underlying_price <= 0:
                continue

            option_close = float(bar["close"])
            if option_close <= 0:
                continue

            # DTE
            exp_dt = pd.Timestamp(info["expiration"])
            trade_dt = pd.Timestamp(trade_date)
            dte = (exp_dt - trade_dt).days
            if dte < 0:
                continue

            # Mid / bid / ask — derive from close with moneyness-based spread
            mid = option_close
            moneyness = abs(info["strike"] - underlying_price) / underlying_price
            spread_pct = 0.015 + 0.04 * moneyness
            bid = max(mid * (1 - spread_pct), 0.01)
            ask = mid * (1 + spread_pct)

            # IV inversion from real market price
            iv = OptionsPricer.implied_vol(
                market_price=mid,
                underlying_price=underlying_price,
                strike=info["strike"],
                dte_days=max(dte, 1),
                option_type=info["option_type"],
            )
            if np.isnan(iv) or iv <= 0:
                iv = 0.20  # fallback

            # Greeks from IV
            greeks = OptionsPricer.compute_greeks(
                underlying_price=underlying_price,
                strike=info["strike"],
                dte_days=max(dte, 1),
                iv=iv,
                option_type=info["option_type"],
            )

            rows.append({
                "trade_date": trade_date,
                "symbol": ticker,
                "underlying": underlying,
                "underlying_price": underlying_price,
                "strike": info["strike"],
                "expiration": info["expiration"],
                "option_type": info["option_type"],
                "dte": dte,
                "mid": round(mid, 2),
                "bid": round(bid, 2),
                "ask": round(ask, 2),
                "close": round(option_close, 2),
                "iv": round(iv, 4),
                "delta": greeks["delta"],
                "gamma": greeks["gamma"],
                "theta": greeks["theta"],
                "vega": greeks["vega"],
                "volume": int(bar.get("volume", 0)),
                "open_interest": 0,
            })

        return pd.DataFrame(rows)

    def _get_underlying_ohlcv(self, underlying: str) -> Optional[pd.DataFrame]:
        """Get cached OHLCV for any underlying."""
        if underlying == "SPY":
            return self._spy_ohlcv
        result = self._underlying_ohlcv.get(underlying)
        if result is not None:
            return result
        return self._broad_ohlcv.get(underlying)

    def _derive_iv_rank_from_chains(self, start: str, end: str) -> None:
        """
        Derive IV rank from real Polygon chain data (replaces ORATS).

        For each trading day, extracts 30-day ATM IV and ranks against
        the past 252 trading days.
        """
        spy_chain = self._chain_dfs.get("SPY")
        if spy_chain is None or spy_chain.empty:
            logger.warning("No SPY chains — cannot derive IV rank")
            return

        cache_key = f"bt_polygon_iv_rank_{start}_{end}"
        cached = self.cache.get(cache_key, ttl_hours=BACKTEST_TTL_HOURS)
        if cached is not None and not cached.empty:
            self._orats_iv = cached
            logger.info(f"Loaded cached IV rank: {len(cached)} days")
            return

        logger.info("Deriving IV rank from Polygon chains...")

        # Extract daily ATM IV (30-day, near-ATM contracts)
        daily_ivs = []
        for date_str, day_chain in spy_chain.groupby("trade_date"):
            # Filter to 25-35 DTE, near ATM
            atm_mask = (
                (day_chain["dte"] >= 25)
                & (day_chain["dte"] <= 45)
                & (day_chain["iv"] > 0)
                & (day_chain["iv"] < 2.0)
            )
            atm = day_chain[atm_mask]

            if atm.empty:
                continue

            # Get contracts closest to ATM
            underlying_price = atm["underlying_price"].iloc[0]
            if underlying_price <= 0:
                continue
            atm["moneyness"] = (atm["strike"] - underlying_price).abs() / underlying_price
            near_atm = atm[atm["moneyness"] < 0.03]

            if near_atm.empty:
                near_atm = atm.nsmallest(4, "moneyness")

            avg_iv = float(near_atm["iv"].mean())
            daily_ivs.append({"tradeDate": date_str, "ivMean30d": avg_iv})

        if not daily_ivs:
            logger.warning("No ATM IV data extracted — using defaults")
            return

        iv_df = pd.DataFrame(daily_ivs)
        iv_df = iv_df.sort_values("tradeDate")

        # Compute rolling percentile rank (252-day lookback)
        iv_series = iv_df["ivMean30d"]
        ranks = []
        for i in range(len(iv_series)):
            lookback_start = max(0, i - 252)
            window = iv_series.iloc[lookback_start : i + 1]
            rank = (window < iv_series.iloc[i]).sum() / max(len(window) - 1, 1) * 100
            ranks.append(rank)

        iv_df["iv30dRnk1y"] = ranks
        iv_df["iv30dPct1y"] = ranks  # Same as rank for our purposes

        self._orats_iv = iv_df
        self.cache.put(cache_key, iv_df)
        logger.info(f"IV rank derived: {len(iv_df)} days")

    def _load_underlying_ohlcv(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """Load OHLCV for QQQ/IWM via yfinance (free). Cached with 10-year TTL."""
        key = f"bt_{ticker.lower()}_ohlcv_{start}_{end}"

        def fetch():
            import yfinance as yf
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df is not None and not df.empty:
                # Handle MultiIndex columns from newer yfinance first
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0].lower() for c in df.columns]
                else:
                    df.columns = [c.lower() for c in df.columns]
            return df

        df = self.cache.get_or_fetch(key, fetch, ttl_hours=BACKTEST_TTL_HOURS)
        return self._tz_normalize(df) if df is not None else pd.DataFrame()

    # ------------------------------------------------------------------
    # Per-day accessors used by the backtester
    # ------------------------------------------------------------------

    def get_chain_for_date(self, date: str, underlying: str = "SPY") -> pd.DataFrame:
        """Extract the option chain snapshot for a specific trading date and underlying."""
        # Look up this underlying's dedicated chain first
        chain_df = self._chain_dfs.get(underlying)
        # Only fall back to the default SPY chain if underlying IS SPY
        if chain_df is None and underlying == "SPY":
            chain_df = self._chain_df
        if chain_df is None or chain_df.empty:
            return pd.DataFrame()

        mask = chain_df["trade_date"] == date
        return chain_df[mask].copy()

    def get_regime_features_for_date(
        self, date: str, lookback: int = 252
    ) -> pd.DataFrame:
        """
        Build the HMM feature matrix up to and including this date.

        Returns DataFrame with columns:
            vix, spy_returns, realized_vol_21d,
            yield_spread_10y_3m, credit_spread_hy_ig
        """
        dt = pd.Timestamp(date)

        # SPY returns
        spy = self._spy_ohlcv
        if spy is None or spy.empty:
            return pd.DataFrame()
        spy_slice = spy.loc[:dt].tail(lookback)
        if "returns" not in spy_slice.columns and "close" in spy_slice.columns:
            spy_slice = spy_slice.copy()
            spy_slice["returns"] = spy_slice["close"].pct_change()

        # Realized vol (21-day rolling std annualized)
        spy_slice = spy_slice.copy()
        spy_slice["realized_vol_21d"] = spy_slice["returns"].rolling(21).std() * np.sqrt(252)

        # VIX
        vix = self._vix
        if vix is not None and not vix.empty:
            vix_slice = vix.loc[:dt].tail(lookback)
        else:
            vix_slice = pd.DataFrame({"vix": [20.0]}, index=[dt])

        # Yield curve (only include if we have real multi-day data;
        # a single-row default causes NaN contamination after reindex+ffill
        # which poisons Full KMRF prediction features)
        yc = self._yield_curve
        yc_has_data = yc is not None and not yc.empty and len(yc) > 1
        if yc_has_data:
            yc_slice = yc.loc[:dt].tail(lookback)
        else:
            yc_slice = None

        # Credit spreads (same guard as yield curve)
        cs = self._credit_spreads
        cs_has_data = cs is not None and not cs.empty and len(cs) > 1
        if cs_has_data:
            cs_slice = cs.loc[:dt].tail(lookback)
        else:
            cs_slice = None

        # Combine into feature matrix
        features = pd.DataFrame(index=spy_slice.index)
        features["spy_returns"] = spy_slice["returns"]
        features["realized_vol_21d"] = spy_slice["realized_vol_21d"]
        features["spy_close"] = spy_slice["close"]
        # Additional OHLCV columns for Full KMRF feature engineering
        if "high" in spy_slice.columns:
            features["spy_high"] = spy_slice["high"]
        if "low" in spy_slice.columns:
            features["spy_low"] = spy_slice["low"]
        if "volume" in spy_slice.columns:
            features["spy_volume"] = spy_slice["volume"]

        # Align VIX to SPY dates
        if "vix" in vix_slice.columns:
            features["vix"] = vix_slice["vix"].reindex(features.index, method="ffill")
        else:
            features["vix"] = vix_slice.iloc[:, 0].reindex(features.index, method="ffill")

        # Align yield spread (omit entirely when no real data — prevents
        # NaN contamination in Full KMRF _build_features rolling windows)
        if yc_slice is not None and "spread_10y_3m" in yc_slice.columns:
            features["yield_spread_10y_3m"] = yc_slice["spread_10y_3m"].reindex(
                features.index, method="ffill"
            )

        # Align credit spread (same logic)
        if cs_slice is not None and "hy_ig_spread" in cs_slice.columns:
            features["credit_spread_hy_ig"] = cs_slice["hy_ig_spread"].reindex(
                features.index, method="ffill"
            )

        return features.dropna()

    def get_training_data(self, cutoff_date: str) -> dict:
        """
        Return training data for Full KMRF detector.
        Uses all cached SPY OHLCV + macro data up to (but not including) cutoff_date.

        Returns:
            dict with keys: spy_ohlcv, vix, yield_spread, credit_spread
        """
        dt = pd.Timestamp(cutoff_date)
        spy = self._spy_ohlcv
        if spy is None or spy.empty:
            return {"spy_ohlcv": pd.DataFrame(), "vix": pd.Series(), "yield_spread": pd.Series(), "credit_spread": pd.Series()}

        spy_train = spy.loc[:dt].iloc[:-1]  # strictly before cutoff

        vix_train = pd.Series(dtype=float)
        if self._vix is not None and not self._vix.empty:
            v = self._vix
            vix_col = "vix" if "vix" in v.columns else v.columns[0]
            vix_train = v[vix_col].loc[:dt].iloc[:-1]
            vix_train = vix_train.reindex(spy_train.index, method="ffill")

        ys_train = pd.Series(dtype=float)
        if self._yield_curve is not None and not self._yield_curve.empty:
            yc = self._yield_curve
            yc_col = "spread_10y_3m" if "spread_10y_3m" in yc.columns else yc.columns[0]
            ys_train = yc[yc_col].loc[:dt].iloc[:-1]
            ys_train = ys_train.reindex(spy_train.index, method="ffill")

        cs_train = pd.Series(dtype=float)
        if self._credit_spreads is not None and not self._credit_spreads.empty:
            cs = self._credit_spreads
            cs_col = "hy_ig_spread" if "hy_ig_spread" in cs.columns else cs.columns[0]
            cs_train = cs[cs_col].loc[:dt].iloc[:-1]
            cs_train = cs_train.reindex(spy_train.index, method="ffill")

        return {
            "spy_ohlcv": spy_train,
            "vix": vix_train,
            "yield_spread": ys_train,
            "credit_spread": cs_train,
        }

    def get_orats_for_date(self, date: str) -> dict:
        """
        Extract ORATS IV rank metrics for a specific date.
        Returns dict matching the format from ORATSClient.get_iv_rank().
        """
        if self._orats_iv is None or self._orats_iv.empty:
            return self._default_orats()

        dt = pd.Timestamp(date)

        # ORATS historical data has a tradeDate column
        if "tradeDate" in self._orats_iv.columns:
            mask = pd.to_datetime(self._orats_iv["tradeDate"]).dt.date == dt.date()
            rows = self._orats_iv[mask]
        elif hasattr(self._orats_iv.index, 'date'):
            try:
                rows = self._orats_iv.loc[self._orats_iv.index.date == dt.date()]
            except Exception:
                rows = pd.DataFrame()
        else:
            rows = pd.DataFrame()

        if rows.empty:
            # Fall back to nearest available date
            return self._default_orats()

        row = rows.iloc[0]
        iv_mean = float(row.get("ivMean30d", row.get("iv_mean_30d", 0.20)))
        hv_forecast = float(row.get("orFcst20d", row.get("hv_forecast_20d", 0.20)))

        return {
            "ticker": "SPY",
            "iv_rank_1y": float(row.get("iv30dRnk1y", row.get("iv_rank_1y", 50))),
            "iv_pct_1y": float(row.get("iv30dPct1y", row.get("iv_pct_1y", 50))),
            "iv_mean_30d": iv_mean,
            "hv_forecast_20d": hv_forecast,
            "iv_forecast_20d": float(row.get("orIvFcst20d", 0.20)),
            "forecast_r2": float(row.get("fcstR2", 0)),
            "slope": float(row.get("slope", 0)),
            "slope_inf": float(row.get("slopeInf", 0)),
            "iv_hv_ratio": iv_mean / max(hv_forecast, 0.01),
        }

    def _default_orats(self) -> dict:
        return {
            "ticker": "SPY",
            "iv_rank_1y": 50,
            "iv_pct_1y": 50,
            "iv_mean_30d": 0.20,
            "hv_forecast_20d": 0.20,
            "iv_forecast_20d": 0.20,
            "forecast_r2": 0,
            "slope": 0,
            "slope_inf": 0,
            "iv_hv_ratio": 1.0,
        }

    def is_high_impact_day(self, date: str) -> dict:
        """Check cached economic calendar for this date."""
        if self._economic_events is None or self._economic_events.empty:
            return {"is_high_impact": False, "events": [], "action": "NORMAL"}

        today_events = self._economic_events[
            self._economic_events["date"] == date
        ].to_dict("records")

        if not today_events:
            return {"is_high_impact": False, "events": [], "action": "NORMAL"}

        # Determine actions from event types
        actions = {}
        event_actions = getattr(self.event_cal, "event_actions", {})
        for event in today_events:
            for key in ["FOMC", "CPI", "NFP"]:
                if key in event.get("event", ""):
                    for k, v in event_actions.get(key, {}).items():
                        if k not in actions:
                            actions[k] = v
                        elif isinstance(v, (int, float)):
                            actions[k] = min(actions[k], v)

        return {
            "is_high_impact": True,
            "events": today_events,
            "action": actions if actions else "HIGH_IMPACT",
        }

    def get_underlying_close(self, date: str, underlying: str = "SPY") -> float:
        """Get close price for any underlying on a specific date."""
        if underlying == "SPY":
            spy = self._spy_ohlcv
            if spy is None or spy.empty:
                return 0.0
            dt = pd.Timestamp(date)
            try:
                row = spy.loc[:dt].iloc[-1]
                close_col = "close" if "close" in spy.columns else "Close"
                return float(row[close_col])
            except Exception:
                return 0.0

        ohlcv = self._underlying_ohlcv.get(underlying)
        if ohlcv is None or ohlcv.empty:
            ohlcv = self._broad_ohlcv.get(underlying)
        if ohlcv is None or ohlcv.empty:
            return 0.0
        dt = pd.Timestamp(date)
        try:
            row = ohlcv.loc[:dt].iloc[-1]
            close_col = "close" if "close" in ohlcv.columns else "Close"
            return float(row[close_col])
        except Exception:
            return 0.0

    def get_trading_days(self, start: str, end: str) -> list:
        """Return list of trading day strings from SPY OHLCV index."""
        if self._spy_ohlcv is None or self._spy_ohlcv.empty:
            return []

        dt_start = pd.Timestamp(start)
        dt_end = pd.Timestamp(end)
        idx = self._spy_ohlcv.loc[dt_start:dt_end].index
        return [d.strftime("%Y-%m-%d") for d in idx]

    # ------------------------------------------------------------------
    # Broad universe support (dynamic mode)
    # ------------------------------------------------------------------

    def load_broad_universe(
        self, start: str, end: str, tickers: list
    ) -> Dict[str, pd.DataFrame]:
        """
        Download/cache OHLCV for the broad liquid universe via yfinance.

        Each ticker is cached as an individual parquet file with 10-year TTL.
        Returns dict of {ticker: DataFrame} and stores in self._broad_ohlcv.
        """
        import yfinance as yf

        logger.info(f"Loading broad universe OHLCV: {len(tickers)} tickers")
        loaded = 0
        failed = 0

        for i, ticker in enumerate(tickers):
            if ticker in self._underlying_ohlcv:
                # Already loaded as a hardcoded underlying
                self._broad_ohlcv[ticker] = self._underlying_ohlcv[ticker]
                loaded += 1
                continue
            if ticker == "SPY" and self._spy_ohlcv is not None:
                self._broad_ohlcv[ticker] = self._spy_ohlcv
                loaded += 1
                continue

            key = f"bt_broad_{ticker}_{start}_{end}"

            def fetch(t=ticker):
                df = yf.download(t, start=start, end=end, progress=False)
                if df is not None and not df.empty:
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = [c[0].lower() for c in df.columns]
                    else:
                        df.columns = [c.lower() for c in df.columns]
                return df

            try:
                df = self.cache.get_or_fetch(key, fetch, ttl_hours=BACKTEST_TTL_HOURS)
                if df is not None and not df.empty:
                    self._broad_ohlcv[ticker] = self._tz_normalize(df)
                    loaded += 1
                else:
                    failed += 1
            except Exception as e:
                logger.debug(f"Broad universe {ticker} failed: {e}")
                failed += 1

            if (i + 1) % 50 == 0:
                logger.info(f"  Broad universe progress: {i+1}/{len(tickers)} ({loaded} loaded, {failed} failed)")

        logger.info(f"Broad universe loaded: {loaded} tickers ({failed} failed)")
        return self._broad_ohlcv

    def load_ticker_metadata(self, path: str = "data/broad_universe_metadata.csv") -> pd.DataFrame:
        """
        Load pre-built ticker metadata CSV.

        Expected columns: ticker, sector, market_cap, avg_options_volume, price
        """
        import os
        if not os.path.exists(path):
            logger.warning(f"Metadata file not found: {path}")
            self._broad_metadata = pd.DataFrame(
                columns=["ticker", "sector", "market_cap", "avg_options_volume", "price"]
            )
            return self._broad_metadata

        self._broad_metadata = pd.read_csv(path)
        logger.info(f"Loaded metadata for {len(self._broad_metadata)} tickers from {path}")
        return self._broad_metadata

    def generate_chain_on_demand(self, ticker: str, date: str) -> pd.DataFrame:
        """
        Fetch real option chain for ONE ticker on ONE date from Polygon.

        Uses per-month caching: first access for a ticker-month fetches the
        entire month from Polygon (amortizes API cost over ~22 trading days).
        Subsequent same-month accesses are instant from cache.
        """
        # Check if already loaded in bulk
        if ticker in self._chain_dfs and not self._chain_dfs[ticker].empty:
            mask = self._chain_dfs[ticker]["trade_date"] == date
            result = self._chain_dfs[ticker][mask]
            if not result.empty:
                return result.copy()

        # Get OHLCV for this ticker
        ohlcv = self._get_underlying_ohlcv(ticker)
        if ohlcv is None or ohlcv.empty:
            return pd.DataFrame()

        # Load the entire month from Polygon (cached)
        dt = pd.Timestamp(date)
        month_start = dt.to_period("M").to_timestamp()
        month_end = month_start + pd.offsets.MonthEnd(0)
        month_key = month_start.strftime("%Y-%m")
        cache_key = f"bt_polygon_chain_{ticker}_{month_key}"

        cached = self.cache.get(cache_key, ttl_hours=BACKTEST_TTL_HOURS)
        if cached is not None and not cached.empty:
            # Store in memory for subsequent same-month lookups
            if ticker not in self._chain_dfs or self._chain_dfs[ticker].empty:
                self._chain_dfs[ticker] = cached
            else:
                self._chain_dfs[ticker] = pd.concat(
                    [self._chain_dfs[ticker], cached], ignore_index=True
                ).drop_duplicates(subset=["trade_date", "symbol"])

            mask = cached["trade_date"] == date
            return cached[mask].copy()

        # Fetch from Polygon for the entire month
        close_col = "close" if "close" in ohlcv.columns else "Close"
        month_prices = ohlcv.loc[month_start:month_end]
        if month_prices.empty:
            return pd.DataFrame()

        price_min = float(month_prices[close_col].min())
        price_max = float(month_prices[close_col].max())

        try:
            contracts = self.polygon.list_option_contracts(
                ticker,
                month_start.strftime("%Y-%m-%d"),
                month_end.strftime("%Y-%m-%d"),
                max_dte_days=65,
            )
        except Exception as e:
            logger.warning(f"On-demand contract listing for {ticker} failed: {e}")
            return pd.DataFrame()

        if contracts.empty:
            return pd.DataFrame()

        # Filter near-money + Friday expirations only
        strike_low = price_min * 0.92
        strike_high = price_max * 1.08
        contracts = contracts[
            (contracts["strike"] >= strike_low)
            & (contracts["strike"] <= strike_high)
        ]
        if not contracts.empty:
            exp_dates = pd.to_datetime(contracts["expiration"])
            contracts = contracts[exp_dates.dt.weekday == 4]

        if contracts.empty:
            return pd.DataFrame()

        logger.info(
            f"On-demand: fetching {len(contracts)} contracts for {ticker} "
            f"{month_key}..."
        )

        try:
            bars = self.polygon.fetch_option_bars_batch(
                contracts["ticker"].tolist(),
                month_start.strftime("%Y-%m-%d"),
                month_end.strftime("%Y-%m-%d"),
            )
        except Exception as e:
            logger.warning(f"On-demand bar fetch for {ticker} failed: {e}")
            return pd.DataFrame()

        if bars.empty:
            return pd.DataFrame()

        chain = self._assemble_polygon_chain(bars, contracts, ticker, ohlcv)

        if not chain.empty:
            self.cache.put(cache_key, chain)
            # Store in memory
            if ticker not in self._chain_dfs or self._chain_dfs[ticker].empty:
                self._chain_dfs[ticker] = chain
            else:
                self._chain_dfs[ticker] = pd.concat(
                    [self._chain_dfs[ticker], chain], ignore_index=True
                ).drop_duplicates(subset=["trade_date", "symbol"])

            mask = chain["trade_date"] == date
            return chain[mask].copy()

        return pd.DataFrame()

    def get_all_ohlcv(self) -> Dict[str, pd.DataFrame]:
        """
        Return merged dict of all loaded OHLCV data.

        Includes SPY, hardcoded underlyings, and broad universe.
        Used by UniverseManager for daily scanning.
        """
        result = {}
        if self._spy_ohlcv is not None:
            result["SPY"] = self._spy_ohlcv
        result.update(self._underlying_ohlcv)
        result.update(self._broad_ohlcv)
        return result
