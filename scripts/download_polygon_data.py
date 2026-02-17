#!/usr/bin/env python3
"""
Polygon.io Data Downloader — Bulk download option chains for backtesting.

Downloads real option chain data from Polygon.io and caches as parquet files.
Supports resume (skips already-cached months) and per-underlying progress.

Usage:
    python scripts/download_polygon_data.py --start 2022-01-01 --end 2025-12-31
    python scripts/download_polygon_data.py --tickers SPY QQQ --start 2024-01-01
    python scripts/download_polygon_data.py --resume   # Continue interrupted download
    python scripts/download_polygon_data.py --equity-only  # Just download OHLCV
"""

import argparse
import logging
import sys
import time
from datetime import datetime

import pandas as pd

# Add project root to path
sys.path.insert(0, ".")

from src.data.polygon_client import PolygonClient, parse_polygon_option_ticker
from src.data.data_cache import DataCache
from src.backtesting.options_pricer import OptionsPricer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_TICKERS = [
    "SPY", "QQQ", "IWM",
    "AAPL", "MSFT", "NVDA", "META", "GOOGL",
]

BACKTEST_TTL_HOURS = 87600  # 10 years


def download_equity_ohlcv(tickers, start, end, cache):
    """Download equity OHLCV for all tickers via yfinance."""
    import yfinance as yf

    logger.info(f"=== Downloading equity OHLCV: {len(tickers)} tickers ===")

    for ticker in tickers:
        key = f"bt_{ticker.lower()}_ohlcv_{start}_{end}"
        cached = cache.get(key, ttl_hours=BACKTEST_TTL_HOURS)
        if cached is not None and not cached.empty:
            logger.info(f"  {ticker}: cached ({len(cached)} bars)")
            continue

        try:
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0].lower() for c in df.columns]
                else:
                    df.columns = [c.lower() for c in df.columns]

                if hasattr(df.index, "tz") and df.index.tz is not None:
                    df.index = df.index.tz_localize(None)

                cache.put(key, df)
                logger.info(f"  {ticker}: downloaded {len(df)} bars")
            else:
                logger.warning(f"  {ticker}: no data")
        except Exception as e:
            logger.error(f"  {ticker}: failed — {e}")

    # Also download SPY specifically
    spy_key = f"bt_spy_ohlcv_{start}_{end}"
    cached = cache.get(spy_key, ttl_hours=BACKTEST_TTL_HOURS)
    if cached is None or cached.empty:
        try:
            df = yf.download("SPY", start=start, end=end, progress=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0].lower() for c in df.columns]
                else:
                    df.columns = [c.lower() for c in df.columns]
                if hasattr(df.index, "tz") and df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                cache.put(spy_key, df)
                logger.info(f"  SPY (main): downloaded {len(df)} bars")
        except Exception as e:
            logger.error(f"  SPY (main): failed — {e}")


def download_option_chains(tickers, start, end, cache, polygon):
    """Download option chains from Polygon.io for all tickers."""
    import numpy as np

    logger.info(f"=== Downloading option chains: {len(tickers)} tickers ===")

    total_api_calls = 0
    start_time = time.time()

    for ticker in tickers:
        logger.info(f"\n--- {ticker} ---")

        # Load OHLCV for strike filtering
        ohlcv = _load_ohlcv(ticker, start, end, cache)
        if ohlcv is None or ohlcv.empty:
            logger.warning(f"  {ticker}: no OHLCV — skipping chains")
            continue

        close_col = "close" if "close" in ohlcv.columns else "Close"
        current = pd.Timestamp(start).normalize().to_period("M").to_timestamp()
        end_dt = pd.Timestamp(end).normalize()
        months_done = 0
        months_total = 0

        # Count total months
        temp = current
        while temp <= end_dt:
            months_total += 1
            temp = (temp + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).normalize()

        current = pd.Timestamp(start).normalize().to_period("M").to_timestamp()

        while current <= end_dt:
            month_end = min(current + pd.offsets.MonthEnd(0), end_dt)
            month_key = current.strftime("%Y-%m")
            cache_key = f"bt_polygon_chain_{ticker}_{month_key}"
            months_done += 1

            # Check cache
            cached = cache.get(cache_key, ttl_hours=BACKTEST_TTL_HOURS)
            if cached is not None and not cached.empty:
                logger.info(
                    f"  {ticker} {month_key}: cached ({len(cached):,} rows) "
                    f"[{months_done}/{months_total}]"
                )
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # Get price range for this month
            month_prices = ohlcv.loc[current:month_end]
            if month_prices.empty:
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue
            price_min = float(month_prices[close_col].min())
            price_max = float(month_prices[close_col].max())

            # List contracts
            try:
                contracts = polygon.list_option_contracts(
                    ticker,
                    current.strftime("%Y-%m-%d"),
                    month_end.strftime("%Y-%m-%d"),
                    max_dte_days=65,
                )
                total_api_calls += 1
            except Exception as e:
                logger.error(f"  {ticker} {month_key}: listing failed — {e}")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            if contracts.empty:
                logger.warning(f"  {ticker} {month_key}: no contracts")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # Filter: near-money (±8%) + Friday expirations only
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
                logger.warning(f"  {ticker} {month_key}: no matching contracts")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            n = len(contracts)
            est_min = n / 95
            logger.info(
                f"  {ticker} {month_key}: {n} contracts (~{est_min:.0f} min) "
                f"[{months_done}/{months_total}]"
            )

            # Fetch bars
            def _progress(done, total):
                if done % 200 == 0 or done == total:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"    {done}/{total} contracts | "
                        f"elapsed {elapsed/60:.1f} min"
                    )

            try:
                bars = polygon.fetch_option_bars_batch(
                    contracts["ticker"].tolist(),
                    current.strftime("%Y-%m-%d"),
                    month_end.strftime("%Y-%m-%d"),
                    progress_callback=_progress,
                )
                total_api_calls += n
            except Exception as e:
                logger.error(f"  {ticker} {month_key}: bar fetch failed — {e}")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            if bars.empty:
                logger.warning(f"  {ticker} {month_key}: no bars")
                current = (month_end + pd.Timedelta(days=1)).normalize()
                continue

            # Assemble chain
            chain = _assemble_chain(bars, contracts, ticker, ohlcv)

            if not chain.empty:
                cache.put(cache_key, chain)
                logger.info(f"  {ticker} {month_key}: saved {len(chain):,} rows")
            else:
                logger.warning(f"  {ticker} {month_key}: assembly produced 0 rows")

            current = (month_end + pd.Timedelta(days=1)).normalize()

    elapsed = time.time() - start_time
    logger.info(
        f"\n=== Download complete ===\n"
        f"  API calls: {total_api_calls:,}\n"
        f"  Total time: {elapsed/60:.1f} min ({elapsed/3600:.1f} hours)"
    )


def _load_ohlcv(ticker, start, end, cache):
    """Load cached OHLCV for a ticker."""
    # Try specific key first
    key = f"bt_{ticker.lower()}_ohlcv_{start}_{end}"
    df = cache.get(key, ttl_hours=BACKTEST_TTL_HOURS)
    if df is not None and not df.empty:
        return df

    # Try SPY-specific key
    if ticker == "SPY":
        key = f"bt_spy_ohlcv_{start}_{end}"
        df = cache.get(key, ttl_hours=BACKTEST_TTL_HOURS)
        if df is not None and not df.empty:
            return df

    return None


def _assemble_chain(bars, contracts, underlying, ohlcv):
    """Assemble Polygon bars into chain DataFrame."""
    import numpy as np

    contract_map = {}
    for _, row in contracts.iterrows():
        try:
            parsed = parse_polygon_option_ticker(row["ticker"])
            contract_map[row["ticker"]] = parsed
        except Exception:
            continue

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

        exp_dt = pd.Timestamp(info["expiration"])
        trade_dt = pd.Timestamp(trade_date)
        dte = (exp_dt - trade_dt).days
        if dte < 0:
            continue

        mid = option_close
        moneyness = abs(info["strike"] - underlying_price) / underlying_price
        spread_pct = 0.015 + 0.04 * moneyness
        bid = max(mid * (1 - spread_pct), 0.01)
        ask = mid * (1 + spread_pct)

        iv = OptionsPricer.implied_vol(
            market_price=mid,
            underlying_price=underlying_price,
            strike=info["strike"],
            dte_days=max(dte, 1),
            option_type=info["option_type"],
        )
        if np.isnan(iv) or iv <= 0:
            iv = 0.20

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


def main():
    parser = argparse.ArgumentParser(
        description="Download Polygon.io option chain data for backtesting"
    )
    parser.add_argument("--start", default="2022-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="Specific tickers (default: all core underlyings)"
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume interrupted download (same as running normally — cached months are skipped)"
    )
    parser.add_argument(
        "--equity-only", action="store_true",
        help="Only download equity OHLCV (skip option chains)"
    )
    parser.add_argument(
        "--cache-dir", default="data/cache/backtest",
        help="Cache directory (default: data/cache/backtest)"
    )

    args = parser.parse_args()
    tickers = args.tickers or DEFAULT_TICKERS

    logger.info(f"Polygon Data Downloader")
    logger.info(f"  Period: {args.start} → {args.end}")
    logger.info(f"  Tickers: {', '.join(tickers)}")
    logger.info(f"  Cache: {args.cache_dir}")

    cache = DataCache(args.cache_dir)
    polygon = PolygonClient()

    # Phase 1: Equity OHLCV (fast, via yfinance)
    download_equity_ohlcv(tickers, args.start, args.end, cache)

    if args.equity_only:
        logger.info("Equity-only mode — done.")
        return

    # Phase 2: Option chains (slow, via Polygon API)
    download_option_chains(tickers, args.start, args.end, cache, polygon)


if __name__ == "__main__":
    main()
