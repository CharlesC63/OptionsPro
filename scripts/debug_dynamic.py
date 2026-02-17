"""
Debug script: Trace why dynamic tickers produce zero trades.
Checks squeeze states, strategy routing, and gating pipeline.
"""

import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.universe.universe_manager import UniverseManager, SqueezeState
from src.universe.squeeze_strategy_router import SqueezeStrategyRouter
import yaml

# Load config
with open("config/universe_config.yaml") as f:
    ucfg = yaml.safe_load(f)

# Load metadata
meta = pd.read_csv("data/broad_universe_metadata.csv")

# Load some broad OHLCV to test squeeze states
import yfinance as yf

# Pick a handful of dynamic tickers
test_tickers = ["AMD", "PLTR", "COIN", "SQ", "SHOP", "CRWD", "PANW", "BA", "GM", "XOM",
                "JPM", "GS", "UNH", "LLY", "HD", "CAT", "NFLX", "DIS", "UBER", "ABNB"]

# Download ~1yr of data for testing
print("Downloading test OHLCV...")
data = yf.download(test_tickers, start="2024-01-01", end="2025-12-31", progress=False)

# Build OHLCV dict
all_ohlcv = {}
for ticker in test_tickers:
    try:
        df = pd.DataFrame({
            "Close": data[("Close", ticker)],
            "High": data[("High", ticker)],
            "Low": data[("Low", ticker)],
            "Volume": data[("Volume", ticker)],
        }).dropna()
        if not df.empty:
            all_ohlcv[ticker] = df
    except Exception:
        pass

print(f"\nLoaded OHLCV for {len(all_ohlcv)} tickers")

# Initialize scanner
scanner_cfg = ucfg.get("dynamic_scan", {})
um = UniverseManager(scanner_cfg)
router = SqueezeStrategyRouter(ucfg)

# Test a few dates
test_dates = ["2024-06-01", "2024-09-01", "2024-12-01", "2025-03-01", "2025-06-01", "2025-09-01"]

for date in test_dates:
    print(f"\n{'='*60}")
    print(f"DATE: {date}")
    print(f"{'='*60}")

    results = {}
    dt = pd.Timestamp(date)

    for ticker, ohlcv in all_ohlcv.items():
        hist = ohlcv.loc[:dt]
        if len(hist) < 25:
            continue
        result = um._analyze_ticker(ticker, hist, meta, is_hardcoded=False)
        if result:
            results[ticker] = result

    # Count squeeze states
    state_counts = {}
    for r in results.values():
        state_counts[r.squeeze_state.value] = state_counts.get(r.squeeze_state.value, 0) + 1

    print(f"Squeeze State Distribution:")
    for state, count in sorted(state_counts.items()):
        print(f"  {state:15s}: {count}")

    # Show actionable (non-NO_SQUEEZE) tickers
    actionable = {t: r for t, r in results.items() if r.squeeze_state != SqueezeState.NO_SQUEEZE}
    print(f"\nActionable tickers: {len(actionable)}/{len(results)}")

    for ticker, scan in sorted(actionable.items()):
        strategies = router.get_strategies_for_scan(scan, "Bull")
        print(f"  {ticker:6s}  state={scan.squeeze_state.value:15s}  "
              f"bars={scan.squeeze_bars:3d}  mom={scan.momentum:>8.2f}  "
              f"adx={scan.adx:5.1f}  iv_rank={scan.iv_rank}  "
              f"strats={strategies}")

    # Show which strategies would be SKIPPED
    skip = {"diagonals", "gamma_scalping", "bear_put_diagonals",
            "wide_iron_condors", "bear_put_spreads", "bull_put_spreads", "iron_condors"}

    non_skipped_count = 0
    for ticker, scan in actionable.items():
        strategies = router.get_strategies_for_scan(scan, "Bull")
        surviving = [s for s in strategies if s not in skip]
        if surviving:
            non_skipped_count += 1

    print(f"\n  Tickers with non-skipped strategies: {non_skipped_count}")
    print(f"  (Backtester _SKIP set removes: {skip})")
