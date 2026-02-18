# OptionsPro — Local Backtester Plan

## Overview
Production-quality local backtester using real historical options data.
Runs the full layered architecture (L1 Regime → L1.5 Microstructure → L1.75 Timing → L2 Sectors → L3 Strategies → Risk) against actual market data.

---

## Data Sources

### Priority 1 — Databento (have key)
- **What**: Full OPRA historical options chains — every strike, every expiration
- **Data**: Bid/ask quotes, volume, open interest, Greeks (delta, gamma, theta, vega)
- **Also**: SPY, VIX, and 11 sector ETF equity OHLCV
- **Cost**: Pay-per-use, ~$0.01-0.05/GB. A 3-year SPY-only backtest is ~$5-20
- **Role**: Options chain data for strategy execution + equity data for timing indicators

### Priority 2 — ORATS (need $99/mo subscription)
- **What**: Historical IV rank, IV surfaces, HV forecasts
- **Data**: Daily IV rank per underlying, skew/term structure, `is_iv_overpriced()` signal
- **Cost**: $99/mo for API access
- **Role**: Real IV rank for gating pipeline (replaces rolling-window approximation)

### Priority 3 — FRED (have key, free)
- **What**: Economic/macro data
- **Data**: Treasury yields (2Y, 10Y), credit spreads (BAA-AAA), Fed funds rate
- **Cost**: Free
- **Role**: Yield curve spread + credit spread features for L1 regime detection

### Priority 4 — Finnhub (free tier)
- **What**: Economic calendar + earnings dates
- **Data**: FOMC dates, CPI releases, NFP, earnings announcements with expected move
- **Cost**: Free (60 calls/min)
- **Role**: Event avoidance — skip trades around high-impact events (matches `event_calendar.py`)

### Priority 5 — Unusual Whales (optional, $48/mo)
- **What**: Historical institutional options flow
- **Data**: Large block trades, dark pool levels, sector flow, market tide
- **Cost**: $48/mo
- **Role**: Real flow sentiment for L1.5 (currently approximated from put/call volume ratio)
- **Note**: Add later if A/B testing shows flow gate adds significant value

### Priority 6 — SpotGamma (optional, $299/mo)
- **What**: Historical dealer gamma exposure
- **Data**: GEX (gamma exposure), DEX (delta exposure), key gamma levels
- **Cost**: $299/mo
- **Role**: Real gamma regime classification for L1.5
- **Note**: Expensive. OI-based proxy may be sufficient for backtesting. Save for live trading.

---

## Architecture

```
src/backtesting/
├── local_backtester.py       # Main engine — event loop over daily bars
├── data_loader.py            # Fetches + caches data from all sources
├── options_pricer.py         # Marks positions to market using historical chains
├── backtrader_engine.py      # (existing, will be replaced)
├── walk_forward.py           # (existing, wired into new engine)
├── performance_analytics.py  # (existing, used for final report)
└── indicator_validation.py   # (existing, A/B tests each indicator)
```

### data_loader.py
- Downloads and caches all historical data to local parquet files
- Databento: SPY OHLCV, VIX, sector ETFs, SPY option chains (EOD snapshots)
- ORATS: Daily IV rank, IV environment classification
- FRED: Yield spreads, credit spreads (daily)
- Finnhub: Earnings dates, economic calendar events
- Caches to `data/cache/backtest/` with date-stamped parquet files
- Only re-downloads data not already cached (cost optimization for Databento)

### local_backtester.py — Main Engine
```
for each trading day in [start_date, end_date]:

    1. MORNING ANALYSIS (9:31 AM equivalent)
       ├── L1: Regime Detection
       │   ├── Compute SPY 21d returns, realized vol
       │   ├── Read VIX level
       │   ├── Read FRED yield/credit spreads
       │   └── Classify: Bull / Volatile / Bear / Recovery
       │
       ├── L1.5: Microstructure
       │   ├── Read ORATS IV rank (real data)
       │   ├── Compute flow proxy from Databento put/call volume
       │   ├── Estimate gamma regime from Databento OI distribution
       │   └── Synthesize: IV environment + flow direction + gamma regime
       │
       ├── L1.75: Timing
       │   ├── Update TTM Squeeze from SPY OHLC
       │   ├── Update ADX/Volume filter
       │   └── Generate squeeze/fire/momentum signals
       │
       ├── L2: Sector Rotation
       │   ├── Compute 63d momentum for 11 sector ETFs
       │   ├── Compute 21d realized vol
       │   └── Score with regime-adaptive weights
       │
       └── Risk: Drawdown Check
           ├── Update peak equity
           └── Check circuit breakers (15%/25%/35%)

    2. ENTRY EVALUATION
       ├── Get SPY option chain for this date from Databento
       ├── Check Finnhub: skip if FOMC/CPI/NFP/earnings today
       ├── Select strategies for current regime
       ├── For each strategy:
       │   ├── Run unified gating pipeline (all layers)
       │   ├── Kelly-VIX position sizing
       │   ├── Select strikes from actual chain (bid/ask available)
       │   ├── Execute at historical bid/ask (realistic fills)
       │   └── Register trade with entry price, DTE, targets
       │
       └── Respect limits: max 12 positions, 80% portfolio heat, 8 daily trades

    3. EXIT MANAGEMENT
       ├── For each open trade:
       │   ├── Mark to market from today's option chain
       │   ├── Check profit target (40-50% of max)
       │   ├── Check stop loss (30-50% of max)
       │   └── Check DTE guard (3d for Bucket A, 14d for Bucket B)
       └── Close expired/triggered positions at historical bid/ask

    4. END OF DAY
       ├── Record equity curve point
       ├── Log regime, VIX, positions, P&L
       └── Store daily metrics
```

### options_pricer.py
- Looks up actual option prices from Databento historical chains
- For mark-to-market: finds the same strike/expiration in today's chain
- Falls back to Black-Scholes interpolation if exact contract not in snapshot
- Accounts for bid/ask spread: entries at ask (buys) / bid (sells)

---

## Strategy Execution with Real Data

Each strategy selects strikes from the actual Databento option chain:

| Strategy | Strike Selection | Entry Price |
|----------|-----------------|-------------|
| Bull Call Spread | ATM call + 3% OTM call | Long at ask, short at bid |
| Bull Put Spread | 3% OTM short put + protective long put | Short at bid, long at ask |
| Iron Condor | 2% OTM short strangle + 5pt wings | Net credit from bid/ask |
| Bear Put Spread | ATM put + 3% OTM short put | Long at ask, short at bid |
| ATM Straddle | ATM call + ATM put | Both at ask |
| Value Call Spread | ATM call + $5 OTM call | Long at ask, short at bid |

---

## Output

### Performance Report (from existing PerformanceAnalytics)
- Total return, annualized return, annualized volatility
- Sharpe ratio, Sortino ratio, Calmar ratio
- Max drawdown, win rate, profit factor
- Monthly consistency, profitable months

### Additional Backtest Output
- Equity curve (daily)
- Trade log with entry/exit prices, P&L per trade
- Regime timeline (which regime was active each day)
- Strategy breakdown (win rate, avg P&L, count per strategy)
- Gating statistics (how many trades filtered by each gate)
- Walk-forward validation results (36mo train / 6mo test)
- A/B indicator validation (each indicator's incremental value)

### Visualization
- Equity curve with regime shading
- Drawdown chart
- Monthly returns heatmap
- Strategy P&L distribution
- Gate filter funnel (how many signals → how many trades)

---

## Cost Estimate (3-year backtest: 2022-2025)

| Source | One-time | Monthly | Notes |
|--------|----------|---------|-------|
| Databento | ~$5-20 | $0 | Pay per query, cached locally |
| ORATS | $0 | $99 | Cancel after downloading history |
| FRED | $0 | $0 | Free, have key |
| Finnhub | $0 | $0 | Free tier sufficient |
| **Total** | **~$5-20** | **$99** | Can cancel ORATS after 1 month |

---

## Implementation Order

1. **data_loader.py** — Download + cache all historical data
2. **options_pricer.py** — Mark-to-market from historical chains
3. **local_backtester.py** — Main event loop with full pipeline
4. Wire into existing `walk_forward.py` and `performance_analytics.py`
5. Wire into existing `indicator_validation.py` for A/B testing
6. Run backtest, generate report
7. Iterate on strategy parameters based on results
