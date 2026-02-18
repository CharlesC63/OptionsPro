# OptionsPro — System Status Report v3.3
**Generated: 2026-02-12 | Backtest Period: 2022-12-01 → 2025-12-31 | Capital: $100,000**

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│  L1: REGIME DETECTION (market-level, SPY-based)             │
│  Full KMRF: KAMA(10) + MSR(2-state) + Random Forest(5-state)│
│  Fallback: Rule-based KMRF (4-state) when RF conf < 0.40   │
├─────────────────────────────────────────────────────────────┤
│  L1.5: MICROSTRUCTURE (per-underlying)                      │
│  IV rank proxy (VIX percentile) • Flow (UW) • Gamma (SG)   │
├─────────────────────────────────────────────────────────────┤
│  L1.75: TIMING (SPY-based, shared across underlyings)       │
│  TTM Squeeze Pro • ADX/Volume Filter • Timing Orchestrator  │
├─────────────────────────────────────────────────────────────┤
│  L2: SECTOR ALLOCATION                                      │
│  Factor scorer (momentum/value/quality/low-vol)             │
│  Hardcoded tickers bypass sector rank gate (always rank 1)  │
├─────────────────────────────────────────────────────────────┤
│  L3: STRATEGY EXECUTION                                     │
│  15 strategies (7 Bucket A, 8 Bucket B)                     │
│  Unified gating: BaseStrategy.should_enter()                │
│  Strategy-adaptive exit management                          │
├─────────────────────────────────────────────────────────────┤
│  RISK: Kelly-VIX sizing • Drawdown monitor • Circuit breakers│
│  IWM relative strength filter • Dead zone theta fallback    │
└─────────────────────────────────────────────────────────────┘
```

### Daily Processing Pipeline (`_process_day`)
```
Phase 1: Morning Analysis
  → Regime detection (Full KMRF → 5-state or rule-based → 4-state)
  → TTM Squeeze + ADX/Volume (SPY-based)
  → VIX read, sector scores, event calendar, drawdown check

Phase 2: Exit Management
  → Strategy-adaptive exits (BCS time-weighted, RR trailing, LEAPS wide, etc.)
  → Universal profit target, DTE guard

Phase 3: Entry Evaluation
  → IWM relative strength filter (20-day return vs SPY, skip if >2% behind)
  → For each of 8 hardcoded underlyings:
    → Per-underlying position limit check (max 3)
    → Microstructure signals (IV rank, flow, gamma)
    → Regime → strategy routing
    → Skip list filter (iron_condors, wide_iron_condors, bull_put_spreads, diagonals, gamma_scalping, bear_put_diagonals)
    → Timing orchestrator gate
    → ML feature compute (if ml_mode != off)
    → Kelly-VIX position sizing
    → Portfolio heat check
    → Order generation + fill at historical bid/ask

Phase 3.5: Dead Zone Theta Fallback
  → If 5+ consecutive days with zero trades & non-Bear regime
  → Deploy conservative bull_put_spread on SPY at 50% normal size

Phase 4: End of Day
  → Mark-to-market all open positions
  → Update equity curve
```

---

## 2. Current Performance (v3.3)

### Headline Metrics
| Metric | Value |
|---|---|
| **Total Return** | +225.3% ($100K → $325.3K) |
| **Annualized Return** | 47.0% |
| **Annualized Volatility** | 26.9% |
| **Sharpe Ratio** | 1.56 |
| **Sortino Ratio** | 2.67 |
| **Calmar Ratio** | 2.11 |
| **Max Drawdown** | 22.2% |
| **Win Rate** | 50.1% (1,723W / 1,713L) |
| **Profit Factor** | 1.34 |
| **Total Trades** | 3,436 |
| **Monthly Consistency** | 62.2% |

### Version History
| Version | Return | Sharpe | Sortino | Max DD | Trades | Key Change |
|---|---|---|---|---|---|---|
| v1.0 SPY-only | +37.4% | 0.46 | — | 17.8% | 853 | Baseline |
| v2.0 KMRF + multi | +112.2% | 1.08 | — | 21.8% | 1,372 | 4-state KMRF, QQQ/IWM |
| v2.2 Round 2 | +117.3% | 1.08 | — | 21.6% | 944 | Gate optimization |
| v3.0 Full KMRF | +117.7% | 1.22 | 1.85 | 16.9% | 1,405 | 5-state RF + hybrid |
| v3.1 + Mag 5 | +213.4% | 1.53 | 2.65 | 16.3% | 2,115 | AAPL/MSFT/NVDA/META/GOOGL |
| v3.2 Baseline | +224.8% | 1.58 | 2.50 | 19.5% | 3,158 | Extended underlyings |
| **v3.3 Current** | **+225.3%** | **1.56** | **2.67** | **22.2%** | **3,436** | Adaptive exits, IWM filter |

---

## 3. Strategy Breakdown

### Active Strategies (v3.3)
| Strategy | Bucket | Trades | Win % | Total P&L | Avg P&L | % of P&L |
|---|---|---|---|---|---|---|
| **leaps_momentum** | B | 400 | 66.2% | $162,555 | $406 | **72.1%** |
| **bull_call_spreads** | A | 966 | 50.0% | $31,922 | $33 | 14.2% |
| **risk_reversals** | A | 1,623 | 49.2% | $28,987 | $18 | 12.9% |
| **atm_straddles** | B | 18 | 55.6% | $3,702 | $206 | 1.6% |
| **bear_put_spreads** | A | 416 | 38.5% | $386 | $1 | 0.2% |
| **short_premium** | A | 1 | 100% | $32 | $32 | 0.0% |
| **bull_put_spreads** | A | 3 | 66.7% | -$19 | -$6 | 0.0% |
| **value_call_spreads** | B | 9 | 44.4% | -$546 | -$61 | -0.2% |

### Skipped Strategies (disabled in backtester `_SKIP` set)
| Strategy | Reason |
|---|---|
| `iron_condors` | 16.8% WR — short puts hammered in Bear_Mild; triggers circuit breakers |
| `wide_iron_condors` | 0% WR — no edge found |
| `bull_put_spreads` | Net negative despite credit filter — structural R/R issue |
| `diagonals` | Requires active management (short leg rolling) |
| `gamma_scalping` | Requires active management (delta rebalancing) |
| `bear_put_diagonals` | Requires active management (short leg rolling) |

### Per-Underlying Breakdown
| Underlying | Trades | Win % | P&L | Avg P&L | Notes |
|---|---|---|---|---|---|
| **META** | 306 | 58.8% | $70,175 | $229 | Highest P&L, best WR |
| **QQQ** | 475 | 53.7% | $52,178 | $110 | Strong via LEAPS |
| **MSFT** | 591 | 53.0% | $46,397 | $78 | Most consistent |
| **AAPL** | 559 | 48.5% | $22,232 | $40 | |
| **NVDA** | 490 | 54.1% | $18,179 | $37 | |
| **SPY** | 460 | 40.7% | $7,121 | $15 | Lowest WR of all |
| **IWM** | 373 | 41.8% | $6,496 | $17 | Filtered by RS gate |
| **GOOGL** | 182 | 52.7% | $4,241 | $23 | Fewest trades |

**Excluded underlyings**: TSLA (-$10.5K), AMZN (-$2.4K) — net losers, removed in v3.1.

---

## 4. Regime Detection

### Full KMRF Configuration
```yaml
active_detector: full_kmrf
kama_period: 10          # Kaufman Adaptive MA period
kama_fast: 2             # Fast EMA constant
kama_slow: 30            # Slow EMA constant
kama_er_flat_threshold: 0.10   # ER below this → Sideways
rf_n_estimators: 220     # Random Forest trees
rf_max_depth: 13
rf_class_weight: balanced
training_lookback_years: 2
min_training_samples: 400
```

### Hybrid Confidence Logic
- RF confidence ≥ 0.40 → use Full KMRF 5-state prediction
- RF confidence < 0.40 → fall back to rule-based KMRF 4-state
- **Observed**: RF confidence averages ~0.43 during Bull (barely above threshold)

### Regime Distribution (772 trading days)
| Regime | Days | % | Strategies Routed |
|---|---|---|---|
| **Bull** | 549 | 71.1% | bull_call_spreads, risk_reversals, leaps_momentum, diagonals |
| **Bear_Mild** | 163 | 21.1% | short_premium, risk_reversals, bear_put_spreads, value_call_spreads |
| **Bear** | 18 | 2.3% | bear_put_spreads, vix_call_spreads, protective_puts, bear_put_diagonals |
| **Bull_Volatile** | 15 | 1.9% | bull_call_spreads, risk_reversals, leaps_momentum |
| **Recovery** | 14 | 1.8% | risk_reversals, short_premium, atm_straddles, value_call_spreads |
| **Sideways** | 10 | 1.3% | iron_condors, short_premium, atm_straddles, wide_iron_condors |
| **Volatile** | 3 | 0.4% | iron_condors, gamma_scalping, wide_iron_condors |

### Known Regime Issues
- **Bear_Mild over-prediction**: RF trained on 2019-2022 data (includes 2022 bear), over-predicts Bear_Mild in 2023-2025 bull market
- **Low confidence**: Bull regime often predicted at 0.43 confidence → just above 0.40 fallback threshold
- **KAMA direction lookback**: Uses 10-day (was 5) to reduce micro-pullback sensitivity

---

## 5. Entry Gating Pipeline

### Gate Filter Funnel (v3.3)
| Strategy | Signals | Passed | Pass % | Primary Rejection Reasons |
|---|---|---|---|---|
| risk_reversals | 2,494 | 1,623 | 65.1% | High IV rank |
| bull_call_spreads | 1,767 | 966 | 54.7% | High IV rank for debit spreads |
| leaps_momentum | 1,415 | 400 | 28.3% | ADX < 20, flow alignment, trend direction |
| short_premium | 941 | 14 | 1.5% | ADX > max (20), IV rank < min (50) |
| bear_put_spreads | 864 | 416 | 48.1% | IV rank too expensive |
| value_call_spreads | 776 | 10 | 1.3% | Confidence < 0.70 minimum |
| atm_straddles | 141 | 18 | 12.8% | IV rank too high, ADX constraints |
| protective_puts | 96 | 17 | 17.7% | IV rank too expensive |
| vix_call_spreads | 96 | 0 | 0.0% | Confidence < 0.65 minimum |

### Unified Gating Pipeline (`BaseStrategy.should_enter`)
```
1. Regime check → strategy allowed in current regime?
2. IV rank gate → debit strategies: IV rank < 30; credit strategies: IV rank > 50
3. Flow alignment → directional alignment ≥ 0.50
4. Timing orchestrator:
   - TTM Squeeze state check (prefer squeeze fire for directional)
   - ADX minimum (15-25 depending on strategy)
   - Confidence minimum (0.55-0.70 depending on strategy)
5. Sector rank gate → hardcoded tickers bypass (rank=1)
6. Event calendar → skip high-impact days
```

---

## 6. Exit Management (v3.3 Adaptive)

### Strategy-Specific Exit Rules

**Bull Call Spreads** — Time-adaptive
| Phase | Time % | Stop Loss | Trailing | Profit Take |
|---|---|---|---|---|
| Early | 0-40% | -60% × VIX mult | — | — |
| Mid | 40-70% | -35% × VIX mult | 60% of peak | — |
| Late | 70-100% | -25% × VIX mult | — | 15%+ |

**Risk Reversals** — Trailing giveback
- Trailing: exit when gave back >55% of peak P&L
- Hard floor: exit when P&L < -1.5× entry cost
- Fallback: VIX-adjusted stop loss

**LEAPS Momentum** — Wide stop + gradual trailing
- Stop: -65% of risk (widened from default -50%)
- Trailing: activates after +25% profit, floor at 30% of peak

**ATM Straddles** — Early profit-taking
- Take profit at 30%+ if less than 50% time elapsed
- Standard VIX-adjusted stop otherwise

**Default (all others)** — VIX-adjusted stop + trailing lock
- Trailing: Bucket A, peak at 70% of profit target → floor at 40% of peak
- Stop: loss_pct × VIX multiplier (1.0 / 1.2 / 1.4 for VIX < 25/35/35+)
- DTE guard: exit at 3 DTE (Bucket A) or 14 DTE (Bucket B)

### VIX Stop Multiplier
| VIX Range | Multiplier | Effect |
|---|---|---|
| < 25 | 1.0× | Normal stops |
| 25-35 | 1.2× | 20% wider stops |
| > 35 | 1.4× | 40% wider stops |

---

## 7. Position Sizing & Risk

### Kelly-VIX Sizing
```yaml
fraction: 0.50           # Half-Kelly
min_edge: 0.05
max_position_pct: 0.10   # 10% max per hardcoded trade
max_position_pct_dynamic: 0.04  # 4% max per dynamic stock

vix_scaling:
  VIX < 15:  1.0×
  VIX 15-25: 0.75×
  VIX 25-35: 0.50×
  VIX > 35:  0.25×
```

### Position Limits
```yaml
max_positions: 20         # Portfolio-wide
max_per_underlying: 3     # Per ticker (hardcoded)
max_per_underlying_dynamic: 2  # Per ticker (dynamic)
portfolio_heat: 0.80      # Max 80% capital deployed
max_daily_trades: 8
```

### Drawdown Circuit Breakers
| Level | Threshold | Action |
|---|---|---|
| Warning | -15% | Reduce position sizes 50% |
| Critical | -25% | Close all Bucket A, halt entries |
| Ruin | -35% | Liquidate everything |

---

## 8. Data Sources & Costs

### Backtesting Data
| Source | Data | Cost | Status |
|---|---|---|---|
| **Databento** | SPY OPRA option chains | Paid (cached) | Working — 10yr TTL cache |
| **yfinance** | QQQ/IWM/Mag5 OHLCV | Free | Working — synthetic B-S chains |
| **yfinance** | SPY/VIX extended training | Free | Working — cached as parquet |
| **FRED** | Yield spread, credit spread | Free (API key) | Working |
| **ORATS** | IV rank/surfaces | Paid | 401 Unauthorized — using VIX percentile proxy |
| **Finnhub** | Economic calendar | Paid | 403 Forbidden — events disabled |
| **Unusual Whales** | Options flow | Paid | Not configured |
| **SpotGamma** | Gamma exposure | Paid | Not configured |

### Cache Structure
```
data/cache/backtest/
├── bt_spy_ohlcv_{start}_{end}.parquet       # SPY OHLCV
├── bt_spy_chains_{start}_{end}.parquet      # Databento OPRA chains
├── bt_{ticker}_ohlcv_{start}_{end}.parquet  # QQQ/IWM/Mag5 OHLCV
├── bt_{ticker}_chains_{start}_{end}.parquet # Synthetic B-S chains
├── rf_training_{start}_{end}_spy.parquet    # RF training data (deterministic)
├── rf_training_{start}_{end}_vix.parquet
└── rf_training_{start}_{end}_macro.parquet
```

---

## 9. Active Optimizations (v3.3 Changes)

### 1. Adaptive Stop Losses ✅ ACTIVE
- **Impact**: BCS P&L $20.9K → $31.9K (+$11K), LEAPS $157K → $162.6K (+$5.6K)
- **Trade-off**: Max DD 19.5% → 22.2% (wider stops allow deeper intra-trade losses)
- **Net**: Sortino improved +0.17 (better downside risk ratio)

### 2. IWM Relative Strength Filter ✅ ACTIVE
- **Logic**: Skip IWM entries when 20-day return underperforms SPY by >2%
- **Impact**: IWM trades 538 → 373, capital redirected to stronger tickers
- **Net**: +$22K portfolio improvement from capital reallocation

### 3. Conviction-Weighted Position Sizing ❌ NO EFFECT
- **Logic**: Scale Kelly fraction by regime confidence (0.40→0.6×, 0.85→1.3×)
- **Result**: RF confidence is consistently ~0.43, making multiplier a constant ~0.64×
- **Reason**: Position sizing already at minimum (1-2 contracts), scaling has no practical effect
- **Status**: Code removed from pipeline

### 4. Dead Zone Theta Fallback ⚠️ NEGLIGIBLE
- **Logic**: Deploy conservative bull_put_spread on SPY after 5+ idle days
- **Result**: Only 3 trades triggered in 3 years, -$19 total
- **Reason**: 8 hardcoded tickers generate sufficient daily signals; 5-day idle streaks are rare
- **Status**: Code active but functionally inert

### 5. ML Entry Classifier ❌ FAILED (prior session)
- **Approach**: LightGBM on 35 features → P(profitable) for trade entry gating
- **Result**: 53.1% walk-forward accuracy (essentially random). ML-gated backtest lost $46K.
- **Reason**: Market-state features cannot predict individual trade outcomes — rule-based gates already capture the signal
- **Status**: Code exists (`src/ml/`), disabled (`ml_mode=off`)

---

## 10. Configuration Files

### File Inventory
| File | Purpose | Key Parameters |
|---|---|---|
| `config/regime_config.yaml` | Regime detector params | KAMA(10,2,30), RF(220 trees, depth 13), fallback < 0.40 |
| `config/strategy_config.yaml` | Strategy params + routing | Bucket A: 7-14 DTE, 40% PT, 2× SL. Bucket B: 30-60 DTE, 60% PT, 50% SL |
| `config/risk_config.yaml` | Position sizing + limits | Half-Kelly, 10% max, 20 positions, 80% heat |
| `config/timing_indicators_config.yaml` | TTM Squeeze + ADX | Squeeze(20, 2.0BB, 1.0/1.5/2.0KC), ADX(14, 20/25 thresholds) |
| `config/universe_config.yaml` | Dynamic scanner (unused) | For `--mode dynamic`, not active in hardcoded mode |

---

## 11. Code Structure

### Module Map (87 Python files)
```
src/
├── data/              (8 files)  API clients: Databento, ORATS, UW, FRED, Finnhub, SpotGamma
├── layer1_regime/     (4 files)  HMM, KMRF, Full KMRF, Regime Classifier
├── layer1_5_microstructure/ (5)  IV env, flow sentiment, gamma rules, orchestrator
├── layer1_75_timing/  (3 files)  TTM Squeeze, ADX/Volume, Timing Orchestrator
├── layer2_allocation/ (4 files)  Sector rotator, factor scorer, portfolio builder
├── layer3_execution/
│   ├── core/          (3 files)  Strategy selector, order manager, position tracker
│   └── strategies/    (15 files) Base + 7 Bucket A + 8 Bucket B
├── risk/              (4 files)  Kelly sizer, drawdown monitor, circuit breakers, Greeks
├── universe/          (2 files)  Universe manager, squeeze strategy router
├── ml/                (2 files)  Feature extractor, entry classifier (disabled)
├── backtesting/       (8 files)  Data loader (44K), local backtester (77K), pricer, analytics
└── utils/             (3 files)  Logging, notifications, database

scripts/               (4 files)  Universe builder, debug tools, classifier training
```

### Key Files by Size
| File | Size | Role |
|---|---|---|
| `src/backtesting/local_backtester.py` | 77K | Main event loop engine |
| `src/backtesting/data_loader.py` | 44K | Data download, caching, chain generation |
| `src/layer1_regime/full_kmrf_detector.py` | 22K | 5-state RF regime detector |
| `src/universe/universe_manager.py` | 14K | TTM Squeeze dynamic scanner |
| `src/backtesting/backtest_microstructure.py` | 11K | Historical microstructure adapter |
| `src/layer1_75_timing/timing_orchestrator.py` | 10K | Strategy-specific timing gates |
| `src/ml/entry_classifier.py` | 10K | LightGBM classifier (disabled) |

---

## 12. Known Issues & Limitations

### Data Limitations
1. **ORATS unavailable** (401) — IV rank uses VIX percentile proxy instead of actual per-stock IV rank
2. **Finnhub unavailable** (403) — Economic calendar events not gated; all days treated as non-event
3. **Unusual Whales not configured** — Flow sentiment signals are synthetic/default
4. **SpotGamma not configured** — Gamma exposure signals are synthetic/default
5. **Synthetic option chains** — QQQ/IWM/Mag5 use Black-Scholes synthetic chains (not real market data)

### Regime Detection
6. **RF Bear_Mild bias** — Trained on 2019-2022 data, over-predicts Bear_Mild in bull markets
7. **Low confidence problem** — RF confidence ~0.43 during Bull → conviction sizing is useless
8. **yfinance data drift** — Adjusted prices change daily (dividends) → RF training data must be cached as parquet for reproducibility

### Strategy Performance
9. **LEAPS concentration** — 72% of all P&L from one strategy (leaps_momentum). High risk if LEAPS stops working
10. **SPY weakest underlying** — 40.7% WR, $7.1K P&L across 460 trades. SPY signal quality is poor
11. **iron_condors disabled** — 16.8% WR in backtest. Sideways regime correctly identified but IV rank too low for premium selling
12. **bear_put_spreads barely profitable** — 38.5% WR, $386 P&L across 416 trades. Marginal edge

### Backtester Architecture
13. **Max DD regression** — v3.0 had 16.9% DD, v3.3 has 22.2% DD. Wider stops + more trades increase drawdown
14. **No intraday data** — All exits evaluated at daily close; gap risk not modeled
15. **No transaction costs** — Commissions and slippage not deducted
16. **No assignment risk** — Short options assumed to expire/close cleanly

---

## 13. Reproducibility

### To reproduce v3.3 results exactly:
```bash
# Requires: cached Databento SPY chains + cached RF training parquets
python run_backtest.py --start 2022-12-01 --end 2025-12-31 --capital 100000

# IMPORTANT: --start 2022-12-01 (NOT 2022-01-01)
# Starting 2022-01-01 includes 11 months of 2022 bear market
# the RF wasn't trained on → dramatically different regime detection
```

### To reproduce v3.2 baseline (no v3.3 optimizations):
Revert adaptive exits in `_check_exits()` to flat VIX-adjusted stop + trailing lock.
Remove IWM relative strength filter from `_process_day()`.

### Dependencies
```
statsmodels>=0.14.0
scikit-learn>=1.3.0
lightgbm>=4.0.0    # For ML classifier (currently disabled)
pandas, numpy, yfinance, fredapi, python-dotenv, pyyaml
```

---

## 14. Research Opportunities

### High-Confidence (Rule-Based Improvements)
1. **SPY signal quality** — 40.7% WR suggests SPY strategies are noise-trading. Consider: SPY-specific timing gates, or reducing SPY allocation
2. **bear_put_spreads optimization** — 38.5% WR, $386 across 416 trades. Tighten entry criteria or remove
3. **LEAPS diversification** — 72% P&L concentration is fragile. Develop secondary high-conviction strategy
4. **Per-underlying adaptive stops** — Currently strategy-level; per-ticker tuning could help (META vs GOOGL have very different volatility profiles)
5. **Regime transition detection** — Current system has no transition signal; adding momentum-of-confidence could anticipate regime shifts

### Medium-Confidence (Structural Changes)
6. **Real IV rank data** — Replacing VIX proxy with per-stock IV rank (ORATS) would fix the IV rank gate accuracy. Currently all stocks get the same IV rank → wrong gating
7. **Intraday exit checks** — Adding a mid-day mark-to-market would reduce gap risk for Bucket A positions
8. **Dynamic universe mode** — Infrastructure built (`src/universe/`) but untested in production. Potential alpha from ~800 stock daily scan
9. **Exit timing ML** — Supervised model predicting optimal exit timing (not entry) may have more signal than entry prediction

### Low-Confidence (Experimental)
10. **DQN exit agent** — Reinforcement learning for exit timing. High complexity, uncertain payoff
11. **Cross-asset signals** — Using bond/commodity/forex signals for regime detection
12. **Earnings-aware gating** — Blocking entries 3 days before earnings (requires working Finnhub API)
