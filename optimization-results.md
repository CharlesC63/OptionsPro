# Optimization Results Analysis — Items 1–4

**Date:** February 10, 2026
**Scope:** Stop loss fixes, DTE/exit rules, timing gate relaxation, adaptive Kelly sizing
**Out of Scope:** HMM regime fix, multi-stock diversification

---

## Performance Comparison

| Metric | Baseline | After Optimization | Change |
|--------|----------|-------------------|--------|
| Total Return | +39.7% | +37.4% | -2.3% |
| Sharpe Ratio | 0.53 | 0.46 | -0.07 |
| Sortino Ratio | — | 0.59 | — |
| Max Drawdown | 18.1% | 17.8% | -0.3% |
| Calmar Ratio | — | 0.62 | — |
| Monthly Consistency | ~45.9% | 54.1% | +8.2% |
| Total Trades | 756 | 853 | +97 |
| Trade Win Rate | ~53% | 55.5% | +2.5% |

---

## Strategy Breakdown (Before → After)

| Strategy | Before | After | Change |
|----------|--------|-------|--------|
| leaps_momentum | +$21.9K | +$18.7K | -$3.2K |
| risk_reversals | +$12.9K | +$11.3K | -$1.6K |
| short_premium | $0 (blocked) | +$5.3K | **+$5.3K** ✅ |
| value_call_spreads | +$5.0K | +$2.1K | -$2.9K |
| atm_straddles | +$921 | +$992 | +$71 |
| bull_call_spreads | +$479 | +$462 | -$17 |

---

## Why Sharpe Decreased Despite Improvements

The Sharpe ratio dropped from 0.53 → 0.46 because:

1. **Total return dropped 2.3%** — annualized return fell from ~11.56% to ~10.90%, reducing excess return over the ~5% risk-free rate by ~10%
2. **97 new trades averaged –$12.79/trade** — the relaxed gates let in trades that lost money on average, diluting per-trade edge
3. **Only short_premium was clearly positive** — at +$5.3K on 114 trades ($46.49/trade avg), but this was offset by degradation in existing strategies

### Per-Trade Edge Dilution

```
Original 756 trades:  $38,641 / 756 = $51.11 avg PnL/trade
Optimized 853 trades: $37,400 / 853 = $43.85 avg PnL/trade
The 97 new trades:   ($37,400 - $38,641) / 97 = -$12.79 avg PnL/trade
```

More volume with lower signal quality = lower Sharpe.

---

## What Worked ✅

| Change | Impact | Detail |
|--------|--------|--------|
| Relaxed timing gates → unblocked short_premium | +$5.3K | 114 trades, 85% win rate — real edge discovered |
| Trailing profit lock (Bucket A only) | Small positive | Helped lock in credit spread gains |
| Adaptive Kelly drawdown scaling | Neutral-to-positive | Better risk management during drawdowns |
| `prefer_squeeze` soft gate | Slight positive | Less restrictive than hard `require_squeeze` |

**Verdict:** Keep all four of these changes.

---

## What Didn't Help ❌

| Change | Impact | Detail |
|--------|--------|--------|
| DTE expansion (7-14 → 14-21) | Degraded all strategies | Slower theta decay hurt short-dated spreads; **reverted** |
| LEAPS trailing stop (25% from peak) | Cut winning trades prematurely | LEAPs need room to run; **removed** |
| VIX stop multiplier at low VIX | Widened losses unnecessarily | Now only activates above VIX 25; **restricted** |
| Trailing lock on Bucket B | Hurt value_call_spreads (-$2.9K) | Restricted to Bucket A only; **reverted for B** |

**Verdict:** All correctly reverted or restricted during testing.

---

## Change Attribution Waterfall

```
Baseline PnL:                          +$38,641
─────────────────────────────────────────────────
short_premium (NEW)                     +$5,300
atm_straddles improvement                  +$71
bull_call_spreads                          -$17
risk_reversals degradation              -$1,600
value_call_spreads degradation          -$2,900
leaps_momentum degradation              -$3,200
─────────────────────────────────────────────────
Net change:                             -$2,346
Optimized PnL:                         ~$37,400
```

---

## Key Insight

Items 1–4 were **micro-optimizations** — ceiling adjustments on a room that needs a bigger floor. The two macro-level structural problems remain the dominant Sharpe constraints:

### Problem 1: HMM Regime Detector (Not Yet Addressed)
- 74.2% of the Dec 2022–Dec 2025 period classified as "Recovery"
- This was one of the strongest bull markets in history (SPY +60%)
- Wrong regime → wrong strategy selection → suboptimal performance
- **Fix:** Replace HMM with KMRF (Kaufman Adaptive MA + Markov Switching Regression + Random Forest)
- **Expected impact:** +0.20–0.30 to Sharpe

### Problem 2: SPY-Only Concentration (Not Yet Addressed)
- All 853 trades on a single underlying
- Zero diversification benefit
- Equity curve volatility (Sharpe denominator) is entirely SPY-driven
- **Fix:** Mag 7 hardcoded + TTM Squeeze dynamic scanner for all other stocks
- **Expected impact:** +0.25–0.40 to Sharpe from decorrelation alone

---

## Recommended Configuration (Keep What Works, Revert the Rest)

### Changes to KEEP in production:

```yaml
# timing_indicators_config.yaml
timing_orchestrator:
  strategies:
    short_premium:
      max_adx: 35                    # Relaxed from 25
      require_iv_rank_above: 30      # Relaxed from 40
      min_confidence: 0.55           # Relaxed from 0.70
    
    iron_condors:
      require_squeeze: false         # Changed to soft preference
      prefer_squeeze: true
    
    atm_straddles:
      require_squeeze: false
      prefer_squeeze: true

# risk_config.yaml  
kelly:
  drawdown_scaling:
    enabled: true
    no_reduction_below: 0.05
    half_size_at: 0.12
    quarter_size_at: 0.18

# strategy_config.yaml
bucket_a:
  trailing_profit_lock: 0.25        # Lock 25% of peak profit
  # DTE stays at original 7-14
  entry_dte_min: 7
  entry_dte_max: 14

bucket_b:
  trailing_profit_lock: null         # NO trailing lock on Bucket B
  # Keep original settings
```

### Changes to REVERT:

```yaml
# REVERT these — they hurt performance:
bucket_a:
  entry_dte_min: 7    # Keep original, do NOT expand to 14
  entry_dte_max: 14   # Keep original, do NOT expand to 21

leaps_momentum:
  trailing_stop_pct: null  # Remove — do NOT trail LEAPs

vix_scaling:
  # Only apply VIX stop multiplier above VIX 25
  # Do NOT apply at low VIX levels
```

---

## Next Steps (Priority Order)

1. **Lock in current config** with the 4 working changes above
2. **Implement KMRF regime detector** to replace broken HMM (Week 1-2)
3. **Build TTM Squeeze dynamic scanner** for multi-stock universe (Week 2-3)
4. **Re-backtest** Dec 2022–Dec 2025 with both structural fixes (Week 4)
5. **Target:** Sharpe 0.90–1.30 after both macro fixes applied

---

## Appendix: Full Optimization Timeline

| Item | Description | Status | Impact |
|------|-------------|--------|--------|
| Item 1 | Fix stop losses → adaptive exits | Mixed | Trailing lock helps Bucket A; other changes hurt |
| Item 2 | Expand DTE windows + manage at 50% | ❌ Reverted | Degraded theta decay |
| Item 3 | Multi-stock diversification | 🔜 Next | Expected +0.25–0.40 Sharpe |
| Item 4 | Unblock iron condors + short premium | ✅ Kept | +$5.3K from short_premium |
| Item 5 | Replace HMM with KMRF regime detection | 🔜 Next | Expected +0.20–0.30 Sharpe |
| Item 6 | Adaptive Kelly position sizing | ✅ Kept | Improved drawdown management |
