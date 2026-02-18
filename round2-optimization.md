# Multi-Stock Backtest Optimization Analysis — Round 2

**Date:** February 10, 2026
**Scope:** Strategy-level P&L analysis after multi-stock expansion (SPY + QQQ + IWM)
**Period:** December 2022 – December 2025

---

## Performance Summary (Multi-Stock)

| Metric | SPY-Only (Baseline) | Multi-Stock (Current) | Change |
|--------|--------------------|-----------------------|--------|
| Total Return | +39.7% | +112.24% | +72.5% |
| Annualized Return | 11.56% | 27.84% | +16.3% |
| Annualized Volatility | 12.29% | 21.14% | +8.9% |
| Sharpe Ratio | 0.53 | 1.08 | +0.55 |
| Sortino Ratio | — | 1.63 | — |
| Calmar Ratio | — | 1.28 | — |
| Max Drawdown | 18.1% | 21.75% | +3.7% |
| Total Trades | 756 | 1,372 | +616 |
| Win Rate | 53% | 53.2% | +0.2% |
| Initial Capital | $100,000 | $100,000 | — |
| Final Equity | $139,700 | $212,238 | +$72,538 |

---

## Key Finding: Extreme P&L Concentration

LEAPs momentum generates **96% of all P&L** ($108K of $112K). Five strategies are net losers, dragging returns by **-$10,612**.

### Strategy P&L Breakdown

| Strategy | Trades | Win Rate | Total PnL | % of Total | Status |
|----------|--------|----------|-----------|------------|--------|
| leaps_momentum | ~120 | — | +$108,000 | 96.2% | ✅ Core driver |
| bull_call + RR + other | ~400+ | — | +$14,849 | 13.2% | ✅ Positive |
| short_premium | ~40 | — | -$1,197 | -1.1% | ⚠️ Fix IV filter |
| value_call_spreads | ~80 | — | -$1,556 | -1.4% | ⚠️ Tighten entry |
| bear_put_spreads | ~14 | 21% | -$1,762 | -1.6% | ❌ Disable |
| wide_iron_condors | 11 | 0% | -$2,613 | -2.3% | ❌ Disable |
| bull_put_spreads | 413 | 70.7% | -$3,483 | -3.1% | ❌ Fix or disable |

---

## Problem #1: Bull Put Spreads (Biggest Drag)

### The Math Is Broken

```
413 trades | 70.7% win rate | -$3,483 total PnL

Avg win:  $17    (291 winners × $17 = $4,947)
Avg loss: -$71   (122 losers × $71 = $8,662)

Loss-to-win ratio: 4.2:1
Breakeven WR needed: 80.7%
Actual WR: 70.7%
Shortfall: 10.0% below breakeven
```

The strategy is collecting tiny credits ($0.06–$0.30 per contract) on $5-wide spreads. When it wins, the max gain is the credit (~$17 avg). When it loses, the spread goes ITM and hits the stop at ~$71. This risk/reward is structurally unprofitable at 70.7% WR.

### Fix: Minimum Credit Filter + Credit-Based Stop

**Option A — Minimum Credit Filter (Recommended)**
- Reject any bull put spread collecting less than $0.30/contract
- Raises avg win from $17 → ~$30
- At 70.7% WR: Expected PnL = (0.707 × $30) - (0.293 × $71) = +$0.38/trade
- Over 413 trades: +$157 instead of -$3,483

**Option B — Tighter Stop Loss**
- Switch from risk-based stop to credit-multiple stop
- Stop at 1.5× credit received (not % of max risk)
- If credit = $0.40, stop at $0.60 total loss
- Reduces avg loss from $71 → ~$35
- At 70.7% WR: Expected PnL = (0.707 × $17) - (0.293 × $35) = +$1.74/trade

**Option C — Implement Both (Best)**
- Min credit $0.30 + stop at 1.5× credit
- Expected PnL = (0.707 × $30) - (0.293 × $45) = +$8.03/trade
- Filters out ~60% of current trades (only take ~165 high-quality ones)
- Projected PnL: 165 × $8.03 = +$1,325 (swing of +$4,808 vs current)

### Config Changes

```yaml
# strategy_config.yaml — bull_put_spreads
bull_put_spreads:
  enabled: true
  min_credit_per_contract: 0.30      # NEW — reject thin credits
  min_credit_to_width_ratio: 0.06    # NEW — min 6% of spread width
  stop_loss_type: "credit_multiple"  # NEW — stop based on credit, not risk
  stop_loss_credit_multiplier: 1.5   # Stop at 1.5x credit received
  max_loss_per_trade: 100            # Hard cap regardless of multiplier
  profit_target_pct: 50              # Take profit at 50% of max credit
```

---

## Problem #2: Wide Iron Condors (0% Win Rate)

11 trades, 0 winners, -$2,613. Average loss: -$238/trade.

**Root cause:** The iron_condors timing gate (`require_squeeze: true`) blocks standard iron condors entirely. Wide iron condors attempt to fill the gap but lack proper entry timing — they're opening in trending markets where one side always gets breached.

**Fix:** Disable immediately. Revisit only after:
1. Iron condors timing gate is unblocked (require_squeeze → prefer_squeeze)
2. Regime detector correctly identifies sideways/range-bound markets
3. IV rank filter ensures sufficient credit collection

```yaml
wide_iron_condors:
  enabled: false  # 0% WR, -$2,613 — no edge, disable
```

---

## Problem #3: Bear Put Spreads (21% Win Rate)

~14 trades, 21% win rate, -$1,762. Opened during "Bull" regime — fundamentally wrong direction.

**Root cause:** The regime detector classified periods as Bull, but bear put spreads were still being generated. Either the strategy router is ignoring regime, or there's a regime transition edge case where the bear signal fires late.

**Fix:** Disable until regime detector is replaced with KMRF.

```yaml
bear_put_spreads:
  enabled: false  # 21% WR in bull market — regime mismatch
```

---

## Problem #4: Value Call Spreads (-$1,556)

Moderate loser. Likely suffering from same entry timing issues as other spread strategies — entering without strong squeeze confirmation.

**Fix:** Tighten entry criteria:

```yaml
value_call_spreads:
  min_adx: 20                 # Was 15 — require stronger trend
  require_flow_alignment: true
  min_confidence: 0.70         # Was 0.65 — higher bar
  prefer_squeeze_fire: true    # Only enter on squeeze firing
  min_squeeze_bars: 8          # Must have been squeezed 8+ bars
```

---

## Problem #5: Short Premium (-$1,197)

Negative despite being unblocked in the last optimization round (where it was +$5.3K on SPY-only). The multi-stock expansion may have opened short premium on QQQ/IWM where conditions are different.

**Fix:** Restrict to high-IV environments:

```yaml
short_premium:
  require_iv_rank_above: 50    # Was 30 — higher IV threshold
  max_adx: 20                  # Was 35 — only in range-bound markets
  allowed_underlyings:         # NEW — restrict to liquid, wide markets
    - SPY
    - QQQ
  # Exclude IWM for short premium (smaller, more volatile)
```

---

## Problem #6: Iron Condors Still Blocked

The timing gate continues to show 0% pass rate. Even after changing `require_squeeze` to `prefer_squeeze`, iron condors never fire.

**Debug checklist:**
1. Confirm the config key matches exactly: `iron_condors` (not `iron_condor` singular)
2. Check if `require_iv_rank_above: 50` is too restrictive — IV rank on SPY rarely exceeds 50 in a bull market
3. Check if `max_adx: 25` blocks entry — ADX > 25 is common in trending markets
4. Lower `min_confidence: 0.75` → `0.60` to see if any signals pass

```yaml
iron_condors:
  enabled: true
  require_squeeze: false        # Soft preference, not hard gate
  prefer_squeeze: true
  squeeze_levels: ['low', 'mid', 'high']  # Accept any squeeze level
  max_adx: 30                   # Was 25 — slightly more permissive
  require_iv_rank_above: 35     # Was 50 — too restrictive in low-vol
  min_confidence: 0.60          # Was 0.75 — allow more signals through
  max_flow_directional: 0.8     # Was 0.7 — slightly more permissive
```

---

## Projected Impact

### Optimization Scenarios

| Scenario | Sharpe | Ann. Return | Ann. Vol | Action |
|----------|--------|-------------|----------|--------|
| **Current** | 1.08 | 27.8% | 21.1% | — |
| Disable 2 worst (WIC + BPS_bear) | ~1.15 | 28.9% | 21.1% | Instant |
| + Fix bull_put_spreads (min credit) | ~1.25 | 30.5% | 21.1% | Config change |
| + Kill remaining losers if unfixed | ~1.35 | 31.5% | 19.5% | Config change |
| + All fixes + vol reduction | **~1.55** | 34.0% | 17.5% | Full optimize |

### P&L Waterfall

```
Current PnL:                          +$112,238
─────────────────────────────────────────────────
Disable wide_iron_condors              +$2,613
Disable bear_put_spreads               +$1,762
Fix bull_put_spreads (min credit)      +$4,808
Fix value_call_spreads                 +$1,556
Fix short_premium                      +$1,197
─────────────────────────────────────────────────
Projected drag removal:               +$11,936
Projected PnL:                        ~$124,174
Projected total return:               ~124.2%
Projected annualized return:          ~30.6%
─────────────────────────────────────────────────
```

---

## Implementation Checklist

### Phase 1: Immediate (Zero Risk)
- [ ] Disable `wide_iron_condors` (`enabled: false`)
- [ ] Disable `bear_put_spreads` (`enabled: false`)
- [ ] Re-backtest → expect +$4,375 PnL improvement

### Phase 2: Bull Put Spread Fix
- [ ] Add `min_credit_per_contract: 0.30` to bull_put_spreads config
- [ ] Add `min_credit_to_width_ratio: 0.06`
- [ ] Switch stop to `credit_multiple` with 1.5x multiplier
- [ ] Re-backtest → expect BPS to go from -$3,483 to ~+$1,325

### Phase 3: Remaining Fixes
- [ ] Tighten `value_call_spreads` entry (min_adx: 20, min_confidence: 0.70)
- [ ] Raise `short_premium` IV rank threshold to 50, restrict to SPY/QQQ
- [ ] Debug `iron_condors` timing gate (check config key, lower thresholds)
- [ ] Re-backtest → expect Sharpe ~1.3–1.5

### Phase 4: Structural (Next Sprint)
- [ ] Replace HMM regime detector with KMRF
- [ ] Implement TTM Squeeze dynamic scanner for full stock universe
- [ ] Re-backtest → target Sharpe 1.5+

---

## Appendix: Progression Tracker

| Version | Date | Sharpe | Return | Key Change |
|---------|------|--------|--------|------------|
| v1.0 — SPY Only Baseline | Feb 10 | 0.53 | 39.7% | Original backtest |
| v1.1 — Items 1-4 Optimization | Feb 10 | 0.46 | 37.4% | Micro-optimizations (mostly hurt) |
| v2.0 — Multi-Stock (SPY+QQQ+IWM) | Feb 10 | 1.08 | 112.2% | Added QQQ + IWM |
| v2.1 — Disable Losers (projected) | — | ~1.25 | ~120% | Kill WIC, BPS_bear, fix BPS |
| v3.0 — KMRF + TTM Scanner (target) | — | ~1.55 | ~130%+ | Regime fix + full universe |
