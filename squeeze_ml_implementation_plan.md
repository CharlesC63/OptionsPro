# SQUEEZE ENTRY OPTIMIZATION: ML CLASSIFIER ARCHITECTURE & FULL IMPLEMENTATION PLAN
## Options Trading Bot — Sharpe 1.52 → 2.0+ Target

---

## EXECUTIVE SUMMARY

**Current State**: Sharpe 1.52 | 212% return | $100K→$312K (Dec 2022–Dec 2025)
**Target State**: Sharpe 2.0+ | Reduce dead zones, improve BCS win rate, add ML entry gating
**Key Finding**: The TTM Squeeze is already in the config but underutilized — 68% of BCS entries are rejected by microstructure/sector gates, yet many accepted entries still lose. An ML classifier trained on squeeze + momentum + regime features can replace hard-coded gates with a probabilistic entry decision, improving both entry quality and coverage.

---

## PHASE 0: DIAGNOSTIC BASELINE (Week 1)
### Establish Metrics Dashboard

#### 0.1 Extract Ground Truth Labels from Backtest
```python
# For every trade in backtest_results.json, label:
# - WIN: P&L > 0
# - LOSS: P&L <= 0
# - QUALITY_WIN: P&L > avg_win (i.e., strong winners)
# - QUALITY_LOSS: P&L < -avg_loss (i.e., large losers)
# Features to extract per trade:
#   entry_date, underlying, strategy, regime, confidence,
#   vix_at_entry, entry_price, dte, exit_reason, pnl
```

#### 0.2 Gate Rejection Audit
Current gate statistics (from backtest):
| Strategy | Passed | Failed | Fail Rate | Top Blocker |
|----------|--------|--------|-----------|-------------|
| Bull Call Spreads | 770 | 1,656 | 68.3% | Microstructure (1,073) |
| Risk Reversals | 1,068 | 1,758 | 62.2% | Microstructure (974) |
| LEAPS Momentum | 311 | 1,491 | 82.7% | Microstructure (852) |
| ATM Straddles | 16 | 658 | 97.6% | Microstructure (432) |
| Short Premium | 5 | 859 | 99.4% | Timing (571) |
| Value Call Spreads | 5 | 856 | 99.4% | Microstructure (436) |

**Key Insight**: Microstructure rejection alone blocks ~4,800 potential entries. The ML classifier should learn WHEN microstructure rejection is correct vs. when it's overly conservative.

#### 0.3 Dead Zone Root Cause
| Dead Zone | Dates | Duration | Equity Flat At | Cause |
|-----------|-------|----------|---------------|-------|
| DZ-1 | Aug 2 – Nov 7, 2024 | 67 trading days | ~$234K | All positions closed, no new entries |
| DZ-2 | Mar 1 – May 9, 2025 | 48 trading days | ~$239K | Same pattern |

**Root Cause**: When regime flips rapidly (Bull→Bear→Recovery) with low confidence, ALL gates fail simultaneously. No fallback theta strategy exists.

---

## PHASE 1: SQUEEZE ENTRY ML CLASSIFIER (Weeks 2-4)
### Architecture: Gradient Boosted Tree (XGBoost/LightGBM) → Binary Classification

#### 1.1 Why ML Classifier (Not Deep Learning)
- **Sample size**: ~2,117 trades is too small for transformers/LSTMs
- **Interpretability**: Feature importance maps directly to config changes
- **Speed**: <1ms inference, compatible with real-time entry decisions
- **Robustness**: Tree ensembles handle mixed feature types (categorical regime + continuous VIX)

#### 1.2 Feature Engineering

**Group A: TTM Squeeze Features** (from timing_indicators_config.yaml)
```python
features_squeeze = {
    'squeeze_active': bool,           # BB inside KC (any level)
    'squeeze_level': int,             # 0=none, 1=low, 2=mid, 3=high
    'squeeze_bars_count': int,        # How many bars in current squeeze
    'squeeze_fire': bool,             # Just released from squeeze
    'squeeze_momentum': float,        # Momentum oscillator value
    'squeeze_momentum_rising': bool,  # Momentum increasing
    'squeeze_momentum_cross_zero': int,  # Bars since zero cross
    'squeeze_to_fire_ratio': float,   # squeeze_bars / avg_fire_duration
}
```

**Group B: Regime & Macro Features** (from regime_config.yaml)
```python
features_regime = {
    'regime': str,                    # Bull/Bear/Recovery/Volatile/BearMild
    'regime_confidence': float,       # 0.6-0.8 from HMM
    'regime_days_in_current': int,    # Stability measure
    'regime_transitions_30d': int,    # Whipsaw count
    'vix_level': float,              # Current VIX
    'vix_percentile_30d': float,     # VIX rank vs recent history
    'vix_term_structure': float,     # VIX - VIX3M (contango/backwardation)
    'yield_spread_10y3m': float,     # From regime features
    'credit_spread_hy_ig': float,    # From regime features
}
```

**Group C: Price Action Features**
```python
features_price = {
    'adx': float,                    # Trend strength (from config: threshold 20)
    'adx_trend_direction': int,      # +DMI vs -DMI
    'rsi_14': float,                 # Overbought/oversold
    'price_vs_20sma': float,         # % above/below 20-day SMA
    'price_vs_50sma': float,         # % above/below 50-day SMA
    'realized_vol_10d': float,       # Short-term RV
    'realized_vol_21d': float,       # Medium-term RV (from regime features)
    'iv_rank': float,                # From ORATS IV rank
    'iv_percentile': float,          # 52-week IV percentile
    'volume_ratio': float,           # Today vol / 20-day avg (from config: 50% threshold)
}
```

**Group D: Strategy-Specific Features**
```python
features_strategy = {
    'strategy_type': str,            # bull_call, risk_rev, leaps, etc.
    'underlying': str,               # SPY, QQQ, AAPL, etc.
    'dte': int,                      # Days to expiration
    'spread_width_pct': float,       # Spread width / underlying price
    'debit_pct_of_max': float,       # Entry debit / max profit
    'sector_rank': int,              # From gate statistics (currently hard cutoff at 5)
    'portfolio_heat': float,         # Current capital deployed %
    'open_positions_count': int,     # Concentration risk
    'same_underlying_count': int,    # Already exposed to this ticker?
    'days_since_last_trade': int,    # Cooldown proxy
}
```

**Group E: Flow & Microstructure Features** (replacing hard gate)
```python
features_flow = {
    'flow_directional_score': float,  # -1 to +1 from Unusual Whales
    'flow_alignment': bool,           # Does flow agree with direction?
    'dark_pool_ratio': float,         # Institutional activity proxy
    'put_call_ratio': float,          # Sentiment
    'gamma_exposure': float,          # GEX for underlying
}
```

**Total Features**: ~35 engineered features per candidate entry

#### 1.3 Label Construction
```python
# Binary classification: Should we take this trade?
# Label = 1 (TAKE) if:
#   - Trade P&L > 0 (winner), OR
#   - Trade P&L > -0.3 * entry_cost (small loss, acceptable)
# Label = 0 (SKIP) if:
#   - Trade P&L < -0.3 * entry_cost (significant loser)
#
# Also include gate-rejected trades with estimated P&L from
# paper-trading the rejection (if underlying moved favorably = label 1)
```

#### 1.4 Model Architecture
```python
import lightgbm as lgb

model = lgb.LGBMClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,     # Prevent overfitting on 2K samples
    reg_alpha=0.1,            # L1 regularization
    reg_lambda=1.0,           # L2 regularization
    scale_pos_weight=1.0,     # Adjust if class imbalance
    random_state=42,
    class_weight='balanced',
)

# Walk-forward validation (NOT random split):
# Train: months 1-12, Validate: months 13-15, Test: months 16-18
# Roll forward by 3 months, retrain
```

#### 1.5 Integration with Existing Pipeline
```
CURRENT FLOW:
  Regime Detector → Strategy Selector → Hard Gates → Entry

NEW FLOW:
  Regime Detector → Strategy Selector → Feature Builder →
  ML Classifier (P(win) > threshold) → Soft Gates → Entry
                                              ↓
                              threshold = f(regime, vix)
                              Bull + Low VIX: 0.55 (more permissive)
                              Bear + High VIX: 0.70 (conservative)
```

#### 1.6 Confidence-Weighted Position Sizing
```python
# Replace fixed Kelly fraction with ML-confidence-weighted sizing:
def ml_position_size(base_size, ml_confidence, regime_confidence):
    # ml_confidence: P(win) from classifier (0.5-1.0)
    # regime_confidence: from HMM (0.6-0.8)

    combined_confidence = 0.6 * ml_confidence + 0.4 * regime_confidence

    # Scale: 0.5x at threshold, 1.5x at high confidence
    size_multiplier = 0.5 + (combined_confidence - 0.5) * 2.0
    size_multiplier = max(0.5, min(1.5, size_multiplier))

    return base_size * size_multiplier
```

---

## PHASE 2: DEAD ZONE ELIMINATION (Weeks 3-5)
### Fallback Theta Strategy Layer

#### 2.1 Dead Zone Detection
```python
class DeadZoneDetector:
    def __init__(self, idle_threshold_days=5):
        self.idle_threshold = idle_threshold_days
        self.days_since_last_entry = 0

    def check(self, daily_metrics):
        if daily_metrics['trades_today'] == 0:
            self.days_since_last_entry += 1
        else:
            self.days_since_last_entry = 0

        return self.days_since_last_entry >= self.idle_threshold
```

#### 2.2 Fallback Strategy: Defensive Theta Collection
When dead zone detected AND equity > 90% of peak:
```yaml
fallback_strategies:
  iron_condors_defensive:
    underlyings: [SPY, QQQ]          # High-liquidity only
    short_delta_call: 0.10            # Very OTM (vs 0.16 normal)
    short_delta_put: -0.10
    wing_width: 10                    # Wide wings
    dte: 30-45                        # Longer DTE for safety
    position_size: 0.03               # 3% max per position (vs 5% normal)
    profit_target: 0.50               # Take 50% of max credit
    stop_loss: 2.0x credit received
    max_concurrent: 2                 # Only 2 IC positions

  put_credit_spreads_defensive:
    underlyings: [SPY, QQQ]
    short_delta: -0.15
    width: 5
    dte: 21-35
    position_size: 0.03
    profit_target: 0.50
    stop_loss: 2.0x credit
    max_concurrent: 2

  # Requirements to activate:
  activation_rules:
    min_idle_days: 5
    max_vix: 30                       # Don't sell premium into panic
    min_regime_confidence: 0.55       # Must have some signal
    equity_above_peak_pct: 0.85       # Don't add risk during drawdowns
```

#### 2.3 Expected Impact
- **67 dead days in DZ-1** × estimated $200/day theta = ~$13,400
- **48 dead days in DZ-2** × estimated $200/day theta = ~$9,600
- **Total recovered**: ~$23,000 → +7.4% return, +0.3 Sharpe points

---

## PHASE 3: EXIT OPTIMIZATION (Weeks 4-6)
### Replace Hard Stops with Adaptive Exits

#### 3.1 Current Exit Problems
From backtest analysis:
- **Stop losses**: Bull call spreads stopped out at -40% to -97% of risk
  - 391 losing BCS trades averaging -$51 loss each
  - Many hit max loss (-90%+ of risk) before stop triggered
- **DTE guard**: 61% of exits are DTE-based (3d left), many leaving money on table
- **Trailing locks**: Working well (peak tracking), but floor too tight

#### 3.2 Time-Weighted Partial Exit (Bull Call Spreads)
```python
class AdaptiveExitManager:
    def check_exit(self, position):
        time_elapsed_pct = 1 - (position.dte_remaining / position.dte_at_entry)
        pnl_pct = position.current_pnl / position.max_risk

        # Phase 1: Early life (0-40% time elapsed)
        if time_elapsed_pct < 0.40:
            if pnl_pct < -0.50:  # Down 50%+ early = cut 50%
                return 'PARTIAL_EXIT_50'
            if pnl_pct > 0.60:   # Up 60%+ early = take profits
                return 'FULL_EXIT_PROFIT'

        # Phase 2: Mid-life (40-70% time elapsed)
        elif time_elapsed_pct < 0.70:
            if pnl_pct < -0.30:  # Down 30% at midpoint = exit
                return 'FULL_EXIT_STOP'
            if pnl_pct > 0.40:   # Hit profit target
                return 'FULL_EXIT_PROFIT'

        # Phase 3: Late life (70%+ time elapsed)
        else:
            if pnl_pct > 0.20:   # Any profit = take it
                return 'FULL_EXIT_PROFIT'
            # Let theta decay work, exit at DTE guard
            return 'HOLD'

        return 'HOLD'
```

#### 3.3 Delta-Based Stops for Risk Reversals
```python
def risk_reversal_exit(position, current_greeks, entry_greeks):
    # Exit when position delta exceeds 2x entry delta
    if abs(current_greeks.delta) > 2.0 * abs(entry_greeks.delta):
        return 'EXIT_DELTA_BREACH'

    # Trailing stop on intrinsic value (not P&L)
    if position.peak_intrinsic > 0:
        current_vs_peak = position.current_intrinsic / position.peak_intrinsic
        if current_vs_peak < 0.40:  # Given back 60% of peak
            return 'EXIT_TRAILING_INTRINSIC'

    return 'HOLD'
```

#### 3.4 LEAPS Momentum: Widen Stops
```yaml
# CURRENT (from strategy_config.yaml):
bucket_b:
  stop_loss_pct: 0.50    # 50% of entry cost

# PROPOSED:
bucket_b:
  stop_loss_pct: 0.60    # 60% of entry cost (more room)
  # Justification: avg LEAPS winner = $506, avg loser = ~$800
  # Wider stop converts some -50% losers into eventual winners
  # Backtest shows many LEAPS hit -50% then recovered
  trailing_lock_floor_pct: 0.35  # Lock 35% of peak (vs current ~40%)
```

---

## PHASE 4: UNIVERSE & GATE REFINEMENT (Weeks 5-7)

#### 4.1 IWM Conditional Filter
```python
class UnderlyingFilter:
    def should_trade_iwm(self, market_data):
        # Only trade IWM when small caps showing relative strength
        iwm_20d_return = market_data['IWM'].pct_change(20).iloc[-1]
        spy_20d_return = market_data['SPY'].pct_change(20).iloc[-1]

        relative_strength = iwm_20d_return - spy_20d_return

        # IWM must be within 2% of SPY performance
        return relative_strength > -0.02
```

**Expected Impact**: Remove ~150 losing IWM trades ($21/trade avg), save ~$3,150

#### 4.2 Sector Rank: Relative vs Absolute
```python
# CURRENT: Hard cutoff "Sector rank X too low ≤ 5"
# Blocks ~800 entries across all strategies

# PROPOSED: Percentile-based relative ranking
def sector_rank_filter(ticker, current_rank, historical_ranks_60d):
    percentile = stats.percentileofscore(historical_ranks_60d, current_rank)

    # Allow if ticker is in top 60% of its own historical distribution
    # (vs current absolute cutoff of rank > 5)
    return percentile >= 40  # More permissive
```

#### 4.3 Microstructure Gate: Regime-Adaptive Threshold
```python
# CURRENT: Single microstructure threshold blocks 4,800 entries

# PROPOSED: Threshold varies by regime confidence
def microstructure_gate(score, regime, regime_confidence, vix):
    base_threshold = 0.50

    if regime == 'Bull' and regime_confidence > 0.70:
        threshold = base_threshold * 0.80   # 20% more permissive
    elif regime == 'Bear':
        threshold = base_threshold * 1.20   # 20% more conservative
    elif vix < 16:
        threshold = base_threshold * 0.85   # Low vol = more permissive
    else:
        threshold = base_threshold

    return score >= threshold
```

#### 4.4 Earnings Avoidance (Single Names)
```python
EARNINGS_BLACKOUT_DAYS = 3  # Before earnings
EARNINGS_RECOVERY_DAYS = 1  # After earnings

def earnings_filter(ticker, trade_date, earnings_calendar):
    if ticker in ['SPY', 'QQQ', 'IWM']:
        return True  # ETFs don't have earnings

    next_earnings = earnings_calendar.get_next(ticker, trade_date)
    if next_earnings:
        days_to_earnings = (next_earnings - trade_date).days
        if 0 < days_to_earnings <= EARNINGS_BLACKOUT_DAYS:
            return False
    return True
```

---

## PHASE 5: ML CLASSIFIER TRAINING & VALIDATION (Weeks 6-8)

#### 5.1 Walk-Forward Backtest Protocol
```
Period 1: Train Dec 2022 – Nov 2023 → Validate Dec 2023 – Feb 2024
Period 2: Train Dec 2022 – Feb 2024 → Validate Mar 2024 – May 2024
Period 3: Train Dec 2022 – May 2024 → Validate Jun 2024 – Aug 2024
Period 4: Train Dec 2022 – Aug 2024 → Validate Sep 2024 – Nov 2024
Period 5: Train Dec 2022 – Nov 2024 → Validate Dec 2024 – Feb 2025
Period 6: Train Dec 2022 – Feb 2025 → Validate Mar 2025 – May 2025
Period 7: Train Dec 2022 – May 2025 → Validate Jun 2025 – Aug 2025
Period 8: Train Dec 2022 – Aug 2025 → Validate Sep 2025 – Dec 2025
```

#### 5.2 Metrics to Track Per Fold
```python
metrics_per_fold = {
    'accuracy': float,          # Basic accuracy
    'precision': float,         # Of trades taken, how many win?
    'recall': float,            # Of actual winners, how many did we catch?
    'f1_score': float,          # Harmonic mean
    'profit_factor': float,     # Sum(wins) / Sum(losses)
    'sharpe_delta': float,      # Sharpe WITH classifier - Sharpe WITHOUT
    'trades_taken_pct': float,  # Coverage (don't want <20%)
    'avg_pnl_taken': float,     # Avg P&L of trades classifier accepted
    'avg_pnl_rejected': float,  # Avg P&L of trades classifier rejected (should be negative)
    'feature_importance': dict,  # Top 10 features per fold
}
```

#### 5.3 Overfitting Guardrails
```python
# 1. Feature importance stability
#    If a feature is in top-10 for <50% of folds, remove it
#
# 2. Minimum coverage requirement
#    Classifier must ACCEPT >= 40% of candidate trades
#    (prevents degenerate model that rejects everything)
#
# 3. Out-of-sample Sharpe must improve
#    If OOS Sharpe < baseline Sharpe for any fold, investigate
#
# 4. Ensemble disagreement check
#    Train 3 models (LightGBM, XGBoost, CatBoost)
#    Only take trade if 2/3 agree (majority vote)
```

#### 5.4 Online Retraining Schedule
```yaml
retraining:
  frequency: monthly            # Retrain on 1st of each month
  min_new_samples: 50           # Need 50+ new trades to retrain
  validation_window: 60_days    # Last 60 days as validation
  rollback_threshold: 0.10      # If new model Sharpe < old - 0.10, keep old
  feature_drift_check: true     # Alert if feature distributions shift >2σ
```

---

## PHASE 6: INTEGRATION & DEPLOYMENT (Weeks 8-10)

#### 6.1 System Architecture
```
┌─────────────────────────────────────────────────────┐
│                   ENTRY PIPELINE                     │
│                                                      │
│  Market Data → Feature Builder → ML Classifier       │
│                     ↓                ↓               │
│              [35 features]    [P(win), confidence]   │
│                                      ↓               │
│                          Threshold Router            │
│                         /       |        \           │
│                    ACCEPT    MARGINAL    REJECT      │
│                   (>0.65)   (0.55-0.65)  (<0.55)    │
│                      ↓         ↓           ↓        │
│                  Full Size  Half Size   No Trade     │
│                      ↓         ↓                     │
│              Strategy Executor (existing)             │
│                      ↓                               │
│              Adaptive Exit Manager (new)              │
│                      ↓                               │
│              Dead Zone Detector → Fallback Theta      │
└─────────────────────────────────────────────────────┘
```

#### 6.2 Config Changes Required

**timing_indicators_config.yaml** — Add ML classifier section:
```yaml
ml_classifier:
  enabled: true
  model_path: "models/entry_classifier_latest.pkl"
  threshold_bull: 0.55
  threshold_recovery: 0.60
  threshold_bear: 0.70
  threshold_volatile: 0.65
  marginal_band: 0.10           # MARGINAL = threshold ± 0.05
  marginal_size_pct: 0.50       # Half size for marginal entries
  min_coverage_pct: 0.40        # Alert if accepting < 40%
  ensemble_voting: true         # Use 3-model majority vote
  log_all_decisions: true
```

**risk_config.yaml** — Add dead zone fallback:
```yaml
dead_zone:
  enabled: true
  idle_threshold_days: 5
  fallback_strategies:
    - iron_condors_defensive
    - put_credit_spreads_defensive
  max_fallback_positions: 4
  max_fallback_capital_pct: 0.12
  max_vix_for_fallback: 30
  min_equity_vs_peak_pct: 0.85
```

**strategy_config.yaml** — Update exit logic:
```yaml
exits:
  bull_call_spreads:
    mode: adaptive_time_weighted  # NEW (vs hard stop)
    early_cut_threshold: -0.50    # Cut 50% if down 50% in first 40% of life
    mid_stop_threshold: -0.30     # Full exit if down 30% at midpoint
    late_profit_threshold: 0.20   # Take any profit after 70% time elapsed

  risk_reversals:
    mode: delta_based             # NEW (vs P&L based)
    delta_breach_multiplier: 2.0  # Exit if delta > 2x entry
    trailing_intrinsic_floor: 0.40

  leaps_momentum:
    stop_loss_pct: 0.60           # WIDENED from 0.50
    trailing_lock_floor_pct: 0.35 # LOOSENED from 0.40
```

---

## IMPLEMENTATION TIMELINE

```
Week 1:  Phase 0 — Extract trade labels, audit gates, establish baseline
Week 2:  Phase 1.1-1.3 — Feature engineering, label construction
Week 3:  Phase 1.4-1.5 — Train initial classifier, integrate pipeline
         Phase 2.1 — Build dead zone detector
Week 4:  Phase 2.2-2.3 — Build fallback theta strategies
         Phase 3.1-3.2 — Implement adaptive exits for BCS
Week 5:  Phase 3.3-3.4 — Delta-based exits, LEAPS stop widening
         Phase 4.1 — IWM conditional filter
Week 6:  Phase 4.2-4.4 — Gate refinement, earnings avoidance
         Phase 5.1-5.2 — Walk-forward validation begins
Week 7:  Phase 5.3-5.4 — Overfitting checks, ensemble training
Week 8:  Phase 6.1-6.2 — Full integration, config updates
Week 9:  Full backtest with all changes, compare to baseline
Week 10: Paper trading deployment, monitoring dashboard
```

---

## EXPECTED IMPACT SUMMARY

| Optimization | Sharpe Impact | Return Impact | Implementation |
|-------------|--------------|---------------|----------------|
| ML Entry Classifier | +0.2 to +0.3 | +15-25% better entry quality | Phase 1 & 5 |
| Dead Zone Elimination | +0.3 to +0.5 | +$23K recovered theta | Phase 2 |
| Adaptive BCS Exits | +0.10 to +0.15 | Reduce BCS losses by 20% | Phase 3 |
| LEAPS Stop Widening | +0.05 to +0.10 | Save ~15 premature stops | Phase 3 |
| IWM Filter | +0.05 | Save ~$3K in IWM losses | Phase 4 |
| Gate Relaxation (Bull) | +0.10 to +0.20 | 20-30% more entries in Bull | Phase 4 |
| Earnings Avoidance | +0.05 | Prevent 5-10 earnings blowups | Phase 4 |
| **COMBINED ESTIMATE** | **+0.85 to +1.3** | **Target: Sharpe 2.0-2.5** | **10 weeks** |

---

## ANSWER: SHOULD THE SQUEEZE ML CLASSIFIER BE COMBINED WITH THE FULL PLAN?

**YES — and it should be the CENTERPIECE.** Here's why:

1. **The squeeze is already configured but underutilized**: `timing_indicators_config.yaml` has TTM Squeeze parameters (BB multiplier 2.0, KC multipliers 1.0/1.5/2.0, momentum thresholds ±0.5) but only uses them as hard pass/fail gates. The ML classifier REPLACES these binary gates with continuous probability scores.

2. **Squeeze features are the strongest entry predictors**: The squeeze state (active/fired/momentum direction) combined with ADX and volume creates a 3-factor entry signal that captures both the "coiling" phase and the breakout. This is exactly what the classifier should learn.

3. **The classifier solves the microstructure gate problem**: 4,800 entries were blocked by microstructure rejection. Rather than removing the gate, the ML classifier SUBSUMES it — learning when microstructure rejection correctly prevents losses vs. when it blocks winners.

4. **It enables regime-adaptive entry quality**: Instead of one-size-fits-all gates, the classifier naturally adjusts its threshold by regime, VIX level, and squeeze state — precisely what the dead zone analysis shows is needed.

5. **The classifier feeds directly into position sizing**: High P(win) from the classifier → larger position size → compounds the improvement from better entries.

**The squeeze ML classifier is not a separate optimization — it IS the optimization framework that enables all the other improvements to work together coherently.**
