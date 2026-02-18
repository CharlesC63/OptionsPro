# REVISED IMPLEMENTATION PLAN v2.0
## Post-ML Entry Classifier Failure — Pivot to Exit Timing, Dead Zones & Position Sizing

---

## EXECUTIVE SUMMARY

| Metric | Rule-Based v3.2 | ML-Gated | Delta |
|--------|-----------------|----------|-------|
| **Return** | +224.8% | +178.7% | **-46.1%** |
| **Sharpe** | 1.53 | 1.49 | -0.04 |
| **Trades** | 3,158 | 1,212 | -1,946 |
| **Win Rate** | 50.9% | 58.2% | +7.3% |

**ML Entry Classifier Verdict**: FAILED. Market-state features cannot predict individual trade outcomes. P(win) ≈ 0.50 for 83% of candidates — pure noise.

**Revised Strategy**: Keep rule-based v3.2 gates permanently. Apply ML to **exit timing** (where signal exists in P&L trajectory), eliminate **dead zones** with theta fallback, and optimize **position sizing**.

**Target**: Sharpe 1.53 → 2.0+ via exit alpha, dead zone recovery, and loss reduction.

---

## PART 1: WHY THE ML ENTRY CLASSIFIER FAILED

### 1.1 The Fundamental Problem

The classifier was trained on market-state features (regime, VIX, squeeze, RSI, ADX) to predict whether individual trades would be profitable. This is a **category error**:

- **Market state describes the environment** — "it's bullish with a squeeze firing"
- **Trade outcome depends on path** — the specific sequence of price bars over the next 7 days
- **No feature set based on daily state can predict 7-day path-dependent outcomes** at >55% accuracy

The backtest proves this: the classifier's P(win) distribution is **0.49 ± 0.02** for ALL strategies, meaning zero discriminative power.

### 1.2 What the ML Destroyed

| Strategy | Trades Filtered | P&L Lost | Mechanism |
|----------|----------------|----------|-----------|
| Risk Reversals | 657 (62%) | -$18,884 | Volume-based edge killed |
| LEAPS Momentum | +11 added | -$15,839 | Filtered high-value entries |
| Bull Call Spreads | 277 (39%) | -$6,377 | Reduced compounding frequency |
| **Total** | **1,946** | **-$46,100** | **Over-conservative filtering** |

### 1.3 The Real Lesson

The existing rule-based gates (regime → strategy mapping, timing, microstructure) already capture the market-state signal optimally. Adding another layer of the same signal type creates over-filtering without improving selectivity.

**ML should be applied where:**
1. **Signal exists in the data** (P&L trajectory, Greeks evolution, time decay curves)
2. **Human rules are suboptimal** (exit timing, position sizing under uncertainty)
3. **Path-dependent decisions matter** (when to take profit, when to cut)

---

## PART 2: REVISED ARCHITECTURE

The key architectural change: **ML moves from entry gate to exit management and position sizing.**

```
KEEP UNCHANGED:
  Regime Detector → Strategy Selector → Rule-Based Gates → Entry

NEW ML APPLICATIONS:
  1. Exit Timing Agent (RL/DQN) — manages open positions
  2. Dead Zone Theta Fallback — activates during idle periods
  3. Adaptive Position Sizer — confidence-weighted allocation
  4. Trade-Specific Feature Scoring — IV surface + strike quality (future R&D)
```

```
┌─────────────────────────────────────────────────────┐
│                   REVISED PIPELINE                   │
│                                                      │
│  Market Data → Regime Detector → Rule-Based Gates    │
│                                    ↓                 │
│                      ┌─────── PASS ──────┐           │
│                      ↓                   ↓           │
│               Strategy Executor    Dead Zone Check   │
│                      ↓            (if FAIL + idle)   │
│              Exit Timing ML              ↓           │
│              (DQN Agent)          Theta Fallback     │
│               /    |    \         (Defensive IC/PCS) │
│           HOLD  PROFIT  STOP                         │
│                      ↓                               │
│              Adaptive Position Sizer                 │
│              (Confidence-Weighted)                   │
└─────────────────────────────────────────────────────┘
```

---

## PART 3: PRIORITY 1 — DEAD ZONE THETA FALLBACK (Weeks 1-3)

> **Confidence: HIGH** | **Sharpe Impact: +0.30 to +0.45** | **No ML Required**

### 3.1 Problem: 68+ Idle Days with Capital Sitting Flat

| Period | Duration | Capital Idle | Est. Theta Recovery |
|--------|----------|-------------|---------------------|
| May 17 – Jun 6, 2023 | 21 days | $123,607 | ~$4,200 |
| Jun 16 – Jun 26, 2023 | 10 days | $126,304 | ~$2,000 |
| Mar 10 – Mar 27, 2025 | 17 days | $240,332 | ~$6,800 |
| Apr 22 – May 12, 2025 | 20 days | $232,000 | ~$8,000 |
| **Total** | **68 days** | | **~$21,000** |

### 3.2 Implementation

```python
class ThetaFallbackManager:
    """
    Activates defensive theta-collection strategies when the primary
    system enters an idle period (no trades for N consecutive days).
    """
    def __init__(self, config):
        self.idle_threshold = 5        # Days with 0 new trades
        self.consecutive_idle = 0
        self.max_fallback_positions = 4
        self.max_capital_pct = 0.12    # Max 12% capital in fallback
        
    def check_and_deploy(self, portfolio_state, market_data):
        if portfolio_state.trades_today == 0:
            self.consecutive_idle += 1
        else:
            self.consecutive_idle = 0
            
        if self.consecutive_idle < self.idle_threshold:
            return []
            
        # ── Safety checks ──
        if market_data.vix > 30:
            return []  # Don't sell premium into panic
        if portfolio_state.equity < portfolio_state.peak * 0.85:
            return []  # Don't add risk during drawdowns
        if portfolio_state.drawdown_active:
            return []  # Respect circuit breakers
            
        candidates = []
        
        # Strategy 1: Defensive Iron Condors on SPY/QQQ
        if portfolio_state.fallback_positions < 2:
            candidates.append({
                'strategy': 'iron_condors_defensive',
                'underlying': 'SPY',
                'short_delta_call': 0.10,     # Very OTM (vs 0.16 normal)
                'short_delta_put': -0.10,
                'wing_width': 10,             # Wide wings
                'dte': 35,
                'size_pct': 0.03,             # 3% max (vs 5% normal)
                'profit_target': 0.50,        # Take 50% of max credit
                'stop_loss': 2.0,             # 2x credit received
            })
        
        # Strategy 2: Put Credit Spreads on SPY
        if portfolio_state.fallback_positions < 4:
            candidates.append({
                'strategy': 'put_credit_spreads_defensive',
                'underlying': 'SPY',
                'short_delta': -0.12,
                'width': 5,
                'dte': 28,
                'size_pct': 0.03,
                'profit_target': 0.50,
                'stop_loss': 2.0,
            })
            
        return candidates
```

### 3.3 Config Addition (`risk_config.yaml`)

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
  underlyings: [SPY, QQQ]        # High-liquidity only
  close_on_primary_resume: true   # Exit fallback when primary system re-engages
```

---

## PART 4: PRIORITY 2 — EXIT TIMING ML AGENT (Weeks 2-6)

> **Confidence: MEDIUM** | **Sharpe Impact: +0.20 to +0.30** | **ML Applied to Exits**

### 4.1 Why Exits Have Signal (But Entries Don't)

| Dimension | Entry Prediction | Exit Prediction |
|-----------|-----------------|-----------------|
| Question | "Will this trade profit?" | "Given current P&L, should I hold?" |
| Information | Single market snapshot | Full realized path so far |
| State space | 35 market features | 12 position-specific features |
| Decision points | 3,158 (one per trade) | ~15,000 (daily per trade) |
| Signal-to-noise | Very low (0.49-0.51) | Higher (P&L trajectory is informative) |

### 4.2 Current Exit Problems (from v3.2 backtest)

| Exit Type | % of Exits | Avg P&L | Problem |
|-----------|-----------|---------|---------|
| Stop loss (-40% to -97%) | ~35% | -$250+ | Too tight, triggers on noise |
| DTE guard (3d left) | ~45% | Variable | Leaves money on table or forces bad exits |
| Profit target | ~12% | +$200+ | Works well, but too rigid |
| Trailing lock | ~8% | +$100+ | Floor too tight, gives back winners |

### 4.3 DQN Exit Agent Architecture

```python
import torch
import torch.nn as nn

class ExitTimingDQN(nn.Module):
    """
    Deep Q-Network for optimal exit timing.
    Trained separately for each strategy type.
    """
    def __init__(self, state_dim=12, action_dim=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )
    
    def forward(self, state):
        return self.net(state)


class ExitTimingAgent:
    """
    State space: 12-dimensional vector per open position
    Action space: [HOLD, TAKE_PROFIT, PARTIAL_EXIT_50, FULL_STOP]
    Reward: Terminal P&L normalized by max risk
    """
    
    STATE_FEATURES = [
        'pnl_pct',                  # Current P&L / max risk (-1.0 to +∞)
        'pnl_peak_pct',             # Peak P&L / max risk
        'pnl_drawdown_from_peak',   # (Peak - Current) / Peak
        'time_elapsed_pct',         # Time used / total DTE at entry
        'dte_remaining',            # Days to expiration (normalized)
        'delta_current',            # Position delta
        'delta_vs_entry',           # Current delta / entry delta
        'theta_daily_pct',          # Daily theta burn / position value
        'vega_exposure',            # Vega × IV change since entry
        'underlying_return',        # Underlying % move since entry
        'vix_change',               # VIX change since entry
        'regime_changed',           # Boolean: regime flipped since entry
    ]
    
    ACTIONS = {
        0: 'HOLD',                  # Continue holding
        1: 'TAKE_PROFIT',          # Full exit at market
        2: 'PARTIAL_EXIT_50',      # Close 50% of position
        3: 'FULL_STOP',            # Emergency exit
    }
```

### 4.4 Training Data Construction

```python
def build_exit_training_data(closed_positions, daily_equity_curve):
    """
    For each of 3,158 completed trades, create a sequence of
    (state, action, reward) tuples at each daily timestep.
    
    This yields ~15,000 decision points (avg 5 days × 3,158 trades).
    
    The optimal action at each step is determined by HINDSIGHT:
    - If P&L peaks today and declines tomorrow → TAKE_PROFIT was optimal
    - If P&L is declining and never recovers → FULL_STOP was optimal
    - If P&L continues rising → HOLD was optimal
    """
    training_data = []
    
    for pos in closed_positions:
        daily_pnl = pos.daily_pnl_series  # [day0, day1, ..., dayN]
        future_max_pnl = np.maximum.accumulate(daily_pnl[::-1])[::-1]
        future_min_pnl = np.minimum.accumulate(daily_pnl[::-1])[::-1]
        
        for t in range(len(daily_pnl)):
            state = compute_state_vector(pos, t)
            
            # Optimal action determination (hindsight)
            remaining_upside = future_max_pnl[t] - daily_pnl[t]
            remaining_downside = daily_pnl[t] - future_min_pnl[t]
            
            if remaining_upside > remaining_downside * 1.5:
                optimal_action = 0  # HOLD — more upside ahead
            elif daily_pnl[t] > pos.max_risk * 0.2 and remaining_downside > daily_pnl[t] * 0.5:
                optimal_action = 1  # TAKE_PROFIT — peak approaching
            elif daily_pnl[t] < -pos.max_risk * 0.3 and remaining_upside < abs(daily_pnl[t]) * 0.3:
                optimal_action = 3  # FULL_STOP — won't recover
            elif daily_pnl[t] > 0 and remaining_downside > remaining_upside:
                optimal_action = 2  # PARTIAL_EXIT — lock some profit
            else:
                optimal_action = 0  # HOLD
            
            reward = daily_pnl[-1] / pos.max_risk  # Terminal P&L (normalized)
            training_data.append((state, optimal_action, reward))
    
    return training_data
```

### 4.5 Strategy-Specific Exit Policies

| Strategy | Exit Focus | Key Change |
|----------|-----------|------------|
| **Bull Call Spreads** (7 DTE) | Aggressive profit-taking after day 3; bounded max loss reduces stop urgency | Profit target: 40% → dynamic (30-60% based on time elapsed) |
| **Risk Reversals** (7 DTE) | Tight stops (asymmetric risk), wide profit targets | Cut at -30% (vs -50%); hold winners past +100% |
| **LEAPS Momentum** (60 DTE) | Patience on drawdowns, partial exits at -35% | Stop widened: -50% → -65%; partial at -35% |
| **ATM Straddles** (45 DTE) | Take profit on large moves early; don't fight theta late | Exit at +30% if <50% time elapsed |

### 4.6 Walk-Forward Validation Protocol

```python
# Train/Validate splits for DQN (time-based, no leakage):
FOLDS = [
    {'train': ('2022-12', '2023-11'), 'val': ('2023-12', '2024-02')},
    {'train': ('2022-12', '2024-02'), 'val': ('2024-03', '2024-05')},
    {'train': ('2022-12', '2024-05'), 'val': ('2024-06', '2024-08')},
    {'train': ('2022-12', '2024-08'), 'val': ('2024-09', '2024-11')},
    {'train': ('2022-12', '2024-11'), 'val': ('2024-12', '2025-02')},
    {'train': ('2022-12', '2025-02'), 'val': ('2025-03', '2025-05')},
    {'train': ('2022-12', '2025-05'), 'val': ('2025-06', '2025-08')},
    {'train': ('2022-12', '2025-08'), 'val': ('2025-09', '2025-12')},
]

# Metrics per fold:
METRICS = {
    'avg_pnl_dqn': float,          # Avg P&L with DQN exits
    'avg_pnl_baseline': float,     # Avg P&L with v3.2 exits
    'sharpe_delta': float,          # Sharpe improvement
    'premature_exits_reduced': int, # DTE guard exits avoided
    'stop_losses_avoided': int,     # Noise stops converted to holds
    'profit_captured_pct': float,   # % of theoretical max captured
}
```

### 4.7 Deployment Safeguards

```python
# Fallback: If DQN action disagrees with hard safety rails, safety wins
HARD_SAFETY_RAILS = {
    'max_loss_pct': -0.85,          # ALWAYS exit at -85% (no override)
    'min_dte': 1,                   # ALWAYS exit at 1 DTE
    'max_delta_multiplier': 3.0,    # ALWAYS exit if delta > 3x entry
}

def execute_exit_decision(dqn_action, position, safety_rails):
    # Safety rails are non-negotiable
    if position.pnl_pct < safety_rails['max_loss_pct']:
        return 'FULL_STOP'  # Override DQN
    if position.dte_remaining <= safety_rails['min_dte']:
        return 'TAKE_PROFIT' if position.pnl > 0 else 'FULL_STOP'
    
    # DQN decision within safety bounds
    return dqn_action
```

---

## PART 5: PRIORITY 3 — ADAPTIVE STOP LOSSES (Weeks 3-5)

> **Confidence: HIGH** | **Sharpe Impact: +0.10 to +0.20** | **Rule-Based, No ML**

### 5.1 Current Stop Loss Damage

Stops trigger at -40% to -97% of max risk. Many positions hit max loss BEFORE the stop triggers, meaning the stop just confirms an already-dead position. The -40% VIX-adjusted trigger is too tight for normal volatility fluctuations.

### 5.2 Time-Adaptive Stops for Bull Call Spreads

```python
class TimeAdaptiveStop:
    """
    Stop loss threshold varies by how much time has elapsed.
    Early in trade life: wide stops (let it develop).
    Late in trade life: tight stops (theta is dominant).
    """
    def __init__(self, entry_dte, max_risk):
        self.entry_dte = entry_dte
        self.max_risk = max_risk
        self.peak_pnl = 0
        
    def check(self, current_pnl, dte_remaining):
        self.peak_pnl = max(self.peak_pnl, current_pnl)
        time_pct = 1 - (dte_remaining / self.entry_dte)
        pnl_pct = current_pnl / self.max_risk
        
        # ── EARLY (0-40% time): Wide stop, let trade develop ──
        if time_pct < 0.40:
            if pnl_pct < -0.60:
                return 'PARTIAL_EXIT_50'    # Cut half, keep optionality
            return 'HOLD'
        
        # ── MID (40-70% time): Tighten based on trajectory ──
        elif time_pct < 0.70:
            if pnl_pct < -0.35:
                return 'FULL_EXIT'           # Down 35% at midpoint = cut
            if self.peak_pnl > 0 and current_pnl < self.peak_pnl * 0.60:
                return 'TAKE_PROFIT'         # Gave back 40% of peak
            return 'HOLD'
        
        # ── LATE (70%+ time): Aggressive — theta decay dominant ──
        else:
            if pnl_pct > 0.15:
                return 'TAKE_PROFIT'         # Any meaningful profit = take it
            if pnl_pct < -0.25:
                return 'FULL_EXIT'           # Cut quickly late in life
            return 'HOLD'                    # Let theta work
```

### 5.3 Delta-Based Stops for Risk Reversals

```python
class DeltaBasedStop:
    """
    Risk reversals have unlimited downside — stop based on delta explosion,
    not just P&L percentage.
    """
    def __init__(self, entry_delta):
        self.entry_delta = entry_delta
        self.peak_pnl = 0
        
    def check(self, current_delta, current_pnl):
        self.peak_pnl = max(self.peak_pnl, current_pnl)
        
        # Delta-based: exit if position risk has doubled
        if abs(current_delta) > 2.0 * abs(self.entry_delta):
            return 'FULL_EXIT'
        
        # Trailing intrinsic: gave back 55% of peak
        if self.peak_pnl > 0:
            give_back = (self.peak_pnl - current_pnl) / self.peak_pnl
            if give_back > 0.55:
                return 'TAKE_PROFIT'
        
        # Hard floor: down more than 1.5x entry cost
        if current_pnl < -1.5 * abs(self.entry_delta):
            return 'FULL_EXIT'
        
        return 'HOLD'
```

### 5.4 LEAPS: Widen Stops + Add Partial Exits

```yaml
# ── CURRENT (strategy_config.yaml) ──
leaps_momentum:
  stop_loss_pct: 0.50       # 50% of entry cost

# ── PROPOSED ──
leaps_momentum:
  stop_loss_pct: 0.65       # WIDENED: 65% of entry cost
  partial_exit:
    enabled: true
    threshold: -0.35         # Cut 50% of position at -35%
    size_pct: 0.50           # Close half
  trailing_lock:
    floor_pct: 0.30          # LOOSENED from ~40% → 30%
    activation: 0.25         # Activate after +25% profit
  
  # Justification:
  # - Avg LEAPS winner = $440/trade → needs room to breathe
  # - Many -50% stops recovered in subsequent weeks on 60-DTE trades
  # - Partial exit at -35% preserves optionality while reducing risk
```

### 5.5 Config Changes (`strategy_config.yaml`)

```yaml
exits:
  bull_call_spreads:
    mode: time_adaptive           # NEW (replaces fixed stop)
    early_partial_threshold: -0.60
    mid_stop_threshold: -0.35
    late_profit_threshold: 0.15
    peak_giveback_exit: 0.40
    
  risk_reversals:
    mode: delta_based              # NEW (replaces P&L-based stop)
    delta_breach_multiplier: 2.0
    trailing_giveback_pct: 0.55
    hard_floor_multiplier: 1.5
    
  leaps_momentum:
    mode: partial_with_wide_stop   # NEW
    stop_loss_pct: 0.65
    partial_exit_threshold: -0.35
    partial_exit_size: 0.50
    trailing_floor_pct: 0.30
    trailing_activation: 0.25
    
  atm_straddles:
    mode: time_adaptive
    early_profit_threshold: 0.30   # Take 30% profit if <50% time elapsed
    late_stop_threshold: -0.40
```

---

## PART 6: PRIORITY 4 — CONVICTION POSITION SIZING (Weeks 4-6)

> **Confidence: MEDIUM** | **Sharpe Impact: +0.05 to +0.15**

### 6.1 Concept

The ML entry classifier failed at binary yes/no decisions, but the regime confidence signal (0.40–0.85 observed range) IS useful for **sizing**. Don't filter trades — modulate their size.

### 6.2 Implementation

```python
class ConvictionSizer:
    """
    Replaces fixed Half-Kelly with dynamic sizing based on:
    1. Regime confidence (from HMM)
    2. VIX environment (from risk_config)
    3. Rolling strategy win rate (momentum)
    """
    def __init__(self, base_kelly=0.50):
        self.base_kelly = base_kelly
        self.strategy_history = defaultdict(list)  # Rolling win rates
        
    def compute_size(self, strategy, regime_conf, vix, portfolio_state):
        base = self.base_kelly
        
        # ── Factor 1: Regime confidence ──
        # Maps [0.40, 0.85] → [0.6, 1.3]
        regime_mult = 0.6 + (regime_conf - 0.40) * 1.56
        regime_mult = max(0.5, min(1.3, regime_mult))
        
        # ── Factor 2: VIX environment (existing from risk_config) ──
        if vix < 15:
            vix_mult = 1.0
        elif vix < 25:
            vix_mult = 0.75
        elif vix < 35:
            vix_mult = 0.50
        else:
            vix_mult = 0.25
        
        # ── Factor 3: Rolling win rate (last 20 trades) ──
        recent = self.strategy_history[strategy][-20:]
        if len(recent) >= 10:
            win_rate = sum(1 for p in recent if p > 0) / len(recent)
            if win_rate > 0.55:
                momentum_mult = 1.1   # Hot streak
            elif win_rate < 0.40:
                momentum_mult = 0.7   # Cold streak
            else:
                momentum_mult = 1.0
        else:
            momentum_mult = 1.0  # Not enough data
        
        # ── Combined ──
        final_kelly = base * regime_mult * vix_mult * momentum_mult
        
        # ── Safety clamps ──
        final_kelly = max(0.20, min(0.80, final_kelly))
        
        return final_kelly
    
    def record_trade(self, strategy, pnl):
        self.strategy_history[strategy].append(pnl)
```

### 6.3 Config Addition (`risk_config.yaml`)

```yaml
conviction_sizing:
  enabled: true
  base_kelly: 0.50
  regime_confidence:
    min_multiplier: 0.5          # At confidence 0.40
    max_multiplier: 1.3          # At confidence 0.85
  momentum:
    lookback_trades: 20
    hot_streak_threshold: 0.55    # Win rate > 55%
    hot_streak_multiplier: 1.1
    cold_streak_threshold: 0.40
    cold_streak_multiplier: 0.7
  clamp:
    min_kelly: 0.20
    max_kelly: 0.80
```

---

## PART 7: IWM CONDITIONAL FILTER (Week 3)

> **Confidence: HIGH** | **Sharpe Impact: +0.03 to +0.05** | **Simple Rule**

### 7.1 Problem

IWM (small caps) has 40.2% win rate in the backtest vs 51.5% for SPY and 58.8% for QQQ. Small caps underperform when they lack relative strength.

### 7.2 Implementation

```python
class IWMRelativeStrengthFilter:
    """
    Only allow IWM trades when small caps show relative strength vs SPY.
    """
    def should_trade_iwm(self, market_data):
        iwm_20d = market_data['IWM'].pct_change(20).iloc[-1]
        spy_20d = market_data['SPY'].pct_change(20).iloc[-1]
        
        relative_strength = iwm_20d - spy_20d
        
        # IWM must be within 2% of SPY 20-day performance
        return relative_strength > -0.02
```

### 7.3 Config Addition (`strategy_config.yaml`)

```yaml
underlying_filters:
  IWM:
    relative_strength:
      benchmark: SPY
      lookback_days: 20
      min_relative_return: -0.02
```

---

## PART 8: FUTURE R&D — TRADE-SPECIFIC FEATURES (Weeks 7-10)

> **Confidence: LOW** | **Sharpe Impact: +0.10 to +0.20** | **Research Phase**

### 8.1 Why Trade-Specific Features Are Different

The ML entry classifier failed because it used MARKET features to predict TRADE outcomes. The next attempt should use features that describe the **quality of the actual trade setup**:

```python
TRADE_SPECIFIC_FEATURES = {
    # ── IV Surface Quality ──
    'iv_skew': float,               # Put IV vs Call IV at same delta
    'iv_term_structure_slope': float, # Near-term IV vs far-term IV
    'iv_rank_vs_underlying': float,  # IV high for THIS stock?
    'iv_vs_realized': float,        # Current IV / realized vol (edge proxy)
    
    # ── Strike Selection Quality ──
    'bid_ask_spread_pct': float,    # Liquidity of selected strikes
    'open_interest_ratio': float,   # OI at our strikes vs nearby
    'delta_precision': float,       # How close to target delta?
    'debit_vs_theoretical': float,  # Entry price / Black-Scholes fair value
    
    # ── Positioning Quality ──
    'distance_to_earnings': int,    # Days until next earnings
    'ex_dividend_risk': bool,       # Ex-div within DTE?
    'gamma_at_entry': float,        # Raw gamma exposure
    'theta_to_delta_ratio': float,  # Theta efficiency
}
```

### 8.2 Data Requirements

- **ORATS or similar** for IV surface data
- **Real bid-ask spreads** (not just midpoint pricing)
- **6+ months** of data collection before training
- This is RESEARCH — not deployment-ready

---

## IMPLEMENTATION TIMELINE

```
Week 1:    Dead Zone detector + Theta fallback strategies (rule-based)
Week 2:    DQN training pipeline — extract 15,000 daily decision points  
Week 3:    Adaptive stops (BCS time-weighted + RR delta-based) + IWM filter
Week 4:    Train DQN exit agents (one per strategy type)
Week 5:    Conviction position sizer + LEAPS stop widening
Week 6:    Walk-forward validation of ALL changes combined
Week 7:    Full integration backtest — measure combined Sharpe
Week 8:    Paper trading deployment + monitoring dashboard
Week 9-10: Begin trade-specific feature data collection (R&D phase)
```

---

## EXPECTED COMBINED IMPACT

| Optimization | Sharpe Δ | Confidence | Week |
|-------------|----------|------------|------|
| Dead Zone Theta Fallback | +0.30 to +0.45 | **HIGH** | 1-3 |
| Exit Timing ML (DQN) | +0.20 to +0.30 | Medium | 2-6 |
| Adaptive Stop Losses | +0.10 to +0.20 | **HIGH** | 3-5 |
| Conviction Position Sizing | +0.05 to +0.15 | Medium | 4-6 |
| IWM Relative Strength Filter | +0.03 to +0.05 | **HIGH** | 3 |
| Trade-Specific Features (R&D) | +0.10 to +0.20 | Low | 7-10 |
| **COMBINED** | **+0.78 to +1.35** | | **Sharpe 2.0-2.5** |

---

## KEY DECISIONS

### ✅ KEEP
- Rule-based v3.2 entry gates (regime → strategy mapping, timing, microstructure)
- TTM Squeeze as a rule-based timing indicator (not ML feature)
- VIX-adjusted position limits from `risk_config.yaml`
- Circuit breaker thresholds (15% warning, 25% critical, 35% ruin)

### ❌ REMOVE
- ML entry classifier (LightGBM/XGBoost entry gating)
- Any market-state → trade-outcome prediction model
- Hard microstructure rejection threshold (absorb into rule-based gate with regime-adaptive threshold)

### 🔄 MODIFY
- Stop losses: Fixed % → time-adaptive (BCS), delta-based (RR), wider + partial (LEAPS)
- Position sizing: Fixed Half-Kelly → conviction-weighted dynamic sizing
- Dead zones: No action → theta fallback strategies
- IWM: Always trade → conditional on relative strength

### 🆕 ADD
- DQN exit timing agent (trained per strategy type)
- Dead zone theta fallback manager
- Partial exit capability (50% position reduction)
- IWM relative strength filter
- Future: Trade-specific feature scoring (IV surface, bid-ask quality)
