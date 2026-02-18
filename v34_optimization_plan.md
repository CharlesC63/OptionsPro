# OPTIONS PRO v3.4 — COMPREHENSIVE OPTIMIZATION PLAN
## Resolving All 16 Known Issues from v3.3 Status Report

---

## EXECUTIVE SUMMARY

**Current State**: v3.3 — Sharpe 1.56 | +225.3% | Max DD 22.2% | 3,436 trades
**Target State**: v3.4 — Sharpe 1.8+ | +250%+ | Max DD <20% | Improved risk-adjusted returns
**Timeline**: 8 weeks
**Approach**: 16 issues organized into 7 workstreams, prioritized by Sharpe impact and confidence

---

## ISSUE INVENTORY & PRIORITY MATRIX

| # | Issue | Category | Sharpe Impact | Confidence | Week |
|---|-------|----------|---------------|------------|------|
| 1 | SPY 40.7% WR — noise trading | Strategy | +0.10–0.15 | HIGH | 1 |
| 2 | bearputspreads 38.5% WR — no edge | Strategy | +0.03–0.05 | HIGH | 1 |
| 3 | LEAPS 72% P&L concentration | Risk | +0.05–0.10 | MEDIUM | 2–3 |
| 4 | Max DD regressed 19.5% → 22.2% | Risk | +0.05–0.10 | HIGH | 2 |
| 5 | RF BearMild bias (trained on 2022) | Regime | +0.05–0.08 | MEDIUM | 3 |
| 6 | RF confidence stuck at 0.43 | Regime | +0.03–0.05 | MEDIUM | 3 |
| 7 | ORATS 401 — no real IV rank | Data | +0.08–0.15 | HIGH | 4 |
| 8 | Finnhub 403 — no earnings calendar | Data | +0.03–0.05 | HIGH | 4 |
| 9 | Unusual Whales — no flow data | Data | +0.03–0.05 | MEDIUM | 4 |
| 10 | SpotGamma — no gamma exposure | Data | +0.02–0.03 | LOW | 4 |
| 11 | Synthetic chains for non-SPY | Data | +0.05–0.08 | MEDIUM | 5 |
| 12 | No transaction costs in backtest | Backtest | Critical | HIGH | 1 |
| 13 | No intraday data — gap risk | Backtest | +0.02–0.03 | LOW | 6 |
| 14 | No assignment risk modeling | Backtest | +0.01–0.02 | LOW | 7 |
| 15 | Per-underlying adaptive stops | Strategy | +0.05–0.08 | MEDIUM | 5 |
| 16 | ironcondors disabled — 16.8% WR | Strategy | Neutral | LOW | 7 |

---

## WORKSTREAM 1: STRATEGY CLEANUP (Week 1)
### Fix SPY, Kill bearputspreads, Add Transaction Costs

#### 1.1 SPY Signal Quality Fix

**Problem**: SPY has 40.7% win rate across 460 trades — the worst of all 8 underlyings. At $15 avg P&L per trade, this is effectively noise-trading and drags Sharpe down.

**Root Cause Analysis**:
- SPY is the most efficient market — hardest to find edge
- The same regime/timing gates that work for individual stocks (META 58.8% WR, MSFT 53.0%) fail for SPY because SPY IS the market — regime detection is circular
- Bull call spreads on SPY are betting "SPY goes up in a bull market" — low alpha

**Solution: SPY-Specific Gating + Allocation Reduction**

```python
class SPYSpecificFilter:
    def should_trade_spy(self, strategy, market_data, regime):
        # Only allow SPY via LEAPS momentum (highest WR)
        # Block SPY from bull_call_spreads and risk_reversals
        if strategy in ['bullcallspreads', 'riskreversals']:
            return False  # SPY WR for these is ~35-40%

        # For LEAPS, require strong momentum confirmation
        if strategy == 'leapsmomentum':
            spy_20d = market_data['SPY'].pct_change(20).iloc[-1]
            spy_rsi = compute_rsi(market_data['SPY'], 14)
            if spy_20d < 0.02 or spy_rsi < 50:
                return False
            return True

        return True

    def spy_position_size_multiplier(self):
        return 0.60  # 60% of normal size for any SPY trade
```

**Config Change** (`strategy_config.yaml`):
```yaml
underlying_overrides:
  SPY:
    allowed_strategies: [leapsmomentum, atmstraddles]
    blocked_strategies: [bullcallspreads, riskreversals]
    position_size_multiplier: 0.60
    min_20d_momentum: 0.02
    min_rsi_14: 50
```

**Expected Impact**: Remove ~300 losing BCS/RR trades on SPY, save ~$5K–$8K, Sharpe +0.10–0.15

---

#### 1.2 bearputspreads Decision: REMOVE

**Problem**: 416 trades, 38.5% WR, $386 total P&L ($0.93/trade). After realistic commissions (~$1.30/contract x 4 legs = $5.20/trade), this strategy is NET NEGATIVE.

**Evidence**:
- $386 gross P&L / 416 trades = $0.93 avg P&L
- Estimated commissions: 416 x $5.20 = $2,163
- Net P&L after commissions: **-$1,777**

**Solution**: Add to SKIP_STRATEGIES set:

```python
SKIP_STRATEGIES = {
    'ironcondors', 'wideironcondors', 'bullputspreads',
    'diagonals', 'gammascalping', 'bearputdiagonals',
    'bearputspreads',  # NEW: 38.5% WR, net negative after commissions
}
```

**Config Change** (`strategy_config.yaml`):
```yaml
regime_strategies:
  Bear:
    bucket_a: [vixcallspreads]       # REMOVED bearputspreads
    bucket_b: [protectiveputs]
  BearMild:
    bucket_a: [riskreversals]        # REMOVED bearputspreads
    bucket_b: [valuecallspreads]
```

**Expected Impact**: Save ~$2K after commissions, remove 416 noise trades, Sharpe +0.03–0.05

---

#### 1.3 Transaction Cost Model

**Problem**: No commissions, slippage, or fees in backtest. Current +225.3% return is overstated.

```python
class TransactionCostModel:
    def __init__(self):
        self.commission_per_contract = 0.65  # Industry standard
        self.slippage_model = {
            'SPY': 0.01, 'QQQ': 0.02, 'IWM': 0.03,
            'AAPL': 0.03, 'MSFT': 0.03, 'NVDA': 0.04,
            'META': 0.04, 'GOOGL': 0.04,
        }

    def compute_cost(self, strategy, underlying, num_contracts=1):
        legs = {
            'bullcallspreads': 2, 'bearputspreads': 2,
            'riskreversals': 2, 'leapsmomentum': 1,
            'ironcondors': 4, 'atmstraddles': 2,
            'valuecallspreads': 2, 'shortpremium': 2,
            'protectiveputs': 1,
        }
        n_legs = legs.get(strategy, 2)
        commission = self.commission_per_contract * n_legs * num_contracts * 2
        slippage = self.slippage_model.get(underlying, 0.05) * 100 * n_legs * num_contracts * 2
        return commission + slippage
```

**Config Addition** (`risk_config.yaml`):
```yaml
transaction_costs:
  enabled: true
  commission_per_contract: 0.65
  default_slippage: 0.03
  include_in_backtest: true
```

**Expected Impact**: Reduces reported return by ~3–5% but makes all optimizations trustworthy.

---

## WORKSTREAM 2: DRAWDOWN CONTROL & LEAPS DIVERSIFICATION (Weeks 2–3)

#### 2.1 Max Drawdown Regression Fix

**Problem**: Max DD 19.5% → 22.2% due to wider stops + more trades. Approaching 25% critical breaker.

**Solution: Smooth Drawdown Throttle**

```python
class DrawdownThrottle:
    def __init__(self):
        self.levels = [
            (0.08, 0.90),  # 8% DD -> 90% allocation
            (0.12, 0.70),  # 12% DD -> 70% allocation (NEW)
            (0.15, 0.50),  # 15% DD -> 50% (existing warning)
            (0.18, 0.30),  # 18% DD -> 30% (NEW)
            (0.20, 0.15),  # 20% DD -> 15% (NEW)
            (0.25, 0.00),  # 25% DD -> halt (existing critical)
        ]

    def get_multiplier(self, current_dd):
        for threshold, mult in self.levels:
            if current_dd <= threshold:
                return mult
        return 0.0
```

**Config Change** (`risk_config.yaml`):
```yaml
drawdown:
  warning: 0.15
  critical: 0.25
  ruin: 0.35
  throttle:
    enabled: true
    levels:
      - {drawdown: 0.08, allocation: 0.90}
      - {drawdown: 0.12, allocation: 0.70}
      - {drawdown: 0.15, allocation: 0.50}
      - {drawdown: 0.18, allocation: 0.30}
      - {drawdown: 0.20, allocation: 0.15}
    throttle_order: [bucket_a, bucket_b]
```

**Expected Impact**: Cap max DD at ~18–20%, improve Calmar ratio

---

#### 2.2 LEAPS Concentration Risk Mitigation

**Problem**: LEAPS = 72.1% of ALL P&L ($162,555 of $225,300). Single strategy failure = system failure.

**Solution A — Hard Cap on LEAPS P&L Contribution**
```python
class LEAPSConcentrationGuard:
    def __init__(self, max_pnl_share=0.55):
        self.max_pnl_share = max_pnl_share

    def should_reduce_leaps(self, portfolio_state):
        total_pnl = sum(s['pnl'] for s in portfolio_state.strategy_pnl.values())
        leaps_pnl = portfolio_state.strategy_pnl.get('leapsmomentum', {}).get('pnl', 0)
        if total_pnl <= 0:
            return False
        return (leaps_pnl / total_pnl) > self.max_pnl_share
        # When True: reduce LEAPS sizing to 50%, redirect to other strategies
```

**Solution B — Develop ATM Straddles as Secondary Engine**

ATM straddles: 55.6% WR, $206 avg P&L on only 18 trades — starved for entries by overly strict gates.

```yaml
# CURRENT (too restrictive):
atmstraddles:
  require_squeeze: true
  max_adx: 20
  require_iv_rank_below: 40
  min_confidence: 0.70

# PROPOSED (relaxed):
atmstraddles:
  require_squeeze: false        # REMOVED
  max_adx: 25                   # RELAXED from 20
  require_iv_rank_below: 50     # RELAXED from 40
  min_confidence: 0.55          # RELAXED from 0.70
  min_rv_iv_ratio: 1.1          # NEW: RV > IV edge condition
  allowed_regimes: [Recovery, Sideways, BearMild, Bull]
```

**Solution C — Block SPY from Risk Reversals**

```python
RR_UNDERLYING_FILTER = {
    'META': True,   # 58.8% WR
    'QQQ': True,    # 53.7% WR
    'MSFT': True,   # 53.0% WR
    'GOOGL': True,  # 52.7% WR
    'NVDA': True,   # 54.1% WR
    'AAPL': True,   # 48.5% WR
    'SPY': False,   # 40.7% WR — BLOCK
    'IWM': True,    # 41.8% WR — RS filter handles
}
```

**Expected Impact**: LEAPS concentration 72% → ~55%, ATM straddles grow from 18 → 80+ trades

---

## WORKSTREAM 3: REGIME DETECTION FIXES (Week 3)

#### 3.1 RF BearMild Over-Prediction

**Problem**: RF trained on 2019–2022 over-predicts BearMild (21.1% of days) during bull market.

**Solution: Recency-Weighted Retraining**

```python
class RegimeRetrainingManager:
    def retrain(self, current_date, all_data):
        training_data = all_data[all_data.index <= current_date]
        days_ago = (current_date - training_data.index).days
        weights = np.exp(-days_ago / 365)  # 1-year half-life
        weights = weights / weights.sum()

        rf = RandomForestClassifier(
            n_estimators=220, max_depth=13,
            class_weight='balanced', random_state=42,
        )
        rf.fit(training_data[features], training_data['regime_label'],
               sample_weight=weights)
        return rf
```

#### 3.2 Fix Low RF Confidence — Merge to 4 States

5 states with limited data spreads probability too thin. Merge rare states:

```yaml
# CURRENT: 7 observed states (many with <20 days)
# Bull=549d, BearMild=163d, Bear=18d, BullVolatile=15d,
# Recovery=14d, Sideways=10d, Volatile=3d

# PROPOSED: 4 states
regime_states:
  Bull: [Bull, BullVolatile]       # 564 days
  BearMild: [BearMild]             # 163 days
  Bear: [Bear, Volatile]           # 21 days
  Recovery: [Recovery, Sideways]   # 24 days
```

#### 3.3 Confidence Calibration

```python
from sklearn.calibration import CalibratedClassifierCV

class ConfidenceCalibrator:
    def fit(self, rf_model, X_val, y_val):
        self.calibrator = CalibratedClassifierCV(
            rf_model, method='isotonic', cv='prefit'
        )
        self.calibrator.fit(X_val, y_val)

    def predict_calibrated(self, X):
        probs = self.calibrator.predict_proba(X)
        predicted_class = np.argmax(probs, axis=1)
        confidence = np.max(probs, axis=1)
        return predicted_class, confidence
```

**Config Change** (`regime_config.yaml`):
```yaml
retraining:
  frequency_days: 30
  recency_weighting:
    enabled: true
    half_life_days: 365
  confidence_calibration:
    enabled: true
    method: isotonic
  n_states: 4                   # Reduced from 5
  rollback_threshold: 0.05
```

**Expected Impact**: RF confidence 0.43 → 0.55+, BearMild days 21% → <15%

---

## WORKSTREAM 4: DATA SOURCE FIXES (Week 4)

#### 4.1 ORATS IV Rank — Fix 401

**Priority: HIGHEST DATA FIX**. Per-stock IV rank determines debit/credit strategy gating.

**Action Items**:
1. Check API key format — ORATS uses `?token=XXX` not Bearer auth
2. Check subscription tier — need Core+ for historical IV data
3. If unfixable: build IV rank from per-stock ATM IV history (252-day lookback)

```python
class IVRankCalculator:
    def compute_from_chains(self, ticker, date, chain_history, lookback=252):
        atm_ivs = []
        for d in chain_history.tail(lookback).index:
            atm_iv = chain_history.loc[d, 'atm_iv']
            atm_ivs.append(atm_iv)

        current_iv = atm_ivs[-1]
        iv_rank = (current_iv - min(atm_ivs)) / (max(atm_ivs) - min(atm_ivs)) * 100
        return iv_rank
```

#### 4.2 Finnhub Earnings Calendar — Fix 403

**Fallback**: Use yfinance earnings_dates if Finnhub remains broken:

```python
class EarningsCalendar:
    def get_next_earnings(self, ticker, current_date):
        # Primary: Finnhub
        # Fallback: yfinance
        try:
            import yfinance as yf
            tk = yf.Ticker(ticker)
            dates = tk.get_earnings_dates(limit=4)
            future = dates.index[dates.index >= pd.Timestamp(current_date)]
            if len(future) > 0:
                return future[0]
        except:
            pass
        return None

    def is_blackout(self, ticker, current_date, blackout_days=3):
        if ticker in ['SPY', 'QQQ', 'IWM']:
            return False
        next_earn = self.get_next_earnings(ticker, current_date)
        if next_earn:
            days_to = (next_earn - pd.Timestamp(current_date)).days
            return 0 <= days_to <= blackout_days
        return False
```

**Config Addition** (`timing_indicators_config.yaml`):
```yaml
earnings_calendar:
  enabled: true
  blackout_days_before: 3
  recovery_days_after: 1
  etf_exempt: [SPY, QQQ, IWM]
  primary_source: finnhub
  fallback_source: yfinance
```

#### 4.3 Unusual Whales + SpotGamma

```yaml
# Configure when API keys available
unusual_whales:
  api_key: ${UW_API_KEY}
  cache_ttl: 300
  fallback_if_unavailable: true

spotgamma:
  api_key: ${SG_API_KEY}
  cache_ttl: 3600
  required_for: [ironcondors, wideironcondors]
```

---

## WORKSTREAM 5: PER-UNDERLYING STOPS & SYNTHETIC CHAINS (Week 5)

#### 5.1 Per-Underlying Volatility-Adjusted Stops

**Problem**: META (IV ~35%) and GOOGL (IV ~25%) use same stop thresholds.

```python
class PerUnderlyingStopCalibrator:
    def compute_stop_multiplier(self, ticker, market_data, lookback=60):
        rv = market_data[ticker].pct_change().tail(lookback).std() * (252**0.5)
        spy_rv = market_data['SPY'].pct_change().tail(lookback).std() * (252**0.5)
        vol_ratio = rv / spy_rv
        return max(0.80, min(1.50, vol_ratio))

    def adjusted_stop(self, base_stop_pct, ticker, market_data):
        mult = self.compute_stop_multiplier(ticker, market_data)
        return base_stop_pct * mult
    # Example: SPY mult=1.0 -> -40%, NVDA mult=1.4 -> -56%
```

**Config Addition** (`strategy_config.yaml`):
```yaml
per_underlying_stops:
  enabled: true
  lookback_days: 60
  baseline: SPY
  clamp: {min: 0.80, max: 1.50}
  overrides:
    NVDA: 1.40
    META: 1.35
```

#### 5.2 Improved Synthetic Chains

Add IV skew curve and bid-ask spread model to B-S synthetic chains:

```python
class ImprovedSyntheticChainGenerator:
    def generate_chain(self, ticker, spot, dte, iv_atm):
        strikes = self._generate_strikes(spot, dte, n_strikes=20)
        chain = []
        for strike in strikes:
            moneyness = np.log(strike / spot)
            skew_adj = -0.15 * moneyness
            strike_iv = iv_atm * (1 + skew_adj)
            strike_iv = max(0.05, strike_iv)

            call_price = self._bs_call(spot, strike, dte/365, strike_iv, 0.05)
            put_price = self._bs_put(spot, strike, dte/365, strike_iv, 0.05)

            # Bid-ask model: wider for OTM
            spread_pct = 0.02 + 0.10 * abs(moneyness)
            chain.append({
                'strike': strike, 'iv': strike_iv,
                'call_bid': call_price * (1 - spread_pct/2),
                'call_ask': call_price * (1 + spread_pct/2),
                'put_bid': put_price * (1 - spread_pct/2),
                'put_ask': put_price * (1 + spread_pct/2),
            })
        return pd.DataFrame(chain)
```

---

## WORKSTREAM 6: BACKTESTER IMPROVEMENTS (Week 6)

#### 6.1 Intraday Exit Approximation

Use daily high/low to check if stop was breached intraday:

```python
class IntradayExitApproximator:
    def check_intraday_stop(self, position, daily_bar):
        if position.is_long:
            worst_price = daily_bar['low']
        else:
            worst_price = daily_bar['high']

        worst_pnl = self._estimate_pnl_at_price(position, worst_price)
        if worst_pnl <= position.stop_loss_level:
            return {'triggered': True, 'exit_price': position.stop_loss_level}
        return {'triggered': False}
```

---

## WORKSTREAM 7: LOW-PRIORITY CLEANUP (Week 7)

#### 7.1 ironcondors Re-Enable Criteria

**Not fixing now.** Requires: real IV rank (ORATS), gamma exposure (SpotGamma), better Sideways detection. Re-enable when >35% WR in paper trading.

#### 7.2 Assignment Risk Warning

```python
def check_assignment_risk(position, underlying_price, dte):
    if dte <= 1 and position.has_short_leg:
        distance = abs(position.short_strike - underlying_price) / underlying_price
        if distance < 0.005:
            return 'ASSIGNMENT_WARNING'
    return None
```

---

## IMPLEMENTATION TIMELINE

```
WEEK 1:  WS1 — SPY filter, kill bearputspreads, add transaction costs
         Run backtest with costs -> establish TRUE v3.3 baseline

WEEK 2:  WS2a — Drawdown throttle (smooth ramp-down)
         WS2b — LEAPS concentration guard + ATM straddles gate relaxation

WEEK 3:  WS2c — Block SPY from RR
         WS3  — RF retraining (recency weights), merge to 4 states,
                confidence calibration

WEEK 4:  WS4 — Fix ORATS auth (or build IV rank from chains)
                Fix Finnhub (or yfinance fallback for earnings)
                Configure Unusual Whales if API key available

WEEK 5:  WS5 — Per-underlying stop calibration
                Improve synthetic chain quality

WEEK 6:  WS6 — Intraday exit approximation
                Full backtest with ALL changes -> v3.4 metrics

WEEK 7:  WS7 — Document ironcondors requirements, assignment risk
                Code cleanup + test suite

WEEK 8:  Final validation backtest, paper trading deployment
```

---

## EXPECTED v3.4 METRICS

| Metric | v3.3 | v3.4 Target | Change |
|--------|------|-------------|--------|
| **Sharpe Ratio** | 1.56 | 1.80+ | +0.24+ |
| **Total Return** | 225.3% | 250%+ | +25%+ |
| **Max Drawdown** | 22.2% | <20% | Improved |
| **Win Rate** | 50.1% | 52%+ | +2%+ |
| **LEAPS Concentration** | 72% | <55% | Diversified |
| **SPY Win Rate** | 40.7% | 55%+ (LEAPS only) | Filtered |
| **Transaction Costs** | None | ~3-5% drag | Realistic |
| **Trades** | 3,436 | ~2,800 | Fewer, higher quality |

---

## CONFIG CHANGE SUMMARY

| File | Changes |
|------|---------|
| `strategy_config.yaml` | SPY override, remove bearputspreads, relax ATM straddle gates, per-underlying stops, LEAPS cap |
| `risk_config.yaml` | Transaction costs, drawdown throttle, smooth ramp-down |
| `regime_config.yaml` | Merge to 4 states, recency weighting, confidence calibration |
| `timing_indicators_config.yaml` | Earnings calendar + blackout rules |

---

## VALIDATION CHECKLIST

Before deploying v3.4:

- [ ] v3.4 Sharpe >= 1.75 (with transaction costs)
- [ ] v3.4 Max DD <= 20%
- [ ] LEAPS P&L share < 60%
- [ ] SPY trades removed from BCS/RR (LEAPS only)
- [ ] bearputspreads disabled
- [ ] Transaction costs applied to all trades
- [ ] RF confidence > 0.50 during Bull (post-calibration)
- [ ] BearMild days < 15% (down from 21.1%)
- [ ] Earnings blackout active for single names
- [ ] Per-underlying stops differ by >5% between tickers
- [ ] No single day loss > 3%
- [ ] Backtest reproducible from cached parquets
