# OptionsPro Live Bot — Post-Audit Remediation Gameplan

> **Audit Date:** February 16, 2026  
> **Audit Result:** 23 confirmed bugs (6 Critical, 7 High, 7 Medium, 3 Low), 0 false positives  
> **Verdict:** Bot is NOT safe for live execution. `main.py` is an incomplete prototype.  
> **Goal:** Bring the live bot to production parity with `local_backtester.py` quality.

---

## Executive Summary

The live bot (`main.py`) has fundamental execution bugs that would cause **total loss on every trade** (C1), **naked short options** (C3), **ghost positions** (C2), and **wildly wrong strike selection** (C4). The backtester is well-engineered; the live entrypoint was never finished. This gameplan prioritizes fixes by blast radius and dependency order across 4 phases.

---

## Phase 0: IMMEDIATE — Kill Switch & Freeze (Day 0)

**Objective:** Ensure no live capital is at risk while fixes are implemented.

| # | Action | Owner | Definition of Done |
|---|--------|-------|--------------------|
| 0.1 | **Disable live trading immediately** — set `TRADING_ENABLED=false` env var or equivalent kill switch | Ops | Bot loop exits before any order submission |
| 0.2 | **Audit open positions at broker** — manually verify there are no orphaned legs, ghost positions, or naked shorts from previous runs | Ops | Broker position report matches expected state; all unintended positions closed |
| 0.3 | **Tag current `main.py` as `v0-audit-frozen`** in git | Dev | Git tag exists; no further commits to main until Phase 1 complete |
| 0.4 | **Create `feature/live-remediation` branch** | Dev | Branch exists with CI pipeline attached |

---

## Phase 1: CRITICAL FIXES — Execution Integrity (Days 1–5)

**Objective:** Fix all bugs that cause direct financial loss or regulatory risk (naked shorts).  
**Rule:** No other work until all 6 Critical + N-C1 are resolved and tested.

### C1: Exits Close at Zero (Total Loss on Every Trade)

**Root Cause:** `update_positions({})` passes empty dict; `current_value` stays 0.0; all exits price at $0.

**Fix:**
```python
# main.py — _check_exits() or equivalent
def _check_exits(self):
    # 1. Fetch live prices for ALL open position underlyings
    open_positions = self.position_tracker.get_open_positions()
    price_data = {}
    for pos in open_positions:
        chain = self.options_data.fetch_current_chain(pos.underlying, pos.expiration)
        price_data[pos.position_id] = self._calculate_current_value(pos, chain)
    
    # 2. Pass real prices to update
    self.position_tracker.update_positions(price_data)
    
    # 3. Exit logic now has real current_value for stop/profit/trailing checks
```

**Tests Required:**
- Unit: `update_positions()` with mock price data → `current_value` updated correctly
- Unit: Profit target fires when `current_pnl_pct >= profit_target_pct`
- Unit: Stop loss fires when `current_pnl_pct <= -stop_loss_pct`
- Integration: Full exit cycle with simulated price movement

---

### C2: Positions Opened Before Fills (Ghost Positions)

**Root Cause:** Position added on `"submitted"` status; rejected orders never cleaned from tracker.

**Fix:**
```python
# main.py — _process_order_result()
def _process_order_result(self, managed_order):
    if managed_order.status == "filled":
        # ONLY add position after confirmed fill
        self.position_tracker.add_position(
            strategy=managed_order.strategy,
            underlying=managed_order.underlying,
            entry_price=managed_order.fill_price,  # Use ACTUAL fill, not limit
            ...
        )
    elif managed_order.status in ("submitted", "pending"):
        # Track as pending — do NOT count toward portfolio heat/Greeks
        self.pending_orders[managed_order.order_id] = managed_order
    # Rejected/expired orders: do nothing (no phantom position)
```

**Additionally — add fill reconciliation loop:**
```python
# order_manager.py — check_fills()
def check_fills(self):
    for order_id, order in list(self.pending_orders.items()):
        status = self.broker.get_order_status(order_id)
        if status == "filled":
            fill_price = self.broker.get_fill_price(order_id)
            self._confirm_position(order, fill_price)
            del self.pending_orders[order_id]
        elif status in ("rejected", "cancelled", "expired"):
            self._log_rejection(order, status)
            del self.pending_orders[order_id]
            # NO position_tracker.add_position() — ghost prevented
```

**Tests Required:**
- Unit: Submitted order → position_tracker has 0 positions
- Unit: Filled order → position_tracker has 1 position with correct fill price
- Unit: Rejected order → position_tracker stays at 0, pending_orders cleaned
- Integration: Submit 5 orders, broker fills 3, rejects 2 → tracker shows exactly 3

---

### C3: Multi-Leg Execution Submits Only First Leg (Naked Short Options)

**Root Cause:** `_submit_multi_leg()` explicitly creates `legs=[order.legs[0]]` and calls `_submit_single_leg()`.

**Fix:**
```python
# order_manager.py — _submit_multi_leg()
def _submit_multi_leg(self, order: TradeOrder) -> ManagedOrder:
    # Submit as atomic multi-leg order to broker
    broker_response = self.broker.submit_combo_order(
        legs=order.legs,           # ALL legs, not just [0]
        order_type="NET_DEBIT" if order.is_debit else "NET_CREDIT",
        limit_price=order.limit_price,
        time_in_force="DAY"
    )
    
    # Verify all legs acknowledged
    if len(broker_response.filled_legs) != len(order.legs):
        # Partial fill — attempt to close filled legs immediately
        self._emergency_close_partial(broker_response)
        return ManagedOrder(status="rejected", reason="partial_fill_reversed")
    
    return ManagedOrder(
        status=broker_response.status,
        legs=order.legs,  # Track ALL legs
        fill_price=broker_response.net_price,
        ...
    )
```

**Tests Required:**
- Unit: 2-leg spread → broker receives both legs
- Unit: 4-leg iron condor → broker receives all 4 legs
- Unit: Partial fill → emergency close triggered, no naked position remains
- **CRITICAL TEST:** For every strategy class, verify leg count matches expected structure

---

### C4: Price/Instrument Mismatch (SPY Price for All Underlyings)

**Root Cause:** `spy_price` fetched once and passed to every strategy in the sector loop.

**Fix:**
```python
# main.py — _check_entries() sector/underlying loop
for underlying in self.universe:
    # Fetch price for THIS underlying, not SPY
    current_price = self.market_data.get_current_price(underlying)
    
    if underlying == "VIX":
        current_price = self.market_data.get_vix_level()  # ~16, not ~580
    
    for strategy in eligible_strategies:
        signal = strategy.generate_signal(
            underlying=underlying,
            current_price=current_price,  # Correct per-underlying price
            ...
        )
```

**Tests Required:**
- Unit: VIX call spread receives VIX level (~16), not SPY price (~580)
- Unit: Each sector ETF receives its own price
- Integration: Generate signals for [SPY, VIX, XLK, META] → strike distances are reasonable

---

### C5: Databento Chain Normalization Crash on Missing Expiration

**Root Cause:** `df.get("expiration", pd.NaT)` returns scalar; `.dt.days` raises AttributeError.

**Fix:**
```python
# options_data.py — normalize_chain()
def normalize_chain(self, df: pd.DataFrame, today: str) -> pd.DataFrame:
    required_cols = ["expiration", "strike", "option_type"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        logger.error(f"Chain missing columns: {missing}")
        return pd.DataFrame()  # Return empty, not crash
    
    df["expiration"] = pd.to_datetime(df["expiration"], errors="coerce")
    df["dte"] = (df["expiration"] - pd.Timestamp(today)).dt.days
    df = df.dropna(subset=["expiration", "strike", "dte"])
    return df
```

**Tests Required:**
- Unit: Chain with missing "expiration" column → returns empty DataFrame, no crash
- Unit: Chain with NaT expirations → rows dropped, valid rows preserved
- Unit: Verify `ohlcv-1d` schema includes required option fields; if not, switch to correct schema

---

### N-C1: No Position Deduplication (Same Trade Every 15 Minutes)

**Root Cause:** `_check_entries()` has no check for existing positions in same strategy+underlying.

**Fix:**
```python
# main.py — _check_entries(), inside strategy loop
for strategy in eligible_strategies:
    # Dedup check: skip if already holding this strategy+underlying
    existing = self.position_tracker.get_positions_by(
        strategy=strategy.name,
        underlying=underlying
    )
    if len(existing) >= self.config["position_limits"]["max_per_underlying_per_strategy"]:
        logger.debug(f"Skip {strategy.name}/{underlying}: already {len(existing)} open")
        continue
    
    signal = strategy.generate_signal(...)
```

**Tests Required:**
- Unit: With 1 open BCS/AAPL, second BCS/AAPL signal is blocked
- Unit: BCS/AAPL does NOT block RR/AAPL (different strategy)
- Integration: Stable conditions over 4 cycles (1 hour) → only 1 position opened, not 4

---

## Phase 2: HIGH FIXES — Risk & Sizing Integrity (Days 6–10)

**Objective:** Fix all bugs that cause incorrect risk exposure or sizing.

### H1: Startup Crashes Without All Secrets

**Fix:** Wrap all provider inits in try/except; set operating mode flags.

```python
# main.py — __init__()
self.operating_mode = "NORMAL"
self.degraded_providers = []

try:
    self.market_data = MarketDataBuilder()
except ValueError as e:
    if "FRED_API_KEY" in str(e):
        self.degraded_providers.append("FRED")
        self.market_data = MarketDataBuilder(fred_enabled=False)
    else:
        raise

try:
    self.microstructure = MicrostructureOrchestrator()
except Exception as e:
    self.degraded_providers.append("MICROSTRUCTURE")
    self.microstructure = NullMicrostructure()  # Returns neutral signals

if self.degraded_providers:
    self.operating_mode = "DEGRADED_DATA"
    logger.warning(f"Operating in DEGRADED mode. Unavailable: {self.degraded_providers}")
    # Reduce max position size by 50% in degraded mode
    self.risk_config["positionlimits"]["maxpositionpct"] *= 0.5
```

---

### H2a: Protective Puts Double-Division ($20 Max Debit on $100K)

**Fix:** Remove the spurious `/100`:
```python
# protective_puts.py line 82
max_debit = capital * self.params["max_debit_pct"]  # 0.02 * 100000 = $2,000
# NOT: capital * 0.02 / 100 = $20
```

---

### H2b: Risk Reversal Max Loss Understated

**Fix:** Calculate true max loss for the short put leg:
```python
# risk_reversals.py
max_loss_short_put = short_put_strike * 100  # True worst case: stock → $0
max_loss = max_loss_short_put - long_call_premium_received
# Use this for position sizing, not width * 100
```

---

### H3: Greeks Monitor Never Updated (Always Zero)

**Fix:** Wire `update_position()` into the position lifecycle:
```python
# main.py — after position opened or updated
self.portfolio_greeks.update_position(pos.position_id, pos.greeks)

# main.py — before new entry
if self.portfolio_greeks.would_breach(proposed_greeks):
    logger.warning(f"Greeks breach: skipping {strategy.name}/{underlying}")
    continue
```

---

### N-H1: Portfolio Heat Calculation Wrong

**Fix:** Sum actual position sizes, not count × proposed size:
```python
# main.py line 363
current_exposure = sum(
    pos.entry_price for pos in self.position_tracker.get_open_positions()
)
heat_pct = current_exposure / self.current_equity
if heat_pct + (proposed_size / self.current_equity) > self.risk_config["portfolioheat"]:
    logger.info(f"Portfolio heat {heat_pct:.1%} + proposed would exceed limit")
    continue
```

---

### N-H2: Kelly Sizing Uses Fictional Hardcoded Params

**Fix:** Use actual strategy performance metrics:
```python
# main.py — get_position_size()
def get_position_size(self, strategy_name, underlying, regime_confidence):
    # Pull real metrics from rolling window or backtest calibration
    metrics = self.strategy_metrics.get(strategy_name, {})
    win_rate = metrics.get("win_rate", 0.50)  # Conservative default
    avg_win = metrics.get("avg_win_pct", 0.15)
    avg_loss = metrics.get("avg_loss_pct", 0.10)
    
    kelly_fraction = (win_rate / avg_loss) - ((1 - win_rate) / avg_win)
    half_kelly = max(0, kelly_fraction * 0.5)
    
    # Apply VIX scaling from config
    vix_mult = self._get_vix_multiplier()
    position_pct = min(half_kelly * vix_mult, self.risk_config["maxpositionpct"])
    return position_pct * self.current_equity
```

---

### N-H3: Market Hours Timezone-Unaware

**Fix:**
```python
import pytz
ET = pytz.timezone("US/Eastern")

def _get_eastern_now(self):
    return datetime.now(ET)

# All time checks use Eastern
now = self._get_eastern_now()
if now.hour == 8 and now.minute >= 45:
    self._morning_routine()
```

---

## Phase 3: MEDIUM FIXES — Operational Robustness (Days 11–15)

| # | Bug | Fix | LOE |
|---|-----|-----|-----|
| M1 | Drawdown breaker actions not enforced | `main.py:245` — read `close_bucket_a`, `close_bucket_b`, `LIQUIDATE_ALL` from drawdown result and call `position_tracker.close_by_bucket()` or `close_all()` | 2h |
| M2 | `min_vix` config ignored for VIX call spreads | Add VIX level check in `timing_orchestrator.py` `evaluate()` method | 1h |
| M3 | `--backtest` flag parsed but unused | Remove dead arg or wire to `run_backtest.py` | 30m |
| N-M1 | No market holiday/weekend check | Add `exchange_calendars` or `pandas_market_calendars` check at loop start; skip non-trading days | 2h |
| N-M2 | Database hardcoded password | Remove default; require `DATABASE_URL` env var or fail with clear message | 30m |
| N-M3 | `sleep(60)` polling misses triggers | Replace with "last run" timestamp tracking per task | 2h |
| N-M4 | Finnhub key never validated at startup | Add to Phase 2 startup health check chain | 30m |

---

## Phase 4: LOW FIXES & TESTING INFRASTRUCTURE (Days 16–25)

### Test Suite (N-L1: Zero Test Coverage → Target: 80%+)

```
tests/
├── unit/
│   ├── test_position_tracker.py      # C1, C2 regression tests
│   ├── test_order_manager.py         # C3 multi-leg tests
│   ├── test_exit_logic.py            # Stop/profit/DTE/trailing
│   ├── test_kelly_sizer.py           # N-H2 real vs fictional params
│   ├── test_portfolio_heat.py        # N-H1 correct exposure calc
│   ├── test_portfolio_greeks.py      # H3 update/breach tests
│   ├── test_drawdown_monitor.py      # M1 action enforcement
│   ├── test_options_data.py          # C5 missing column handling
│   ├── test_timing_orchestrator.py   # M2 min_vix check
│   ├── test_protective_puts.py       # H2a max_debit fix
│   ├── test_risk_reversals.py        # H2b max_loss fix
│   └── test_deduplication.py         # N-C1 same-trade blocking
├── integration/
│   ├── test_full_entry_cycle.py      # Signal → order → fill → position
│   ├── test_full_exit_cycle.py       # Price update → exit trigger → close
│   ├── test_degraded_mode.py         # H1 missing providers
│   ├── test_circuit_breakers.py      # Drawdown → action → cooldown
│   └── test_market_hours.py          # N-H3 timezone, N-M1 holidays
├── regression/
│   ├── test_backtester_parity.py     # Run same day through both engines
│   └── test_config_schema.py         # All configs parse and validate
└── conftest.py                       # Shared fixtures, mock broker
```

### L1: Microstructure Unregistered Strategy Names

**Fix:** Add name mapping in `microstructure_orchestrator.py`:
```python
STRATEGY_NAME_MAP = {
    "credit_spreads": "bullputspreads",
    "straddles": "atmstraddles",
    "debit_spreads": "bullcallspreads",
    "leaps": "leapsmomentum",
}
```

### N-L2: Swallowed Databento Init Errors

**Fix:** Catch specific exceptions; re-raise unexpected ones:
```python
try:
    self.client = db.Historical(key=api_key)
except db.BentoError as e:
    logger.warning(f"Databento unavailable: {e}")
    self.client = None
# Remove bare `except Exception`
```

---

## Dependency Graph & Execution Order

```
Phase 0 (Day 0)          Phase 1 (Days 1-5)           Phase 2 (Days 6-10)         Phase 3+4 (Days 11-25)
─────────────           ────────────────              ────────────────             ──────────────────
Kill switch ──┐
              ├──→ C4: Price mismatch ──────────────→ H2a: Puts debit ──────────→ M1: DD actions
Freeze code ──┘   C3: Multi-leg ──→ C2: Ghost pos     H2b: RR max_loss            M2: min_vix
                  C1: Exit pricing ──→ N-C1: Dedup     H1: Startup graceful        N-M1: Holidays
                  C5: Chain crash                      H3: Greeks wiring           N-M2: DB creds
                                                       N-H1: Heat calc             N-M3: Polling
                                                       N-H2: Kelly real            N-M4: Finnhub
                                                       N-H3: Timezone              Tests (N-L1)
                                                                                   L1: Name map
                                                                                   N-L2: Errors
```

**Why this order:**
1. C4 (price mismatch) is independent — fix first, unblocks correct strike selection testing
2. C3 (multi-leg) must be fixed before C2 (ghost positions) — fill confirmation depends on knowing what was actually submitted
3. C1 (exit pricing) is the single highest-impact bug — every exit is a total loss
4. N-C1 (dedup) depends on C2 being fixed — can't deduplicate against ghost positions
5. Phase 2 sizing/risk fixes depend on positions being real (Phase 1 complete)

---

## Go-Live Gate Checklist

Before ANY live capital is deployed, ALL of the following must be true:

- [ ] **All 6 Critical bugs fixed and regression-tested**
- [ ] **All 7 High bugs fixed and regression-tested**
- [ ] **All 7 Medium bugs fixed**
- [ ] **Test coverage ≥ 80% on critical paths** (position lifecycle, order management, exit logic, sizing)
- [ ] **Backtester parity test passes** — same 5-day window produces equivalent results in both engines
- [ ] **Paper trading for ≥ 2 weeks** with real market data, simulated fills
- [ ] **Paper trading metrics reviewed:**
  - [ ] No ghost positions
  - [ ] No duplicate trades
  - [ ] All multi-leg orders have correct leg count
  - [ ] Greeks monitor shows non-zero values
  - [ ] Drawdown breaker triggers correctly in simulation
  - [ ] Exit prices are non-zero and match market
- [ ] **Code review by second developer** on all Phase 1+2 changes
- [ ] **Operating mode framework verified** — bot correctly enters DEGRADED/HALT when providers fail
- [ ] **Timezone and holiday handling verified** across DST transition dates

---

## Estimated Timeline

| Phase | Days | Effort | Deliverable |
|-------|------|--------|-------------|
| 0: Kill Switch | Day 0 | 2 hours | Trading disabled, positions reconciled |
| 1: Critical Fixes | Days 1–5 | ~40 hours | 7 bugs fixed, unit tests for each |
| 2: High Fixes | Days 6–10 | ~30 hours | 7 bugs fixed, integration tests |
| 3: Medium Fixes | Days 11–15 | ~15 hours | 7 bugs fixed |
| 4: Tests & Low | Days 16–25 | ~40 hours | Test suite, parity tests, low fixes |
| Paper Trading | Days 26–40 | Monitoring | 2-week paper validation |
| **Go-Live Gate** | **Day 40** | **Review** | **All checklist items green** |

**Total estimated effort: ~125 hours of development + 2 weeks of paper trading monitoring.**

---

## Risk if Fixes are Deployed Out of Order

| Mistake | Consequence |
|---------|-------------|
| Fix C1 (exits) without fixing C3 (multi-leg) | Exits now work, but positions are still single-leg → naked shorts get "correctly" priced and held |
| Fix C2 (ghost positions) without fixing C3 | Ghost positions removed, but real positions are still single-leg → false confidence |
| Fix sizing (N-H1, N-H2) without fixing C4 (price mismatch) | Correctly sized positions on wrongly priced strikes → precise allocation of capital to wrong trades |
| Skip paper trading | Any remaining interaction bug between fixes goes live with real money |

---

## Post-Go-Live Monitoring (Ongoing)

- **Daily:** Reconcile broker positions vs tracker positions (automated)
- **Daily:** Verify all exits had non-zero exit prices
- **Daily:** Check for duplicate position IDs in same strategy+underlying
- **Weekly:** Compare live trade distribution to backtest expectations
- **Weekly:** Review Greeks monitor output vs manual calculation on sample positions
- **Monthly:** Full regression test suite against latest market data
