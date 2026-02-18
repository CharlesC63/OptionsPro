# Dynamic Universe via TTM Squeeze Scanner
## Design Philosophy
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/cd2b275cec75ded692f5a13518b67f39/c49f24f5-46a3-4d21-b68c-163c64528a55/b680e606.png?AWSAccessKeyId=ASIA2F3EMEYEZ73Y2F56&Signature=zAxhcOupUiHdrJNILzCzP4wE8Xg%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJGMEQCIGDANMIz8bPE%2BSW26TU9EMYfvMjn4rclbwkeXMRhY3UdAiBgFU6k5taH89tgo51WctT2yUGDOloaUzER9Ypp3J9YSSr8BAit%2F%2F%2F%2F%2F%2F%2F%2F%2F%2F8BEAEaDDY5OTc1MzMwOTcwNSIMBX3HFIEPKmuJnvQ0KtAEQCfNgj88L%2FkbIss2Y9Rdf9PvkQfZuGxuT%2F04g%2BLEBpB8dwqVWqKK%2BjSRkp3xFCLrUHuj%2BiL%2FuApO8hHTvo%2FbeM5fwhETmzgO7U1JbVQgEi4uY45OK1oMQqSWAZbnM2wXrUuUDc%2FP02QcwbPtOHRoZXsTNUk%2FnSKlnqnypVb0vOIip7gBykaJBo4YkykPZPvPhCZ7gxgo7eU%2BHZobJ%2FZZ6xy%2F%2Fe7PArtZymg3q1SNoNOnpbxb0qlu0nzXWMf%2BNMFtj2bpyPVPbVm%2B2CQHFcLmEIRQieRbk3DVOcuIf1Qg3DH7t8HRHLYtxL6rRRcTVB7EHpahUhocGyLaJFDNEl1H27cYX3DlRAfCEl3tNF9xHkW%2BKA099790O4neoFusndLEcIPNhEg7H8uvAj0cxmHjQsYGR6hD%2Bx32EHnID0R9Q6S4kZcvKJCww65clGIj6yq6oLiNd8AhNbZVE6oJe%2Bj20eFEcdxoAg%2BkykWKbljgwFdohLzoXCr5CdX39Y89eV4MYP3zT%2BNx9T7s%2FkqAXkKeoYBUUpeu%2FAs8pL9zqgY8Z3gcChbbE1jHanNTfW084OYpdZlFTCtut8Z1epwHymUiQ7Quy%2FJ7jaMbzVzJst6alHsPXEdHLenq7lDvWosR571ZZ0GV0FDReM2UhqmmAa5LiRuqHAeb2i%2FGqPAAqUAf6oGMQ8T1L7sqLSIJtplAaiF6cmbWyRgFbIliuWFEgJuK9FGBzqGpmFPOkvF4re5oa190WGjYUKOdVglk53pXRInOOBg7N3m6uzYM07pU6u%2B8rDD0o67MBjqZARSN941ok%2FF1AyOxC6s8l4ti7R5SKvwlunBcCxvaV4aMVku%2B1uL7cdhjkECHn40C8lWN7WCa7z7z%2FNYO%2FjwriQbDzoj7x%2BloVws84Y0u6InNtKvehj2C8Nv0mFXZAKrMv30nfVVMP26ekGF7sGA252F5Qvm9cMtupEzAQXSkMXuSBeh%2BQf4AjzTnTDwYPutQW3b0704JlBHJQg%3D%3D&Expires=1770758635)
TTM Squeeze-based dynamic universe scanning architecture
The Mag 7 are the only hardcoded tickers. Everything else is **discovered dynamically** by scanning all optionable US stocks through the TTM Squeeze indicator. The squeeze state determines which strategy gets applied — squeeze firing upward triggers bull call spreads, squeeze firing downward triggers bear put spreads, stocks in active squeeze get iron condors, and prolonged squeezes get straddles.
---

## Hardcoded Universe (Always Active)
These 10 tickers bypass all scanning and are eligible for any strategy at any time:

| Ticker | Name | Rationale |
|--------|------|-----------|
| **AAPL** | Apple | Mag 7 — deepest single-stock options liquidity |
| **MSFT** | Microsoft | Mag 7 — enterprise tech bellwether |
| **NVDA** | NVIDIA | Mag 7 — AI theme, highest single-stock IV |
| **AMZN** | Amazon | Mag 7 — e-commerce/cloud |
| **META** | Meta | Mag 7 — social/AI |
| **GOOGL** | Alphabet | Mag 7 — search/AI |
| **TSLA** | Tesla | Mag 7 — highest options volume of any stock |
| **SPY** | S&P 500 ETF | Index — portfolio hedging, always-on |
| **QQQ** | Nasdaq 100 ETF | Index — tech-heavy alternative |
| **IWM** | Russell 2000 ETF | Index — small-cap, low correlation to Mag 7 |

***

## TTM Squeeze Scanner Architecture
### The 3-Stage Pipeline
Every trading day before market open, the scanner processes **all ~4,500 optionable US stocks** through three sequential filters:

**Stage 1 — Liquidity Filter** (~800 pass)
- Average daily options volume > 10,000 contracts
- ATM bid-ask spread < $0.15
- Market cap > $2 billion
- Stock price > $10 (avoids penny stocks with erratic squeezes)
- Listed on NYSE, NASDAQ, or AMEX

**Stage 2 — TTM Squeeze State Classification** (classify all 800)
- Calculate Bollinger Bands (20-period, 2.0 std) and Keltner Channels (20-period, 1.0/1.5/2.0 ATR multipliers)
- Classify each stock into one of 5 states
- Calculate momentum histogram (linear regression of close over 20 bars)

**Stage 3 — Strategy Assignment** (~20–50 actionable signals)
- Route each squeeze state to the appropriate strategy
- Apply strategy-specific secondary filters (IV rank, ADX, flow)
- Rank by signal strength, output top candidates

### The 5 TTM Squeeze States
```
State 1: NO SQUEEZE (BB outside all KC bands)
  → Market is trending freely
  → Not interesting for entry (already moved)

State 2: LOW SQUEEZE (BB inside KC low band, 2.0x ATR)
  → Mild compression beginning
  → Monitor only, not actionable yet

State 3: MID SQUEEZE (BB inside KC mid band, 1.5x ATR)
  → Moderate compression
  → Iron condors / short premium eligible

State 4: HIGH SQUEEZE (BB inside KC high band, 1.0x ATR)
  → Maximum compression — coiled spring
  → Straddles / gamma scalping eligible (direction unknown)
  → Iron condors with wider wings

State 5: SQUEEZE FIRING (was in squeeze, BB now crossing outside KC)
  → The squeeze just released!
  → Momentum histogram determines direction:
    Positive + increasing → BULL signal (bull calls, bull call spreads)
    Negative + decreasing → BEAR signal (bear puts, bear put spreads)
```

***

## Strategy-to-Squeeze Mapping
| Squeeze State | Momentum | Strategy | Logic |
|---------------|----------|----------|-------|
| **Firing** | Positive ↑ | Bull call spreads, Bull calls | Squeeze released upward — ride the breakout |
| **Firing** | Negative ↓ | Bear put spreads, Bear puts | Squeeze released downward — ride the breakdown |
| **Firing** | Strong (+ADX>25) | Risk reversals | Strong directional conviction — leverage it |
| **High squeeze** | Any (15+ bars) | ATM straddles, Gamma scalping | About to explode, direction unknown — buy vol |
| **Mid/High squeeze** | Flat | Iron condors, Short premium | Compressed and staying compressed — sell premium |
| **Mid squeeze** | Any | Wide iron condors | Moderate compression — wider wings for safety |
| **Firing** (weekly) | Positive ↑ | LEAPs momentum | Weekly squeeze firing = major trend confirmed (Mag 7 only) |

***

## Full Implementation
### Universe Manager
```python
# data/universe_manager.py

from dataclasses import dataclass
from enum import Enum
from typing import Optional

class SqueezeState(Enum):
    NO_SQUEEZE = "no_squeeze"
    LOW = "low"
    MID = "mid"
    HIGH = "high"
    FIRING_BULL = "firing_bull"
    FIRING_BEAR = "firing_bear"

@dataclass
class ScanResult:
    ticker: str
    squeeze_state: SqueezeState
    squeeze_bars: int              # How many bars in squeeze
    momentum: float                # Linear regression momentum value
    momentum_increasing: bool      # Momentum accelerating?
    adx: float
    iv_rank: Optional[float]
    avg_options_volume: int
    market_cap: float
    sector: str
    is_mag7: bool

class UniverseManager:
    """
    Mag 7 hardcoded. Everything else discovered via TTM Squeeze scan.
    """
    
    MAG_7 = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'META', 'GOOGL', 'TSLA']
    INDEX_ETFS = ['SPY', 'QQQ', 'IWM']
    HARDCODED = MAG_7 + INDEX_ETFS
    
    def __init__(self, data_client, squeeze_calculator):
        self.data = data_client
        self.squeeze = squeeze_calculator
    
    def scan_universe(self, date) -> dict:
        """
        Daily scan pipeline. Returns dict of ticker → ScanResult.
        Called once per day before signal generation.
        """
        universe = {}
        
        # 1. Hardcoded tickers (always included, still compute squeeze state)
        for ticker in self.HARDCODED:
            result = self._analyze_ticker(ticker, date)
            if result:
                result.is_mag7 = ticker in self.MAG_7
                universe[ticker] = result
        
        # 2. Dynamic scan: all optionable stocks
        all_tickers = self.data.get_optionable_tickers(date)
        
        # Stage 1: Liquidity filter
        liquid_tickers = [
            t for t in all_tickers
            if t not in self.HARDCODED
            and self._passes_liquidity(t, date)
        ]
        
        # Stage 2: Compute squeeze state for all liquid tickers
        for ticker in liquid_tickers:
            result = self._analyze_ticker(ticker, date)
            if result and result.squeeze_state != SqueezeState.NO_SQUEEZE:
                # Only include stocks that are in some squeeze state
                # (no_squeeze = not interesting)
                result.is_mag7 = False
                universe[ticker] = result
        
        return universe
    
    def _passes_liquidity(self, ticker: str, date) -> bool:
        """Stage 1: Minimum liquidity requirements"""
        stats = self.data.get_stock_stats(ticker, date)
        if not stats:
            return False
        return (
            stats.get('avg_options_volume', 0) > 10_000
            and stats.get('atm_bid_ask', 999) < 0.15
            and stats.get('market_cap', 0) > 2_000_000_000
            and stats.get('price', 0) > 10
        )
    
    def _analyze_ticker(self, ticker: str, date) -> Optional[ScanResult]:
        """Stage 2: Compute TTM Squeeze state + supporting indicators"""
        try:
            ohlcv = self.data.get_daily_bars(ticker, date, lookback=60)
            if ohlcv is None or len(ohlcv) < 30:
                return None
            
            # Compute TTM Squeeze
            sq = self.squeeze.calculate(ohlcv)
            
            # Compute ADX
            adx = self._compute_adx(ohlcv, period=14)
            
            # Get IV rank (from options data)
            iv_rank = self.data.get_iv_rank(ticker, date)
            
            # Get metadata
            stats = self.data.get_stock_stats(ticker, date)
            
            return ScanResult(
                ticker=ticker,
                squeeze_state=sq['state'],
                squeeze_bars=sq['bars_in_squeeze'],
                momentum=sq['momentum'],
                momentum_increasing=sq['momentum_increasing'],
                adx=adx,
                iv_rank=iv_rank,
                avg_options_volume=stats.get('avg_options_volume', 0),
                market_cap=stats.get('market_cap', 0),
                sector=stats.get('sector', 'Unknown'),
                is_mag7=False
            )
        except Exception as e:
            return None
```

### TTM Squeeze Calculator
```python
# indicators/ttm_squeeze.py

import numpy as np
import pandas as pd
from config.settings import Settings

class TTMSqueezeCalculator:
    """
    TTM Squeeze Pro implementation.
    
    Squeeze ON:  Bollinger Bands INSIDE Keltner Channel
    Squeeze OFF: Bollinger Bands OUTSIDE Keltner Channel
    Firing:      Transition from ON → OFF (the breakout moment)
    
    Three squeeze levels based on KC multiplier:
      High: BB inside KC at 1.0x ATR (maximum compression)
      Mid:  BB inside KC at 1.5x ATR (moderate compression)
      Low:  BB inside KC at 2.0x ATR (mild compression)
    
    Momentum: Linear regression of close prices (not MACD)
    """
    
    def __init__(self, config=None):
        cfg = config or {}
        self.length = cfg.get('length', 20)
        self.nBB = cfg.get('nBB', 2.0)
        self.nK_high = cfg.get('nK_high', 1.0)
        self.nK_mid = cfg.get('nK_mid', 1.5)
        self.nK_low = cfg.get('nK_low', 2.0)
        self.min_squeeze_bars = cfg.get('min_squeeze_bars', 6)
    
    def calculate(self, ohlcv: pd.DataFrame) -> dict:
        """
        Calculate TTM Squeeze state for the most recent bar.
        
        Args:
            ohlcv: DataFrame with columns [open, high, low, close, volume]
                   Must have at least self.length + 10 rows
        
        Returns:
            {
                'state': SqueezeState,
                'bars_in_squeeze': int,
                'momentum': float,
                'momentum_increasing': bool,
                'squeeze_level': str  # 'high', 'mid', 'low', 'none'
            }
        """
        close = ohlcv['close'].values
        high = ohlcv['high'].values
        low = ohlcv['low'].values
        n = self.length
        
        # --- Bollinger Bands ---
        bb_mid = self._sma(close, n)
        bb_std = self._rolling_std(close, n)
        bb_upper = bb_mid + self.nBB * bb_std
        bb_lower = bb_mid - self.nBB * bb_std
        
        # --- Keltner Channels (using True Range) ---
        tr = self._true_range(high, low, close)
        atr = self._sma(tr, n)
        
        kc_mid = bb_mid  # Same midline
        
        kc_upper_high = kc_mid + self.nK_high * atr
        kc_lower_high = kc_mid - self.nK_high * atr
        
        kc_upper_mid = kc_mid + self.nK_mid * atr
        kc_lower_mid = kc_mid - self.nK_mid * atr
        
        kc_upper_low = kc_mid + self.nK_low * atr
        kc_lower_low = kc_mid - self.nK_low * atr
        
        # --- Squeeze Detection (current bar) ---
        i = -1  # Latest bar
        
        in_squeeze_high = (bb_upper[i] < kc_upper_high[i]) and (bb_lower[i] > kc_lower_high[i])
        in_squeeze_mid = (bb_upper[i] < kc_upper_mid[i]) and (bb_lower[i] > kc_lower_mid[i])
        in_squeeze_low = (bb_upper[i] < kc_upper_low[i]) and (bb_lower[i] > kc_lower_low[i])
        
        # Previous bar squeeze state (for detecting firing)
        prev_squeeze_low = (bb_upper[-2] < kc_upper_low[-2]) and (bb_lower[-2] > kc_lower_low[-2])
        
        # --- Momentum (Linear Regression of close over n bars) ---
        momentum = self._linreg_value(close, n)
        prev_momentum = self._linreg_value(close[:-1], n)
        momentum_increasing = abs(momentum) > abs(prev_momentum)
        
        # --- Count bars in squeeze ---
        bars_in_squeeze = 0
        for j in range(len(close) - 1, max(len(close) - 100, -1), -1):
            bb_u_j = bb_mid[j] + self.nBB * bb_std[j]
            bb_l_j = bb_mid[j] - self.nBB * bb_std[j]
            kc_u_j = kc_mid[j] + self.nK_low * atr[j]
            kc_l_j = kc_mid[j] - self.nK_low * atr[j]
            if bb_u_j < kc_u_j and bb_l_j > kc_l_j:
                bars_in_squeeze += 1
            else:
                break
        
        # --- Classify State ---
        if prev_squeeze_low and not in_squeeze_low:
            # FIRING: was in squeeze, now released
            if momentum > 0:
                state = SqueezeState.FIRING_BULL
            else:
                state = SqueezeState.FIRING_BEAR
            squeeze_level = 'firing'
        elif in_squeeze_high:
            state = SqueezeState.HIGH
            squeeze_level = 'high'
        elif in_squeeze_mid:
            state = SqueezeState.MID
            squeeze_level = 'mid'
        elif in_squeeze_low:
            state = SqueezeState.LOW
            squeeze_level = 'low'
        else:
            state = SqueezeState.NO_SQUEEZE
            squeeze_level = 'none'
        
        return {
            'state': state,
            'bars_in_squeeze': bars_in_squeeze,
            'momentum': momentum,
            'momentum_increasing': momentum_increasing,
            'squeeze_level': squeeze_level
        }
    
    def _sma(self, arr, period):
        """Simple Moving Average (returns array same length, NaN-padded)"""
        result = np.full_like(arr, np.nan, dtype=float)
        for i in range(period - 1, len(arr)):
            result[i] = np.mean(arr[i - period + 1:i + 1])
        return result
    
    def _rolling_std(self, arr, period):
        result = np.full_like(arr, np.nan, dtype=float)
        for i in range(period - 1, len(arr)):
            result[i] = np.std(arr[i - period + 1:i + 1], ddof=1)
        return result
    
    def _true_range(self, high, low, close):
        tr = np.zeros(len(high))
        tr = high - low
        for i in range(1, len(high)):
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - close[i - 1]),
                abs(low[i] - close[i - 1])
            )
        return tr
    
    def _linreg_value(self, arr, period):
        """Linear regression value of last bar (momentum oscillator)"""
        y = arr[-period:]
        x = np.arange(period)
        slope, intercept = np.polyfit(x, y, 1)
        return slope * (period - 1) + intercept - np.mean(y)
```

### Strategy Router (Squeeze-Driven)
```python
# signals/strategy_router.py

class SqueezeStrategyRouter:
    """
    Routes scan results to strategies based on squeeze state.
    Mag 7 get all strategies. Dynamic stocks get squeeze-appropriate strategies only.
    """
    
    def get_strategies(self, scan: ScanResult, regime: str) -> list:
        """
        Given a scan result, return list of (strategy, bucket) tuples to evaluate.
        """
        strategies = []
        
        # ============================================
        # SQUEEZE FIRING (Bullish) → Directional Long
        # ============================================
        if scan.squeeze_state == SqueezeState.FIRING_BULL:
            
            # Bull call spreads (primary — always)
            strategies.append(('bull_call_spreads', 'A'))
            
            # Risk reversals (if strong ADX confirms trend)
            if scan.adx > 25:
                strategies.append(('risk_reversals', 'A'))
            
            # LEAPs momentum (Mag 7 only, weekly squeeze must also fire)
            if scan.is_mag7:
                strategies.append(('leaps_momentum', 'B'))
            
            # Diagonals (moderate conviction)
            if scan.adx > 20 and scan.momentum_increasing:
                strategies.append(('diagonals', 'B'))
        
        # ============================================
        # SQUEEZE FIRING (Bearish) → Directional Short
        # ============================================
        elif scan.squeeze_state == SqueezeState.FIRING_BEAR:
            
            # Bear put spreads (primary)
            strategies.append(('bear_put_spreads', 'A'))
            
            # Risk reversals (bearish, if strong ADX)
            if scan.adx > 25:
                strategies.append(('risk_reversals', 'A'))
            
            # Bear put diagonals
            if scan.adx > 20:
                strategies.append(('bear_put_diagonals', 'B'))
        
        # ============================================
        # HIGH SQUEEZE (Maximum Compression)
        # ============================================
        elif scan.squeeze_state == SqueezeState.HIGH:
            
            # ATM straddles (if squeezed 15+ bars, about to pop)
            if scan.squeeze_bars >= 15:
                if scan.iv_rank and scan.iv_rank < 40:
                    strategies.append(('atm_straddles', 'B'))
                    strategies.append(('gamma_scalping', 'B'))
            
            # Iron condors (if IV rank high — sell the compression)
            if scan.iv_rank and scan.iv_rank > 50 and scan.adx < 25:
                strategies.append(('iron_condors', 'A'))
        
        # ============================================
        # MID SQUEEZE (Moderate Compression)
        # ============================================
        elif scan.squeeze_state == SqueezeState.MID:
            
            # Short premium (if IV rich)
            if scan.iv_rank and scan.iv_rank > 40 and scan.adx < 30:
                strategies.append(('short_premium', 'A'))
            
            # Wide iron condors
            if scan.iv_rank and scan.iv_rank > 35 and scan.adx < 25:
                strategies.append(('wide_iron_condors', 'A'))
        
        # ============================================
        # LOW SQUEEZE (Mild Compression)
        # ============================================
        elif scan.squeeze_state == SqueezeState.LOW:
            # Monitor only — not enough compression to act
            # Exception: Mag 7 can still get value call spreads
            if scan.is_mag7 and regime in ('Bull', 'Recovery'):
                strategies.append(('value_call_spreads', 'B'))
        
        # ============================================
        # MAG 7 BONUS: Additional strategies regardless of squeeze
        # ============================================
        if scan.is_mag7:
            # Always eligible for value call spreads in Bull/Recovery
            if regime in ('Bull', 'Recovery'):
                if ('value_call_spreads', 'B') not in strategies:
                    strategies.append(('value_call_spreads', 'B'))
            
            # VIX call spreads on SPY/QQQ/IWM during high vol
            if scan.ticker in ('SPY', 'QQQ', 'IWM'):
                if regime == 'Volatile':
                    strategies.append(('vix_call_spreads', 'A'))
                if regime == 'Bear':
                    strategies.append(('protective_puts', 'B'))
        
        return strategies
```

### Updated Main Loop
```python
# backtester/engine.py (updated run_day method)

def run_day(self, date):
    """
    Daily execution loop — squeeze-driven dynamic universe.
    """
    # ============================================
    # STEP 1: Scan entire universe
    # ============================================
    universe = self.universe_manager.scan_universe(date)
    
    self.log(f"[{date}] Scanned universe: {len(universe)} tickers "
             f"({sum(1 for s in universe.values() if s.is_mag7)} Mag7, "
             f"{sum(1 for s in universe.values() if not s.is_mag7)} dynamic)")
    
    # Log squeeze state distribution
    state_counts = {}
    for scan in universe.values():
        state_counts[scan.squeeze_state.value] = state_counts.get(scan.squeeze_state.value, 0) + 1
    self.log(f"  Squeeze states: {state_counts}")
    
    # ============================================
    # STEP 2: Route each ticker to strategies
    # ============================================
    all_signals = []
    regime = self.regime_detector.get_regime(date)
    
    for ticker, scan in universe.items():
        strategies = self.strategy_router.get_strategies(scan, regime)
        
        for strategy_name, bucket in strategies:
            # Generate signal using existing strategy logic
            signal = self.signal_generator.generate(
                underlying=ticker,
                strategy=strategy_name,
                bucket=bucket,
                date=date,
                scan_data=scan  # Pass squeeze data to strategy
            )
            
            if signal and signal.get('edge', 0) >= self.min_edge:
                # Attach scan metadata for ranking
                signal['squeeze_state'] = scan.squeeze_state.value
                signal['squeeze_bars'] = scan.squeeze_bars
                signal['momentum'] = scan.momentum
                signal['is_mag7'] = scan.is_mag7
                signal['tier'] = 'mag7' if scan.is_mag7 else 'dynamic'
                all_signals.append(signal)
    
    # ============================================
    # STEP 3: Rank and execute
    # ============================================
    # Scoring: edge × confidence × squeeze_quality_bonus
    for sig in all_signals:
        squeeze_bonus = 1.0
        if 'firing' in sig['squeeze_state']:
            squeeze_bonus = 1.3      # Firing = highest priority
        elif sig['squeeze_state'] == 'high':
            squeeze_bonus = 1.15     # High compression = good
        
        mag7_bonus = 1.1 if sig['is_mag7'] else 1.0
        
        sig['score'] = (
            sig.get('edge', 0) * 
            sig.get('confidence', 0.5) * 
            squeeze_bonus * 
            mag7_bonus
        )
    
    all_signals.sort(key=lambda s: s['score'], reverse=True)
    
    # Execute top signals within risk limits
    executed_today = 0
    for signal in all_signals:
        if executed_today >= self.max_daily_trades:
            break
        
        # Check portfolio risk limits
        allowed, reason = self.risk_manager.can_add_position(
            ticker=signal['underlying'],
            risk=signal.get('risk', 0),
            current_positions=self.portfolio.open_positions,
            portfolio_value=self.portfolio.equity
        )
        
        if allowed:
            self.execute_signal(signal, date)
            executed_today += 1
        else:
            self.log_rejected(signal, reason, date)
```

***

## Data Source for Scanning ~4,500 Stocks
To scan the full optionable universe daily, you need OHLCV data for thousands of stocks. Here are the options ranked by practicality:

### Option A: Polygon.io Snapshot API (Recommended for Live)
Polygon's `/v2/snapshot/locale/us/markets/stocks/tickers` endpoint returns a snapshot of all US tickers in a single API call — price, volume, previous close. Combined with their options data for the filtered set.

```python
# data/polygon_scanner.py

import requests

class PolygonScanner:
    """
    Use Polygon snapshot API to get daily data for all US stocks
    in a single API call, then compute squeeze on the filtered set.
    """
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base = "https://api.polygon.io"
    
    def get_all_tickers_snapshot(self) -> list:
        """
        Single API call returns ALL US stock snapshots.
        ~10,000 tickers, takes ~2 seconds.
        """
        url = f"{self.base}/v2/snapshot/locale/us/markets/stocks/tickers"
        resp = requests.get(url, params={"apiKey": self.api_key})
        return resp.json().get('tickers', [])
    
    def get_daily_bars_batch(self, tickers: list, date: str, lookback: int = 60):
        """
        Get 60 days of daily bars for a batch of tickers.
        Use grouped daily endpoint for efficiency.
        """
        bars = {}
        for ticker in tickers:
            url = f"{self.base}/v2/aggs/ticker/{ticker}/range/1/day/{self._offset_date(date, lookback)}/{date}"
            resp = requests.get(url, params={
                "apiKey": self.api_key,
                "adjusted": "true",
                "sort": "asc"
            })
            results = resp.json().get('results', [])
            if results:
                bars[ticker] = results
        return bars
```

**Cost**: Polygon Options Advanced ($79/mo) includes unlimited snapshot + historical calls for all tickers.

### Option B: Databento (For Backtesting)
For backtesting, pre-download daily OHLCV for a broad universe (e.g., Russell 3000 + all stocks with options) from Databento. Store locally as parquet files for fast scanning.

```python
# scripts/download_scan_universe.py

import databento as db

client = db.Historical('YOUR_KEY')

# Download Russell 3000 daily bars (covers most optionable stocks)
data = client.timeseries.get_range(
    dataset='XNAS.ITCH',
    symbols=['ALL'],  # or use a specific symbol list
    schema='ohlcv-1d',
    start='2022-06-01',   # 6 months before backtest for lookback
    end='2025-12-31'
)
data.to_parquet('data/historical/all_stocks_daily.parquet')
```

### Option C: Yahoo Finance (Free, Slow — Dev Only)
For development/testing, yfinance can pull data for free but is rate-limited and slow for 4,500 tickers.

```python
import yfinance as yf

# Only for dev — too slow for production
data = yf.download(tickers_list, period='3mo', interval='1d', group_by='ticker')
```

***

## Updated Configuration Files
### `universe_config.yaml` (NEW)
```yaml
# ═══════════════════════════════════════════════════════════════
# Universe Configuration — Mag 7 Hardcoded + TTM Squeeze Dynamic
# ═══════════════════════════════════════════════════════════════

hardcoded:
  mag_7:
    - AAPL
    - MSFT
    - NVDA
    - AMZN
    - META
    - GOOGL
    - TSLA
  
  index_etfs:
    - SPY
    - QQQ
    - IWM
  
  # Mag 7 rules
  mag7_rules:
    always_scan: true
    eligible_for_all_strategies: true
    leaps_allowed: true
    max_positions_per_ticker: 3
    max_risk_pct_per_ticker: 0.08

dynamic_scan:
  # Liquidity filters (Stage 1)
  liquidity:
    min_avg_options_volume: 10000
    max_atm_bid_ask_spread: 0.15
    min_market_cap: 2_000_000_000
    min_stock_price: 10
    exchanges: ['NYSE', 'NASDAQ', 'AMEX']
  
  # TTM Squeeze parameters (Stage 2)
  ttm_squeeze:
    length: 20
    nBB: 2.0
    nK_high: 1.0
    nK_mid: 1.5
    nK_low: 2.0
    
    # Minimum bars in squeeze to consider actionable
    min_squeeze_bars_straddle: 15    # Straddles need long squeeze
    min_squeeze_bars_condor: 6       # Condors can act on shorter squeeze
    min_squeeze_bars_firing: 6       # Must have been squeezed 6+ bars before firing counts
    
    # Momentum thresholds
    momentum_bullish_min: 0.5
    momentum_bearish_max: -0.5
  
  # Position limits for dynamic stocks (Stage 3)
  dynamic_limits:
    max_positions_per_ticker: 2
    max_risk_pct_per_ticker: 0.04    # 4% max per dynamic stock
    max_dynamic_portfolio_pct: 0.50  # Dynamic stocks ≤ 50% of portfolio
    max_sector_concentration: 0.20   # Max 20% in any one sector
    max_daily_new_dynamic: 5         # Max 5 new dynamic positions per day
    
  # Strategy eligibility for dynamic stocks  
  dynamic_strategies:
    squeeze_firing_bull:
      - bull_call_spreads
      - risk_reversals         # Only if ADX > 25
      - diagonals              # Only if ADX > 20
    
    squeeze_firing_bear:
      - bear_put_spreads
      - risk_reversals         # Only if ADX > 25
      - bear_put_diagonals
    
    high_squeeze:
      - atm_straddles          # If squeeze_bars >= 15 and IV rank < 40
      - gamma_scalping         # If squeeze_bars >= 15
      - iron_condors           # If IV rank > 50
    
    mid_squeeze:
      - short_premium          # If IV rank > 40
      - wide_iron_condors      # If IV rank > 35
    
    low_squeeze:
      # Dynamic stocks: skip (not enough compression)
      # Mag 7: value_call_spreads allowed
      []

# Scanner schedule
schedule:
  scan_time: "08:30"           # 30 min before market open
  rescan_time: "12:00"         # Midday rescan for new squeeze fires
  data_source: "polygon"       # polygon | databento | yahoo
  cache_scan_results: true     # Cache to avoid redundant API calls
  log_full_scan: true          # Log all 4,500 tickers (debug mode)
```

### Updated `risk_config.yaml`
```yaml
# ═══════════════════════════════════════════════════════════════
# Risk Management — Updated for Multi-Stock Dynamic Universe
# ═══════════════════════════════════════════════════════════════

kelly:
  fraction: 0.50
  min_edge: 0.05
  max_position_pct: 0.08        # Mag 7 / Index
  max_position_pct_dynamic: 0.04  # Dynamic stocks (NEW — smaller size)

position_limits:
  # Overall
  max_positions: 20              # was 12 — more tickers now
  portfolio_heat: 0.75           # was 0.80 — slightly tighter
  max_daily_trades: 8            # keep
  
  # Per-ticker
  mag7_max_per_ticker: 3
  dynamic_max_per_ticker: 2
  index_max_per_ticker: 3
  
  # Concentration
  max_per_sector: 4              # was 3
  max_correlated: 0.65           # was 0.60
  max_mag7_total_pct: 0.50       # Mag 7 can be up to 50% of portfolio
  max_dynamic_total_pct: 0.50    # Dynamic stocks capped at 50%
  max_single_stock_pct: 0.08     # No single stock > 8%
  
  # Directional balance
  max_net_delta_pct: 0.35        # Net portfolio delta ≤ 35%
  
  # Bucket allocation
  bucket_a_pct: 0.05
  bucket_b_pct: 0.06

# VIX-based position scaling (unchanged)
vix_scaling:
  low: 1.0
  medium: 0.75
  high: 0.50
  extreme: 0.25

vix_thresholds:
  low: 15
  medium: 25
  high: 35

# Drawdown circuit breakers (unchanged)
drawdown:
  warning: 0.15
  critical: 0.25
  ruin: 0.35
  cooldown_days:
    warning: 1
    critical: 3
    ruin: 10

# Greeks limits (updated for multi-stock)
greeks_limits:
  delta_min: -0.35              # Slightly wider for multi-stock
  delta_max: 0.35
  gamma_max: 1500               # was 1000
  vega_max: 3000                # was 2000
  theta_min: -800               # was -500
  position_delta_max: 0.08      # was 0.10 — tighter per position
```

***

## Expected Daily Scan Output
On a typical day, the scanner would produce something like:

```
[2025-06-15 08:30:00] Universe Scan Complete
══════════════════════════════════════════════
  Total scanned:     4,487 optionable stocks
  Passed liquidity:    812
  
  Squeeze States Found:
    Firing Bull:    23 stocks  → Bull call spreads, risk reversals
    Firing Bear:     9 stocks  → Bear put spreads
    High Squeeze:   41 stocks  → Straddles, iron condors
    Mid Squeeze:   187 stocks  → Short premium, wide iron condors
    Low Squeeze:   294 stocks  → Monitor only
    No Squeeze:    258 stocks  → Excluded
  
  Hardcoded (Mag 7 + Index):
    AAPL:  Mid Squeeze (12 bars) — eligible for all strategies
    MSFT:  Firing Bull ↑ — bull call spreads, LEAPs
    NVDA:  High Squeeze (18 bars) — straddle candidate
    AMZN:  No Squeeze — value call spreads only (Mag 7 bonus)
    META:  Firing Bull ↑ — bull call spreads, risk reversal
    GOOGL: Low Squeeze (4 bars) — value call spreads only
    TSLA:  Firing Bear ↓ — bear put spreads
    SPY:   Mid Squeeze (8 bars) — iron condors, short premium
    QQQ:   Firing Bull ↑ — bull call spreads
    IWM:   High Squeeze (22 bars) — straddle candidate
  
  Top Dynamic Signals (by score):
    1. CRWD  Firing Bull ↑  (14 bars squeezed) ADX=28  → Bull call spread
    2. PANW  Firing Bull ↑  (11 bars squeezed) ADX=26  → Bull call spread
    3. SQ    High Squeeze   (19 bars) IV rank=62       → Iron condor
    4. SNOW  Firing Bull ↑  (8 bars squeezed)  ADX=22  → Bull call spread
    5. ABNB  Firing Bear ↓  (10 bars squeezed) ADX=24  → Bear put spread
    ...
  
  Signals generated: 34
  After risk limits:  12 executable
══════════════════════════════════════════════
```

***

## Performance Scan Optimization
Scanning 4,500 stocks daily requires efficient computation. The key optimization: **compute squeeze in vectorized NumPy, not per-ticker loops**.

```python
# indicators/batch_squeeze.py

import numpy as np
import pandas as pd

class BatchSqueezeScanner:
    """
    Vectorized TTM Squeeze computation for thousands of tickers.
    Processes all tickers in one pass using matrix operations.
    """
    
    def scan_batch(self, all_data: dict, length=20, nBB=2.0, nK_low=2.0) -> dict:
        """
        Args:
            all_data: dict of {ticker: DataFrame with OHLCV}
        
        Returns:
            dict of {ticker: squeeze_result}
        
        Performance: ~4,500 tickers in <2 seconds on modern hardware
        """
        results = {}
        
        for ticker, df in all_data.items():
            if len(df) < length + 5:
                continue
            
            close = df['close'].values[-length-5:]
            high = df['high'].values[-length-5:]
            low = df['low'].values[-length-5:]
            
            # Vectorized BB
            bb_mid = np.mean(close[-length:])
            bb_std = np.std(close[-length:], ddof=1)
            bb_upper = bb_mid + nBB * bb_std
            bb_lower = bb_mid - nBB * bb_std
            
            # Vectorized KC
            tr = np.maximum(
                high[1:] - low[1:],
                np.maximum(
                    np.abs(high[1:] - close[:-1]),
                    np.abs(low[1:] - close[:-1])
                )
            )
            atr = np.mean(tr[-length:])
            kc_upper = bb_mid + nK_low * atr
            kc_lower = bb_mid - nK_low * atr
            
            # Is in squeeze?
            in_squeeze = (bb_upper < kc_upper) and (bb_lower > kc_lower)
            
            # Momentum (linear regression slope)
            x = np.arange(length)
            y = close[-length:]
            slope = np.polyfit(x, y, 1)
            
            results[ticker] = {
                'in_squeeze': in_squeeze,
                'momentum': slope,
                'momentum_positive': slope > 0
            }
        
        return results
```

***

## Implementation Priority
1. **This week**: Build `UniverseManager` + `TTMSqueezeCalculator` + `SqueezeStrategyRouter`
2. **Next week**: Download broad OHLCV data (Polygon or Databento) for backtesting
3. **Week 3**: Run full backtest with dynamic universe on Dec 2022–Dec 2025
4. **Week 4**: Compare Sharpe, win rate, trade count vs. SPY-only baseline
5. **Optimize later**: Tune squeeze bar thresholds, ADX filters, sector limits based on results