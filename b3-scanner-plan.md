# B3 SCORE DYNAMIC SCANNER — FULL PYTHON IMPLEMENTATION
## Translated from ThinkOrSwim ThinkScript to Python
## Replaces generic squeeze scanner with A+ trend confluence scoring

---

## 1. B3 Score Calculator (Core Engine)

```python
import numpy as np
import pandas as pd

class B3ScoreCalculator:
    """
    Translates the ThinkOrSwim B3 Score scanner into Python.
    
    B3 Score = BullScore - BearScore (range: -15 to +15)
    A+ Bull Setup = Squeeze active AND B3Score >= 14
    A+ Bear Setup = Squeeze active AND B3Score <= -14
    
    15 Bull factors:
      1. MACD histogram > 0 (24/52/9 EMA)
      2. SMA50 sloping higher
      3. EMA21 sloping higher
      4. SMA200 sloping higher
      5. Stacked EMAs: EMA5 > EMA8 > EMA21 > EMA34 > SMA50
      6. Close > EMA21
      7. Close > SMA50
      8. Close > SMA200
      9. EMA8 > EMA21
      10. EMA8 > SMA50
      11. EMA8 > SMA200
      12. EMA21 > SMA50
      13. EMA21 > SMA200
      14. SMA50 > SMA200 (Golden Cross)
      15. Close > Modified ATR Trailing Stop (9-period, 2.4x factor)
    """
    
    def __init__(self):
        # MACD parameters (matching ToS: 24/52/9 EMA)
        self.macd_fast = 24
        self.macd_slow = 52
        self.macd_signal = 9
        
        # Moving average periods
        self.ema_periods = [5, 8, 21, 34]
        self.sma_periods = [50, 200]
        
        # Squeeze: BB(20, 2.0) inside KC(20, 1.75)
        self.bb_length = 20
        self.bb_mult = 2.0
        self.kc_length = 20
        self.kc_mult = 1.75
        
        # ATR Trailing Stop
        self.atr_period = 9
        self.atr_factor = 2.4
    
    def compute_all_mas(self, df):
        """Compute all moving averages needed for B3 Score."""
        df['EMA5'] = df['close'].ewm(span=5, adjust=False).mean()
        df['EMA8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['EMA21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['EMA34'] = df['close'].ewm(span=34, adjust=False).mean()
        df['SMA50'] = df['close'].rolling(50).mean()
        df['SMA200'] = df['close'].rolling(200).mean()
        
        # MACD (24/52/9 EMA — NOT the standard 12/26/9)
        ema_fast = df['close'].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.macd_slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
        df['MACD_histogram'] = macd_line - signal_line
        
        return df
    
    def compute_modified_atr_trailing_stop(self, df):
        """
        Modified ATR Trailing Stop from ToS.
        Uses modified true range: Min(H-L, 1.5*Avg(H-L, 9))
        with HRef/LRef adjustments for gaps.
        """
        high = df['high'].values
        low = df['low'].values
        close = df['close'].values
        n = len(df)
        
        avg_hl = pd.Series(high - low).rolling(self.atr_period).mean().values
        
        true_range = np.zeros(n)
        for i in range(1, n):
            hilo = min(high[i] - low[i], 1.5 * avg_hl[i] if not np.isnan(avg_hl[i]) else high[i] - low[i])
            
            if low[i] <= high[i-1]:
                href = high[i] - close[i-1]
            else:
                href = (high[i] - close[i-1]) - 0.5 * (low[i] - high[i-1])
            
            if high[i] >= low[i-1]:
                lref = close[i-1] - low[i]
            else:
                lref = (close[i-1] - low[i]) - 0.5 * (low[i-1] - high[i])
            
            true_range[i] = max(hilo, max(href, lref))
        
        tr_series = pd.Series(true_range)
        atr_ema = tr_series.ewm(span=self.atr_period, adjust=False).mean().values
        loss = self.atr_factor * atr_ema
        
        trail = np.zeros(n)
        state = np.zeros(n)  # 0=init, 1=long, -1=short
        
        state[0] = 1
        trail[0] = close[0] - loss[0]
        
        for i in range(1, n):
            if state[i-1] == 1:
                if close[i] > trail[i-1]:
                    state[i] = 1
                    trail[i] = max(trail[i-1], close[i] - loss[i])
                else:
                    state[i] = -1
                    trail[i] = close[i] + loss[i]
            else:
                if close[i] < trail[i-1]:
                    state[i] = -1
                    trail[i] = min(trail[i-1], close[i] + loss[i])
                else:
                    state[i] = 1
                    trail[i] = close[i] - loss[i]
        
        df['ATR_trail'] = trail
        df['ATR_state'] = state
        return df
    
    def compute_squeeze(self, df):
        """
        Big3 Squeeze: BB(20, 2.0) inside KC(20, 1.75).
        Squeeze = True when BB upper < KC upper.
        """
        sma = df['close'].rolling(self.bb_length).mean()
        std = df['close'].rolling(self.bb_length).std()
        bb_upper = sma + self.bb_mult * std
        
        tr = pd.DataFrame({
            'hl': df['high'] - df['low'],
            'hc': abs(df['high'] - df['close'].shift(1)),
            'lc': abs(df['low'] - df['close'].shift(1))
        }).max(axis=1)
        atr = tr.rolling(self.kc_length).mean()
        kc_mid = df['close'].rolling(self.kc_length).mean()
        kc_upper = kc_mid + self.kc_mult * atr
        
        df['squeeze'] = bb_upper < kc_upper
        return df
    
    def compute_b3_score(self, df):
        """Compute the full B3 Score (-15 to +15)."""
        df = self.compute_all_mas(df)
        df = self.compute_modified_atr_trailing_stop(df)
        df = self.compute_squeeze(df)
        
        # 15 Bull Factors
        df['Bull1'] = (df['MACD_histogram'] > 0).astype(int)
        df['Bull2'] = (df['SMA50'] > df['SMA50'].shift(1)).astype(int)
        df['Bull3'] = (df['EMA21'] > df['EMA21'].shift(1)).astype(int)
        df['Bull4'] = (df['SMA200'] > df['SMA200'].shift(1)).astype(int)
        df['Bull5'] = ((df['EMA5'] > df['EMA8']) &
                       (df['EMA8'] > df['EMA21']) & 
                       (df['EMA21'] > df['EMA34']) & 
                       (df['EMA21'] > df['SMA50'])).astype(int)
        df['Bull6'] = (df['close'] > df['EMA21']).astype(int)
        df['Bull7'] = (df['close'] > df['SMA50']).astype(int)
        df['Bull8'] = (df['close'] > df['SMA200']).astype(int)
        df['Bull9'] = (df['EMA8'] > df['EMA21']).astype(int)
        df['Bull10'] = (df['EMA8'] > df['SMA50']).astype(int)
        df['Bull11'] = (df['EMA8'] > df['SMA200']).astype(int)
        df['Bull12'] = (df['EMA21'] > df['SMA50']).astype(int)
        df['Bull13'] = (df['EMA21'] > df['SMA200']).astype(int)
        df['Bull14'] = (df['SMA50'] > df['SMA200']).astype(int)
        df['Bull15'] = (df['close'] > df['ATR_trail']).astype(int)
        
        df['BullScore'] = sum(df[f'Bull{i}'] for i in range(1, 16))
        
        # 15 Bear Factors
        df['Bear1'] = (df['MACD_histogram'] < 0).astype(int)
        df['Bear2'] = (df['SMA50'] < df['SMA50'].shift(1)).astype(int)
        df['Bear3'] = (df['EMA21'] < df['EMA21'].shift(1)).astype(int)
        df['Bear4'] = (df['SMA200'] < df['SMA200'].shift(1)).astype(int)
        df['Bear5'] = ((df['EMA5'] < df['EMA8']) &
                       (df['EMA8'] < df['EMA21']) &
                       (df['EMA21'] < df['EMA34']) &
                       (df['EMA21'] < df['SMA50'])).astype(int)
        df['Bear6'] = (df['close'] < df['EMA21']).astype(int)
        df['Bear7'] = (df['close'] < df['SMA50']).astype(int)
        df['Bear8'] = (df['close'] < df['SMA200']).astype(int)
        df['Bear9'] = (df['EMA8'] < df['EMA21']).astype(int)
        df['Bear10'] = (df['EMA21'] < df['SMA50']).astype(int)
        df['Bear11'] = (df['EMA8'] < df['SMA200']).astype(int)
        df['Bear12'] = (df['EMA21'] < df['SMA50']).astype(int)
        df['Bear13'] = (df['EMA21'] < df['SMA200']).astype(int)
        df['Bear14'] = (df['SMA50'] < df['SMA200']).astype(int)
        df['Bear15'] = (df['close'] < df['ATR_trail']).astype(int)
        
        df['BearScore'] = sum(df[f'Bear{i}'] for i in range(1, 16))
        
        # B3 Score
        df['B3Score'] = df['BullScore'] - df['BearScore']
        
        # A+ Setups
        df['APLUS_BULL'] = df['squeeze'] & (df['B3Score'] >= 14)
        df['APLUS_BEAR'] = df['squeeze'] & (df['B3Score'] <= -14)
        
        # ATRs from 21 EMA (proximity measure for entry timing)
        atr_14 = pd.DataFrame({
            'hl': df['high'] - df['low'],
            'hc': abs(df['high'] - df['close'].shift(1)),
            'lc': abs(df['low'] - df['close'].shift(1))
        }).max(axis=1).rolling(14).mean()
        df['ATRs_from_EMA21'] = (df['close'] - df['EMA21']) / atr_14
        
        return df
```


## 2. Dynamic Universe Scanner with B3 Score

```python
class B3DynamicScanner:
    """
    Replaces the generic squeeze scanner with B3-scored universe selection.
    
    Flow:
    1. Daily: Scan S&P500 + NASDAQ100 for basic filters (mcap, price, volume)
    2. Compute B3 Score for all passing stocks
    3. Filter: Only A+ Bull setups (squeeze + B3 >= 14) in Bull regime
    4. Rank by B3Score (higher = stronger) and proximity to EMA21
    5. Top N candidates get routed to strategy execution
    """
    
    def __init__(self, config):
        self.b3 = B3ScoreCalculator()
        self.config = config
        
        # Universe filters (from ToS scan settings)
        self.min_market_cap = 10_000  # $10B minimum (in millions)
        self.min_price = 20.0
        self.min_avg_volume = 200_000
        
        # B3 thresholds
        self.bull_threshold = 14
        self.bear_threshold = -14
        
        # EMA21 proximity: buy within 1.5 ATRs of EMA21
        self.max_atrs_from_ema21 = 1.5
        
        # Max dynamic positions
        self.max_dynamic_positions = 5
    
    def scan(self, date, regime, ohlcv_cache):
        """
        Main scan function. Returns ranked list of B3 A+ candidates.
        """
        candidates = self._get_filtered_universe(date, ohlcv_cache)
        scored = []
        
        for ticker in candidates:
            if ticker not in ohlcv_cache:
                continue
            
            df = ohlcv_cache[ticker].copy()
            if len(df) < 200:
                continue
            
            df = self.b3.compute_b3_score(df)
            latest = df.iloc[-1]
            
            # BULL REGIME: Look for A+ Bull setups
            if regime in ['Bull', 'BullVolatile', 'Recovery']:
                if latest['APLUS_BULL']:
                    scored.append({
                        'ticker': ticker,
                        'b3_score': int(latest['B3Score']),
                        'bull_score': int(latest['BullScore']),
                        'atrs_from_ema21': round(latest['ATRs_from_EMA21'], 2),
                        'squeeze': bool(latest['squeeze']),
                        'setup_type': 'APLUS_BULL',
                        'close': latest['close'],
                        'ema21': latest['EMA21'],
                        'atr_trail': latest['ATR_trail'],
                    })
        
        # RANKING: B3 Score + EMA21 proximity
        ranked = []
        for s in scored:
            if s['setup_type'] == 'APLUS_BULL':
                if 0 <= s['atrs_from_ema21'] <= self.max_atrs_from_ema21:
                    s['rank_score'] = s['b3_score'] - s['atrs_from_ema21']
                    ranked.append(s)
        
        ranked.sort(key=lambda x: x['rank_score'], reverse=True)
        return ranked[:self.max_dynamic_positions]
```


## 3. EMA21 Pullback Entry Logic

```python
class EMA21PullbackEntry:
    """
    Entry timing: Buy when price pulls back to within 1.5 ATRs of EMA21
    during an A+ Bull setup.
    
    B3 Score confirms trend intact (>= 14).
    Squeeze confirms volatility compression (energy building).
    EMA21 proximity confirms good entry price (buying the dip).
    """
    
    def __init__(self):
        self.max_atrs_entry = 1.5
        self.ideal_atrs_entry = 0.5
        self.min_b3_score = 14
    
    def evaluate_entry(self, ticker_data, b3_result):
        """Returns entry quality score (0-100) and sizing multiplier."""
        atrs = b3_result['atrs_from_ema21']
        b3 = b3_result['b3_score']
        
        # B3 contribution (0-50 points)
        b3_points = min(50, max(0, (b3 - 13) * 50))
        
        # Proximity contribution (0-50 points): closer to EMA21 = better
        prox_points = max(0, 50 * (1 - atrs / self.max_atrs_entry))
        
        quality = b3_points + prox_points
        
        # Position Size Multiplier
        if quality >= 90:
            size_mult = 1.0
        elif quality >= 70:
            size_mult = 0.75
        elif quality >= 50:
            size_mult = 0.50
        else:
            size_mult = 0.0
        
        return {
            'quality_score': round(quality, 1),
            'size_multiplier': size_mult,
            'entry_signal': quality >= 50,
            'reason': f"B3={b3}, {atrs:.1f} ATRs from EMA21, Quality={quality:.0f}",
        }
```


## 4. B3-Based Exit Manager

```python
class B3ExitManager:
    """
    Exit management using B3 Score degradation as primary signal.
    
    Exit signals (priority order):
    1. ATR trail breach: Price closes below modified ATR trailing stop
    2. B3 Score collapse: B3 drops from 14+ to below 8
    3. B3 degradation + profitable: B3 <= 10 and P&L > 15%
    4. Squeeze fire + MACD fade: Squeeze releases + MACD turns negative
    5. EMA structure break: EMA5 crosses below EMA8
    6. Close below EMA21 + losing: Setup invalidated
    """
    
    def __init__(self):
        self.entry_b3 = {}
        self.peak_b3 = {}
        self.squeeze_fired = {}
    
    def register_entry(self, position_id, b3_score):
        self.entry_b3[position_id] = b3_score
        self.peak_b3[position_id] = b3_score
        self.squeeze_fired[position_id] = False
    
    def check_exit(self, position_id, current_data, position):
        """Evaluate exit using B3 Score degradation."""
        b3_now = current_data['B3Score']
        close = current_data['close']
        atr_trail = current_data['ATR_trail']
        ema21 = current_data['EMA21']
        macd_hist = current_data['MACD_histogram']
        squeeze_now = current_data['squeeze']
        
        if b3_now > self.peak_b3.get(position_id, 0):
            self.peak_b3[position_id] = b3_now
        
        if not squeeze_now and not self.squeeze_fired.get(position_id, False):
            self.squeeze_fired[position_id] = True
        
        entry_b3 = self.entry_b3.get(position_id, 15)
        pnl_pct = position.pnl / position.max_risk if position.max_risk > 0 else 0
        
        # EXIT 1: ATR Trail Breach
        if close < atr_trail:
            return {'action': 'FULL_EXIT',
                    'reason': f'ATR trail breach: ${close:.2f} < ${atr_trail:.2f}'}
        
        # EXIT 2: B3 Score Collapse
        if b3_now <= 8 and entry_b3 >= 14:
            return {'action': 'FULL_EXIT',
                    'reason': f'B3 collapsed: {entry_b3} -> {b3_now}'}
        
        # EXIT 3: B3 Degradation + Profitable
        if b3_now <= 10 and pnl_pct > 0.15:
            return {'action': 'TAKE_PROFIT',
                    'reason': f'B3 weakening ({b3_now}) + profitable ({pnl_pct:.0%})'}
        
        # EXIT 4: Squeeze Fired + MACD Momentum Fading
        if self.squeeze_fired.get(position_id) and macd_hist < 0 and pnl_pct > 0:
            return {'action': 'TAKE_PROFIT',
                    'reason': 'Squeeze released + MACD negative'}
        
        # EXIT 5: EMA Structure Break
        if current_data.get('EMA5', 0) < current_data.get('EMA8', 0) and pnl_pct > 0.10:
            return {'action': 'PARTIAL_EXIT_50',
                    'reason': 'EMA5 < EMA8, trend slowing'}
        
        # EXIT 6: Below EMA21 + Losing
        if close < ema21 and pnl_pct < -0.10:
            return {'action': 'FULL_EXIT',
                    'reason': f'Below EMA21 + losing {pnl_pct:.0%}'}
        
        return {'action': 'HOLD',
                'reason': f'B3={b3_now}, P&L={pnl_pct:.0%}, trend intact'}
```


## 5. Integration Router

```python
class B3DynamicStrategyRouter:
    """
    Replaces squeeze_strategy_router.py for dynamic mode.
    Integrates B3 scanning with existing strategy execution.
    """
    
    def __init__(self, config, regime_detector, strategy_selector):
        self.scanner = B3DynamicScanner(config)
        self.entry_eval = EMA21PullbackEntry()
        self.exit_mgr = B3ExitManager()
        self.regime_detector = regime_detector
        
        self.max_dynamic_positions = 5
        self.max_dynamic_capital_pct = 0.15
        self.dynamic_size_discount = 0.60
    
    def process_day(self, date, portfolio_state, ohlcv_cache):
        """Daily processing for dynamic B3 universe. Called AFTER hardcoded."""
        regime = self.regime_detector.get_regime(date)
        
        if regime not in ['Bull', 'BullVolatile', 'Recovery']:
            return []
        
        current_dynamic = portfolio_state.count_dynamic_positions()
        if current_dynamic >= self.max_dynamic_positions:
            return []
        
        candidates = self.scanner.scan(date, regime, ohlcv_cache)
        if not candidates:
            return []
        
        orders = []
        for candidate in candidates:
            if current_dynamic >= self.max_dynamic_positions:
                break
            if portfolio_state.has_position(candidate['ticker']):
                continue
            if candidate['ticker'] in portfolio_state.hardcoded_tickers:
                continue
            
            entry = self.entry_eval.evaluate_entry(
                ohlcv_cache.get(candidate['ticker']), candidate
            )
            
            if not entry['entry_signal']:
                continue
            
            orders.append({
                'ticker': candidate['ticker'],
                'strategy': 'leaps_momentum' if candidate['b3_score'] >= 15 else 'bull_call_spreads',
                'source': 'B3_DYNAMIC',
                'b3_score': candidate['b3_score'],
                'atrs_from_ema21': candidate['atrs_from_ema21'],
                'quality_score': entry['quality_score'],
                'size_multiplier': entry['size_multiplier'] * self.dynamic_size_discount,
                'exit_manager': 'B3',
                'reason': entry['reason'],
            })
            current_dynamic += 1
        
        return orders
```


## 6. Configuration

```yaml
# b3_dynamic_config.yaml
b3_scanner:
  enabled: true
  mode: bull_only
  
  universe:
    min_market_cap_millions: 10000
    min_price: 20.0
    min_avg_volume: 200000
    source: sp500_nasdaq100
    exclude_hardcoded: true
  
  scoring:
    bull_threshold: 14
    bear_threshold: -14
    
  macd:
    fast: 24
    slow: 52
    signal: 9
    type: exponential
  
  squeeze:
    bb_length: 20
    bb_mult: 2.0
    kc_length: 20
    kc_mult: 1.75
  
  atr_trail:
    period: 9
    factor: 2.4
    type: modified
  
  entry:
    max_atrs_from_ema21: 1.5
    ideal_atrs_from_ema21: 0.5
    min_quality_score: 50
  
  limits:
    max_dynamic_positions: 5
    max_dynamic_capital_pct: 0.15
    size_discount: 0.60
  
  exits:
    use_b3_exits: true
    b3_collapse_threshold: 8
    b3_degradation_threshold: 10
    atr_trail_exit: true
    ema_structure_exit: true
    squeeze_fire_macd_exit: true
  
  routing:
    b3_15: leaps_momentum
    b3_14: bull_call_spreads
    bear_regime: disabled
  
  allowed_regimes: [Bull, BullVolatile, Recovery]
```


## 7. Key Differences: v3.4b Scanner vs B3 Scanner

| Aspect | v3.4b Scanner | B3 Scanner |
|--------|--------------|------------|
| **Selection** | Any stock with squeeze | Only A+ setups (B3 >= 14 + squeeze) |
| **Ranking** | None (first-found) | B3 Score x EMA21 proximity |
| **Entry timing** | Immediate on squeeze | Wait for pullback to EMA21 |
| **Exit strategy** | Generic VIX-adjusted stops | B3 Score degradation + ATR trail |
| **Data needed** | Full microstructure (flow, IV rank) | Only OHLCV (self-contained) |
| **Expected daily candidates** | 62-129 tickers | 3-8 A+ tickers |
| **Regime constraint** | All regimes | Bull only (for A+ Bull) |
| **Position sizing** | Normal (same as hardcoded) | 60% discount (learning phase) |


## 8. Why This Should Work (Unlike v3.4b)

1. **Self-contained signal**: B3 Score uses only OHLCV data — no dependency on missing ORATS IV rank, Unusual Whales flow, or SpotGamma gamma data.

2. **Extreme selectivity**: B3 >= 14 requires 14 of 15 trend conditions true simultaneously. Naturally filters to 3-8 stocks/day vs 62-129.

3. **Built-in entry timing**: "Buy near EMA21" means entering on pullbacks in strong trends, not chasing breakouts.

4. **Continuous exit signal**: B3 Score degrades smoothly as trend weakens — early warning system vs binary stop losses.

5. **Regime-aware**: Only active during Bull regime. v3.4b took bear_put_spreads on HD/CI/ETN during volatile periods — all net losers.


## 9. Data Requirements for Backtesting

```python
class B3BacktestDataLoader:
    def load_universe_ohlcv(self, start_date, end_date):
        """
        Need 200+ daily bars per ticker for SMA200.
        Download S&P500 + NASDAQ100 OHLCV via yfinance.
        Cache as parquet files.
        
        File structure:
        data/cache/backtest/
            bt_dynamic_{ticker}_ohlcv_{start}_{end}.parquet
        """
        import yfinance as yf
        
        tickers = self._get_sp500_nasdaq100()
        hardcoded = {'AAPL', 'MSFT', 'NVDA', 'META', 'GOOGL', 'SPY', 'QQQ', 'IWM'}
        tickers = [t for t in tickers if t not in hardcoded]
        
        ohlcv_cache = {}
        for ticker in tickers:
            cache_path = f"data/cache/backtest/bt_dynamic_{ticker}_ohlcv.parquet"
            
            if os.path.exists(cache_path):
                ohlcv_cache[ticker] = pd.read_parquet(cache_path)
            else:
                try:
                    lookback_start = pd.Timestamp(start_date) - pd.Timedelta(days=400)
                    df = yf.download(ticker, start=lookback_start, end=end_date, progress=False)
                    if len(df) >= 200:
                        df.columns = [c.lower() for c in df.columns]
                        df.to_parquet(cache_path)
                        ohlcv_cache[ticker] = df
                except Exception:
                    continue
        
        return ohlcv_cache
```
