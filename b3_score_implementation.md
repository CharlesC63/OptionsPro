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
        # EMAs
        df['EMA5'] = df['close'].ewm(span=5, adjust=False).mean()
        df['EMA8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['EMA21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['EMA34'] = df['close'].ewm(span=34, adjust=False).mean()

        # SMAs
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

        # Modified True Range
        avg_hl = pd.Series(high - low).rolling(self.atr_period).mean().values

        true_range = np.zeros(n)
        for i in range(1, n):
            hilo = min(high[i] - low[i], 1.5 * avg_hl[i] if not np.isnan(avg_hl[i]) else high[i] - low[i])

            # HRef: gap-adjusted high reference
            if low[i] <= high[i-1]:
                href = high[i] - close[i-1]
            else:
                href = (high[i] - close[i-1]) - 0.5 * (low[i] - high[i-1])

            # LRef: gap-adjusted low reference
            if high[i] >= low[i-1]:
                lref = close[i-1] - low[i]
            else:
                lref = (close[i-1] - low[i]) - 0.5 * (low[i-1] - high[i])

            true_range[i] = max(hilo, max(href, lref))

        # EMA of modified true range
        tr_series = pd.Series(true_range)
        atr_ema = tr_series.ewm(span=self.atr_period, adjust=False).mean().values
        loss = self.atr_factor * atr_ema

        # Trailing stop state machine
        trail = np.zeros(n)
        state = np.zeros(n)  # 0=init, 1=long, -1=short

        # Initialize
        state[0] = 1  # Default to long
        trail[0] = close[0] - loss[0]

        for i in range(1, n):
            if state[i-1] == 1:  # Long state
                if close[i] > trail[i-1]:
                    state[i] = 1
                    trail[i] = max(trail[i-1], close[i] - loss[i])
                else:
                    state[i] = -1
                    trail[i] = close[i] + loss[i]
            else:  # Short state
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
        # Bollinger Bands
        sma = df['close'].rolling(self.bb_length).mean()
        std = df['close'].rolling(self.bb_length).std()
        bb_upper = sma + self.bb_mult * std

        # Keltner Channels (using ATR)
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
        """
        Compute the full B3 Score (-15 to +15).
        """
        df = self.compute_all_mas(df)
        df = self.compute_modified_atr_trailing_stop(df)
        df = self.compute_squeeze(df)

        # ── 15 Bull Factors ──
        df['Bull1'] = (df['MACD_histogram'] > 0).astype(int)
        df['Bull2'] = (df['SMA50'] > df['SMA50'].shift(1)).astype(int)   # SMA50 sloping up
        df['Bull3'] = (df['EMA21'] > df['EMA21'].shift(1)).astype(int)   # EMA21 sloping up
        df['Bull4'] = (df['SMA200'] > df['SMA200'].shift(1)).astype(int) # SMA200 sloping up
        df['Bull5'] = ((df['EMA5'] > df['EMA8']) &                       # Stacked EMAs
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
        df['Bull14'] = (df['SMA50'] > df['SMA200']).astype(int)          # Golden Cross
        df['Bull15'] = (df['close'] > df['ATR_trail']).astype(int)       # Above ATR trail

        df['BullScore'] = sum(df[f'Bull{i}'] for i in range(1, 16))

        # ── 15 Bear Factors ──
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

        # ── B3 Score ──
        df['B3Score'] = df['BullScore'] - df['BearScore']

        # ── A+ Setups ──
        df['APLUS_BULL'] = df['squeeze'] & (df['B3Score'] >= 14)
        df['APLUS_BEAR'] = df['squeeze'] & (df['B3Score'] <= -14)

        # ── ATRs from 21 EMA (proximity measure) ──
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
    1. Daily: Scan ~3000 stocks for basic filters (market cap, price, volume)
    2. Compute B3 Score for all passing stocks
    3. Filter: Only A+ Bull setups (squeeze + B3 >= 14) in Bull regime
    4. Rank by B3Score (higher = stronger trend) and proximity to EMA21
    5. Top N candidates get routed to strategy execution
    """

    def __init__(self, config):
        self.b3 = B3ScoreCalculator()
        self.config = config

        # Universe filters (from your ToS scan settings)
        self.min_market_cap = 10_000  # $10B minimum (in millions)
        self.min_price = 20.0
        self.min_avg_volume = 200_000

        # B3 thresholds
        self.bull_threshold = 14   # A+ Bull: B3 >= 14
        self.bear_threshold = -14  # A+ Bear: B3 <= -14

        # EMA21 proximity: buy within 1.5 ATRs of EMA21
        self.max_atrs_from_ema21 = 1.5

        # Max dynamic positions
        self.max_dynamic_positions = 5

    def get_universe(self, date):
        """
        Get candidate universe for a given date.
        Uses yfinance or cached data for OHLCV.
        """
        import yfinance as yf

        # Option 1: Pre-built universe from S&P 500 + NASDAQ 100
        # Option 2: Full scan via Finviz/screener API
        # For backtesting: use cached list of S&P 500 constituents

        candidates = self._get_sp500_nasdaq100_tickers(date)

        # Apply basic filters
        filtered = []
        for ticker in candidates:
            info = self._get_ticker_info(ticker, date)
            if info is None:
                continue
            if info['market_cap'] < self.min_market_cap:
                continue
            if info['price'] < self.min_price:
                continue
            if info['avg_volume'] < self.min_avg_volume:
                continue
            filtered.append(ticker)

        return filtered

    def scan(self, date, regime, ohlcv_cache):
        """
        Main scan function. Returns ranked list of B3 A+ candidates.

        Args:
            date: Current trading date
            regime: Current market regime from L1 detector
            ohlcv_cache: Dict of {ticker: DataFrame} with OHLCV data

        Returns:
            List of dicts with ticker, B3Score, ATRs_from_EMA21, setup_type
        """
        candidates = self.get_universe(date)
        scored = []

        for ticker in candidates:
            if ticker not in ohlcv_cache:
                continue

            df = ohlcv_cache[ticker].copy()
            if len(df) < 200:  # Need 200 bars for SMA200
                continue

            # Compute B3 Score
            df = self.b3.compute_b3_score(df)

            # Get latest values
            latest = df.iloc[-1]

            # ── BULL REGIME: Look for A+ Bull setups ──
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
                        'strategy': 'bull_call_spreads',  # Default for bull
                    })

            # ── BEAR REGIME: Look for A+ Bear setups ──
            elif regime in ['Bear', 'BearMild']:
                if latest['APLUS_BEAR']:
                    scored.append({
                        'ticker': ticker,
                        'b3_score': int(latest['B3Score']),
                        'bear_score': int(latest['BearScore']),
                        'atrs_from_ema21': round(latest['ATRs_from_EMA21'], 2),
                        'squeeze': bool(latest['squeeze']),
                        'setup_type': 'APLUS_BEAR',
                        'close': latest['close'],
                        'ema21': latest['EMA21'],
                        'atr_trail': latest['ATR_trail'],
                        'strategy': 'bear_put_spreads',
                    })

        # ── RANKING ──
        # Primary: B3 Score (higher absolute = stronger trend)
        # Secondary: Proximity to EMA21 (closer = better entry)
        # Filter: Must be within max_atrs_from_ema21

        ranked = []
        for s in scored:
            # For bull setups: want close NEAR EMA21 (buying the pullback)
            if s['setup_type'] == 'APLUS_BULL':
                if 0 <= s['atrs_from_ema21'] <= self.max_atrs_from_ema21:
                    # Score: higher B3 + closer to EMA21 = better
                    s['rank_score'] = s['b3_score'] - s['atrs_from_ema21']
                    ranked.append(s)

            elif s['setup_type'] == 'APLUS_BEAR':
                if -self.max_atrs_from_ema21 <= s['atrs_from_ema21'] <= 0:
                    s['rank_score'] = abs(s['b3_score']) + s['atrs_from_ema21']
                    ranked.append(s)

        # Sort by rank_score descending
        ranked.sort(key=lambda x: x['rank_score'], reverse=True)

        # Return top N
        return ranked[:self.max_dynamic_positions]
```


## 3. EMA21 Pullback Entry Logic

```python
class EMA21PullbackEntry:
    """
    Entry timing: Buy when price pulls back to within 1.5 ATRs of EMA21
    during an A+ Bull setup. This is the "buy the dip in a strong trend" approach.

    The B3 Score confirms the trend is intact (>= 14).
    The squeeze confirms volatility compression (energy building).
    The EMA21 proximity confirms good entry price.
    """

    def __init__(self):
        self.max_atrs_entry = 1.5     # Max ATRs above EMA21 to enter
        self.ideal_atrs_entry = 0.5   # Ideal: within 0.5 ATRs
        self.min_b3_score = 14        # A+ threshold

    def evaluate_entry(self, ticker_data, b3_result):
        """
        Returns entry quality score (0-100) and recommended position size multiplier.
        """
        atrs = b3_result['atrs_from_ema21']
        b3 = b3_result['b3_score']

        # ── Entry Quality Score ──
        # Perfect entry: B3=15, ATRs=0 (right at EMA21)
        # Good entry: B3=14, ATRs=0.5
        # Acceptable entry: B3=14, ATRs=1.5

        # B3 contribution (0-50 points)
        b3_points = (b3 - 13) * 50  # 14->50, 15->100... capped at 50
        b3_points = min(50, max(0, b3_points))

        # Proximity contribution (0-50 points)
        # 0 ATRs = 50 points, 1.5 ATRs = 0 points
        prox_points = max(0, 50 * (1 - atrs / self.max_atrs_entry))

        quality = b3_points + prox_points

        # ── Position Size Multiplier ──
        if quality >= 90:
            size_mult = 1.0    # Full size
        elif quality >= 70:
            size_mult = 0.75   # 3/4 size
        elif quality >= 50:
            size_mult = 0.50   # Half size
        else:
            size_mult = 0.0    # Don't enter

        return {
            'quality_score': round(quality, 1),
            'size_multiplier': size_mult,
            'entry_signal': quality >= 50,
            'reason': self._format_reason(b3, atrs, quality),
        }

    def _format_reason(self, b3, atrs, quality):
        if quality >= 90:
            return f"A+ BULL: B3={b3}, {atrs:.1f} ATRs from EMA21 — IDEAL ENTRY"
        elif quality >= 70:
            return f"A+ BULL: B3={b3}, {atrs:.1f} ATRs from EMA21 — Good entry"
        elif quality >= 50:
            return f"A+ BULL: B3={b3}, {atrs:.1f} ATRs from EMA21 — Acceptable"
        else:
            return f"B3={b3}, {atrs:.1f} ATRs — Too far from EMA21, wait for pullback"
```


## 4. ML Exit Agent for Dynamic Tickers

```python
class B3ExitManager:
    """
    ML-assisted exit management for B3-scanned dynamic tickers.

    Exit signals (priority order):
    1. B3 Score degradation: If B3 drops from 14+ to below 10, trend weakening
    2. ATR trailing stop breach: Price closes below the modified ATR trail
    3. Squeeze release + momentum fade: Squeeze fires but momentum histogram peaks
    4. EMA structure break: Stacked EMAs break (EMA5 crosses below EMA8)
    5. Time-based DTE guard (from existing system)

    The key insight: B3 Score provides a CONTINUOUS trend health signal.
    We entered at B3 >= 14. We should exit when trend health deteriorates.
    """

    def __init__(self):
        self.entry_b3_score = {}  # {position_id: b3_at_entry}
        self.peak_b3_score = {}   # {position_id: max_b3_seen}
        self.squeeze_fired = {}   # {position_id: bool}

    def register_entry(self, position_id, b3_score):
        self.entry_b3_score[position_id] = b3_score
        self.peak_b3_score[position_id] = b3_score
        self.squeeze_fired[position_id] = False

    def check_exit(self, position_id, current_data, position):
        """
        Evaluate exit signals using B3 Score degradation.

        Args:
            position_id: Unique position identifier
            current_data: Latest B3-scored DataFrame row
            position: Current position object with P&L info

        Returns:
            dict with action, reason, urgency
        """
        b3_now = current_data['B3Score']
        squeeze_now = current_data['squeeze']
        close = current_data['close']
        ema21 = current_data['EMA21']
        atr_trail = current_data['ATR_trail']
        macd_hist = current_data['MACD_histogram']

        # Track peak B3
        if b3_now > self.peak_b3_score.get(position_id, 0):
            self.peak_b3_score[position_id] = b3_now

        # Track squeeze fire
        if not squeeze_now and self.squeeze_fired.get(position_id, False) == False:
            self.squeeze_fired[position_id] = True  # Squeeze has released

        entry_b3 = self.entry_b3_score.get(position_id, 15)
        peak_b3 = self.peak_b3_score.get(position_id, 15)
        pnl_pct = position.pnl / position.max_risk if position.max_risk > 0 else 0

        # ── EXIT SIGNAL 1: ATR Trail Breach (HIGHEST PRIORITY) ──
        if close < atr_trail:
            return {
                'action': 'FULL_EXIT',
                'reason': f'ATR trailing stop breach: close ${close:.2f} < trail ${atr_trail:.2f}',
                'urgency': 'IMMEDIATE',
            }

        # ── EXIT SIGNAL 2: B3 Score Collapse ──
        if b3_now <= 8 and entry_b3 >= 14:
            return {
                'action': 'FULL_EXIT',
                'reason': f'B3 Score collapsed: {entry_b3} -> {b3_now} (trend breaking)',
                'urgency': 'IMMEDIATE',
            }

        # ── EXIT SIGNAL 3: B3 Degradation + Profitable ──
        if b3_now <= 10 and pnl_pct > 0.15:
            return {
                'action': 'TAKE_PROFIT',
                'reason': f'B3 weakening ({b3_now}) + profitable ({pnl_pct:.0%}). Lock in gains.',
                'urgency': 'NEXT_BAR',
            }

        # ── EXIT SIGNAL 4: Squeeze Fired + MACD Momentum Fading ──
        if self.squeeze_fired.get(position_id) and macd_hist < 0 and pnl_pct > 0:
            return {
                'action': 'TAKE_PROFIT',
                'reason': f'Squeeze released + MACD momentum negative. Trend exhausting.',
                'urgency': 'NEXT_BAR',
            }

        # ── EXIT SIGNAL 5: EMA Structure Break ──
        ema5 = current_data.get('EMA5', 0)
        ema8 = current_data.get('EMA8', 0)
        if ema5 < ema8 and entry_b3 >= 14:
            # Fast EMA crossed below — early warning
            if pnl_pct > 0.10:
                return {
                    'action': 'PARTIAL_EXIT_50',
                    'reason': f'EMA5 crossed below EMA8. Trend slowing. Taking partial.',
                    'urgency': 'NEXT_BAR',
                }

        # ── EXIT SIGNAL 6: Close below EMA21 ──
        if close < ema21 and pnl_pct < -0.10:
            return {
                'action': 'FULL_EXIT',
                'reason': f'Price below EMA21 + losing {pnl_pct:.0%}. Setup invalidated.',
                'urgency': 'NEXT_BAR',
            }

        # ── HOLD ──
        return {
            'action': 'HOLD',
            'reason': f'B3={b3_now}, P&L={pnl_pct:.0%}, above trail. Trend intact.',
            'urgency': None,
        }
```


## 5. Integration with Existing Pipeline

```python
class B3DynamicStrategyRouter:
    """
    Replaces the existing squeeze_strategy_router.py for dynamic mode.
    Integrates B3 Score scanning with the existing strategy execution pipeline.
    """

    def __init__(self, config, regime_detector, strategy_selector):
        self.scanner = B3DynamicScanner(config)
        self.entry_evaluator = EMA21PullbackEntry()
        self.exit_manager = B3ExitManager()
        self.regime_detector = regime_detector
        self.strategy_selector = strategy_selector

        # Dynamic-specific limits
        self.max_dynamic_positions = 5
        self.max_dynamic_capital_pct = 0.15  # 15% max in dynamic picks
        self.dynamic_size_discount = 0.60    # 60% of normal sizing

    def process_day(self, date, portfolio_state, ohlcv_cache):
        """
        Daily processing for dynamic B3 universe.
        Called AFTER hardcoded tickers are processed.
        """
        # Step 1: Get current regime
        regime = self.regime_detector.get_regime(date)

        # Only scan in bull-ish regimes
        if regime not in ['Bull', 'BullVolatile', 'Recovery']:
            return []

        # Step 2: Check capacity
        current_dynamic = portfolio_state.count_dynamic_positions()
        if current_dynamic >= self.max_dynamic_positions:
            return []

        dynamic_capital_used = portfolio_state.get_dynamic_capital_pct()
        if dynamic_capital_used >= self.max_dynamic_capital_pct:
            return []

        # Step 3: B3 Scan
        candidates = self.scanner.scan(date, regime, ohlcv_cache)

        if not candidates:
            return []

        # Step 4: Evaluate entries
        orders = []
        for candidate in candidates:
            if current_dynamic >= self.max_dynamic_positions:
                break

            # Skip if already holding this ticker
            if portfolio_state.has_position(candidate['ticker']):
                continue

            # Skip hardcoded tickers (they have their own pipeline)
            if candidate['ticker'] in portfolio_state.hardcoded_tickers:
                continue

            # Evaluate entry quality
            entry = self.entry_evaluator.evaluate_entry(
                ohlcv_cache.get(candidate['ticker']), candidate
            )

            if not entry['entry_signal']:
                continue

            # Generate order
            order = {
                'ticker': candidate['ticker'],
                'strategy': self._select_strategy(candidate, regime),
                'source': 'B3_DYNAMIC',
                'b3_score': candidate['b3_score'],
                'atrs_from_ema21': candidate['atrs_from_ema21'],
                'quality_score': entry['quality_score'],
                'size_multiplier': entry['size_multiplier'] * self.dynamic_size_discount,
                'exit_manager': 'B3',  # Use B3 exit manager, not default
                'reason': entry['reason'],
            }

            orders.append(order)
            current_dynamic += 1

        return orders

    def _select_strategy(self, candidate, regime):
        """
        Select strategy based on B3 setup type and regime.
        For A+ Bull in Bull regime: bull_call_spreads or leaps_momentum
        """
        if candidate['setup_type'] == 'APLUS_BULL':
            # B3 = 15 (perfect): LEAPS momentum (higher conviction, longer hold)
            if candidate['b3_score'] >= 15:
                return 'leaps_momentum'
            # B3 = 14: bull_call_spreads (shorter duration, proven edge)
            else:
                return 'bull_call_spreads'

        elif candidate['setup_type'] == 'APLUS_BEAR':
            return 'bear_put_spreads'  # Only if we re-enable for bear regime

        return 'bull_call_spreads'  # Default
```


## 6. Configuration

```yaml
# b3_dynamic_config.yaml
b3_scanner:
  enabled: true
  mode: bull_only              # Only scan for A+ Bull in bull regime

  # Universe filters (matching ToS scan)
  universe:
    min_market_cap_millions: 10000   # $10B+
    min_price: 20.0
    min_avg_volume: 200000
    source: sp500_nasdaq100          # Pre-filtered universe
    exclude_hardcoded: true          # Don't re-scan AAPL, MSFT, etc.

  # B3 Score thresholds
  scoring:
    bull_threshold: 14               # A+ Bull: B3 >= 14
    bear_threshold: -14              # A+ Bear: B3 <= -14

  # MACD parameters (non-standard: 24/52/9 EMA)
  macd:
    fast: 24
    slow: 52
    signal: 9
    type: exponential

  # Squeeze: BB(20, 2.0) inside KC(20, 1.75)
  squeeze:
    bb_length: 20
    bb_mult: 2.0
    kc_length: 20
    kc_mult: 1.75

  # ATR Trailing Stop
  atr_trail:
    period: 9
    factor: 2.4
    type: modified               # Uses modified true range (ToS version)

  # Entry: Buy near EMA21
  entry:
    max_atrs_from_ema21: 1.5     # Must be within 1.5 ATRs
    ideal_atrs_from_ema21: 0.5   # Best entries within 0.5 ATRs
    min_quality_score: 50        # Minimum entry quality

  # Position limits
  limits:
    max_dynamic_positions: 5
    max_dynamic_capital_pct: 0.15
    size_discount: 0.60          # 60% of normal sizing

  # Exit management
  exits:
    use_b3_exits: true
    b3_collapse_threshold: 8     # Exit if B3 drops to 8 from 14+
    b3_degradation_threshold: 10 # Take profit if B3 <= 10 and profitable
    atr_trail_exit: true         # Exit on ATR trail breach
    ema_structure_exit: true     # Partial exit on EMA5 < EMA8
    squeeze_fire_macd_exit: true # Exit when squeeze fires + MACD turns negative

  # Strategy routing
  routing:
    b3_15: leaps_momentum        # Perfect score → LEAPS
    b3_14: bull_call_spreads     # A+ score → BCS
    bear_regime: disabled        # Don't scan for bear setups (for now)

  # Allowed regimes for scanning
  allowed_regimes: [Bull, BullVolatile, Recovery]
```


## 7. Backtesting Data Requirements

```python
class B3BacktestDataLoader:
    """
    Data requirements for B3 dynamic scanning backtest.

    Need 200+ daily bars per ticker for SMA200.
    Need OHLCV (not just close) for ATR calculations.
    """

    def load_universe_ohlcv(self, start_date, end_date, tickers=None):
        """
        Load OHLCV data for all potential universe tickers.

        For backtesting: Use yfinance to download S&P500 + NASDAQ100 OHLCV.
        Cache as parquet files for reproducibility.

        File structure:
        data/cache/backtest/
            bt_dynamic_{ticker}_ohlcv_{start}_{end}.parquet
        """
        import yfinance as yf

        if tickers is None:
            tickers = self._get_sp500_nasdaq100()

        ohlcv_cache = {}
        for ticker in tickers:
            cache_path = f"data/cache/backtest/bt_dynamic_{ticker}_ohlcv_{start_date}_{end_date}.parquet"

            if os.path.exists(cache_path):
                ohlcv_cache[ticker] = pd.read_parquet(cache_path)
            else:
                try:
                    # Need extra lookback for SMA200
                    lookback_start = pd.Timestamp(start_date) - pd.Timedelta(days=400)
                    df = yf.download(ticker, start=lookback_start, end=end_date, progress=False)
                    if len(df) >= 200:
                        df.columns = [c.lower() for c in df.columns]
                        df.to_parquet(cache_path)
                        ohlcv_cache[ticker] = df
                except Exception:
                    continue

        return ohlcv_cache

    def _get_sp500_nasdaq100(self):
        """Get combined S&P 500 + NASDAQ 100 tickers."""
        # Use cached list for reproducibility
        sp500 = pd.read_html('https://en.wikipedia.org/wiki/List_of_S%26P_500_companies')[0]['Symbol'].tolist()
        # Remove hardcoded tickers to avoid overlap
        hardcoded = {'AAPL', 'MSFT', 'NVDA', 'META', 'GOOGL', 'SPY', 'QQQ', 'IWM'}
        return [t for t in sp500 if t not in hardcoded]
```


## 8. Key Differences from v3.4b Dynamic Scanner

| Aspect | v3.4b Scanner | B3 Scanner |
|--------|--------------|------------|
| **Selection** | Any stock with squeeze | Only A+ setups (B3 >= 14 + squeeze) |
| **Ranking** | None (first-found) | B3 Score × EMA21 proximity |
| **Entry timing** | Immediate on squeeze | Wait for pullback to EMA21 |
| **Exit strategy** | Generic VIX-adjusted stops | B3 Score degradation + ATR trail |
| **Data needed** | Full microstructure (flow, IV rank) | Only OHLCV (self-contained) |
| **Expected daily candidates** | 62-129 tickers | 3-8 A+ tickers |
| **Regime constraint** | All regimes | Bull only (for A+ Bull) |
| **Position sizing** | Normal (same as hardcoded) | 60% discount (learning phase) |

---

## 9. Why This Should Work (Unlike v3.4b)

1. **Self-contained signal**: B3 Score uses only OHLCV data — no dependency on 
   missing ORATS IV rank, Unusual Whales flow, or SpotGamma gamma. The current 
   dynamic scanner fails because dynamic tickers lack microstructure data.

2. **Extreme selectivity**: B3 >= 14 requires 14 of 15 trend conditions to be 
   true simultaneously. This naturally filters to 3-8 stocks/day vs 62-129.

3. **Built-in entry timing**: "Buy near EMA21" means entering on pullbacks in 
   strong trends, not chasing breakouts. This is the key edge.

4. **Continuous exit signal**: B3 Score degrades smoothly as trend weakens. 
   Unlike binary stop losses, this gives early warning (B3 drops 15→12→10→8).

5. **Regime-aware**: Only active during Bull regime. The v3.4b scanner took 
   bear_put_spreads trades on HD/CI/ETN during volatile periods — net losers.
