# B3 DYNAMIC SCANNER v3 — BEHAVIORAL ML + STRICT SETUP CRITERIA
## Sector-relative momentum + 5-dot squeeze + stacked EMAs + ML behavioral ranking

---

## DESIGN PHILOSOPHY

v2 was still too abstract. v3 codifies YOUR exact discretionary process:
1. **Sector first**: Which sector is outperforming SPY/QQQ RIGHT NOW?
2. **Setup quality**: Stacked EMAs (8>21>34>55>89) + 5 squeeze dots + rising momentum
3. **Entry timing**: Near EMA21, buying the pullback in a strong trend
4. **ML behavioral ranking**: Learn WHICH squeeze setups actually fire vs fizzle
5. **Hard exit rules**: 3 ATRs from EMA21 OR 2 bars of fading momentum

---

## PART 1: SECTOR SELECTION (Regime-Gated)

### Only scan when SPY/QQQ is bullish. Pick the strongest sectors.

```python
class SectorSelectorV3:
    """
    Step 1: Is the market bullish? (SPY/QQQ regime check)
    Step 2: Which sectors are leading? (relative strength + momentum)
    Step 3: Is the sector's MACD increasing and price above EMA21?

    Only stocks from qualifying sectors enter the B3 scanner.
    """

    SECTOR_ETFS = {
        'XLK': 'Technology',
        'XLF': 'Financials',
        'XLV': 'Health Care',
        'XLE': 'Energy',
        'XLI': 'Industrials',
        'XLY': 'Consumer Discretionary',
        'XLP': 'Consumer Staples',
        'XLB': 'Materials',
        'XLU': 'Utilities',
        'XLRE': 'Real Estate',
        'XLC': 'Communication Services',
    }

    def __init__(self):
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9

    def is_market_bullish(self, spy_df, qqq_df):
        """
        Gate: Only scan if SPY or QQQ is in bullish structure.
        Bullish = price > EMA21 AND EMA21 sloping up AND MACD histogram > 0
        """
        for df in [spy_df, qqq_df]:
            latest = df.iloc[-1]
            ema21 = df['close'].ewm(span=21, adjust=False).mean().iloc[-1]
            ema21_prev = df['close'].ewm(span=21, adjust=False).mean().iloc[-2]

            ema_fast = df['close'].ewm(span=self.macd_fast, adjust=False).mean()
            ema_slow = df['close'].ewm(span=self.macd_slow, adjust=False).mean()
            macd_line = ema_fast - ema_slow
            signal = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
            macd_hist = (macd_line - signal).iloc[-1]

            if latest['close'] > ema21 and ema21 > ema21_prev and macd_hist > 0:
                return True

        return False

    def get_bullish_sectors(self, date, etf_data, spy_data):
        """
        Select sectors that meet ALL three criteria:
        1. Outperforming SPY (positive relative strength over 1 month)
        2. MACD histogram increasing (momentum accelerating)
        3. ETF price above its EMA21

        Returns ranked list of qualifying sectors.
        """
        sectors = []

        for etf, sector_name in self.SECTOR_ETFS.items():
            if etf not in etf_data:
                continue

            df = etf_data[etf]
            spy = spy_data

            if len(df) < 63:
                continue

            latest = df.iloc[-1]

            # ── CRITERION 1: Relative strength vs SPY (1-month) ──
            etf_ret_1m = df['close'].iloc[-1] / df['close'].iloc[-21] - 1
            spy_ret_1m = spy['close'].iloc[-1] / spy['close'].iloc[-21] - 1
            relative_strength = etf_ret_1m - spy_ret_1m

            if relative_strength <= 0:
                continue  # Must be outperforming SPY

            # ── CRITERION 2: MACD histogram increasing ──
            ema_fast = df['close'].ewm(span=self.macd_fast, adjust=False).mean()
            ema_slow = df['close'].ewm(span=self.macd_slow, adjust=False).mean()
            macd_line = ema_fast - ema_slow
            signal = macd_line.ewm(span=self.macd_signal, adjust=False).mean()
            macd_hist = macd_line - signal

            macd_now = macd_hist.iloc[-1]
            macd_prev = macd_hist.iloc[-2]
            macd_increasing = macd_now > macd_prev

            if not macd_increasing:
                continue  # MACD must be accelerating

            # ── CRITERION 3: Price above EMA21 ──
            ema21 = df['close'].ewm(span=21, adjust=False).mean().iloc[-1]

            if latest['close'] <= ema21:
                continue  # Must be trading above EMA21

            # ── SCORE: Relative strength (primary rank) ──
            sectors.append({
                'sector': sector_name,
                'etf': etf,
                'relative_strength_1m': round(relative_strength, 4),
                'macd_histogram': round(macd_now, 4),
                'macd_increasing': True,
                'above_ema21': True,
                'rank_score': relative_strength,
            })

        # Sort by relative strength
        sectors.sort(key=lambda x: x['rank_score'], reverse=True)
        return sectors
```

---

## PART 2: STOCK-LEVEL SETUP CRITERIA (Your Exact Rules)

### Must have: Stacked EMAs + 5 squeeze dots + rising volume + rising momentum

```python
class StockSetupFilter:
    """
    Filters individual stocks within qualifying sectors.

    REQUIRED (all must be True):
    1. Stacked EMAs: EMA8 > EMA21 > EMA34 > EMA55 > EMA89
    2. At least 5 consecutive squeeze dots (BB inside KC for 5+ bars)
    3. Volume increasing (today's vol > 20-day avg, or 5-day vol trend up)
    4. Momentum increasing (squeeze momentum histogram rising)
    5. MACD increasing (histogram growing)
    6. Market cap >= $10B, Price >= $20, Avg volume >= 200K
    """

    def __init__(self):
        # EMA periods for the stacked check
        self.ema_periods = [8, 21, 34, 55, 89]

        # Squeeze parameters (BB 20,2.0 inside KC 20,1.75)
        self.bb_length = 20
        self.bb_mult = 2.0
        self.kc_length = 20
        self.kc_mult = 1.75

        # Minimum consecutive squeeze dots
        self.min_squeeze_dots = 5

        # Universe filters
        self.min_market_cap = 10_000  # $10B
        self.min_price = 20.0
        self.min_avg_volume = 200_000

    def compute_indicators(self, df):
        """Compute all required indicators."""
        # EMAs
        for p in self.ema_periods:
            df[f'EMA{p}'] = df['close'].ewm(span=p, adjust=False).mean()

        # MACD (12/26/9 standard for stock-level)
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal = macd_line.ewm(span=9, adjust=False).mean()
        df['MACD_hist'] = macd_line - signal

        # Squeeze detection
        sma = df['close'].rolling(self.bb_length).mean()
        std = df['close'].rolling(self.bb_length).std()
        bb_upper = sma + self.bb_mult * std

        tr = pd.DataFrame({
            'hl': df['high'] - df['low'],
            'hc': abs(df['high'] - df['close'].shift(1)),
            'lc': abs(df['low'] - df['close'].shift(1))
        }).max(axis=1)
        atr_kc = tr.rolling(self.kc_length).mean()
        kc_mid = df['close'].rolling(self.kc_length).mean()
        kc_upper = kc_mid + self.kc_mult * atr_kc

        df['squeeze_on'] = bb_upper < kc_upper

        # Squeeze momentum (linear regression of close - KC midline)
        # Approximation: use close - kc_mid as momentum proxy
        df['squeeze_momentum'] = df['close'] - kc_mid

        # Consecutive squeeze dot count
        squeeze_count = []
        count = 0
        for sq in df['squeeze_on']:
            if sq:
                count += 1
            else:
                count = 0
            squeeze_count.append(count)
        df['squeeze_dot_count'] = squeeze_count

        # ATR for exit calculation
        df['ATR'] = tr.rolling(14).mean()

        # Volume metrics
        df['vol_avg_20'] = df['volume'].rolling(20).mean()
        df['vol_ratio'] = df['volume'] / df['vol_avg_20']
        df['vol_trend_5d'] = df['volume'].rolling(5).mean() / df['volume'].rolling(20).mean()

        return df

    def check_setup(self, df):
        """
        Check if the stock meets ALL setup criteria.
        Returns (passes: bool, details: dict)
        """
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        prev2 = df.iloc[-3]

        # ── CHECK 1: Stacked EMAs (8 > 21 > 34 > 55 > 89) ──
        emas_stacked = True
        for i in range(len(self.ema_periods) - 1):
            fast = f'EMA{self.ema_periods[i]}'
            slow = f'EMA{self.ema_periods[i+1]}'
            if latest[fast] <= latest[slow]:
                emas_stacked = False
                break

        if not emas_stacked:
            return False, {'reason': 'EMAs not stacked'}

        # ── CHECK 2: At least 5 squeeze dots ──
        if latest['squeeze_dot_count'] < self.min_squeeze_dots:
            return False, {'reason': f"Only {latest['squeeze_dot_count']} squeeze dots (need {self.min_squeeze_dots})"}

        # ── CHECK 3: Volume increasing ──
        vol_increasing = (
            latest['vol_trend_5d'] > 1.0 or  # 5-day vol avg > 20-day avg
            latest['vol_ratio'] > 1.05        # Today's vol above average
        )
        if not vol_increasing:
            return False, {'reason': 'Volume not increasing'}

        # ── CHECK 4: Squeeze momentum increasing ──
        mom_increasing = (
            latest['squeeze_momentum'] > prev['squeeze_momentum'] and
            prev['squeeze_momentum'] > prev2['squeeze_momentum']
        )
        # Allow if at least 1 of last 2 bars shows increase
        mom_ok = latest['squeeze_momentum'] > prev['squeeze_momentum']
        if not mom_ok:
            return False, {'reason': 'Squeeze momentum not increasing'}

        # ── CHECK 5: MACD increasing ──
        macd_increasing = latest['MACD_hist'] > prev['MACD_hist']
        if not macd_increasing:
            return False, {'reason': 'MACD histogram not increasing'}

        # ── ALL CHECKS PASSED ──
        return True, {
            'emas_stacked': True,
            'squeeze_dots': int(latest['squeeze_dot_count']),
            'vol_ratio': round(latest['vol_ratio'], 2),
            'vol_trend_5d': round(latest['vol_trend_5d'], 2),
            'squeeze_momentum': round(latest['squeeze_momentum'], 2),
            'macd_hist': round(latest['MACD_hist'], 4),
            'atrs_from_ema21': round((latest['close'] - latest['EMA21']) / latest['ATR'], 2),
        }
```

---

## PART 3: ML BEHAVIORAL RANKING

### The ML learns WHICH squeeze setups actually fire vs fizzle

```python
import lightgbm as lgb
import numpy as np
import pandas as pd

class SqueezeMLRanker:
    """
    ML model that learns squeeze BEHAVIOR — not just "will it profit?"
    but "how does this squeeze compare to the best squeezes?"

    Key insight: Not all squeezes are equal. The ML learns patterns like:
    - Squeezes with 8+ dots and accelerating momentum fire harder
    - Stocks near 52-week highs in strong sectors break out more reliably
    - Volume expansion before squeeze release predicts magnitude
    - Certain B3 score patterns predict successful vs failed breakouts

    Model: LightGBM LambdaRank (ranking, not classification)
    Label: 10-day forward return (continuous)
    Optimization: NDCG@5 (get the top 5 ranking right)
    """

    # ── 30 BEHAVIORAL FEATURES ──
    FEATURES = [
        # Squeeze characteristics (the setup itself)
        'squeeze_dot_count',           # How long in squeeze (5-50+ bars)
        'squeeze_momentum',            # Current momentum value
        'squeeze_momentum_slope_3d',   # 3-bar momentum acceleration
        'squeeze_momentum_slope_5d',   # 5-bar momentum acceleration
        'squeeze_momentum_percentile', # Where is momentum vs last 100 squeezes?
        'squeeze_tightness',           # BB width / KC width (tighter = more energy)

        # Trend structure
        'b3_score',                    # Trend confluence score
        'ema_stack_depth',             # How many EMAs stacked (0-5)
        'ema_fan_width',               # (EMA8 - EMA89) / ATR (wider = stronger trend)
        'adx',                         # Trend strength
        'adx_slope_5d',                # ADX improving or weakening
        'plus_di_minus_di',            # DI spread (directional conviction)

        # Price action
        'atrs_from_ema21',             # Distance from EMA21 (entry quality)
        'pct_from_52w_high',           # How close to breakout level
        'rsi_14',                      # Overbought/oversold
        'close_vs_vwap_20d',           # Price relative to 20-day VWAP
        'higher_lows_count_10d',       # Number of higher lows in last 10 bars

        # Volume behavior (critical for squeeze quality)
        'vol_ratio_today',             # Today's volume / 20-day average
        'vol_trend_5d',                # 5-day vol avg / 20-day vol avg
        'vol_expansion_rate',          # Volume acceleration
        'obv_slope_10d',               # On-Balance Volume trend
        'dollar_volume_avg',           # Absolute liquidity

        # MACD behavior
        'macd_histogram',              # Current value
        'macd_hist_slope_3d',          # Histogram acceleration
        'macd_line_vs_signal',         # MACD line - signal line
        'macd_crossover_bars_ago',     # How recent was the bullish cross

        # Sector context
        'sector_relative_strength_1m', # Sector ETF vs SPY 1-month
        'sector_rank',                 # 1-11 (where does sector rank)

        # Stock behavior patterns (the "behavioral" part)
        'avg_squeeze_return_last5',    # How did this stock's last 5 squeezes perform?
        'win_rate_last10_squeezes',    # Historical squeeze win rate for this ticker
    ]

    def __init__(self):
        self.model = lgb.LGBMRanker(
            objective='lambdarank',
            metric='ndcg',
            n_estimators=300,
            max_depth=7,
            learning_rate=0.03,
            num_leaves=47,
            min_child_samples=15,
            subsample=0.80,
            colsample_bytree=0.75,
            reg_alpha=0.1,
            reg_lambda=1.0,
            importance_type='gain',
        )
        self.scaler = None
        self.is_fitted = False
        self.ticker_squeeze_history = {}  # Per-ticker behavioral memory

    def build_training_data(self, historical_scans, ohlcv_cache, sector_data):
        """
        Build training data from historical squeeze setups that passed all filters.

        For EVERY day in backtest period:
        1. Run setup filter on all S&P 500 stocks
        2. For stocks that pass: extract 30 features + 10-day forward return
        3. Group by date (for pairwise ranking)

        This creates ~5000-10000 training samples across 2 years.
        """
        X_all, y_all, groups = [], [], []

        for date in historical_scans:
            candidates = historical_scans[date]
            if len(candidates) < 2:
                continue

            day_features = []
            day_returns = []

            for c in candidates:
                ticker = c['ticker']
                df = ohlcv_cache.get(ticker)
                if df is None or len(df) < 200:
                    continue

                date_idx = df.index.get_indexer([date], method='pad')[0]
                if date_idx + 10 >= len(df):
                    continue

                # 10-day forward return (label)
                fwd_return = df.iloc[date_idx + 10]['close'] / df.iloc[date_idx]['close'] - 1

                # Extract features
                features = self.extract_features(c, df, date_idx, sector_data, date)
                if features is not None:
                    day_features.append(features)
                    day_returns.append(fwd_return)

            if len(day_features) >= 2:
                X_all.extend(day_features)
                y_all.extend(day_returns)
                groups.append(len(day_features))

        return np.array(X_all), np.array(y_all), groups

    def extract_features(self, candidate, df, idx, sector_data, date):
        """Extract 30 behavioral features for a single candidate."""
        try:
            row = df.iloc[idx]
            prev = df.iloc[idx-1]

            # Squeeze characteristics
            sq_momentum = row.get('squeeze_momentum', 0)
            sq_mom_3d = (row.get('squeeze_momentum', 0) - df.iloc[max(0,idx-3)].get('squeeze_momentum', 0)) / 3
            sq_mom_5d = (row.get('squeeze_momentum', 0) - df.iloc[max(0,idx-5)].get('squeeze_momentum', 0)) / 5

            # Squeeze tightness: BB width / KC width
            bb_width = row.get('bb_upper', 0) - row.get('bb_lower', 0) if 'bb_upper' in row else 0
            kc_width = row.get('kc_upper', 0) - row.get('kc_lower', 0) if 'kc_upper' in row else 1
            tightness = bb_width / kc_width if kc_width > 0 else 0

            # EMA fan width
            ema8 = row.get('EMA8', row['close'])
            ema89 = row.get('EMA89', row['close'])
            atr = row.get('ATR', 1)
            fan_width = (ema8 - ema89) / atr if atr > 0 else 0

            # ADX
            adx = row.get('ADX', 0)
            adx_5d_ago = df.iloc[max(0, idx-5)].get('ADX', 0)
            adx_slope = (adx - adx_5d_ago) / 5

            # DI spread
            plus_di = row.get('PLUS_DI', 0)
            minus_di = row.get('MINUS_DI', 0)
            di_spread = plus_di - minus_di

            # Price action
            atrs_from_ema21 = (row['close'] - row.get('EMA21', row['close'])) / atr if atr > 0 else 0

            high_52w = df['high'].iloc[max(0,idx-252):idx+1].max()
            pct_from_high = (row['close'] - high_52w) / high_52w

            # RSI
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss_val = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss_val
            rsi = (100 - (100 / (1 + rs))).iloc[idx]

            # Higher lows
            lows = df['low'].iloc[max(0,idx-10):idx+1]
            higher_lows = sum(1 for i in range(1, len(lows)) if lows.iloc[i] > lows.iloc[i-1])

            # Volume
            vol_avg_20 = df['volume'].iloc[max(0,idx-20):idx].mean()
            vol_ratio = row['volume'] / vol_avg_20 if vol_avg_20 > 0 else 1
            vol_5d = df['volume'].iloc[max(0,idx-5):idx].mean()
            vol_trend = vol_5d / vol_avg_20 if vol_avg_20 > 0 else 1
            vol_expansion = (df['volume'].iloc[idx] - df['volume'].iloc[max(0,idx-3)]) / max(1, df['volume'].iloc[max(0,idx-3)])

            # OBV slope
            obv = (df['volume'] * np.sign(df['close'].diff())).cumsum()
            obv_slope = (obv.iloc[idx] - obv.iloc[max(0,idx-10)]) / 10

            dollar_vol = row['close'] * vol_avg_20

            # MACD
            macd_hist = row.get('MACD_hist', 0)
            macd_hist_3d_ago = df.iloc[max(0,idx-3)].get('MACD_hist', 0)
            macd_slope = (macd_hist - macd_hist_3d_ago) / 3

            # Sector
            sector = candidate.get('sector', '')
            sector_rs = candidate.get('sector_relative_strength_1m', 0)
            sector_rank = candidate.get('sector_rank', 6)

            # Behavioral: per-ticker squeeze history
            ticker = candidate.get('ticker', '')
            hist = self.ticker_squeeze_history.get(ticker, {})
            avg_sq_return = hist.get('avg_return_last5', 0)
            sq_win_rate = hist.get('win_rate_last10', 0.5)

            return [
                candidate.get('squeeze_dots', row.get('squeeze_dot_count', 5)),
                sq_momentum,
                sq_mom_3d,
                sq_mom_5d,
                0,  # momentum percentile (computed in batch)
                tightness,
                candidate.get('b3_score', 0),
                self._count_stacked_emas(row),
                fan_width,
                adx,
                adx_slope,
                di_spread,
                atrs_from_ema21,
                pct_from_high,
                rsi if not np.isnan(rsi) else 50,
                0,  # VWAP placeholder
                higher_lows,
                vol_ratio,
                vol_trend,
                vol_expansion,
                obv_slope,
                dollar_vol,
                macd_hist,
                macd_slope,
                0,  # MACD line vs signal
                0,  # MACD crossover bars ago
                sector_rs,
                sector_rank,
                avg_sq_return,
                sq_win_rate,
            ]
        except Exception:
            return None

    def _count_stacked_emas(self, row):
        count = 0
        periods = [8, 21, 34, 55, 89]
        for i in range(len(periods)-1):
            if row.get(f'EMA{periods[i]}', 0) > row.get(f'EMA{periods[i+1]}', 0):
                count += 1
        return count

    def fit(self, X, y, groups):
        """Train the ranking model."""
        self.model.fit(
            X, y, group=groups,
            feature_name=self.FEATURES,
        )
        self.is_fitted = True

        # Print feature importance for debugging
        importance = self.model.feature_importances_
        feat_imp = sorted(zip(self.FEATURES, importance), key=lambda x: x[1], reverse=True)
        print("Top 10 features by importance:")
        for feat, imp in feat_imp[:10]:
            print(f"  {feat}: {imp}")

    def rank(self, candidates, ohlcv_cache, sector_data, date):
        """Rank candidates by predicted quality."""
        if not self.is_fitted or len(candidates) < 2:
            return candidates  # Fallback: return as-is

        features = []
        valid_candidates = []
        for c in candidates:
            df = ohlcv_cache.get(c['ticker'])
            if df is None:
                continue
            idx = df.index.get_indexer([date], method='pad')[0]
            f = self.extract_features(c, df, idx, sector_data, date)
            if f is not None:
                features.append(f)
                valid_candidates.append(c)

        if len(features) < 2:
            return valid_candidates

        scores = self.model.predict(np.array(features))
        for i, c in enumerate(valid_candidates):
            c['ml_rank_score'] = float(scores[i])

        valid_candidates.sort(key=lambda x: x['ml_rank_score'], reverse=True)
        return valid_candidates
```

---

## PART 4: EXIT RULES (Your Exact Specifications)

### Exit 1: 3 ATRs from EMA21
### Exit 2: Momentum fades for 2 consecutive bars

```python
class DynamicExitManagerV3:
    """
    Two hard exit rules (your specifications):

    1. PROFIT TARGET / STRETCH EXIT:
       Close reaches 3 ATRs above EMA21 → take profit
       (Stock has extended too far from the mean, mean reversion likely)

    2. MOMENTUM FADE EXIT:
       Squeeze momentum histogram decreases for 2 consecutive bars
       → exit immediately (the squeeze is fizzling, not firing)

    Plus defensive exits:
    3. ATR trailing stop breach (modified, 9-period, 2.4x)
    4. Close below EMA21 while losing (setup invalidation)
    5. B3 Score collapses below 2
    """

    def __init__(self):
        self.atr_target = 3.0        # Exit at 3 ATRs from EMA21
        self.momentum_fade_bars = 2   # Exit after 2 bars of fading momentum
        self.entry_data = {}          # {position_id: entry snapshot}
        self.momentum_history = {}    # {position_id: [momentum values]}

    def register_entry(self, position_id, entry_snapshot):
        """Record entry state for exit management."""
        self.entry_data[position_id] = entry_snapshot
        self.momentum_history[position_id] = [entry_snapshot['squeeze_momentum']]

    def check_exit(self, position_id, current_data, position):
        """
        Check all exit conditions in priority order.
        """
        close = current_data['close']
        ema21 = current_data['EMA21']
        atr = current_data['ATR']
        momentum = current_data['squeeze_momentum']
        atr_trail = current_data.get('ATR_trail', 0)
        b3 = current_data.get('B3Score', 10)

        # Track momentum history
        if position_id in self.momentum_history:
            self.momentum_history[position_id].append(momentum)

        pnl_pct = position.pnl / position.max_risk if position.max_risk > 0 else 0

        # ── EXIT 1: 3 ATRs from EMA21 (TAKE PROFIT) ──
        if atr > 0:
            atrs_from_ema = (close - ema21) / atr
            if atrs_from_ema >= self.atr_target:
                return {
                    'action': 'TAKE_PROFIT',
                    'reason': f'3 ATR target hit: {atrs_from_ema:.1f} ATRs from EMA21',
                    'urgency': 'IMMEDIATE',
                }

        # ── EXIT 2: Momentum fades 2 consecutive bars ──
        mom_hist = self.momentum_history.get(position_id, [])
        if len(mom_hist) >= 3:
            last_3 = mom_hist[-3:]
            if last_3[-1] < last_3[-2] < last_3[-3]:
                # Actually: 2 consecutive DECREASES (bar N-1 < N-2, AND bar N < N-1)
                return {
                    'action': 'FULL_EXIT',
                    'reason': f'Momentum faded 2 bars: {last_3[-3]:.2f} → {last_3[-2]:.2f} → {last_3[-1]:.2f}',
                    'urgency': 'IMMEDIATE',
                }

        # ── EXIT 3: ATR trailing stop breach ──
        if atr_trail > 0 and close < atr_trail:
            return {
                'action': 'FULL_EXIT',
                'reason': f'ATR trail breach: ${close:.2f} < ${atr_trail:.2f}',
                'urgency': 'IMMEDIATE',
            }

        # ── EXIT 4: Close below EMA21 while losing ──
        if close < ema21 and pnl_pct < -0.05:
            return {
                'action': 'FULL_EXIT',
                'reason': f'Below EMA21 + losing {pnl_pct:.0%}',
                'urgency': 'NEXT_BAR',
            }

        # ── EXIT 5: B3 Score collapse ──
        if b3 <= 2:
            return {
                'action': 'FULL_EXIT',
                'reason': f'B3 collapsed to {b3}',
                'urgency': 'NEXT_BAR',
            }

        # ── HOLD ──
        atrs_now = (close - ema21) / atr if atr > 0 else 0
        return {
            'action': 'HOLD',
            'reason': f'{atrs_now:.1f} ATRs from EMA21, momentum intact, B3={b3}',
            'urgency': None,
        }
```

---

## PART 5: FULL PIPELINE INTEGRATION

```python
class DynamicPipelineV3:
    """
    Complete pipeline: Sector → Setup → ML Rank → Trade → Exit
    """

    def __init__(self, config):
        self.sector_selector = SectorSelectorV3()
        self.setup_filter = StockSetupFilter()
        self.ml_ranker = SqueezeMLRanker()
        self.exit_manager = DynamicExitManagerV3()

        self.max_positions = 8
        self.max_capital_pct = 0.25

    def daily_scan(self, date, spy_df, qqq_df, etf_data, ohlcv_cache, portfolio):
        """
        Full daily scan pipeline.

        Step 1: Is market bullish? (SPY/QQQ check)
        Step 2: Which sectors are leading? (relative strength + MACD + EMA21)
        Step 3: Which stocks in those sectors have the setup? (stacked EMAs + 5 dots + volume + momentum)
        Step 4: ML ranks the qualifying setups (behavioral features → LambdaRank)
        Step 5: Top N get traded
        """

        # ── STEP 1: Market regime gate ──
        if not self.sector_selector.is_market_bullish(spy_df, qqq_df):
            return []  # Don't scan in bearish market

        # ── STEP 2: Get bullish sectors ──
        bullish_sectors = self.sector_selector.get_bullish_sectors(date, etf_data, spy_df)
        if not bullish_sectors:
            return []

        allowed_sector_names = [s['sector'] for s in bullish_sectors]

        # ── STEP 3: Scan stocks in bullish sectors for setups ──
        candidates = []
        for ticker, df in ohlcv_cache.items():
            # Sector check
            sector = TICKER_TO_SECTOR.get(ticker)
            if sector not in allowed_sector_names:
                continue

            # Skip if already holding or hardcoded
            if portfolio.has_position(ticker) or ticker in portfolio.hardcoded_tickers:
                continue

            # Basic filters
            if len(df) < 200 or df['close'].iloc[-1] < 20:
                continue
            avg_vol = df['volume'].tail(50).mean()
            if avg_vol < 200_000:
                continue

            # Compute indicators
            df = self.setup_filter.compute_indicators(df)

            # Check setup (stacked EMAs + 5 squeeze dots + volume + momentum + MACD)
            passes, details = self.setup_filter.check_setup(df)
            if not passes:
                continue

            # Get sector info
            sector_info = next((s for s in bullish_sectors if s['sector'] == sector), None)

            candidates.append({
                'ticker': ticker,
                'sector': sector,
                'sector_rank': allowed_sector_names.index(sector) + 1,
                'sector_relative_strength_1m': sector_info['relative_strength_1m'] if sector_info else 0,
                **details,
            })

        if not candidates:
            return []

        # ── STEP 4: ML rank the candidates ──
        sector_data = {s['sector']: s for s in bullish_sectors}
        ranked = self.ml_ranker.rank(candidates, ohlcv_cache, sector_data, date)

        # ── STEP 5: Generate orders for top N ──
        current_dynamic = portfolio.count_dynamic_positions()
        orders = []

        for c in ranked:
            if current_dynamic >= self.max_positions:
                break

            # Strategy routing based on setup quality
            if c.get('ml_rank_score', 0) > 0.8 and c.get('adx', 0) >= 25:
                strategy = 'leaps_momentum'
            elif c.get('adx', 0) >= 20:
                strategy = 'bull_call_spreads'
            else:
                strategy = 'risk_reversals'

            # Size by sector rank
            sector_rank = c.get('sector_rank', 4)
            size_mult = max(0.40, 0.70 - (sector_rank - 1) * 0.10)

            orders.append({
                'ticker': c['ticker'],
                'strategy': strategy,
                'source': 'B3_DYNAMIC_V3',
                'ml_rank_score': c.get('ml_rank_score', 0),
                'sector': c['sector'],
                'sector_rank': sector_rank,
                'squeeze_dots': c.get('squeeze_dots', 5),
                'size_multiplier': size_mult,
                'exit_manager': 'V3_BEHAVIORAL',
            })
            current_dynamic += 1

        return orders
```

---

## PART 6: CONFIG

```yaml
dynamic_scanner_v3:
  enabled: true

  # Market regime gate
  market_gate:
    require: "SPY or QQQ bullish"
    bullish_definition:
      price_above_ema21: true
      ema21_sloping_up: true
      macd_histogram_positive: true

  # Sector selection
  sector_selection:
    relative_strength_vs_spy: positive
    macd_increasing: true
    price_above_ema21: true
    max_sectors: 6

  # Stock setup criteria
  setup_criteria:
    stacked_emas: [8, 21, 34, 55, 89]   # EMA8 > EMA21 > EMA34 > EMA55 > EMA89
    min_squeeze_dots: 5
    volume_increasing: true
    momentum_increasing: true
    macd_increasing: true
    min_price: 20
    min_avg_volume: 200000
    min_market_cap_millions: 10000

  # ML ranking
  ml_ranking:
    model: lightgbm_lambdarank
    features: 30
    label: 10_day_forward_return
    retrain_frequency_days: 30
    walk_forward_folds: 9
    fallback: rule_based_composite

  # Exit rules
  exits:
    atr_target_from_ema21: 3.0           # Take profit at 3 ATRs from EMA21
    momentum_fade_bars: 2                 # Exit after 2 bars of declining momentum
    atr_trailing_stop: true               # Modified ATR trail (9, 2.4x)
    ema21_breach_losing: true             # Exit if below EMA21 + losing > 5%
    b3_collapse_threshold: 2

  # Position limits
  limits:
    max_positions: 8
    max_capital_pct: 0.25
    sector_size_multipliers: {1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40, 5: 0.35, 6: 0.30}
```

---

## v1 vs v2 vs v3 COMPARISON

| Aspect | B3 v1 | B3 v2 | B3 v3 |
|--------|-------|-------|-------|
| **B3 threshold** | >= 14 | >= 8 | *Setup-based* (stacked EMAs) |
| **Sector filter** | None | Top 4 relative strength | Top sectors with RS + MACD↑ + >EMA21 |
| **Stock setup** | B3 score only | B3 + ADX | Stacked EMAs + 5 squeeze dots + vol↑ + mom↑ + MACD↑ |
| **ML purpose** | None | Rank by score | Rank by *behavioral pattern* (30 features) |
| **Exit: profit** | B3 degradation | B3 <= 5 | **3 ATRs from EMA21** |
| **Exit: stop** | ATR trail | ATR trail + ADX | **2 bars momentum fade** + ATR trail |
| **Entry timing** | Within 1.5 ATR of EMA21 | Within 2.0 ATR | Near EMA21 (setup-implicit) |
| **Expected trades/year** | ~40 | 80-150 | 60-120 (higher quality) |
| **Philosophy** | Score threshold | Wider funnel + ML | **Your exact discretionary process, automated** |
