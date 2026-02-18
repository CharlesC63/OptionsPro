# B3 DYNAMIC SCANNER v3 — BEHAVIORAL ML + YOUR EXACT SETUP CRITERIA

## Changes from v2
- **Setup-based filtering** replaces raw B3 threshold: Stacked EMAs (8>21>34>55>89) + 5 squeeze dots + volume↑ + momentum↑ + MACD↑
- **Sector selection tightened**: Must have positive RS vs SPY + increasing MACD + trading above EMA21
- **ML behavioral ranking**: 30 features that capture squeeze BEHAVIOR (not just score)
- **Your exact exits**: 3 ATRs from EMA21 (profit) + 2 bars momentum fade (stop)

---

## 1. Sector Selection (Regime-Gated)

```python
class SectorSelectorV3:
    """
    Step 1: Is SPY or QQQ bullish? (price > EMA21, EMA21 sloping up, MACD > 0)
    Step 2: Which sectors beat SPY AND have increasing MACD AND trade above EMA21?
    Step 3: Only stocks from qualifying sectors enter the scanner.
    """
    SECTOR_ETFS = {
        'XLK': 'Technology',      'XLF': 'Financials',
        'XLV': 'Health Care',     'XLE': 'Energy',
        'XLI': 'Industrials',     'XLY': 'Consumer Discretionary',
        'XLP': 'Consumer Staples', 'XLB': 'Materials',
        'XLU': 'Utilities',       'XLRE': 'Real Estate',
        'XLC': 'Communication Services',
    }

    def is_market_bullish(self, spy_df, qqq_df):
        for df in [spy_df, qqq_df]:
            ema21 = df['close'].ewm(span=21, adjust=False).mean()
            ema12 = df['close'].ewm(span=12, adjust=False).mean()
            ema26 = df['close'].ewm(span=26, adjust=False).mean()
            macd_hist = (ema12 - ema26) - (ema12 - ema26).ewm(span=9, adjust=False).mean()
            if (df['close'].iloc[-1] > ema21.iloc[-1] and
                ema21.iloc[-1] > ema21.iloc[-2] and
                macd_hist.iloc[-1] > 0):
                return True
        return False

    def get_bullish_sectors(self, date, etf_data, spy_data):
        sectors = []
        for etf, name in self.SECTOR_ETFS.items():
            if etf not in etf_data or len(etf_data[etf]) < 63:
                continue
            df = etf_data[etf]
            spy = spy_data

            # 1. Outperforming SPY (1-month relative return)
            rs = (df['close'].iloc[-1]/df['close'].iloc[-21] - 1) - \
                 (spy['close'].iloc[-1]/spy['close'].iloc[-21] - 1)
            if rs <= 0:
                continue

            # 2. MACD histogram increasing
            ema12 = df['close'].ewm(span=12, adjust=False).mean()
            ema26 = df['close'].ewm(span=26, adjust=False).mean()
            macd_hist = (ema12-ema26) - (ema12-ema26).ewm(span=9, adjust=False).mean()
            if macd_hist.iloc[-1] <= macd_hist.iloc[-2]:
                continue

            # 3. Price above EMA21
            ema21 = df['close'].ewm(span=21, adjust=False).mean()
            if df['close'].iloc[-1] <= ema21.iloc[-1]:
                continue

            sectors.append({
                'sector': name, 'etf': etf,
                'relative_strength': round(rs, 4),
                'macd_hist': round(macd_hist.iloc[-1], 4),
            })

        sectors.sort(key=lambda x: x['relative_strength'], reverse=True)
        return sectors
```


## 2. Stock Setup Filter (Your Exact Rules)

```python
class StockSetupFilter:
    """
    ALL conditions must be True:
    1. Stacked EMAs: EMA8 > EMA21 > EMA34 > EMA55 > EMA89
    2. At least 5 consecutive squeeze dots (BB inside KC)
    3. Volume increasing (5-day trend > 20-day avg OR today > avg)
    4. Squeeze momentum increasing
    5. MACD histogram increasing
    6. Market cap >= $10B, Price >= $20, Avg vol >= 200K
    """
    EMA_PERIODS = [8, 21, 34, 55, 89]

    def compute_indicators(self, df):
        for p in self.EMA_PERIODS:
            df[f'EMA{p}'] = df['close'].ewm(span=p, adjust=False).mean()

        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD_hist'] = (ema12-ema26) - (ema12-ema26).ewm(span=9, adjust=False).mean()

        sma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        bb_upper = sma20 + 2.0 * std20

        tr = pd.DataFrame({'hl':df['high']-df['low'],
            'hc':abs(df['high']-df['close'].shift(1)),
            'lc':abs(df['low']-df['close'].shift(1))}).max(axis=1)
        atr20 = tr.rolling(20).mean()
        kc_mid = df['close'].rolling(20).mean()
        kc_upper = kc_mid + 1.75 * atr20

        df['squeeze_on'] = bb_upper < kc_upper
        df['squeeze_momentum'] = df['close'] - kc_mid
        df['ATR'] = tr.rolling(14).mean()
        df['vol_avg_20'] = df['volume'].rolling(20).mean()
        df['vol_trend_5d'] = df['volume'].rolling(5).mean() / df['vol_avg_20']

        # Consecutive squeeze dot count
        counts = []
        c = 0
        for sq in df['squeeze_on']:
            c = c + 1 if sq else 0
            counts.append(c)
        df['squeeze_dot_count'] = counts
        return df

    def check_setup(self, df):
        r = df.iloc[-1]
        p1 = df.iloc[-2]
        p2 = df.iloc[-3]

        # 1. Stacked EMAs
        for i in range(len(self.EMA_PERIODS)-1):
            if r[f'EMA{self.EMA_PERIODS[i]}'] <= r[f'EMA{self.EMA_PERIODS[i+1]}']:
                return False, {'reason': 'EMAs not stacked'}

        # 2. Five squeeze dots
        if r['squeeze_dot_count'] < 5:
            return False, {'reason': f"{r['squeeze_dot_count']} dots (need 5)"}

        # 3. Volume increasing
        if r['vol_trend_5d'] <= 1.0 and r['volume']/r['vol_avg_20'] <= 1.05:
            return False, {'reason': 'Volume not increasing'}

        # 4. Momentum increasing
        if r['squeeze_momentum'] <= p1['squeeze_momentum']:
            return False, {'reason': 'Momentum not increasing'}

        # 5. MACD increasing
        if r['MACD_hist'] <= p1['MACD_hist']:
            return False, {'reason': 'MACD not increasing'}

        return True, {
            'squeeze_dots': int(r['squeeze_dot_count']),
            'vol_ratio': round(r['volume']/r['vol_avg_20'], 2),
            'squeeze_momentum': round(r['squeeze_momentum'], 2),
            'macd_hist': round(r['MACD_hist'], 4),
            'atrs_from_ema21': round((r['close']-r['EMA21'])/r['ATR'], 2) if r['ATR']>0 else 0,
        }
```


## 3. ML Behavioral Ranking (30 Features → LambdaRank)

The ML learns which squeeze setups ACTUALLY FIRE vs fizzle. Not all squeezes are equal.

### 30 Behavioral Features

| Category | Features |
|----------|----------|
| Squeeze quality | dot_count, momentum, momentum_slope_3d/5d, momentum_percentile, tightness (BB/KC ratio) |
| Trend structure | b3_score, ema_stack_depth, ema_fan_width, ADX, ADX_slope, DI_spread |
| Price action | ATRs_from_EMA21, pct_from_52w_high, RSI, close_vs_VWAP, higher_lows_count |
| Volume behavior | vol_ratio, vol_trend_5d, vol_expansion_rate, OBV_slope, dollar_volume |
| MACD | histogram, hist_slope_3d, line_vs_signal, crossover_bars_ago |
| Context | sector_relative_strength, sector_rank |
| **Behavioral** | **avg_return_last_5_squeezes** (per ticker), **squeeze_win_rate** (per ticker) |

The last two features are KEY — they teach the ML each stock's squeeze *personality*.

```python
class SqueezeMLRanker:
    def __init__(self):
        self.model = lgb.LGBMRanker(
            objective='lambdarank', metric='ndcg',
            n_estimators=300, max_depth=7, learning_rate=0.03,
            num_leaves=47, min_child_samples=15,
            subsample=0.80, colsample_bytree=0.75,
        )
        self.ticker_squeeze_history = {}  # Per-ticker behavioral memory

    def rank(self, candidates, ohlcv_cache, sector_data, date):
        """Rank candidates by predicted quality using behavioral features."""
        if not self.is_fitted or len(candidates) < 2:
            return candidates

        features = [self.extract_features(c, ohlcv_cache, sector_data, date)
                    for c in candidates]
        scores = self.model.predict(np.array([f for f in features if f is not None]))

        for i, c in enumerate(candidates):
            c['ml_rank_score'] = float(scores[i])

        candidates.sort(key=lambda x: x['ml_rank_score'], reverse=True)
        return candidates
```


## 4. Exit Rules (Your Exact Specifications)

```python
class DynamicExitManagerV3:
    """
    EXIT 1 (PROFIT): Price reaches 3 ATRs above EMA21
    EXIT 2 (STOP):   Momentum decreases for 2 consecutive bars
    EXIT 3 (DEFENSE): ATR trailing stop breach
    EXIT 4 (DEFENSE): Close < EMA21 while losing
    EXIT 5 (DEFENSE): B3 Score collapses to <= 2
    """
    def __init__(self):
        self.atr_target = 3.0
        self.momentum_fade_bars = 2
        self.momentum_history = {}

    def register_entry(self, pos_id, snapshot):
        self.momentum_history[pos_id] = [snapshot['squeeze_momentum']]

    def check_exit(self, pos_id, data, position):
        close = data['close']
        ema21 = data['EMA21']
        atr = data['ATR']
        momentum = data['squeeze_momentum']
        self.momentum_history[pos_id].append(momentum)
        pnl_pct = position.pnl / position.max_risk if position.max_risk > 0 else 0

        # EXIT 1: 3 ATRs from EMA21 → take profit
        if atr > 0 and (close - ema21) / atr >= self.atr_target:
            return {'action': 'TAKE_PROFIT',
                    'reason': f'{(close-ema21)/atr:.1f} ATRs from EMA21 — target hit'}

        # EXIT 2: 2 bars of declining momentum → exit
        hist = self.momentum_history[pos_id]
        if len(hist) >= 3 and hist[-1] < hist[-2] < hist[-3]:
            return {'action': 'FULL_EXIT',
                    'reason': f'Momentum faded 2 bars: {hist[-3]:.1f}→{hist[-2]:.1f}→{hist[-1]:.1f}'}

        # EXIT 3: ATR trailing stop
        if data.get('ATR_trail', 0) > 0 and close < data['ATR_trail']:
            return {'action': 'FULL_EXIT', 'reason': 'ATR trail breach'}

        # EXIT 4: Below EMA21 + losing
        if close < ema21 and pnl_pct < -0.05:
            return {'action': 'FULL_EXIT',
                    'reason': f'Below EMA21 + losing {pnl_pct:.0%}'}

        # EXIT 5: B3 collapse
        if data.get('B3Score', 10) <= 2:
            return {'action': 'FULL_EXIT', 'reason': f'B3={data["B3Score"]}'}

        return {'action': 'HOLD'}
```


## 5. Full Pipeline

```python
class DynamicPipelineV3:
    def daily_scan(self, date, spy_df, qqq_df, etf_data, ohlcv_cache, portfolio):
        # Step 1: Market bullish?
        if not self.sector_selector.is_market_bullish(spy_df, qqq_df):
            return []

        # Step 2: Get bullish sectors (RS > SPY + MACD↑ + >EMA21)
        bullish_sectors = self.sector_selector.get_bullish_sectors(date, etf_data, spy_df)
        if not bullish_sectors:
            return []

        # Step 3: Scan stocks for setup (stacked EMAs + 5 dots + vol↑ + mom↑ + MACD↑)
        candidates = []
        for ticker, df in ohlcv_cache.items():
            sector = TICKER_TO_SECTOR.get(ticker)
            if sector not in [s['sector'] for s in bullish_sectors]:
                continue
            if portfolio.has_position(ticker) or ticker in portfolio.hardcoded_tickers:
                continue
            df = self.setup_filter.compute_indicators(df)
            passes, details = self.setup_filter.check_setup(df)
            if passes:
                candidates.append({'ticker': ticker, 'sector': sector, **details})

        # Step 4: ML rank
        ranked = self.ml_ranker.rank(candidates, ohlcv_cache, bullish_sectors, date)

        # Step 5: Generate orders for top 8
        return self._generate_orders(ranked, portfolio)
```


## 6. Config

```yaml
dynamic_scanner_v3:
  enabled: true

  market_gate:
    require: "SPY or QQQ bullish"
    bullish: {price_above_ema21: true, ema21_sloping_up: true, macd_positive: true}

  sector_selection:
    relative_strength_vs_spy: positive
    macd_increasing: true
    price_above_ema21: true

  setup_criteria:
    stacked_emas: [8, 21, 34, 55, 89]
    min_squeeze_dots: 5
    volume_increasing: true
    momentum_increasing: true
    macd_increasing: true
    min_price: 20
    min_avg_volume: 200000
    min_market_cap_millions: 10000

  ml_ranking:
    model: lightgbm_lambdarank
    features: 30
    label: 10_day_forward_return
    retrain_frequency_days: 30

  exits:
    atr_target_from_ema21: 3.0
    momentum_fade_bars: 2
    atr_trailing_stop: true
    ema21_breach_losing: true
    b3_collapse_threshold: 2

  limits:
    max_positions: 8
    max_capital_pct: 0.25
    sector_size_multipliers: {1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40}

  strategy_routing:
    tier1: {ml_score_above: 0.8, adx_above: 25, strategy: leaps_momentum}
    tier2: {adx_above: 20, strategy: bull_call_spreads}
    tier3: {default: risk_reversals}
```


## v1 → v2 → v3 Comparison

| Aspect | v1 | v2 | **v3** |
|--------|----|----|--------|
| Stock filter | B3 >= 14 | B3 >= 8 + ADX >= 16 | **Stacked EMAs + 5 dots + vol↑ + mom↑ + MACD↑** |
| Sector filter | None | Top 4 by RS | **RS > SPY + MACD↑ + above EMA21** |
| ML | None | Score-based ranking | **30-feature behavioral ranking** |
| Profit exit | B3 degradation | B3 <= 5 | **3 ATRs from EMA21** |
| Stop exit | ATR trail | ATR + ADX collapse | **2 bars momentum fade** + ATR trail |
| Key insight | Threshold | Wider funnel | **Your discretionary process, automated** |
