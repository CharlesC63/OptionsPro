# B3 DYNAMIC SCANNER v2 — ENHANCED WITH SECTOR ROTATION + ML RANKING
## Lower B3 threshold, sector-aware, volume-weighted, ML-assisted

---

## EXECUTIVE SUMMARY

**Problem**: B3 v1 with threshold >= 14 was too selective. Dynamic stocks barely traded.
**Changes in v2**:
1. B3 threshold lowered: 14 → **8** (much wider funnel)
2. ADX filter: >= 20 ideal, >= 16 minimum (confirms trend strength)
3. **Sector rotation layer**: Only buy stocks in bullish sectors (ETF relative strength)
4. **Volume-weighted ranking**: Higher average volume = higher priority
5. **ML ranking model**: Random Forest ranks candidates by expected profit, not just B3 score
6. More positions: 5 → **8 max dynamic**, 15% → **25% capital**

**Goal**: Trade 50-150 dynamic setups per year (vs 27 in v3.4b) with positive P&L.

---

## PART 1: SECTOR ROTATION ENGINE

### 1.1 Why Sector Rotation Matters

The v3.4b dynamic scanner treated all stocks equally — HD (Home Depot) got the same
weight as NVDA. But sectors cycle: Technology leads one quarter, Financials the next,
Energy the next. Buying stocks in a sector that's rotating OUT guarantees mediocre results.

Sector rotation uses ETF relative strength to determine which sectors have momentum.
Only stocks in the top-ranked sectors get traded.

### 1.2 Sector ETF Universe

```python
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

# Map tickers to sectors (for S&P 500 constituents)
# This mapping is loaded from a static file or Wikipedia scrape
TICKER_TO_SECTOR = {
    'HD': 'Consumer Discretionary',
    'CI': 'Health Care',
    'ETN': 'Industrials',
    'GS': 'Financials',
    'TMO': 'Health Care',
    'TSLA': 'Consumer Discretionary',
    'SPGI': 'Financials',
    'KLAC': 'Technology',
    # ... full S&P 500 mapping loaded from data file
}
```

### 1.3 Sector Strength Scoring

```python
class SectorRotationEngine:
    """
    Ranks sectors by multi-timeframe relative strength.
    Uses sector ETFs as proxies.

    Scoring: Weighted average of 1-month, 3-month, and 6-month
    returns relative to SPY.
    """

    def __init__(self):
        self.sector_etfs = SECTOR_ETFS
        self.weights = {
            '1m': 0.50,    # Most weight on recent momentum
            '3m': 0.30,
            '6m': 0.20,
        }
        self.top_n_sectors = 4  # Only trade stocks in top 4 sectors

    def rank_sectors(self, date, etf_data):
        """
        Rank sectors by relative strength vs SPY.

        Returns:
            List of (sector_name, score) sorted descending
        """
        spy_data = etf_data['SPY']
        rankings = []

        for etf, sector in self.sector_etfs.items():
            if etf not in etf_data:
                continue

            df = etf_data[etf]
            spy = spy_data

            # Get date-aligned data
            idx = df.index.get_indexer([date], method='pad')[0]
            if idx < 126:  # Need 6 months of data
                continue

            # Relative returns vs SPY
            ret_1m = (df.iloc[idx]['close'] / df.iloc[idx-21]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-21]['close'] - 1)

            ret_3m = (df.iloc[idx]['close'] / df.iloc[idx-63]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-63]['close'] - 1)

            ret_6m = (df.iloc[idx]['close'] / df.iloc[idx-126]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-126]['close'] - 1)

            # Weighted score
            score = (self.weights['1m'] * ret_1m + 
                     self.weights['3m'] * ret_3m + 
                     self.weights['6m'] * ret_6m)

            # Bonus: positive absolute momentum (sector going up, not just less bad)
            abs_ret_1m = df.iloc[idx]['close'] / df.iloc[idx-21]['close'] - 1
            if abs_ret_1m > 0:
                score += 0.02  # Bonus for positive absolute return

            rankings.append({
                'sector': sector,
                'etf': etf,
                'score': round(score, 4),
                'ret_1m': round(ret_1m, 4),
                'ret_3m': round(ret_3m, 4),
                'ret_6m': round(ret_6m, 4),
                'abs_ret_1m': round(abs_ret_1m, 4),
            })

        # Sort by score descending
        rankings.sort(key=lambda x: x['score'], reverse=True)
        return rankings

    def get_allowed_sectors(self, date, etf_data):
        """Return top N sectors that are allowed for dynamic trading."""
        rankings = self.rank_sectors(date, etf_data)

        # Only allow sectors with positive relative AND absolute momentum
        allowed = []
        for r in rankings[:self.top_n_sectors]:
            if r['score'] > 0 and r['abs_ret_1m'] > 0:
                allowed.append(r['sector'])

        return allowed

    def get_sector_multiplier(self, sector, rankings):
        """
        Position size multiplier based on sector rank.
        #1 sector: 1.0x, #2: 0.85x, #3: 0.70x, #4: 0.55x
        """
        for i, r in enumerate(rankings):
            if r['sector'] == sector:
                return max(0.55, 1.0 - i * 0.15)
        return 0.0  # Not in top sectors
```

### 1.4 Config

```yaml
sector_rotation:
  enabled: true
  top_n_sectors: 4
  scoring_weights:
    1m: 0.50
    3m: 0.30
    6m: 0.20
  require_positive_absolute: true
  rebalance_frequency: weekly    # Re-rank sectors every Monday
  sector_etfs: [XLK, XLF, XLV, XLE, XLI, XLY, XLP, XLB, XLU, XLRE, XLC]
```

---

## PART 2: REVISED B3 SCANNER v2

### 2.1 Key Changes from v1

| Parameter | B3 v1 | B3 v2 | Rationale |
|-----------|-------|-------|-----------|
| B3 threshold | >= 14 | >= 8 | Much wider funnel, let ML do the fine ranking |
| ADX minimum | None | >= 16 (prefer >= 20) | Confirms real trend, not just MA alignment |
| Volume ranking | None | Higher volume = higher priority | Liquidity = tighter spreads = better fills |
| Sector filter | None | Top 4 sectors only | Only buy stocks in sectors with momentum |
| Max positions | 5 | 8 | More capacity for dynamic picks |
| Capital allocation | 15% | 25% | More room for dynamic alpha |
| Size discount | 60% | 70% (top sector), 40% (#4 sector) | Sector-weighted sizing |
| Regime filter | Bull only | Bull + BullVolatile + Recovery | Wider regime window |

### 2.2 Revised Scanner

```python
class B3DynamicScannerV2:
    """
    B3 Scanner v2: Lower threshold + sector rotation + volume ranking + ADX filter.
    """

    def __init__(self, config):
        self.b3 = B3ScoreCalculator()
        self.sector_engine = SectorRotationEngine()
        self.config = config

        # Universe filters
        self.min_market_cap = 10_000    # $10B+
        self.min_price = 20.0
        self.min_avg_volume = 200_000

        # REVISED thresholds
        self.b3_threshold = 8           # LOWERED from 14
        self.adx_preferred = 20         # Ideal ADX
        self.adx_minimum = 16           # Minimum acceptable
        self.max_atrs_from_ema21 = 2.0  # WIDENED from 1.5

        # Position limits
        self.max_dynamic_positions = 8
        self.max_dynamic_capital_pct = 0.25

    def compute_adx(self, df, period=14):
        """Compute ADX (Average Directional Index)."""
        high = df['high']
        low = df['low']
        close = df['close']

        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

        tr = pd.DataFrame({
            'hl': high - low,
            'hc': abs(high - close.shift(1)),
            'lc': abs(low - close.shift(1))
        }).max(axis=1)

        atr = tr.ewm(span=period, adjust=False).mean()
        plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)

        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.ewm(span=period, adjust=False).mean()

        df['ADX'] = adx
        df['PLUS_DI'] = plus_di
        df['MINUS_DI'] = minus_di
        return df

    def scan(self, date, regime, ohlcv_cache, etf_data):
        """
        Enhanced scan with sector rotation + ADX + volume ranking.
        """
        if regime not in ['Bull', 'BullVolatile', 'Recovery']:
            return []

        # Step 1: Get allowed sectors
        allowed_sectors = self.sector_engine.get_allowed_sectors(date, etf_data)
        sector_rankings = self.sector_engine.rank_sectors(date, etf_data)

        if not allowed_sectors:
            return []

        # Step 2: Scan universe
        scored = []
        for ticker, ticker_df in ohlcv_cache.items():
            # Basic filters
            if len(ticker_df) < 200:
                continue

            latest_close = ticker_df['close'].iloc[-1]
            if latest_close < self.min_price:
                continue

            avg_vol = ticker_df['volume'].tail(50).mean()
            if avg_vol < self.min_avg_volume:
                continue

            # Sector filter
            sector = TICKER_TO_SECTOR.get(ticker)
            if sector not in allowed_sectors:
                continue

            # Compute B3 Score + ADX
            df = ticker_df.copy()
            df = self.b3.compute_b3_score(df)
            df = self.compute_adx(df)

            latest = df.iloc[-1]
            b3_score = int(latest['B3Score'])
            adx = latest['ADX']
            atrs_from_ema = latest['ATRs_from_EMA21']

            # B3 threshold (LOWERED to 8)
            if b3_score < self.b3_threshold:
                continue

            # ADX filter (minimum 16, prefer 20+)
            if adx < self.adx_minimum:
                continue

            # Must be in squeeze
            if not latest['squeeze']:
                continue

            # EMA21 proximity (within 2.0 ATRs)
            if atrs_from_ema < 0 or atrs_from_ema > self.max_atrs_from_ema21:
                continue

            # Compute composite rank score
            # Volume bonus: normalized 0-1 (higher = better)
            vol_score = min(1.0, avg_vol / 5_000_000)  # Cap at 5M

            # ADX bonus: 0-1 scale (20+ = full credit)
            adx_score = min(1.0, (adx - self.adx_minimum) / (30 - self.adx_minimum))

            # B3 score: normalized 0-1 (8=0, 15=1)
            b3_norm = (b3_score - self.b3_threshold) / (15 - self.b3_threshold)

            # EMA proximity: closer = better (0 ATRs = 1.0, 2 ATRs = 0)
            prox_score = max(0, 1.0 - atrs_from_ema / self.max_atrs_from_ema21)

            # Sector rank bonus
            sector_mult = self.sector_engine.get_sector_multiplier(sector, sector_rankings)

            # COMPOSITE RANK (weighted)
            rank_score = (
                0.25 * b3_norm +        # Trend strength
                0.25 * prox_score +     # Entry timing
                0.20 * vol_score +      # Liquidity/tradability
                0.15 * adx_score +      # Trend conviction
                0.15 * sector_mult      # Sector momentum
            )

            scored.append({
                'ticker': ticker,
                'sector': sector,
                'b3_score': b3_score,
                'adx': round(adx, 1),
                'avg_volume': int(avg_vol),
                'atrs_from_ema21': round(atrs_from_ema, 2),
                'rank_score': round(rank_score, 3),
                'vol_score': round(vol_score, 2),
                'sector_multiplier': sector_mult,
                'close': latest['close'],
                'ema21': latest['EMA21'],
                'squeeze': True,
                'setup_type': 'B3_BULL',
            })

        # Sort by composite rank score
        scored.sort(key=lambda x: x['rank_score'], reverse=True)

        return scored[:self.max_dynamic_positions]
```

---

## PART 3: ML RANKING MODEL

### 3.1 Where ML Helps (This Time)

The entry classifier failed because it asked "will this trade profit?" (binary yes/no).
The B3 ML ranker asks a DIFFERENT question: **"Given 20 B3-qualified candidates, which 
5 will perform BEST?"** This is a RANKING problem, not a classification problem.

Key difference:
- **Classification** (failed): P(profit) for each trade independently → 0.49-0.51 for all
- **Ranking** (new): Relative ordering of candidates → "KLAC > GS > TMO > HD > CI"

Learning to rank is easier than absolute prediction because you only need to get the 
ORDER right, not the exact P&L.

### 3.2 ML Feature Set (Trade-Quality Features, NOT Market-State)

```python
ML_RANKING_FEATURES = {
    # B3 Score components (the signal we trust)
    'b3_score': 'int',                    # Overall B3 (-15 to +15)
    'bull_score': 'int',                  # Raw bull count (0-15)
    'bear_score': 'int',                  # Raw bear count (0-15)

    # Trend strength
    'adx': 'float',                       # ADX value
    'adx_slope_5d': 'float',             # ADX direction (improving/weakening)
    'ema_stack_depth': 'int',             # How many EMAs are stacked (0-5)

    # Entry quality
    'atrs_from_ema21': 'float',           # Proximity to EMA21
    'pct_from_ema21': 'float',            # % distance from EMA21
    'rsi_14': 'float',                    # RSI at entry (30-50 ideal for pullback)

    # Volume confirmation
    'volume_ratio_20d': 'float',          # Today's vol / 20-day avg
    'volume_trend_5d': 'float',           # 5-day volume slope
    'avg_dollar_volume': 'float',         # Avg daily $ volume (liquidity)

    # Squeeze state
    'squeeze_duration_days': 'int',       # How long in squeeze
    'squeeze_momentum': 'float',          # Squeeze momentum histogram value
    'squeeze_momentum_slope': 'float',    # Momentum increasing/decreasing

    # Sector context
    'sector_rank': 'int',                 # 1-11 (current sector rank)
    'sector_relative_1m': 'float',        # Sector 1-month relative return

    # Price action
    'atr_pct': 'float',                   # ATR as % of price (volatility)
    'distance_from_52w_high': 'float',    # % below 52-week high
    'macd_histogram': 'float',            # MACD histogram value
    'macd_histogram_slope': 'float',      # MACD direction
}
```

### 3.3 Training: Learning to Rank

```python
from sklearn.ensemble import GradientBoostingRegressor
import lightgbm as lgb

class B3RankingModel:
    """
    ML model that ranks B3 candidates by expected 7-day forward return.

    Trained on historical B3 signals with known outcomes.
    Uses LambdaRank (LightGBM) for proper ranking optimization.
    """

    def __init__(self):
        self.model = lgb.LGBMRanker(
            objective='lambdarank',
            metric='ndcg',
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
        )
        self.feature_names = list(ML_RANKING_FEATURES.keys())
        self.is_fitted = False

    def build_training_data(self, historical_signals, ohlcv_cache):
        """
        Build training data from historical B3 signals.

        For each date where B3 >= 8 + squeeze:
        1. Record all feature values
        2. Record 7-day forward return (the label)
        3. Group by date (for pairwise ranking)
        """
        X_all = []
        y_all = []
        groups = []

        for date, candidates in historical_signals.items():
            if len(candidates) < 2:  # Need at least 2 to rank
                continue

            features_day = []
            returns_day = []

            for c in candidates:
                ticker = c['ticker']
                df = ohlcv_cache[ticker]

                # Get 7-day forward return
                date_idx = df.index.get_indexer([date], method='pad')[0]
                if date_idx + 7 >= len(df):
                    continue

                fwd_return = df.iloc[date_idx + 7]['close'] / df.iloc[date_idx]['close'] - 1

                # Extract features
                features = self._extract_features(c, df, date_idx)
                features_day.append(features)
                returns_day.append(fwd_return)

            if len(features_day) >= 2:
                X_all.extend(features_day)
                y_all.extend(returns_day)
                groups.append(len(features_day))

        return np.array(X_all), np.array(y_all), groups

    def fit(self, X, y, groups):
        """Train the ranking model."""
        self.model.fit(
            X, y,
            group=groups,
            feature_name=self.feature_names,
        )
        self.is_fitted = True

    def rank_candidates(self, candidates, ohlcv_cache, date):
        """
        Rank B3 candidates by predicted quality.
        Returns candidates sorted by predicted rank (best first).
        """
        if not self.is_fitted:
            # Fallback: use composite rule-based score
            return sorted(candidates, key=lambda x: x['rank_score'], reverse=True)

        features = []
        for c in candidates:
            df = ohlcv_cache[c['ticker']]
            date_idx = df.index.get_indexer([date], method='pad')[0]
            f = self._extract_features(c, df, date_idx)
            features.append(f)

        X = np.array(features)
        scores = self.model.predict(X)

        # Attach ML scores
        for i, c in enumerate(candidates):
            c['ml_rank_score'] = float(scores[i])

        # Sort by ML score descending
        candidates.sort(key=lambda x: x['ml_rank_score'], reverse=True)
        return candidates

    def _extract_features(self, candidate, df, date_idx):
        """Extract feature vector for a single candidate."""
        row = df.iloc[date_idx]

        # ADX slope
        adx_5d_ago = df.iloc[max(0, date_idx-5)].get('ADX', 0)
        adx_slope = (row.get('ADX', 0) - adx_5d_ago) / 5

        # Volume ratio
        vol_20d = df['volume'].iloc[max(0,date_idx-20):date_idx].mean()
        vol_ratio = row['volume'] / vol_20d if vol_20d > 0 else 1.0

        # Squeeze duration
        sqz_duration = 0
        for j in range(date_idx, max(0, date_idx-60), -1):
            if df.iloc[j].get('squeeze', False):
                sqz_duration += 1
            else:
                break

        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        rsi_val = rsi.iloc[date_idx]

        # Distance from 52-week high
        high_52w = df['high'].iloc[max(0,date_idx-252):date_idx+1].max()
        dist_from_high = (row['close'] - high_52w) / high_52w

        # MACD slope
        macd_5d_ago = df.iloc[max(0, date_idx-5)].get('MACD_histogram', 0)
        macd_slope = (row.get('MACD_histogram', 0) - macd_5d_ago) / 5

        return [
            candidate.get('b3_score', 0),
            candidate.get('bull_score', 0) if 'bull_score' in candidate else max(0, candidate.get('b3_score', 0)),
            candidate.get('bear_score', 0) if 'bear_score' in candidate else 0,
            row.get('ADX', 0),
            adx_slope,
            self._count_stacked_emas(row),
            candidate.get('atrs_from_ema21', 0),
            (row['close'] - row.get('EMA21', row['close'])) / row['close'] * 100,
            rsi_val if not np.isnan(rsi_val) else 50,
            vol_ratio,
            0,  # volume trend placeholder
            row['close'] * vol_20d,  # dollar volume
            sqz_duration,
            row.get('MACD_histogram', 0) * 100,  # squeeze momentum proxy
            macd_slope,
            candidate.get('sector_rank', 5),
            candidate.get('sector_relative_1m', 0),
            0,  # ATR % placeholder
            dist_from_high,
            row.get('MACD_histogram', 0),
            macd_slope,
        ]

    def _count_stacked_emas(self, row):
        """Count how many EMA layers are properly stacked."""
        count = 0
        pairs = [('EMA5','EMA8'), ('EMA8','EMA21'), ('EMA21','EMA34'), ('EMA34','SMA50'), ('SMA50','SMA200')]
        for fast, slow in pairs:
            if row.get(fast, 0) > row.get(slow, 0):
                count += 1
        return count
```

### 3.4 Walk-Forward Training Schedule

```python
TRAINING_FOLDS = [
    # Train on historical B3 signals, validate on next 3 months
    {'train': ('2022-12', '2023-08'), 'val': ('2023-09', '2023-11')},
    {'train': ('2022-12', '2023-11'), 'val': ('2023-12', '2024-02')},
    {'train': ('2022-12', '2024-02'), 'val': ('2024-03', '2024-05')},
    {'train': ('2022-12', '2024-05'), 'val': ('2024-06', '2024-08')},
    {'train': ('2022-12', '2024-08'), 'val': ('2024-09', '2024-11')},
    {'train': ('2022-12', '2024-11'), 'val': ('2024-12', '2025-02')},
    {'train': ('2022-12', '2025-02'), 'val': ('2025-03', '2025-05')},
    {'train': ('2022-12', '2025-05'), 'val': ('2025-06', '2025-08')},
    {'train': ('2022-12', '2025-08'), 'val': ('2025-09', '2025-12')},
]

# Key metric: NDCG@5 (ranking quality of top 5 picks)
# Baseline: Random ranking NDCG ≈ 0.75
# Target: ML ranking NDCG >= 0.85
```

---

## PART 4: ENHANCED EXIT MANAGEMENT

### 4.1 B3 Exit Rules (Revised for B3 >= 8 Threshold)

Since we're entering at B3 = 8 instead of 14, the exit thresholds also shift:

```python
class B3ExitManagerV2:
    """
    Revised exits for B3 >= 8 entries.

    Key changes from v1:
    - B3 collapse: now exit at B3 <= 2 (was <= 8)
    - B3 degradation profit-take: exit at B3 <= 5 and profitable (was <= 10)
    - ATR trail still primary hard stop
    - EMA21 breach still invalidation trigger
    - NEW: ADX degradation exit (ADX drops below 14)
    """

    EXIT_RULES = {
        'atr_trail_breach': {
            'priority': 1,
            'action': 'FULL_EXIT',
            'condition': 'close < ATR_trail',
        },
        'b3_collapse': {
            'priority': 2,
            'action': 'FULL_EXIT', 
            'condition': 'B3Score <= 2 and entry_B3 >= 8',
        },
        'adx_collapse': {
            'priority': 3,
            'action': 'FULL_EXIT',
            'condition': 'ADX < 14 and entry_ADX >= 16',
        },
        'b3_degradation_profitable': {
            'priority': 4,
            'action': 'TAKE_PROFIT',
            'condition': 'B3Score <= 5 and pnl_pct > 0.15',
        },
        'squeeze_fire_macd_fade': {
            'priority': 5,
            'action': 'TAKE_PROFIT',
            'condition': 'squeeze_fired and MACD_hist < 0 and pnl > 0',
        },
        'ema_break_partial': {
            'priority': 6,
            'action': 'PARTIAL_EXIT_50',
            'condition': 'EMA5 < EMA8 and pnl_pct > 0.10',
        },
        'ema21_breach_losing': {
            'priority': 7,
            'action': 'FULL_EXIT',
            'condition': 'close < EMA21 and pnl_pct < -0.10',
        },
    }
```

---

## PART 5: WHAT MAKES NON-MAG7 SETUPS PROFITABLE

### 5.1 The Core Problem

Mag7 stocks (AAPL, MSFT, NVDA, META, GOOGL) work because:
- Massive options liquidity (tight bid-ask)
- Strong trending behavior (momentum factor)
- Institutional flow data available
- High correlation with regime detector (SPY-based)

Non-Mag7 stocks lack some of these. The B3 + Sector Rotation approach compensates:

### 5.2 What Needs to Be True for Dynamic Trades to Profit

| Requirement | How B3 v2 Delivers |
|-------------|-------------------|
| **Trend confirmation** | B3 >= 8 confirms multi-timeframe trend alignment |
| **Sector tailwind** | Only stocks in top 4 sectors with positive momentum |
| **Entry timing** | Within 2 ATRs of EMA21 = buying the pullback |
| **Sufficient liquidity** | 200K+ avg volume, higher volume = higher rank |
| **Trend strength** | ADX >= 16 minimum, >= 20 preferred |
| **Volatility setup** | Active squeeze = energy building for directional move |
| **Appropriate sizing** | 70% of normal for #1 sector, 40% for #4 sector |
| **Intelligent exit** | B3 degradation + ATR trail (not blind % stops) |

### 5.3 Strategy Routing for Dynamic Stocks

```python
def select_strategy_for_dynamic(candidate, regime):
    """
    Strategy selection for B3 dynamic candidates.

    Higher B3 scores and better sectors get more aggressive strategies.
    """
    b3 = candidate['b3_score']
    adx = candidate['adx']
    sector_rank = candidate.get('sector_rank', 5)

    # TIER 1: Strong trend + top sector → LEAPS (highest conviction)
    if b3 >= 13 and adx >= 25 and sector_rank <= 2:
        return 'leaps_momentum'

    # TIER 2: Good trend + decent sector → Bull Call Spreads
    if b3 >= 10 and adx >= 20:
        return 'bull_call_spreads'

    # TIER 3: Moderate trend → Risk Reversals (lower cost, defined risk)
    if b3 >= 8 and adx >= 16:
        return 'risk_reversals'

    # Default: Bull Call Spreads
    return 'bull_call_spreads'
```

---

## PART 6: REVISED CONFIGURATION

```yaml
# b3_dynamic_config_v2.yaml
b3_scanner:
  version: 2
  enabled: true

  universe:
    min_market_cap_millions: 10000
    min_price: 20.0
    min_avg_volume: 200000
    source: sp500_nasdaq100
    exclude_hardcoded: true

  scoring:
    b3_threshold: 8               # LOWERED from 14
    adx_minimum: 16               # NEW: minimum ADX
    adx_preferred: 20             # Ideal ADX
    max_atrs_from_ema21: 2.0      # WIDENED from 1.5
    require_squeeze: true

  ranking_weights:
    b3_score: 0.25
    ema21_proximity: 0.25
    volume: 0.20
    adx: 0.15
    sector_rank: 0.15

  ml_ranking:
    enabled: true
    model: lightgbm_lambdarank
    retrain_frequency_days: 30
    min_training_signals: 200
    fallback_to_rule_based: true   # Use composite score if ML not ready

  sector_rotation:
    enabled: true
    top_n_sectors: 4
    scoring_weights:
      1m: 0.50
      3m: 0.30
      6m: 0.20
    require_positive_absolute: true
    rebalance_frequency: weekly

  limits:
    max_dynamic_positions: 8       # UP from 5
    max_dynamic_capital_pct: 0.25  # UP from 15%
    sector_size_multipliers:       # Sector rank → size
      1: 0.70                      # #1 sector: 70% normal
      2: 0.60
      3: 0.50
      4: 0.40

  strategy_routing:
    tier1:                         # B3 >= 13, ADX >= 25, top 2 sector
      strategy: leaps_momentum
    tier2:                         # B3 >= 10, ADX >= 20
      strategy: bull_call_spreads
    tier3:                         # B3 >= 8, ADX >= 16
      strategy: risk_reversals

  exits:
    b3_collapse_threshold: 2       # LOWERED from 8 (since entry is 8)
    b3_degradation_threshold: 5    # LOWERED from 10
    adx_collapse_threshold: 14     # NEW
    atr_trail_exit: true
    ema_structure_exit: true
    squeeze_fire_macd_exit: true

  allowed_regimes: [Bull, BullVolatile, Recovery]
```

---

## EXPECTED IMPACT

| Metric | v3.4b Dynamic | B3 v2 Target |
|--------|--------------|--------------|
| **Dynamic trades/year** | 27 | 80-150 |
| **Dynamic P&L** | -$3,315 | +$5K to +$15K |
| **Dynamic win rate** | ~40% | 52-56% |
| **Sectors traded** | Random | Top 4 momentum sectors |
| **Candidates/day** | 62-129 (unranked) | 5-15 (B3 ranked) |
| **Hardcoded P&L** | $228,380 | $228,380 (unchanged) |
| **Combined Sharpe** | 1.49 | 1.60-1.70 |

---

## IMPLEMENTATION TIMELINE

```
Week 1:  Sector rotation engine + sector ETF data pipeline
         Lower B3 threshold to 8, add ADX filter >= 16

Week 2:  Volume-weighted ranking, revised exit thresholds
         Backtest B3 v2 rule-based (no ML) — establish baseline

Week 3:  Build ML training pipeline — extract historical B3 signals
         with 7-day forward returns across S&P 500

Week 4:  Train LightGBM LambdaRank model
         Walk-forward validation (9 folds)
         Compare ML-ranked vs rule-based ranked

Week 5:  Integration backtest with sector rotation + ML ranking
         Measure combined v3.4 + dynamic Sharpe

Week 6:  Paper trading deployment + monitoring
```
