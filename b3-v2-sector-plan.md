# B3 DYNAMIC SCANNER v2 — SECTOR ROTATION + ML RANKING + RELAXED THRESHOLDS

## Changes from v1
- B3 threshold: 14 → **8** (wider funnel)
- ADX filter: **>= 16 minimum** (prefer >= 20)
- **Sector rotation**: Only buy stocks in top 4 bullish sectors
- **Volume-weighted ranking**: Higher volume = higher priority
- **ML LambdaRank**: Ranks candidates by expected return (ranking, not classification)
- Positions: 5 → **8 max**, Capital: 15% → **25%**

---

## 1. Sector Rotation Engine

```python
SECTOR_ETFS = {
    'XLK': 'Technology',      'XLF': 'Financials',
    'XLV': 'Health Care',     'XLE': 'Energy',
    'XLI': 'Industrials',     'XLY': 'Consumer Discretionary',
    'XLP': 'Consumer Staples', 'XLB': 'Materials',
    'XLU': 'Utilities',       'XLRE': 'Real Estate',
    'XLC': 'Communication Services',
}

class SectorRotationEngine:
    """
    Ranks sectors by multi-timeframe relative strength vs SPY.
    Only stocks in top 4 sectors with positive momentum are tradeable.
    """
    def __init__(self):
        self.weights = {'1m': 0.50, '3m': 0.30, '6m': 0.20}
        self.top_n_sectors = 4

    def rank_sectors(self, date, etf_data):
        spy = etf_data['SPY']
        rankings = []

        for etf, sector in SECTOR_ETFS.items():
            if etf not in etf_data:
                continue
            df = etf_data[etf]
            idx = df.index.get_indexer([date], method='pad')[0]
            if idx < 126:
                continue

            ret_1m = (df.iloc[idx]['close'] / df.iloc[idx-21]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-21]['close'] - 1)
            ret_3m = (df.iloc[idx]['close'] / df.iloc[idx-63]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-63]['close'] - 1)
            ret_6m = (df.iloc[idx]['close'] / df.iloc[idx-126]['close'] - 1) - \
                     (spy.iloc[idx]['close'] / spy.iloc[idx-126]['close'] - 1)

            score = (self.weights['1m'] * ret_1m +
                     self.weights['3m'] * ret_3m +
                     self.weights['6m'] * ret_6m)

            abs_ret_1m = df.iloc[idx]['close'] / df.iloc[idx-21]['close'] - 1
            if abs_ret_1m > 0:
                score += 0.02

            rankings.append({
                'sector': sector, 'etf': etf, 'score': round(score, 4),
                'ret_1m': round(ret_1m, 4), 'abs_ret_1m': round(abs_ret_1m, 4),
            })

        rankings.sort(key=lambda x: x['score'], reverse=True)
        return rankings

    def get_allowed_sectors(self, date, etf_data):
        rankings = self.rank_sectors(date, etf_data)
        return [r['sector'] for r in rankings[:self.top_n_sectors]
                if r['score'] > 0 and r['abs_ret_1m'] > 0]

    def get_sector_multiplier(self, sector, rankings):
        for i, r in enumerate(rankings):
            if r['sector'] == sector:
                return max(0.40, 0.70 - i * 0.10)
        return 0.0
```


## 2. B3 Scanner v2 (Relaxed Thresholds + Sector + ADX + Volume)

```python
class B3DynamicScannerV2:
    def __init__(self, config):
        self.b3 = B3ScoreCalculator()  # From v1 (unchanged)
        self.sector_engine = SectorRotationEngine()

        self.min_market_cap = 10_000
        self.min_price = 20.0
        self.min_avg_volume = 200_000

        # REVISED thresholds
        self.b3_threshold = 8           # DOWN from 14
        self.adx_preferred = 20
        self.adx_minimum = 16           # NEW
        self.max_atrs_from_ema21 = 2.0  # WIDENED from 1.5
        self.max_dynamic_positions = 8  # UP from 5

    def compute_adx(self, df, period=14):
        high, low, close = df['high'], df['low'], df['close']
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
        df['ADX'] = dx.ewm(span=period, adjust=False).mean()
        return df

    def scan(self, date, regime, ohlcv_cache, etf_data):
        if regime not in ['Bull', 'BullVolatile', 'Recovery']:
            return []

        allowed_sectors = self.sector_engine.get_allowed_sectors(date, etf_data)
        sector_rankings = self.sector_engine.rank_sectors(date, etf_data)
        if not allowed_sectors:
            return []

        scored = []
        for ticker, ticker_df in ohlcv_cache.items():
            if len(ticker_df) < 200:
                continue
            if ticker_df['close'].iloc[-1] < self.min_price:
                continue

            avg_vol = ticker_df['volume'].tail(50).mean()
            if avg_vol < self.min_avg_volume:
                continue

            sector = TICKER_TO_SECTOR.get(ticker)
            if sector not in allowed_sectors:
                continue

            df = ticker_df.copy()
            df = self.b3.compute_b3_score(df)
            df = self.compute_adx(df)
            latest = df.iloc[-1]

            b3 = int(latest['B3Score'])
            adx = latest['ADX']
            atrs = latest['ATRs_from_EMA21']

            if b3 < self.b3_threshold:
                continue
            if adx < self.adx_minimum:
                continue
            if not latest['squeeze']:
                continue
            if atrs < 0 or atrs > self.max_atrs_from_ema21:
                continue

            # Composite ranking
            vol_score = min(1.0, avg_vol / 5_000_000)
            adx_score = min(1.0, (adx - self.adx_minimum) / (30 - self.adx_minimum))
            b3_norm = (b3 - self.b3_threshold) / (15 - self.b3_threshold)
            prox_score = max(0, 1.0 - atrs / self.max_atrs_from_ema21)
            sect_mult = self.sector_engine.get_sector_multiplier(sector, sector_rankings)

            rank_score = (0.25*b3_norm + 0.25*prox_score +
                         0.20*vol_score + 0.15*adx_score + 0.15*sect_mult)

            scored.append({
                'ticker': ticker, 'sector': sector,
                'b3_score': b3, 'adx': round(adx, 1),
                'avg_volume': int(avg_vol),
                'atrs_from_ema21': round(atrs, 2),
                'rank_score': round(rank_score, 3),
                'sector_multiplier': sect_mult,
                'close': latest['close'], 'ema21': latest['EMA21'],
            })

        scored.sort(key=lambda x: x['rank_score'], reverse=True)
        return scored[:self.max_dynamic_positions]
```


## 3. ML Ranking Model (LambdaRank — Ranking, NOT Classification)

### Why This ML Approach Is Different (And Should Work)

The entry classifier asked "will this trade profit?" → binary yes/no → P(win) ≈ 0.50 for all.

The **LambdaRank model** asks: "Given 15 B3-qualified candidates today, which 5 will perform BEST?"

This is a **ranking** problem. You only need to get the ORDER right, not the absolute P&L.
LambdaRank (via LightGBM) optimizes NDCG — a ranking quality metric.

```python
import lightgbm as lgb
import numpy as np

ML_RANKING_FEATURES = [
    'b3_score', 'bull_score', 'bear_score',
    'adx', 'adx_slope_5d', 'ema_stack_depth',
    'atrs_from_ema21', 'pct_from_ema21', 'rsi_14',
    'volume_ratio_20d', 'volume_trend_5d', 'avg_dollar_volume',
    'squeeze_duration_days', 'squeeze_momentum', 'squeeze_momentum_slope',
    'sector_rank', 'sector_relative_1m',
    'atr_pct', 'distance_from_52w_high',
    'macd_histogram', 'macd_histogram_slope',
]

class B3RankingModel:
    """
    LightGBM LambdaRank model that ranks B3 candidates.
    Trained on historical B3 signals with 7-day forward returns.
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
        self.is_fitted = False

    def build_training_data(self, historical_signals, ohlcv_cache):
        """
        For each date with B3 >= 8 + squeeze candidates:
        1. Extract features for all candidates
        2. Get 7-day forward return (label for ranking)
        3. Group by date (required for pairwise ranking)
        """
        X_all, y_all, groups = [], [], []

        for date, candidates in historical_signals.items():
            if len(candidates) < 2:
                continue

            features_day, returns_day = [], []
            for c in candidates:
                ticker = c['ticker']
                df = ohlcv_cache.get(ticker)
                if df is None:
                    continue

                date_idx = df.index.get_indexer([date], method='pad')[0]
                if date_idx + 7 >= len(df):
                    continue

                fwd_return = df.iloc[date_idx + 7]['close'] / df.iloc[date_idx]['close'] - 1
                features = self._extract_features(c, df, date_idx)
                features_day.append(features)
                returns_day.append(fwd_return)

            if len(features_day) >= 2:
                X_all.extend(features_day)
                y_all.extend(returns_day)
                groups.append(len(features_day))

        return np.array(X_all), np.array(y_all), groups

    def fit(self, X, y, groups):
        self.model.fit(X, y, group=groups, feature_name=ML_RANKING_FEATURES)
        self.is_fitted = True

    def rank_candidates(self, candidates, ohlcv_cache, date):
        if not self.is_fitted:
            return sorted(candidates, key=lambda x: x['rank_score'], reverse=True)

        features = []
        for c in candidates:
            df = ohlcv_cache[c['ticker']]
            date_idx = df.index.get_indexer([date], method='pad')[0]
            features.append(self._extract_features(c, df, date_idx))

        scores = self.model.predict(np.array(features))
        for i, c in enumerate(candidates):
            c['ml_rank_score'] = float(scores[i])

        candidates.sort(key=lambda x: x['ml_rank_score'], reverse=True)
        return candidates
```


## 4. B3 Exit Manager v2 (Adjusted for B3 >= 8 Entries)

```python
class B3ExitManagerV2:
    """
    Exits adjusted for lower B3 threshold entries.
    
    Priority order:
    1. ATR trail breach → FULL EXIT
    2. B3 collapse to <= 2 → FULL EXIT
    3. ADX collapse below 14 → FULL EXIT
    4. B3 degradation to <= 5 + profitable → TAKE PROFIT
    5. Squeeze fire + MACD fade → TAKE PROFIT
    6. EMA5 < EMA8 + profitable → PARTIAL EXIT 50%
    7. Close < EMA21 + losing → FULL EXIT
    """
    def check_exit(self, position_id, current_data, position):
        b3 = current_data['B3Score']
        close = current_data['close']
        trail = current_data['ATR_trail']
        ema21 = current_data['EMA21']
        adx = current_data.get('ADX', 20)
        macd = current_data['MACD_histogram']
        pnl_pct = position.pnl / position.max_risk if position.max_risk > 0 else 0

        if close < trail:
            return {'action': 'FULL_EXIT', 'reason': f'ATR trail breach'}
        if b3 <= 2:
            return {'action': 'FULL_EXIT', 'reason': f'B3 collapsed to {b3}'}
        if adx < 14:
            return {'action': 'FULL_EXIT', 'reason': f'ADX collapsed to {adx:.0f}'}
        if b3 <= 5 and pnl_pct > 0.15:
            return {'action': 'TAKE_PROFIT', 'reason': f'B3={b3}, +{pnl_pct:.0%}'}
        if self.squeeze_fired.get(position_id) and macd < 0 and pnl_pct > 0:
            return {'action': 'TAKE_PROFIT', 'reason': 'Squeeze fired + MACD negative'}
        if current_data.get('EMA5',0) < current_data.get('EMA8',0) and pnl_pct > 0.10:
            return {'action': 'PARTIAL_EXIT_50', 'reason': 'EMA5 < EMA8'}
        if close < ema21 and pnl_pct < -0.10:
            return {'action': 'FULL_EXIT', 'reason': f'Below EMA21, losing {pnl_pct:.0%}'}

        return {'action': 'HOLD', 'reason': f'B3={b3}, ADX={adx:.0f}, trend intact'}
```


## 5. Strategy Routing for Dynamic Stocks

```python
def select_strategy_dynamic(candidate, regime):
    """
    Tiered strategy selection based on B3 + ADX + sector rank.
    """
    b3 = candidate['b3_score']
    adx = candidate['adx']
    sector_rank = candidate.get('sector_rank', 5)

    # TIER 1: Strong trend + top sector → LEAPS
    if b3 >= 13 and adx >= 25 and sector_rank <= 2:
        return 'leaps_momentum'

    # TIER 2: Good trend → Bull Call Spreads
    if b3 >= 10 and adx >= 20:
        return 'bull_call_spreads'

    # TIER 3: Moderate trend → Risk Reversals (lower cost)
    if b3 >= 8 and adx >= 16:
        return 'risk_reversals'

    return 'bull_call_spreads'
```


## 6. Configuration

```yaml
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
    b3_threshold: 8
    adx_minimum: 16
    adx_preferred: 20
    max_atrs_from_ema21: 2.0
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
    fallback_to_rule_based: true

  sector_rotation:
    enabled: true
    top_n_sectors: 4
    scoring_weights: {1m: 0.50, 3m: 0.30, 6m: 0.20}
    require_positive_absolute: true
    rebalance_frequency: weekly

  limits:
    max_dynamic_positions: 8
    max_dynamic_capital_pct: 0.25
    sector_size_multipliers: {1: 0.70, 2: 0.60, 3: 0.50, 4: 0.40}

  strategy_routing:
    tier1: {b3_min: 13, adx_min: 25, sector_max: 2, strategy: leaps_momentum}
    tier2: {b3_min: 10, adx_min: 20, strategy: bull_call_spreads}
    tier3: {b3_min: 8, adx_min: 16, strategy: risk_reversals}

  exits:
    b3_collapse_threshold: 2
    b3_degradation_threshold: 5
    adx_collapse_threshold: 14
    atr_trail_exit: true
    ema_structure_exit: true

  allowed_regimes: [Bull, BullVolatile, Recovery]
```


## 7. v3.4b vs B3 v1 vs B3 v2 Comparison

| Aspect | v3.4b Scanner | B3 v1 | B3 v2 |
|--------|--------------|-------|-------|
| B3 threshold | N/A (squeeze only) | >= 14 | >= 8 |
| ADX filter | None | None | >= 16 |
| Sector filter | None | None | Top 4 momentum sectors |
| Volume ranking | None | None | Higher vol = higher rank |
| ML ranking | None | None | LambdaRank (NDCG) |
| Entry timing | Immediate | Within 1.5 ATR of EMA21 | Within 2.0 ATR of EMA21 |
| Expected candidates/day | 62-129 | 3-8 | 8-20 |
| Expected trades/year | 27 | ~40 | 80-150 |
| Max positions | N/A | 5 | 8 |
| Capital allocation | Same as hardcoded | 15% | 25% |
| Exit strategy | VIX-adjusted stops | B3 degradation | B3 + ADX + sector |


## 8. Implementation Timeline

```
Week 1: Sector rotation engine + sector ETF data pipeline
        Lower B3 to 8, add ADX >= 16, widen to 2.0 ATRs
        Download S&P 500 OHLCV for backtest universe

Week 2: Volume-weighted composite ranking
        Revised B3 exit thresholds (collapse at 2, profit at 5)
        Backtest rule-based B3 v2 (no ML) — establish baseline

Week 3: Build ML training pipeline — extract historical B3 signals
        with 7-day forward returns across S&P 500 universe
        Train LightGBM LambdaRank (9-fold walk-forward)

Week 4: Compare ML-ranked vs rule-based ranked
        Integration backtest: hardcoded + B3 v2 dynamic
        Measure combined Sharpe, dynamic P&L contribution

Week 5: Tune thresholds based on backtest results
        Paper trading deployment + monitoring dashboard

Week 6: Go live with B3 v2 dynamic scanner
```
