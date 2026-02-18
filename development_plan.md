
# ML-DRIVEN DYNAMIC STOCK SCANNER — FULL DEVELOPMENT PLAN
# Squeeze + MACD + ATR Trailing Stop → LightGBM LambdaMART Ranker
# Target: Sharpe 1.5–2.0+ | Dynamic multi-stock | Options strategies

## ═══════════════════════════════════════════════════════════════
## PHASE 0: FOUNDATION & DATA INFRASTRUCTURE (Week 1)
## ═══════════════════════════════════════════════════════════════

### Sprint 0.1: Data Provider Setup (Days 1–2)
- Task: Set up Polygon.io (now Massive.com) API for bulk historical data
- Files to create:
  - `data/providers/polygon_client.py` — API wrapper with rate limiting
  - `data/providers/options_chain.py` — Options chain snapshot fetcher
  - `data/cache/` — Local parquet cache for daily bars
- Requirements:
  - Polygon.io Developer+ plan ($199/mo) for full historical daily bars
  - Alternative: yfinance for prototyping (free, but rate-limited)
  - Store: ticker, date, OHLCV, adj_close for 500+ liquid stocks
- Deliverable: `UniverseDataLoader` class that returns clean OHLCV DataFrame
  for any list of tickers over any date range

### Sprint 0.2: Universe Definition (Days 2–3)
- Task: Build dynamic universe selector
- File: `universe/universe_builder.py`
- Logic:
  ```
  1. Start with Russell 1000 or S&P 500 constituents
  2. Filter: avg_daily_dollar_volume > $10M (last 20 days)
  3. Filter: price > $10 (options liquidity)
  4. Filter: has weekly options chain available
  5. Filter: not in earnings blackout (±2 days)
  6. Output: ~300-500 tradeable tickers per day
  ```
- Config addition to `strategy_config.yaml`:
  ```yaml
  universe:
    base: "russell_1000"
    min_dollar_volume: 10_000_000
    min_price: 10.0
    require_weekly_options: true
    earnings_blackout_days: 2
    max_stocks: 500
    refresh_frequency: "daily"
  ```
- Deliverable: `get_tradeable_universe(date) -> List[str]`

### Sprint 0.3: Database Schema (Day 3)
- Task: Set up local storage for features + model artifacts
- Files:
  - `data/storage/feature_store.py` — Parquet-based feature storage
  - `data/storage/model_registry.py` — Versioned model storage
  - `data/storage/trade_log.py` — Enhanced trade logging
- Schema (features stored as daily parquet partitioned by date):
  ```
  features/
    YYYY-MM-DD/
      features.parquet  (columns: ticker, feature_1..feature_N)
  models/
    v001/
      model.lgb
      config.json
      feature_importance.csv
      validation_metrics.json
  ```

## ═══════════════════════════════════════════════════════════════
## PHASE 1: FEATURE ENGINE (Week 2)
## ═══════════════════════════════════════════════════════════════

### Sprint 1.1: TTM Squeeze Features (Days 1–2)
- Task: Implement TTM Squeeze indicator + derived ML features
- File: `features/squeeze_features.py`
- Class: `SqueezeFeatureEngine`
- Features to compute (per ticker, per day):
  ```python
  def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
      # Core TTM Squeeze
      bb_upper, bb_lower = bollinger_bands(close, length=20, mult=2.0)
      kc_upper, kc_lower = keltner_channels(hlc, length=20, mult=1.5)

      # Feature 1: squeeze_on (bool → int)
      squeeze_on = (bb_lower > kc_lower) & (bb_upper < kc_upper)

      # Feature 2: squeeze_bars (consecutive bars in squeeze)
      squeeze_bars = consecutive_count(squeeze_on)

      # Feature 3: squeeze_fired (transition from ON → OFF)
      squeeze_fired = squeeze_on.shift(1) & ~squeeze_on

      # Feature 4: squeeze_fired_bars (bars since last fire, 0-100)
      squeeze_fired_bars = bars_since(squeeze_fired).clip(0, 100)

      # Feature 5: momentum_linreg (linear regression of delta)
      delta = close - midline  # midline = (bb_upper + bb_lower) / 2
      mom_linreg = rolling_linreg(delta, length=20)

      # Feature 6: momentum_linreg_slope (acceleration)
      mom_linreg_slope = mom_linreg.diff(3) / 3

      # Feature 7: squeeze_width_ratio (compression intensity)
      bb_width = bb_upper - bb_lower
      kc_width = kc_upper - kc_lower
      squeeze_width_ratio = bb_width / kc_width  # <1 = in squeeze

      # Feature 8: squeeze_width_zscore (how unusual)
      squeeze_width_zscore = zscore(squeeze_width_ratio, window=60)

      # Feature 9: multi_squeeze (check multiple KC multipliers)
      kc_hi = keltner_channels(hlc, length=20, mult=1.0)
      kc_lo = keltner_channels(hlc, length=20, mult=2.0)
      squeeze_level = 0  # none
      if bb inside kc_lo: squeeze_level = 1  # low
      if bb inside kc_mid: squeeze_level = 2  # mid  
      if bb inside kc_hi: squeeze_level = 3  # high (tightest)

      return features_df
  ```
- Config update to `timing_indicators_config.yaml`:
  ```yaml
  squeeze_ml_features:
    enabled: true
    lengths: [10, 20, 40]  # multi-scale squeeze detection
    bb_mult: 2.0
    kc_mults: [1.0, 1.5, 2.0]
    linreg_length: 20
    zscore_window: 60
  ```
- Unit tests: `tests/test_squeeze_features.py`
  - Verify squeeze detection matches TradingView TTM Squeeze
  - Verify linreg momentum matches LazyBear implementation
  - Edge cases: all NaN, single bar, no squeeze in window

### Sprint 1.2: MACD Features (Days 2–3)
- Task: Multi-timeframe MACD feature engineering
- File: `features/macd_features.py`
- Class: `MACDFeatureEngine`
- Features:
  ```python
  def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
      close = ohlcv['close']
      vol_63 = close.pct_change().rolling(63).std()

      # Standard MACD (12, 26, 9)
      macd_line = ema(close, 12) - ema(close, 26)
      signal = ema(macd_line, 9)
      histogram = macd_line - signal

      # Feature 1: macd_hist_norm (vol-normalized histogram)
      macd_hist_norm = histogram / (vol_63 * close)

      # Feature 2: macd_hist_slope (5-bar acceleration)
      macd_hist_slope = histogram.diff(5) / 5

      # Feature 3: macd_cross_days (days since signal crossover)
      cross_up = (macd_line > signal) & (macd_line.shift(1) <= signal.shift(1))
      cross_dn = (macd_line < signal) & (macd_line.shift(1) >= signal.shift(1))
      macd_cross_days = bars_since(cross_up | cross_dn)

      # Feature 4: macd_cross_direction (+1 bullish, -1 bearish)
      macd_cross_dir = np.where(macd_line > signal, 1, -1)

      # Feature 5: macd_divergence (price vs MACD disagreement)
      price_higher_high = close > close.rolling(20).max().shift(1)
      macd_lower_high = macd_line < macd_line.rolling(20).max().shift(1)
      macd_divergence = (price_higher_high & macd_lower_high).astype(int)

      # Multi-timeframe MACD (Baz et al. 2015 approach)
      for fast, slow in [(8, 24), (16, 48), (32, 96)]:
          macd_k = ema(close, fast) - ema(close, slow)
          signal_k = ema(macd_k, int(slow * 0.35))
          # Feature 6-8: macd_multi_{fast}_{slow}
          features[f'macd_multi_{fast}_{slow}'] = macd_k / (vol_63 * close)

      # Feature 9: macd_composite (blended multi-horizon)
      macd_composite = sum of all normalized macd_k / N

      return features_df
  ```
- Dependencies: `pandas_ta` or custom EMA implementation

### Sprint 1.3: ATR & Volatility Features (Days 3–4)
- Task: ATR-based volatility regime features
- File: `features/atr_features.py`
- Class: `ATRFeatureEngine`
- Features:
  ```python
  def compute(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
      # Feature 1: atr_14 (standard)
      atr_14 = average_true_range(high, low, close, 14)

      # Feature 2: atr_pct (normalized — critical for cross-sectional)
      atr_pct = atr_14 / close * 100

      # Feature 3: atr_zscore (regime detection)
      atr_zscore = (atr_14 - atr_14.rolling(63).mean()) / atr_14.rolling(63).std()

      # Feature 4: atr_ratio_7_21 (short vs long vol)
      atr_ratio = average_true_range(h, l, c, 7) / average_true_range(h, l, c, 21)

      # Feature 5: range_compression (intraday range vs expected)
      range_compression = (high - low) / atr_14

      # Feature 6: atr_percentile (rolling percentile rank)
      atr_percentile = atr_14.rolling(252).rank(pct=True)

      # Feature 7: vol_regime (clustered: 0=low, 1=mid, 2=high)
      vol_regime = pd.cut(atr_zscore, bins=[-np.inf, -0.5, 0.5, np.inf], 
                          labels=[0, 1, 2])

      # Feature 8: garman_klass_vol (more efficient vol estimator)
      gk_vol = garman_klass(ohlcv, window=21)

      return features_df
  ```

### Sprint 1.4: Momentum & Cross-Sectional Features (Day 4)
- Task: Price momentum + sector + liquidity features  
- File: `features/momentum_features.py`
- Class: `MomentumFeatureEngine`
- Features:
  ```python
  # Momentum returns (multiple horizons)
  ret_5d, ret_21d, ret_63d, ret_126d, ret_252d

  # Vol-adjusted momentum
  ret_norm_k = ret_k / vol_k * sqrt(k)

  # RSI
  rsi_14 = RSI(close, 14)

  # Relative volume
  rvol = volume / volume.rolling(20).mean()

  # Dollar volume rank (cross-sectional)
  dollar_vol = close * volume
  dollar_vol_rank = dollar_vol.rank(pct=True)  # computed cross-sectionally

  # Sector relative strength
  sector_rs = stock_ret_21d - sector_etf_ret_21d

  # 52-week high proximity
  high_52w_pct = close / close.rolling(252).max()

  # IV rank (if options data available)
  iv_rank = iv_percentile(current_iv, historical_iv_252d)
  ```

### Sprint 1.5: Feature Pipeline Orchestrator (Day 5)
- Task: Combine all feature engines into unified pipeline
- File: `features/feature_pipeline.py`
- Class: `FeaturePipeline`
- Logic:
  ```python
  class FeaturePipeline:
      def __init__(self, config):
          self.squeeze = SqueezeFeatureEngine(config)
          self.macd = MACDFeatureEngine(config)
          self.atr = ATRFeatureEngine(config)
          self.momentum = MomentumFeatureEngine(config)

      def compute_all(self, date, universe) -> pd.DataFrame:
          """Returns DataFrame: index=ticker, columns=all features"""
          ohlcv = self.data_loader.get_bulk(universe, 
                      start=date - pd.Timedelta(days=400), end=date)

          all_features = []
          for ticker in universe:
              ticker_data = ohlcv[ohlcv.ticker == ticker]
              features = {}
              features.update(self.squeeze.compute(ticker_data).iloc[-1])
              features.update(self.macd.compute(ticker_data).iloc[-1])
              features.update(self.atr.compute(ticker_data).iloc[-1])
              features.update(self.momentum.compute(ticker_data).iloc[-1])
              features['ticker'] = ticker
              all_features.append(features)

          return pd.DataFrame(all_features).set_index('ticker')

      def compute_bulk_historical(self, start, end, universe):
          """Backfill features for training data"""
          # Vectorized computation across all tickers + dates
          # Store to parquet feature store
  ```
- New config file: `ml_features_config.yaml`:
  ```yaml
  feature_pipeline:
    squeeze:
      enabled: true
      multi_scale: [10, 20, 40]
    macd:
      enabled: true
      timeframes: [[8,24], [12,26], [16,48], [32,96]]
    atr:
      enabled: true
      periods: [7, 14, 21]
    momentum:
      enabled: true
      windows: [5, 21, 63, 126, 252]
    cross_sectional:
      rank_features: true
      zscore_features: true
  ```
- Deliverable: `feature_pipeline.compute_all(date, universe)` returns 
  ~30 features × 500 stocks DataFrame

## ═══════════════════════════════════════════════════════════════
## PHASE 2: ML RANKING MODEL (Week 3)
## ═══════════════════════════════════════════════════════════════

### Sprint 2.1: Triple Barrier Labeling (Days 1–2)
- Task: Implement Marcos López de Prado's Triple Barrier labels
- File: `ml/labeling/triple_barrier.py`
- Class: `TripleBarrierLabeler`
- Logic:
  ```python
  class TripleBarrierLabeler:
      def __init__(self, pt_mult=2.0, sl_mult=1.5, max_days=10):
          self.pt_mult = pt_mult   # take-profit = pt_mult × ATR
          self.sl_mult = sl_mult   # stop-loss = sl_mult × ATR
          self.max_days = max_days # vertical barrier

      def label(self, ohlcv: pd.DataFrame) -> pd.Series:
          atr = average_true_range(ohlcv, 14)
          labels = []

          for i in range(len(ohlcv) - self.max_days):
              entry = ohlcv.close.iloc[i]
              pt = entry + self.pt_mult * atr.iloc[i]
              sl = entry - self.sl_mult * atr.iloc[i]

              future = ohlcv.iloc[i+1 : i+1+self.max_days]

              # Check which barrier is hit first
              pt_hit = future[future.high >= pt].index
              sl_hit = future[future.low <= sl].index

              if len(pt_hit) > 0 and (len(sl_hit) == 0 or pt_hit[0] < sl_hit[0]):
                  labels.append(2)  # Strong positive
              elif len(sl_hit) > 0 and (len(pt_hit) == 0 or sl_hit[0] < pt_hit[0]):
                  labels.append(0)  # Negative
              else:
                  # Time exit — label based on return magnitude
                  ret = (future.close.iloc[-1] - entry) / entry
                  if ret > 0.005:
                      labels.append(1)  # Weak positive
                  else:
                      labels.append(0)  # Negative / flat

          return pd.Series(labels, ...)
  ```
- Config:
  ```yaml
  labeling:
    method: "triple_barrier"
    take_profit_atr_mult: 2.0
    stop_loss_atr_mult: 1.5
    max_holding_days: 10
    min_return_for_weak_positive: 0.005
  ```

### Sprint 2.2: Training Data Construction (Day 2)
- Task: Build cross-sectional training dataset
- File: `ml/data/dataset_builder.py`
- Logic:
  ```python
  class RankingDatasetBuilder:
      def build(self, start_date, end_date, universe_per_date):
          """
          For each date:
            - Compute features for all stocks in universe
            - Compute triple-barrier labels (forward-looking)
            - Group = one date's worth of stocks

          Output:
            X: (n_dates × n_stocks, n_features)
            y: (n_dates × n_stocks,)  labels 0/1/2
            groups: [n_stocks_date1, n_stocks_date2, ...]
          """
          X_all, y_all, groups = [], [], []

          for date in trading_dates(start_date, end_date):
              universe = get_universe(date)
              features = feature_pipeline.compute_all(date, universe)
              labels = labeler.label_all(date, universe)  # forward-looking

              # Cross-sectional normalization (rank transform)
              features_ranked = features.rank(pct=True)

              X_all.append(features_ranked)
              y_all.append(labels)
              groups.append(len(universe))

          return np.vstack(X_all), np.concatenate(y_all), groups
  ```
- Key decision: Use RANK TRANSFORM on features before feeding to LightGBM
  - Converts absolute values to percentile ranks within each date
  - Makes features comparable across different volatility regimes
  - Reduces impact of outliers

### Sprint 2.3: LightGBM LambdaMART Training (Days 3–4)
- Task: Train the ranking model with walk-forward validation
- File: `ml/models/ranker.py`
- Class: `StockRanker`
- Implementation:
  ```python
  from lightgbm import LGBMRanker

  class StockRanker:
      def __init__(self, config):
          self.model = LGBMRanker(
              objective='lambdarank',
              metric='ndcg',
              n_estimators=config.get('n_estimators', 300),
              num_leaves=config.get('num_leaves', 31),
              learning_rate=config.get('learning_rate', 0.05),
              max_depth=config.get('max_depth', 6),
              min_child_samples=config.get('min_child_samples', 20),
              reg_alpha=config.get('lambda_l1', 1.0),
              reg_lambda=config.get('lambda_l2', 1.0),
              subsample=config.get('subsample', 0.8),
              colsample_bytree=config.get('colsample_bytree', 0.8),
              n_jobs=-1,
              random_state=42,
              importance_type='gain'
          )
          self.feature_names = None

      def train(self, X_train, y_train, groups_train, 
                X_val, y_val, groups_val):
          self.model.fit(
              X_train, y_train,
              group=groups_train,
              eval_set=[(X_val, y_val)],
              eval_group=[groups_val],
              eval_at=[5, 10, 20],
              callbacks=[
                  lgb.early_stopping(25),
                  lgb.log_evaluation(10)
              ]
          )
          self.feature_names = [f'f_{i}' for i in range(X_train.shape[1])]
          return self

      def rank(self, X_today) -> np.ndarray:
          """Returns predicted relevance scores"""
          return self.model.predict(X_today)

      def get_top_k(self, features_df, k=10) -> pd.DataFrame:
          """Returns top-K ranked stocks with scores"""
          scores = self.rank(features_df.values)
          features_df['rank_score'] = scores
          return features_df.nlargest(k, 'rank_score')
  ```
- Config: `ml_model_config.yaml`:
  ```yaml
  ranker:
    algorithm: "lambdarank"
    hyperparameters:
      n_estimators: 300
      num_leaves: 31
      learning_rate: 0.05
      max_depth: 6
      min_child_samples: 20
      lambda_l1: 1.0
      lambda_l2: 1.0
      subsample: 0.8
      colsample_bytree: 0.8
    training:
      ndcg_eval_at: [5, 10, 20]
      early_stopping_rounds: 25
    selection:
      top_k: 10
      min_score_threshold: 0.0  # only positive-scoring stocks
  ```

### Sprint 2.4: Walk-Forward Validation Framework (Days 4–5)
- Task: Implement rolling walk-forward train/validate/test
- File: `ml/validation/walk_forward.py`
- Class: `WalkForwardValidator`
- Logic:
  ```python
  class WalkForwardValidator:
      def __init__(self, 
                   train_months=24,
                   val_months=3,
                   test_months=1,
                   retrain_every_months=1):
          ...

      def run(self, full_dataset, feature_pipeline):
          results = []

          for fold in self.generate_folds(full_dataset):
              # Train on historical data
              ranker = StockRanker(config)
              ranker.train(fold.X_train, fold.y_train, fold.groups_train,
                          fold.X_val, fold.y_val, fold.groups_val)

              # Test on forward period
              for date in fold.test_dates:
                  universe = get_universe(date)
                  features = feature_pipeline.compute_all(date, universe)
                  top_k = ranker.get_top_k(features, k=10)

                  # Record picks + actual forward returns
                  actual_returns = get_forward_returns(top_k.index, date, 10)
                  results.append({
                      'date': date,
                      'picks': top_k.index.tolist(),
                      'scores': top_k.rank_score.tolist(),
                      'actual_returns': actual_returns,
                      'ndcg_5': compute_ndcg(top_k, actual_returns, 5),
                      'ndcg_10': compute_ndcg(top_k, actual_returns, 10),
                  })

              # Log feature importance for this fold
              log_feature_importance(ranker, fold)

          return WalkForwardReport(results)
  ```
- Deliverable: Walk-forward report showing NDCG@5, NDCG@10, and 
  Sharpe ratio of top-K long portfolio across all folds

### Sprint 2.5: Hyperparameter Optimization (Day 5)
- Task: Bayesian optimization of model hyperparameters
- File: `ml/optimization/hyperopt.py`
- Tool: Optuna
- Logic:
  ```python
  import optuna

  def objective(trial):
      params = {
          'n_estimators': trial.suggest_int('n_estimators', 100, 500),
          'num_leaves': trial.suggest_int('num_leaves', 15, 63),
          'learning_rate': trial.suggest_float('lr', 0.01, 0.1, log=True),
          'max_depth': trial.suggest_int('max_depth', 4, 8),
          'lambda_l1': trial.suggest_float('l1', 0, 10),
          'lambda_l2': trial.suggest_float('l2', 0, 10),
          'min_child_samples': trial.suggest_int('min_child', 10, 50),
          'subsample': trial.suggest_float('subsample', 0.6, 0.95),
          'colsample_bytree': trial.suggest_float('colsample', 0.5, 1.0),
      }

      # Use walk-forward validation as objective
      wf = WalkForwardValidator(train_months=18, val_months=3)
      report = wf.run_with_params(params)

      return report.mean_ndcg_at_10  # maximize

  study = optuna.create_study(direction='maximize')
  study.optimize(objective, n_trials=100)
  ```

## ═══════════════════════════════════════════════════════════════
## PHASE 3: ADAPTIVE ATR TRAILING STOP (Week 4)
## ═══════════════════════════════════════════════════════════════

### Sprint 3.1: ATR Trailing Stop Engine (Days 1–2)
- Task: Replace ALL fixed stop losses with adaptive trailing stops
- File: `execution/exits/atr_trailing_stop.py`
- Class: `AdaptiveATRTrailingStop`
- Logic:
  ```python
  class AdaptiveATRTrailingStop:
      def __init__(self, config):
          self.base_mult = config.get('base_multiplier', 2.0)
          self.activation_atr = config.get('activation_threshold_atr', 1.0)
          self.step_size_atr = config.get('step_size_atr', 0.25)
          self.regime_mults = config.get('regime_multipliers', {
              'low_vol': 3.0,    # ATR_z < -0.5
              'mid_vol': 2.0,    # -0.5 <= ATR_z <= 0.5
              'high_vol': 1.5,   # ATR_z > 0.5
              'squeeze_fire': 2.5  # just released from squeeze
          })

      def compute_stop(self, position, current_bar, atr, atr_zscore, 
                       squeeze_fired):
          # Determine regime multiplier
          if squeeze_fired:
              mult = self.regime_mults['squeeze_fire']
          elif atr_zscore < -0.5:
              mult = self.regime_mults['low_vol']
          elif atr_zscore > 0.5:
              mult = self.regime_mults['high_vol']
          else:
              mult = self.regime_mults['mid_vol']

          # Raw stop level
          if position.direction == 'long':
              raw_stop = current_bar.high - mult * atr
          else:
              raw_stop = current_bar.low + mult * atr

          # Activation: don't trail until in profit by 1×ATR
          unrealized = position.current_pnl(current_bar.close)
          if unrealized < self.activation_atr * atr * position.quantity:
              return position.initial_stop  # hold initial stop

          # Trail: only move in favorable direction, in step increments
          if position.direction == 'long':
              step_adjusted = round_to_step(raw_stop, 
                  self.step_size_atr * atr)
              new_stop = max(position.current_stop, step_adjusted)
          else:
              step_adjusted = round_to_step(raw_stop, 
                  self.step_size_atr * atr)
              new_stop = min(position.current_stop, step_adjusted)

          return new_stop

      def check_exit(self, position, current_bar, features):
          stop = self.compute_stop(position, current_bar, 
                                   features.atr_14, features.atr_zscore,
                                   features.squeeze_fired)

          # Exit conditions (priority order):
          # 1. Opposing MACD cross
          if self._opposing_signal(position, features):
              return ExitSignal('opposing_signal', current_bar.close)

          # 2. Stop hit
          if position.direction == 'long' and current_bar.low <= stop:
              return ExitSignal('trailing_stop', stop)
          elif position.direction == 'short' and current_bar.high >= stop:
              return ExitSignal('trailing_stop', stop)

          # 3. Time-based (DTE guard for options — keep but soften)
          if position.dte <= self._min_dte(position):
              return ExitSignal('dte_guard', current_bar.close)

          return None  # hold position

      def _opposing_signal(self, position, features):
          if position.direction == 'long':
              return (features.macd_cross_dir == -1 and 
                      features.macd_cross_days <= 1)
          else:
              return (features.macd_cross_dir == 1 and 
                      features.macd_cross_days <= 1)
  ```
- Config update — replace stop-loss sections in `strategy_config.yaml`:
  ```yaml
  exits:
    method: "adaptive_atr_trailing"
    atr_trailing:
      base_multiplier: 2.0
      activation_threshold_atr: 1.0
      step_size_atr: 0.25
      regime_multipliers:
        low_vol: 3.0
        mid_vol: 2.0
        high_vol: 1.5
        squeeze_fire: 2.5
    opposing_signal:
      enabled: true
      macd_cross_exit: true
      squeeze_reversal_exit: true
    dte_guard:
      bucket_a_min_dte: 2  # softened from 3
      bucket_b_min_dte: 7  # softened from 14
    profit_target:
      enabled: true  # keep as ceiling
      bucket_a_pct: 0.50  # raised from 0.40
      bucket_b_pct: 0.75  # raised from 0.60
  ```

### Sprint 3.2: Exit Backtester (Days 2–3)
- Task: A/B test old fixed stops vs new adaptive trailing
- File: `backtesting/exit_comparison.py`
- Logic:
  ```
  For each historical trade in backtest_results.json:
    1. Replay price bars from entry to actual exit
    2. Simulate adaptive ATR trailing stop exit
    3. Compare: which exit performs better?
    4. Aggregate: total PnL change, Sharpe change, win rate change
  ```
- Output: CSV report showing per-trade comparison

### Sprint 3.3: DTE Guard Refinement (Day 3)
- Task: Soften DTE guard (currently 61% of exits)
- Current problem: 461 of 756 trades exit via DTE guard, many leaving
  money on the table
- Changes:
  - Bucket A: DTE guard from 3 → 2 days
  - Bucket B: DTE guard from 14 → 7 days
  - Add "profit lock" mode: if position is >20% profitable at DTE guard,
    convert to market-on-close order instead of immediate exit

## ═══════════════════════════════════════════════════════════════
## PHASE 4: STRATEGY ROUTING & OPTIONS INTEGRATION (Week 5)
## ═══════════════════════════════════════════════════════════════

### Sprint 4.1: Feature-to-Strategy Router (Days 1–2)
- Task: Map ranked stock's feature profile to optimal options strategy
- File: `execution/strategy_router.py`
- Class: `StrategyRouter`
- Logic:
  ```python
  class StrategyRouter:
      def route(self, stock_features: dict, regime: str) -> StrategyConfig:
          squeeze = stock_features['squeeze_fired']
          macd_dir = stock_features['macd_cross_dir']
          atr_z = stock_features['atr_zscore']
          iv_rank = stock_features.get('iv_rank', 50)
          mom_lr = stock_features['mom_linreg']

          # Decision tree for strategy selection
          if squeeze and mom_lr > 0 and macd_dir > 0:
              # Bullish breakout from squeeze
              if iv_rank < 30:
                  return BullCallSpread(stock)  # cheap premium
              else:
                  return BullPutSpread(stock)  # sell rich premium

          elif squeeze and mom_lr < 0 and macd_dir < 0:
              # Bearish breakout from squeeze
              if iv_rank < 30:
                  return BearPutSpread(stock)
              else:
                  return BearCallSpread(stock)

          elif atr_z < -0.5 and not squeeze:
              # Low vol, no squeeze — sell premium
              if abs(macd_dir) < 0.3:  # neutral
                  return IronCondor(stock)
              elif macd_dir > 0:
                  return BullPutSpread(stock)
              else:
                  return BearCallSpread(stock)

          elif atr_z > 0.5 and squeeze:
              # High vol + squeeze = explosive move expected
              return LongStraddle(stock) if iv_rank < 40 else None

          elif mom_lr > 0 and macd_dir > 0 and not squeeze:
              # Trending bullish, no squeeze
              return LeapsMomentum(stock) if regime == 'Bull' else                      BullCallSpread(stock)

          else:
              return None  # skip — no clear edge
  ```

### Sprint 4.2: Multi-Underlying Position Manager (Days 2–3)
- Task: Extend position manager to handle multiple underlyings
- File: `execution/position_manager.py`
- Changes to `risk_config.yaml`:
  ```yaml
  position_limits:
    max_positions: 15  # increased from 12
    max_per_sector: 4  # increased from 3
    max_per_underlying: 2  # keep at 2
    max_correlated: 0.60
    min_unique_underlyings: 5  # NEW: force diversification
    max_single_underlying_pct: 0.20  # NEW: no more than 20% in one name
  ```

### Sprint 4.3: Correlation Guard (Days 3–4)
- Task: Ensure multi-stock portfolio doesn't concentrate in correlated names
- File: `risk/correlation_guard.py`
- Logic:
  ```python
  class CorrelationGuard:
      def __init__(self, max_corr=0.60, lookback=60):
          self.max_corr = max_corr
          self.lookback = lookback

      def filter_picks(self, ranked_stocks: list, 
                       current_positions: list) -> list:
          approved = []
          for stock in ranked_stocks:
              corr_with_existing = max(
                  correlation(stock, pos, self.lookback)
                  for pos in current_positions + approved
              ) if (current_positions + approved) else 0

              if corr_with_existing < self.max_corr:
                  approved.append(stock)

              if len(approved) >= max_new_positions:
                  break

          return approved
  ```

### Sprint 4.4: Enhanced Kelly Sizing (Day 4)
- Task: Use ML model confidence for position sizing
- File: `risk/kelly_sizing.py`
- Logic:
  ```python
  class MLKellySizer:
      def size(self, rank_score, features, risk_config):
          # Base Kelly from historical win rate of similar setups
          base_kelly = risk_config['kelly_fraction']  # 0.50 (half-Kelly)

          # Scale by ML confidence (rank_score normalized to 0-1)
          confidence_mult = np.clip(rank_score / max_score, 0.3, 1.0)

          # Scale by VIX regime (existing config)
          vix_mult = vix_scaling(current_vix)

          # Scale by ATR regime
          atr_mult = 1.0 if features.atr_zscore < 0.5 else 0.7

          # Final position size
          position_pct = base_kelly * confidence_mult * vix_mult * atr_mult

          # Enforce limits
          return min(position_pct, risk_config['max_position_pct'])
  ```

## ═══════════════════════════════════════════════════════════════
## PHASE 5: BACKTESTING & VALIDATION (Week 6)
## ═══════════════════════════════════════════════════════════════

### Sprint 5.1: Full System Backtest (Days 1–3)
- Task: End-to-end backtest of complete ML pipeline
- File: `backtesting/full_system_backtest.py`
- Period: 2020-01-01 to 2025-12-31 (6 years)
  - Training: 2020-2022
  - Walk-forward test: 2023-2025
- Metrics to track:
  ```
  - Sharpe Ratio (monthly)
  - Sortino Ratio
  - Maximum Drawdown
  - Calmar Ratio (return / max DD)
  - Win Rate
  - Average Win / Average Loss
  - NDCG@5 and NDCG@10 of stock picks
  - Feature importance stability across folds
  - Turnover (how many new stocks per rebalance)
  - Sector concentration over time
  - Stop loss PnL vs trailing stop PnL comparison
  ```

### Sprint 5.2: Ablation Studies (Days 3–4)
- Task: Measure marginal contribution of each component
- Tests:
  ```
  A. Full model (all features) — baseline
  B. Remove squeeze features → measure NDCG drop
  C. Remove MACD features → measure NDCG drop
  D. Remove ATR features → measure NDCG drop
  E. Remove momentum features → measure NDCG drop
  F. Fixed stops vs adaptive ATR trailing → Sharpe comparison
  G. Single underlying (SPY only) vs multi-stock → Sharpe comparison
  H. LambdaMART vs simple regression → ranking quality comparison
  I. Cross-sectional rank transform ON vs OFF → robustness check
  ```

### Sprint 5.3: Regime Stress Testing (Day 4)
- Task: Test across different market regimes
- Periods:
  ```
  - COVID crash: Feb-Apr 2020
  - Post-COVID rally: Apr-Dec 2020
  - 2022 bear market: Jan-Oct 2022
  - 2023-2024 AI rally: Jan 2023 - Jul 2024
  - Aug 2024 vol spike (carry trade unwind)
  - Current: 2025
  ```
- For each period: Sharpe, max DD, win rate, feature importance

### Sprint 5.4: Transaction Cost Modeling (Day 5)
- Task: Ensure edge survives realistic costs
- Costs to model:
  ```
  - Options spread: $0.65/contract commission
  - Bid-ask slippage: 50% of spread width for entry/exit
  - Market impact: 0.01% for stocks, 0.05% for options
  - Margin cost: Federal Funds Rate on margin usage
  ```
- Deliverable: Net-of-cost Sharpe ratio

## ═══════════════════════════════════════════════════════════════
## PHASE 6: PRODUCTION DEPLOYMENT (Week 7)
## ═══════════════════════════════════════════════════════════════

### Sprint 6.1: Daily Pipeline Scheduler (Days 1–2)
- Task: Automated daily scan + ranking + signal generation
- File: `scheduler/daily_pipeline.py`
- Schedule:
  ```
  6:00 AM ET — Refresh universe (check earnings, delistings)
  6:30 AM ET — Download latest OHLCV data
  7:00 AM ET — Compute features for full universe
  7:15 AM ET — Run LightGBM ranker → top-K picks
  7:30 AM ET — Strategy router → options strategy for each pick
  7:45 AM ET — Risk check → correlation guard, Kelly sizing
  8:00 AM ET — Generate order list + alerts
  9:30 AM ET — Market open → execute entries
  Intraday   — Monitor adaptive trailing stops (every 5 min)
  4:00 PM ET — EOD reconciliation + logging
  ```

### Sprint 6.2: Monitoring Dashboard (Days 2–3)
- Task: Real-time monitoring of model performance
- File: `monitoring/dashboard.py`
- Panels:
  ```
  - Current positions (ticker, strategy, PnL, trailing stop level)
  - Today's top-K picks + scores
  - Feature importance (current model)
  - Rolling Sharpe ratio (30-day, 90-day)
  - Drawdown tracker vs circuit breaker levels
  - Model health: NDCG decay over time
  - Regime detection: current vol cluster
  ```

### Sprint 6.3: Model Retraining Pipeline (Days 3–4)
- Task: Automated monthly retraining with drift detection
- File: `ml/retraining/auto_retrain.py`
- Logic:
  ```python
  class AutoRetrainer:
      def should_retrain(self):
          # Retrain triggers:
          # 1. Monthly schedule (30 days since last)
          # 2. NDCG decay: rolling NDCG@10 drops below 0.5
          # 3. Feature drift: KS-test on feature distributions
          # 4. Regime change: vol cluster transition
          ...

      def retrain(self):
          # 1. Rebuild training data with latest 24 months
          # 2. Optuna hyperparameter search (50 trials)
          # 3. Walk-forward validation on last 3 months
          # 4. Compare new model NDCG vs current model
          # 5. If improved: deploy new model
          # 6. If worse: keep current, log warning
          ...
  ```

### Sprint 6.4: Alerting & Circuit Breakers (Day 5)
- Task: Production safety guardrails
- Alerts:
  ```
  - Daily loss > 3% → reduce position sizes 50%
  - Daily loss > 5% → halt new entries
  - Max drawdown > 15% → close all Bucket A
  - Max drawdown > 25% → liquidate everything
  - Model NDCG < 0.3 → switch to index-only mode
  - Feature computation failure → fallback to last known features
  ```

## ═══════════════════════════════════════════════════════════════
## PHASE 7: ITERATION & ENHANCEMENT (Week 8+)
## ═══════════════════════════════════════════════════════════════

### Sprint 7.1: Intraday Features (Optional Enhancement)
- Add 5-min or 15-min intraday squeeze detection for tighter entries
- Requires: Polygon.io websocket for real-time aggregates

### Sprint 7.2: Options-Specific Features
- IV surface features: skew, term structure slope
- Put/call ratio, unusual options activity
- Greeks-based features: gamma exposure, net delta by strike

### Sprint 7.3: Ensemble Models
- Add XGBoost and CatBoost rankers
- Stack or blend predictions for more robust rankings

### Sprint 7.4: Reinforcement Learning Exit Optimization
- Train PPO agent specifically for exit timing
- State: position P&L, ATR, squeeze state, MACD
- Action: hold, tighten stop, close
- Reward: risk-adjusted P&L

## ═══════════════════════════════════════════════════════════════
## FILE STRUCTURE
## ═══════════════════════════════════════════════════════════════

```
project/
├── config/
│   ├── strategy_config.yaml          (MODIFIED)
│   ├── risk_config.yaml              (MODIFIED)
│   ├── timing_indicators_config.yaml (MODIFIED)
│   ├── regime_config.yaml            (MODIFIED)
│   ├── ml_features_config.yaml       (NEW)
│   └── ml_model_config.yaml          (NEW)
├── data/
│   ├── providers/
│   │   ├── polygon_client.py         (NEW)
│   │   └── options_chain.py          (NEW)
│   ├── storage/
│   │   ├── feature_store.py          (NEW)
│   │   ├── model_registry.py         (NEW)
│   │   └── trade_log.py              (MODIFIED)
│   └── cache/
├── universe/
│   └── universe_builder.py           (NEW)
├── features/
│   ├── squeeze_features.py           (NEW)
│   ├── macd_features.py              (NEW)
│   ├── atr_features.py               (NEW)
│   ├── momentum_features.py          (NEW)
│   └── feature_pipeline.py           (NEW)
├── ml/
│   ├── labeling/
│   │   └── triple_barrier.py         (NEW)
│   ├── data/
│   │   └── dataset_builder.py        (NEW)
│   ├── models/
│   │   └── ranker.py                 (NEW)
│   ├── validation/
│   │   └── walk_forward.py           (NEW)
│   ├── optimization/
│   │   └── hyperopt.py               (NEW)
│   └── retraining/
│       └── auto_retrain.py           (NEW)
├── execution/
│   ├── exits/
│   │   └── atr_trailing_stop.py      (NEW — replaces fixed stops)
│   ├── strategy_router.py            (NEW)
│   └── position_manager.py           (MODIFIED)
├── risk/
│   ├── correlation_guard.py          (NEW)
│   └── kelly_sizing.py               (MODIFIED)
├── backtesting/
│   ├── full_system_backtest.py       (NEW)
│   ├── exit_comparison.py            (NEW)
│   └── ablation_studies.py           (NEW)
├── scheduler/
│   └── daily_pipeline.py             (NEW)
├── monitoring/
│   └── dashboard.py                  (NEW)
└── tests/
    ├── test_squeeze_features.py      (NEW)
    ├── test_macd_features.py         (NEW)
    ├── test_atr_trailing_stop.py     (NEW)
    ├── test_ranker.py                (NEW)
    ├── test_triple_barrier.py        (NEW)
    └── test_strategy_router.py       (NEW)
```

## ═══════════════════════════════════════════════════════════════
## DEPENDENCIES (requirements.txt additions)
## ═══════════════════════════════════════════════════════════════

```
lightgbm>=4.0.0
optuna>=3.4.0
pandas-ta>=0.3.14b
polygon-api-client>=1.12.0   # or massive-api-client
pyarrow>=14.0.0              # parquet storage
scikit-learn>=1.3.0
scipy>=1.11.0
vectorbt>=0.26.0             # walk-forward backtesting
plotly>=5.18.0               # dashboard
schedule>=1.2.0              # daily pipeline
```

## ═══════════════════════════════════════════════════════════════
## SUCCESS CRITERIA
## ═══════════════════════════════════════════════════════════════

| Metric                    | Minimum Target | Stretch Target |
|---------------------------|---------------|----------------|
| Walk-forward Sharpe       | 1.2           | 2.0+           |
| Max Drawdown              | < 20%         | < 12%          |
| Win Rate                  | > 55%         | > 62%          |
| NDCG@10 (stock ranking)   | > 0.50        | > 0.70         |
| Stop Loss PnL Reduction   | > 50%         | > 70%          |
| Unique Underlyings/Month  | > 15          | > 30           |
| Feature Importance Stable  | > 0.7 corr    | > 0.85 corr    |
| Net-of-Cost Sharpe        | > 1.0         | > 1.5          |
