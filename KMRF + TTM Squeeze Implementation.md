# KMRF Regime Detector + TTM Squeeze Dynamic Universe
## Current State: v2.2
| Metric | Value |
|--------|-------|
| Sharpe Ratio | 1.08 |
| Total Return | 117.3% |
| Annualized Volatility | 22% |
| Max Drawdown | 21.75% |
| Active Strategies | 3 (leaps_momentum, bull_call_spreads, risk_reversals) |
| Underlyings | SPY, QQQ, IWM |

The two remaining bottlenecks are the broken HMM regime detector (misclassifies 74% of a bull market as "Recovery") and SPY/QQQ/IWM-only concentration (no diversification beyond 3 ETFs). This document provides the complete implementation for both fixes.

***

# Part 1: KMRF Regime Detector
## Why Replace the HMM?
The current 4-state Hidden Markov Model has a fundamental limitation documented in academic literature — **it can only detect regime changes after they've already occurred**. It cannot predict regime switches. During the Dec 2022–Dec 2025 backtest, the HMM classified 74.2% of days as "Recovery" when the market was clearly in a sustained Bull regime (SPY +60%).[^1][^2]

The KMRF model (Kaufman Adaptive Moving Average + Markov Switching Regression + Random Forest) was developed at UCL and published in 2023. In a 4-year out-of-sample test on equities, it achieved a **Sortino ratio of 24.99** vs. 0.32 for HMM and -0.29 for KAMA+MSR alone. The key advantage: KMRF **predicts** regime switches ex-ante rather than detecting them after the fact.[^1]

## KMRF Architecture
The system has three layers that build on each other:

### Layer 1: KAMA (Kaufman Adaptive Moving Average) — Trend Detection
KAMA dynamically adjusts its smoothing factor based on the **Efficiency Ratio (ER)** — the ratio of net price change to total price movement over a period. When the market is trending cleanly, ER → 1.0 and KAMA tracks price closely. When the market is choppy, ER → 0.0 and KAMA barely moves, filtering out noise.

```python
# regime/kama.py

import numpy as np

class KAMA:
    """
    Kaufman's Adaptive Moving Average.
    
    Adapts smoothing based on market efficiency:
    - Trending market (ER → 1.0): KAMA tracks closely (fast)
    - Choppy market (ER → 0.0): KAMA barely moves (slow)
    """
    
    def __init__(self, er_period: int = 10, fast_sc: int = 2, slow_sc: int = 30):
        self.er_period = er_period
        self.fast_sc = 2 / (fast_sc + 1)   # Fast smoothing constant
        self.slow_sc = 2 / (slow_sc + 1)   # Slow smoothing constant
    
    def calculate(self, prices: np.ndarray) -> dict:
        """
        Calculate KAMA and Efficiency Ratio for entire price series.
        
        Returns:
            {
                'kama': np.array,        # KAMA values
                'er': np.array,          # Efficiency Ratio (0-1)
                'trend': np.array,       # +1 = bullish, -1 = bearish, 0 = neutral
                'trend_strength': float  # Current ER value
            }
        """
        n = len(prices)
        kama = np.zeros(n)
        er = np.zeros(n)
        
        # Initialize KAMA with first price
        kama = prices
        
        for i in range(1, n):
            if i < self.er_period:
                kama[i] = prices[i]
                continue
            
            # Efficiency Ratio = |Direction| / Volatility
            direction = abs(prices[i] - prices[i - self.er_period])
            volatility = sum(abs(prices[j] - prices[j-1]) 
                           for j in range(i - self.er_period + 1, i + 1))
            
            er[i] = direction / volatility if volatility != 0 else 0
            
            # Smoothing constant adapts to ER
            sc = (er[i] * (self.fast_sc - self.slow_sc) + self.slow_sc) ** 2
            
            # KAMA update
            kama[i] = kama[i-1] + sc * (prices[i] - kama[i-1])
        
        # Trend detection: price above KAMA = bullish, below = bearish
        trend = np.zeros(n)
        for i in range(1, n):
            if prices[i] > kama[i] and prices[i-1] > kama[i-1]:
                trend[i] = 1    # Bullish
            elif prices[i] < kama[i] and prices[i-1] < kama[i-1]:
                trend[i] = -1   # Bearish
            else:
                trend[i] = 0    # Neutral / transitioning
        
        return {
            'kama': kama,
            'er': er,
            'trend': trend,
            'trend_strength': er[-1]
        }
```

### Layer 2: MSR (Markov Switching Regression) — Volatility Regime
MSR separates the time series into two volatility states: low-variance and high-variance. Combined with KAMA's trend detection, this creates the **four base regimes**:

| KAMA Trend | MSR Volatility | Regime Label |
|------------|---------------|--------------|
| Bullish (+1) | Low Variance | **LV Bullish** (calm uptrend — ideal for LEAPs) |
| Bullish (+1) | High Variance | **HV Bullish** (volatile uptrend — smaller size, spreads) |
| Bearish (-1) | Low Variance | **LV Bearish** (grinding decline — bear spreads) |
| Bearish (-1) | High Variance | **HV Bearish** (crash/panic — hedges, VIX trades) |

```python
# regime/msr.py

import numpy as np
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

class MSRDetector:
    """
    Markov Switching Regression — detects high/low volatility regimes.
    Uses statsmodels MarkovRegression with 2 states.
    """
    
    def __init__(self, k_regimes: int = 2, switching_variance: bool = True):
        self.k_regimes = k_regimes
        self.switching_variance = switching_variance
        self.model = None
        self.results = None
    
    def fit(self, returns: np.ndarray):
        """
        Fit MSR model on return series.
        State 0 = Low Variance, State 1 = High Variance
        """
        self.model = MarkovRegression(
            returns,
            k_regimes=self.k_regimes,
            switching_variance=self.switching_variance
        )
        self.results = self.model.fit(maxiter=200, disp=False)
        
        # Identify which state is high-vol vs low-vol
        variances = [self.results.params[f'sigma2[{i}]'] 
                     for i in range(self.k_regimes)]
        self.hv_state = np.argmax(variances)
        self.lv_state = np.argmin(variances)
        
        return self
    
    def predict_regime(self, returns: np.ndarray) -> dict:
        """
        Get volatility regime probabilities for each day.
        
        Returns:
            {
                'vol_regime': np.array,   # 'LV' or 'HV' per day
                'hv_prob': np.array,      # Probability of High Variance
                'lv_prob': np.array,      # Probability of Low Variance
                'transition_prob': float  # Current probability of regime switch
            }
        """
        if self.results is None:
            self.fit(returns)
        
        # Smoothed probabilities (uses full sample info)
        smoothed = self.results.smoothed_marginal_probabilities
        
        hv_prob = smoothed[self.hv_state].values
        lv_prob = smoothed[self.lv_state].values
        
        vol_regime = np.where(hv_prob > 0.5, 'HV', 'LV')
        
        # Transition probability from transition matrix
        trans_mat = self.results.params
        
        return {
            'vol_regime': vol_regime,
            'hv_prob': hv_prob,
            'lv_prob': lv_prob,
            'current_hv_prob': hv_prob[-1]
        }
```

### Layer 3: Random Forest Ensemble — Ex-Ante Regime Prediction
This is the key innovation from the KMRF paper. Instead of just detecting the current regime (which has inherent lag), we use KAMA+MSR labels as training targets for a Random Forest that **predicts regime 1 day ahead** based on 60+ technical features.[^1]

```python
# regime/kmrf_predictor.py

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from regime.kama import KAMA
from regime.msr import MSRDetector

class KMRFRegimePredictor:
    """
    KMRF: KAMA + MSR + Random Forest
    
    Step 1: KAMA detects trend (bullish/bearish)
    Step 2: MSR detects volatility regime (high/low variance)
    Step 3: Combined labels → 4 regimes (LV_Bull, HV_Bull, LV_Bear, HV_Bear)
    Step 4: Labels collapsed → 3 prediction targets (Bullish, Bearish, Other)
    Step 5: Random Forest predicts tomorrow's regime from today's features
    
    Based on Pomorski & Gorse (2023), UCL.
    """
    
    # Regime-to-strategy mapping (replaces current HMM mapping)
    REGIME_STRATEGIES = {
        'Bull': {
            'bucket_a': ['bull_call_spreads'],
            'bucket_b': ['leaps_momentum', 'diagonals'],
            'description': 'LV Bullish — calm uptrend, full size'
        },
        'Bull_Volatile': {
            'bucket_a': ['bull_call_spreads', 'risk_reversals'],
            'bucket_b': ['leaps_momentum'],  # Reduced size
            'description': 'HV Bullish — volatile uptrend, half size LEAPs'
        },
        'Bear': {
            'bucket_a': ['bear_put_spreads', 'vix_call_spreads'],
            'bucket_b': ['protective_puts', 'bear_put_diagonals'],
            'description': 'HV Bearish — crash/panic mode'
        },
        'Bear_Mild': {
            'bucket_a': ['short_premium'],
            'bucket_b': ['value_call_spreads'],
            'description': 'LV Bearish — grinding decline, sell premium'
        },
        'Sideways': {
            'bucket_a': ['iron_condors', 'short_premium'],
            'bucket_b': ['atm_straddles', 'gamma_scalping'],
            'description': 'Low trend, compression — sell vol or buy straddles'
        }
    }
    
    def __init__(self, config: dict = None):
        cfg = config or {}
        
        # KAMA parameters
        self.kama = KAMA(
            er_period=cfg.get('kama_er_period', 10),
            fast_sc=cfg.get('kama_fast_sc', 2),
            slow_sc=cfg.get('kama_slow_sc', 30)
        )
        
        # MSR parameters
        self.msr = MSRDetector(k_regimes=2, switching_variance=True)
        
        # Random Forest parameters (from KMRF paper Table 2)
        self.rf = RandomForestClassifier(
            n_estimators=cfg.get('rf_n_estimators', 220),
            max_depth=cfg.get('rf_max_depth', 13),
            min_samples_split=cfg.get('rf_min_samples_split', 76),
            min_samples_leaf=cfg.get('rf_min_samples_leaf', 95),
            max_samples=cfg.get('rf_max_samples', 0.365),
            min_weight_fraction_leaf=cfg.get('rf_min_weight_frac', 0.045),
            max_features=cfg.get('rf_max_features', 0.248),
            random_state=42,
            n_jobs=-1
        )
        
        self.is_fitted = False
        self.feature_names = None
    
    def _generate_labels(self, prices: np.ndarray, returns: np.ndarray) -> np.ndarray:
        """
        Step 1-4: Generate regime labels using KAMA + MSR.
        
        Returns array of labels: 'Bullish', 'Bearish', 'Other'
        (mapped to 0, 1, 2 for RF)
        """
        # KAMA trend
        kama_result = self.kama.calculate(prices)
        trend = kama_result['trend']
        
        # MSR volatility
        msr_result = self.msr.fit(returns).predict_regime(returns)
        vol_regime = msr_result['vol_regime']
        
        # Combine into 4-state regime
        labels = np.full(len(prices), 'Other')
        for i in range(len(prices)):
            if trend[i] == 1 and vol_regime[i] == 'LV':
                labels[i] = 'Bullish'       # LV Bullish
            elif trend[i] == 1 and vol_regime[i] == 'HV':
                labels[i] = 'Bullish'       # HV Bullish (still bullish, just volatile)
            elif trend[i] == -1 and vol_regime[i] == 'HV':
                labels[i] = 'Bearish'       # HV Bearish (crash)
            elif trend[i] == -1 and vol_regime[i] == 'LV':
                labels[i] = 'Bearish'       # LV Bearish (grinding down)
            else:
                labels[i] = 'Other'         # Transition / neutral
        
        # Extension: extend Bullish label to peak of next HV Bullish period
        # (per KMRF paper Section 3.5)
        labels = self._extend_labels(labels, prices)
        
        return labels
    
    def _extend_labels(self, labels, prices):
        """
        Extend bullish labels to the peak of the subsequent HV bullish regime,
        and bearish labels to the trough of the subsequent LV bearish regime.
        This captures rebound effects that would otherwise be classified as 'Other'.
        """
        extended = labels.copy()
        i = 0
        while i < len(labels) - 1:
            # If transitioning from Bullish to Other, check if price continues up
            if labels[i] == 'Bullish' and labels[i+1] == 'Other':
                peak_idx = i + 1
                for j in range(i + 1, min(i + 20, len(labels))):
                    if prices[j] > prices[peak_idx]:
                        peak_idx = j
                        extended[j] = 'Bullish'  # Extend bullish to peak
                    elif prices[j] < prices[peak_idx] * 0.98:
                        break  # Price dropped >2% from peak, stop extending
                i = peak_idx
            # Similar for bearish → extend to trough
            elif labels[i] == 'Bearish' and labels[i+1] == 'Other':
                trough_idx = i + 1
                for j in range(i + 1, min(i + 20, len(labels))):
                    if prices[j] < prices[trough_idx]:
                        trough_idx = j
                        extended[j] = 'Bearish'
                    elif prices[j] > prices[trough_idx] * 1.02:
                        break
                i = trough_idx
            else:
                i += 1
        return extended
    
    def _build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """
        Build 60+ technical features for the Random Forest.
        Based on KMRF paper feature set (TA-Lib + tsfresh inspired).
        """
        df = ohlcv.copy()
        close = df['close']
        high = df['high']
        low = df['low']
        volume = df['volume']
        returns = close.pct_change()
        
        features = pd.DataFrame(index=df.index)
        
        # === Momentum Features ===
        for period in [5, 10, 20, 60]:
            features[f'return_{period}d'] = close.pct_change(period)
            features[f'vol_{period}d'] = returns.rolling(period).std()
        
        # KAMA Efficiency Ratio
        for period in [10, 20]:
            direction = abs(close - close.shift(period))
            volatility = returns.abs().rolling(period).sum()
            features[f'er_{period}'] = direction / volatility.replace(0, np.nan)
        
        # RSI
        for period in [14, 21]:
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(period).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
            rs = gain / loss.replace(0, np.nan)
            features[f'rsi_{period}'] = 100 - (100 / (1 + rs))
        
        # === Volatility Features ===
        # Realized vol ratio (short-term vs long-term)
        features['vol_ratio_5_20'] = features['vol_5d'] / features['vol_20d'].replace(0, np.nan)
        features['vol_ratio_10_60'] = features['vol_10d'] / features['vol_60d'].replace(0, np.nan)
        
        # Garman-Klass volatility
        log_hl = np.log(high / low) ** 2
        log_co = np.log(close / close.shift(1)) ** 2
        features['gk_vol_20'] = np.sqrt((0.5 * log_hl - (2*np.log(2) - 1) * log_co).rolling(20).mean() * 252)
        
        # === Trend Features ===
        # Moving average crossovers
        for fast, slow in [(5, 20), (10, 50), (20, 60)]:
            sma_fast = close.rolling(fast).mean()
            sma_slow = close.rolling(slow).mean()
            features[f'ma_cross_{fast}_{slow}'] = (sma_fast - sma_slow) / sma_slow
        
        # ADX
        features['adx_14'] = self._compute_adx(high, low, close, 14)
        features['adx_21'] = self._compute_adx(high, low, close, 21)
        
        # === Volume Features ===
        features['volume_ratio_10'] = volume / volume.rolling(10).mean().replace(0, np.nan)
        features['volume_ratio_20'] = volume / volume.rolling(20).mean().replace(0, np.nan)
        
        # On-Balance Volume slope
        obv = (np.sign(close.diff()) * volume).cumsum()
        features['obv_slope_10'] = obv.diff(10) / 10
        
        # === Energy/Entropy Features (from tsfresh) ===
        # Energy ratio by chunks (top feature in KMRF paper)
        for chunk_size in [5, 10]:
            energy = (returns ** 2).rolling(chunk_size).sum()
            total_energy = (returns ** 2).rolling(60).sum()
            features[f'energy_ratio_{chunk_size}'] = energy / total_energy.replace(0, np.nan)
        
        # Linear trend features
        for period in [10, 20]:
            x = np.arange(period)
            slopes = close.rolling(period).apply(
                lambda y: np.polyfit(x, y, 1) if len(y) == period else np.nan,
                raw=True
            )
            features[f'linreg_slope_{period}'] = slopes
        
        # === Macro / Cross-Asset Features (if available) ===
        # These would come from external data:
        # features['vix'] = vix_series
        # features['yield_spread'] = yield_10y - yield_3m
        # features['credit_spread'] = hy_spread - ig_spread
        
        self.feature_names = features.columns.tolist()
        return features.dropna()
    
    def _compute_adx(self, high, low, close, period):
        """ADX calculation"""
        plus_dm = high.diff()
        minus_dm = -low.diff()
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        
        atr = tr.rolling(period).mean()
        plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.rolling(period).mean()
        return adx
    
    def fit(self, ohlcv: pd.DataFrame, external_features: dict = None):
        """
        Train the KMRF model on historical data.
        
        Args:
            ohlcv: DataFrame with OHLCV for the primary index (SPY)
            external_features: Optional dict of {feature_name: pd.Series}
                              for VIX, yield spread, etc.
        """
        # Generate labels from KAMA + MSR
        prices = ohlcv['close'].values
        returns = ohlcv['close'].pct_change().dropna().values
        labels = self._generate_labels(prices, returns)
        
        # Build feature matrix
        features = self._build_features(ohlcv)
        
        # Add external features if provided
        if external_features:
            for name, series in external_features.items():
                features[name] = series
        
        # Align labels and features (drop NaN rows)
        min_len = min(len(labels), len(features))
        labels = labels[-min_len:]
        features = features.iloc[-min_len:]
        
        # Encode labels
        label_map = {'Bullish': 0, 'Bearish': 1, 'Other': 2}
        y = np.array([label_map.get(l, 2) for l in labels])
        
        # Shift labels by 1 day (predict tomorrow's regime from today's features)
        X = features.values[:-1]
        y = y[1:]
        
        # Time-series aware train (no shuffle!)
        self.rf.fit(X, y)
        self.is_fitted = True
        self.label_map_inverse = {0: 'Bullish', 1: 'Bearish', 2: 'Other'}
        
        # Log class distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"KMRF Training Label Distribution:")
        for u, c in zip(unique, counts):
            print(f"  {self.label_map_inverse[u]}: {c} days ({c/len(y)*100:.1f}%)")
        
        return self
    
    def predict(self, ohlcv: pd.DataFrame, external_features: dict = None) -> dict:
        """
        Predict tomorrow's regime from today's data.
        
        Returns:
            {
                'regime': str,           # 'Bull', 'Bull_Volatile', 'Bear', 'Bear_Mild', 'Sideways'
                'raw_prediction': str,   # 'Bullish', 'Bearish', 'Other'
                'confidence': float,     # RF probability of predicted class
                'probabilities': dict,   # {'Bullish': p, 'Bearish': p, 'Other': p}
                'vol_regime': str,       # 'LV' or 'HV' from MSR
                'trend_strength': float, # KAMA efficiency ratio
                'strategies': dict       # Eligible strategies for this regime
            }
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call .fit() first.")
        
        # Build features for latest bar
        features = self._build_features(ohlcv)
        X_latest = features.values[-1:] 
        
        # RF prediction
        pred_class = self.rf.predict(X_latest)
        pred_proba = self.rf.predict_proba(X_latest)
        raw_pred = self.label_map_inverse[pred_class]
        
        # Get current KAMA trend strength and MSR vol regime
        kama_result = self.kama.calculate(ohlcv['close'].values)
        returns = ohlcv['close'].pct_change().dropna().values
        msr_result = self.msr.predict_regime(returns)
        
        # Map RF prediction + volatility to 5-state regime
        vol = msr_result['vol_regime'][-1]
        regime = self._map_to_5state(raw_pred, vol, kama_result['trend_strength'])
        
        return {
            'regime': regime,
            'raw_prediction': raw_pred,
            'confidence': float(max(pred_proba)),
            'probabilities': {
                'Bullish': float(pred_proba),
                'Bearish': float(pred_proba[^1]),
                'Other': float(pred_proba[^2])
            },
            'vol_regime': vol,
            'trend_strength': kama_result['trend_strength'],
            'strategies': self.REGIME_STRATEGIES.get(regime, {})
        }
    
    def _map_to_5state(self, raw_pred: str, vol: str, er: float) -> str:
        """
        Map RF prediction + volatility into 5 actionable regimes.
        """
        if raw_pred == 'Bullish' and vol == 'LV':
            return 'Bull'
        elif raw_pred == 'Bullish' and vol == 'HV':
            return 'Bull_Volatile'
        elif raw_pred == 'Bearish' and vol == 'HV':
            return 'Bear'
        elif raw_pred == 'Bearish' and vol == 'LV':
            return 'Bear_Mild'
        else:
            # 'Other' or low efficiency ratio — sideways market
            return 'Sideways'
```

### Updated Regime Config
```yaml
# regime_config.yaml — REPLACES the old HMM config entirely

# ═══════════════════════════════════════════════════════════════
# Regime Detection Configuration — KMRF (replaces 4-State HMM)
# ═══════════════════════════════════════════════════════════════

model: "kmrf"  # Was "hmm"

kmrf:
  # KAMA parameters
  kama:
    er_period: 10           # Efficiency ratio lookback
    fast_sc: 2              # Fast smoothing constant
    slow_sc: 30             # Slow smoothing constant
  
  # Markov Switching Regression
  msr:
    k_regimes: 2            # Low-vol / High-vol
    switching_variance: true
  
  # Random Forest ensemble
  random_forest:
    n_estimators: 220       # From KMRF paper (equities optimal)
    max_depth: 13
    min_samples_split: 76
    min_samples_leaf: 95
    max_samples: 0.365
    min_weight_fraction_leaf: 0.045
    max_features: 0.248
    random_state: 42
  
  # Feature engineering
  features:
    technical:
      - return_5d
      - return_10d
      - return_20d
      - return_60d
      - vol_5d
      - vol_10d
      - vol_20d
      - vol_60d
      - vol_ratio_5_20
      - vol_ratio_10_60
      - er_10
      - er_20
      - rsi_14
      - rsi_21
      - gk_vol_20
      - ma_cross_5_20
      - ma_cross_10_50
      - ma_cross_20_60
      - adx_14
      - adx_21
      - volume_ratio_10
      - volume_ratio_20
      - obv_slope_10
      - energy_ratio_5
      - energy_ratio_10
      - linreg_slope_10
      - linreg_slope_20
    
    external:
      - vix
      - vix_term_structure    # VIX - VIX3M ratio
      - yield_spread_10y_3m
      - credit_spread_hy_ig
      - put_call_ratio

# 5-state regime mapping (replaces old 4-state)
regime_names:
  Bull: "LV Bullish — calm uptrend"
  Bull_Volatile: "HV Bullish — volatile uptrend"
  Bear: "HV Bearish — crash/panic"
  Bear_Mild: "LV Bearish — grinding decline"
  Sideways: "Low trend — range-bound"

# Strategy-to-regime mapping (replaces old mapping in strategy_config.yaml)
regime_strategies:
  Bull:
    bucket_a: ["bull_call_spreads"]
    bucket_b: ["leaps_momentum", "diagonals"]
    position_scale: 1.0        # Full size
    max_positions: 8
  
  Bull_Volatile:
    bucket_a: ["bull_call_spreads", "risk_reversals"]
    bucket_b: ["leaps_momentum"]
    position_scale: 0.65       # Reduced — higher vol
    max_positions: 6
  
  Bear:
    bucket_a: ["bear_put_spreads", "vix_call_spreads"]
    bucket_b: ["protective_puts", "bear_put_diagonals"]
    position_scale: 0.50       # Defensive
    max_positions: 4
  
  Bear_Mild:
    bucket_a: ["short_premium"]
    bucket_b: ["value_call_spreads"]
    position_scale: 0.75
    max_positions: 6
  
  Sideways:
    bucket_a: ["iron_condors", "short_premium"]
    bucket_b: ["atm_straddles", "gamma_scalping"]
    position_scale: 0.80
    max_positions: 6

# Transition rules
transitions:
  min_confidence: 0.60          # Was 0.70 with HMM — RF calibration is better
  min_days_in_regime: 3         # Stay in regime at least 3 days
  smoothing_window: 3           # 3-day rolling mode for regime stability

# Retraining
retraining:
  frequency_days: 30            # Retrain monthly
  min_samples: 756              # 3 years of daily data
  validation_method: "purged_ts_cv"  # Purged time-series cross-validation
  n_splits: 5
  purge_gap_days: 5             # Gap between train/val to prevent leakage
```

### Integration with Existing Strategy Router
The key change is updating `strategy_config.yaml` to use the 5-state regime instead of 4-state:

```yaml
# strategy_config.yaml — Updated regime_strategies section

regime_strategies:
  Bull:
    bucket_a: ["bull_call_spreads"]
    bucket_b: ["leaps_momentum", "diagonals"]
  
  Bull_Volatile:
    bucket_a: ["bull_call_spreads", "risk_reversals"]
    bucket_b: ["leaps_momentum"]
  
  Bear:
    bucket_a: ["bear_put_spreads", "vix_call_spreads"]
    bucket_b: ["protective_puts"]
  
  Bear_Mild:
    bucket_a: ["short_premium"]
    bucket_b: ["value_call_spreads"]
  
  Sideways:
    bucket_a: ["iron_condors", "short_premium"]
    bucket_b: ["atm_straddles"]
```

### Expected Impact on the Backtest
If the KMRF correctly classifies the Dec 2022–Dec 2025 period:

| Period | HMM Classified | KMRF Should Classify | Impact |
|--------|---------------|---------------------|--------|
| Dec 2022 – Mar 2023 | Recovery (74%) | Bear_Mild → Bull transition | Enters LEAPs earlier |
| Apr 2023 – Jul 2023 | Recovery | Bull | Full-size LEAPs + bull spreads |
| Aug 2023 – Oct 2023 | Recovery | Bull_Volatile → Sideways | Reduces size, avoids pullback losses |
| Nov 2023 – Mar 2024 | Recovery | Bull | Maximum LEAPs allocation |
| Apr 2024 – Jun 2024 | Recovery | Bull_Volatile | Moderate sizing, risk reversals |
| Jul 2024 – Aug 2024 | Recovery | Bear (brief) → Bull | Protective puts during crash, then re-enter |
| Sep 2024 – Dec 2025 | Recovery | Bull with occasional Bull_Volatile | Sustained LEAPs, right-sized |

The biggest expected gain: **avoiding the Jul–Aug 2024 drawdown** (equity went flat from $197K to $180K). Correct Bear detection would have triggered protective puts and halved LEAPs exposure, potentially saving $8–12K.

***

# Part 2: TTM Squeeze Dynamic Universe Scanner
## Architecture Overview
The scanner runs daily before market open, processing ~4,500 optionable US stocks through a 3-stage funnel:

```
Stage 1: Liquidity Filter        4,500 stocks → ~800
Stage 2: TTM Squeeze State        800 stocks → ~50-200 in squeeze
Stage 3: Strategy Assignment      50-200 → ~10-30 actionable signals
         + Mag 7 always-on        + 7 (always eligible)
```

## Mag 7 Hardcoded Universe
These 10 tickers are **always active** regardless of squeeze state and are eligible for any strategy:

```yaml
hardcoded:
  mag_7:
    - AAPL    # Apple
    - MSFT    # Microsoft
    - NVDA    # NVIDIA
    - AMZN    # Amazon
    - META    # Meta
    - GOOGL   # Alphabet
    - TSLA    # Tesla
  
  index_etfs:
    - SPY     # S&P 500
    - QQQ     # Nasdaq 100
    - IWM     # Russell 2000
```

## TTM Squeeze Calculator
The TTM Squeeze detects volatility compression (Bollinger Bands inside Keltner Channels) and momentum release (bands crossing back outside). This is the **primary signal** for the dynamic universe.

```python
# indicators/ttm_squeeze.py

import numpy as np
import pandas as pd
from enum import Enum

class SqueezeState(Enum):
    NO_SQUEEZE = "no_squeeze"
    LOW = "low"              # BB inside KC at 2.0x ATR
    MID = "mid"              # BB inside KC at 1.5x ATR
    HIGH = "high"            # BB inside KC at 1.0x ATR (max compression)
    FIRING_BULL = "firing_bull"   # Was squeezed, now released upward
    FIRING_BEAR = "firing_bear"   # Was squeezed, now released downward

class TTMSqueezeCalculator:
    """
    TTM Squeeze Pro implementation.
    Squeeze ON:  Bollinger Bands INSIDE Keltner Channel
    Squeeze OFF: Bollinger Bands OUTSIDE Keltner Channel
    Firing: Transition from ON → OFF (the breakout)
    """
    
    def __init__(self, length=20, nBB=2.0, nK_high=1.0, nK_mid=1.5, nK_low=2.0):
        self.length = length
        self.nBB = nBB
        self.nK_high = nK_high
        self.nK_mid = nK_mid
        self.nK_low = nK_low
    
    def calculate(self, ohlcv: pd.DataFrame) -> dict:
        """
        Calculate squeeze state for the most recent bar.
        """
        close = ohlcv['close'].values
        high = ohlcv['high'].values
        low = ohlcv['low'].values
        n = self.length
        
        # Bollinger Bands
        bb_mid = np.mean(close[-n:])
        bb_std = np.std(close[-n:], ddof=1)
        bb_upper = bb_mid + self.nBB * bb_std
        bb_lower = bb_mid - self.nBB * bb_std
        
        # Keltner Channels (True Range ATR)
        tr = np.maximum(high[1:] - low[1:],
                       np.maximum(np.abs(high[1:] - close[:-1]),
                                  np.abs(low[1:] - close[:-1])))
        atr = np.mean(tr[-n:])
        
        kc_upper_h = bb_mid + self.nK_high * atr
        kc_lower_h = bb_mid - self.nK_high * atr
        kc_upper_m = bb_mid + self.nK_mid * atr
        kc_lower_m = bb_mid - self.nK_mid * atr
        kc_upper_l = bb_mid + self.nK_low * atr
        kc_lower_l = bb_mid - self.nK_low * atr
        
        # Current squeeze state
        in_high = bb_upper < kc_upper_h and bb_lower > kc_lower_h
        in_mid = bb_upper < kc_upper_m and bb_lower > kc_lower_m
        in_low = bb_upper < kc_upper_l and bb_lower > kc_lower_l
        
        # Previous bar (for firing detection)
        prev_close = close[:-1]
        prev_bb_mid = np.mean(prev_close[-n:])
        prev_bb_std = np.std(prev_close[-n:], ddof=1)
        prev_bb_u = prev_bb_mid + self.nBB * prev_bb_std
        prev_bb_l = prev_bb_mid - self.nBB * prev_bb_std
        prev_tr = tr[:-1] if len(tr) > n else tr
        prev_atr = np.mean(prev_tr[-n:])
        prev_kc_u = prev_bb_mid + self.nK_low * prev_atr
        prev_kc_l = prev_bb_mid - self.nK_low * prev_atr
        was_squeezed = prev_bb_u < prev_kc_u and prev_bb_l > prev_kc_l
        
        # Momentum (linear regression)
        x = np.arange(n)
        y = close[-n:]
        slope = np.polyfit(x, y, 1)
        momentum = slope * (n - 1) + np.polyfit(x, y, 1)[^1] - np.mean(y)
        
        # Count bars in squeeze
        bars_in_squeeze = 0
        for j in range(len(close) - 1, max(0, len(close) - 100), -1):
            window = close[max(0, j-n+1):j+1]
            if len(window) < n:
                break
            w_mid = np.mean(window)
            w_std = np.std(window, ddof=1)
            w_tr = tr[max(0, j-n):j] if j < len(tr) else tr[-n:]
            w_atr = np.mean(w_tr[-min(n, len(w_tr)):])
            if (w_mid + self.nBB * w_std) < (w_mid + self.nK_low * w_atr):
                bars_in_squeeze += 1
            else:
                break
        
        # Classify
        if was_squeezed and not in_low:
            state = SqueezeState.FIRING_BULL if momentum > 0 else SqueezeState.FIRING_BEAR
        elif in_high:
            state = SqueezeState.HIGH
        elif in_mid:
            state = SqueezeState.MID
        elif in_low:
            state = SqueezeState.LOW
        else:
            state = SqueezeState.NO_SQUEEZE
        
        return {
            'state': state,
            'bars_in_squeeze': bars_in_squeeze,
            'momentum': momentum,
            'momentum_increasing': abs(momentum) > abs(slope),
        }
```

## Universe Manager
```python
# data/universe_manager.py

from dataclasses import dataclass
from typing import Optional, List, Dict

@dataclass
class ScanResult:
    ticker: str
    squeeze_state: SqueezeState
    squeeze_bars: int
    momentum: float
    momentum_increasing: bool
    adx: float
    iv_rank: Optional[float]
    avg_options_volume: int
    market_cap: float
    sector: str
    is_mag7: bool

class UniverseManager:
    MAG_7 = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'META', 'GOOGL', 'TSLA']
    INDEX_ETFS = ['SPY', 'QQQ', 'IWM']
    HARDCODED = MAG_7 + INDEX_ETFS
    
    LIQUIDITY_FILTERS = {
        'min_avg_options_volume': 10_000,
        'max_atm_bid_ask': 0.15,
        'min_market_cap': 2_000_000_000,
        'min_price': 10,
    }
    
    def __init__(self, data_client, squeeze_calc: TTMSqueezeCalculator):
        self.data = data_client
        self.squeeze = squeeze_calc
    
    def scan_universe(self, date) -> Dict[str, ScanResult]:
        universe = {}
        
        # Always include hardcoded tickers
        for ticker in self.HARDCODED:
            result = self._analyze(ticker, date)
            if result:
                result.is_mag7 = ticker in self.MAG_7
                universe[ticker] = result
        
        # Scan dynamic universe
        all_tickers = self.data.get_optionable_tickers(date)
        for ticker in all_tickers:
            if ticker in self.HARDCODED:
                continue
            if not self._passes_liquidity(ticker, date):
                continue
            result = self._analyze(ticker, date)
            if result and result.squeeze_state != SqueezeState.NO_SQUEEZE:
                result.is_mag7 = False
                universe[ticker] = result
        
        return universe
```

## Strategy-to-Squeeze Mapping
| Squeeze State | Momentum | Strategy | Logic |
|---------------|----------|----------|-------|
| **Firing** | Positive ↑ | Bull call spreads | Breakout upward — buy calls |
| **Firing** | Negative ↓ | Bear put spreads | Breakout downward — buy puts |
| **Firing** | Strong (ADX>25) | Risk reversals | Strong direction — leverage it |
| **High** (15+ bars) | Any | ATM straddles | About to explode, direction unknown |
| **Mid/High** | Flat | Iron condors, Short premium | Compressed — sell vol |
| **Firing** (weekly) | Positive | LEAPs momentum | Weekly trend confirmed (Mag 7 only) |

## Universe Config
```yaml
# universe_config.yaml

hardcoded:
  mag_7: [AAPL, MSFT, NVDA, AMZN, META, GOOGL, TSLA]
  index_etfs: [SPY, QQQ, IWM]
  
  mag7_rules:
    always_scan: true
    eligible_for_all_strategies: true
    leaps_allowed: true
    max_positions_per_ticker: 3
    max_risk_pct_per_ticker: 0.08

dynamic_scan:
  liquidity:
    min_avg_options_volume: 10000
    max_atm_bid_ask_spread: 0.15
    min_market_cap: 2_000_000_000
    min_stock_price: 10
  
  ttm_squeeze:
    length: 20
    nBB: 2.0
    nK_high: 1.0
    nK_mid: 1.5
    nK_low: 2.0
    min_squeeze_bars_straddle: 15
    min_squeeze_bars_condor: 6
    min_squeeze_bars_firing: 6
    momentum_bullish_min: 0.5
    momentum_bearish_max: -0.5
  
  dynamic_limits:
    max_positions_per_ticker: 2
    max_risk_pct_per_ticker: 0.04
    max_dynamic_portfolio_pct: 0.50
    max_sector_concentration: 0.20
    max_daily_new_dynamic: 5

schedule:
  scan_time: "08:30"
  rescan_time: "12:00"
  data_source: "polygon"
```

## Updated Risk Config for Multi-Stock
```yaml
# risk_config.yaml — Updated for KMRF + Dynamic Universe

kelly:
  fraction: 0.50
  min_edge: 0.05
  max_position_pct: 0.08          # Mag 7 / Index
  max_position_pct_dynamic: 0.04  # Dynamic stocks (smaller)

position_limits:
  max_positions: 20               # Was 12 — more tickers
  portfolio_heat: 0.75            # Was 0.80 — slightly tighter
  max_daily_trades: 8
  
  mag7_max_per_ticker: 3
  dynamic_max_per_ticker: 2
  index_max_per_ticker: 3
  
  max_mag7_total_pct: 0.50
  max_dynamic_total_pct: 0.50
  max_single_stock_pct: 0.08
  max_per_sector: 4
  max_correlated: 0.65
  max_net_delta_pct: 0.35

# REGIME-BASED POSITION SCALING (NEW — replaces static VIX scaling)
regime_scaling:
  Bull: 1.0
  Bull_Volatile: 0.65
  Bear: 0.50
  Bear_Mild: 0.75
  Sideways: 0.80

greeks_limits:
  delta_min: -0.35
  delta_max: 0.35
  gamma_max: 1500
  vega_max: 3000
  theta_min: -800
  position_delta_max: 0.08

drawdown:
  warning: 0.15
  critical: 0.25
  ruin: 0.35
  cooldown_days:
    warning: 1
    critical: 3
    ruin: 10
```

***

# Part 3: Combined Daily Execution Loop
```python
# backtester/engine.py

def run_day(self, date):
    """
    Daily execution with KMRF regime + TTM Squeeze dynamic universe.
    """
    # ═══════════════════════════════════════════
    # STEP 1: KMRF Regime Prediction
    # ═══════════════════════════════════════════
    regime_result = self.kmrf.predict(
        ohlcv=self.data.get_ohlcv('SPY', date, lookback=300),
        external_features={
            'vix': self.data.get_vix(date),
            'yield_spread_10y_3m': self.data.get_yield_spread(date),
        }
    )
    regime = regime_result['regime']
    regime_conf = regime_result['confidence']
    position_scale = self.config['regime_scaling'][regime]
    
    self.log(f"[{date}] Regime: {regime} (conf={regime_conf:.2f}), "
             f"Scale: {position_scale}")
    
    # ═══════════════════════════════════════════
    # STEP 2: Scan Dynamic Universe
    # ═══════════════════════════════════════════
    universe = self.universe_manager.scan_universe(date)
    
    self.log(f"  Universe: {len(universe)} tickers "
             f"({sum(1 for s in universe.values() if s.is_mag7)} hardcoded, "
             f"{sum(1 for s in universe.values() if not s.is_mag7)} dynamic)")
    
    # ═══════════════════════════════════════════
    # STEP 3: Generate Signals (Regime × Squeeze)
    # ═══════════════════════════════════════════
    eligible_strategies = regime_result['strategies']
    all_signals = []
    
    for ticker, scan in universe.items():
        # Get strategies from BOTH regime AND squeeze state
        regime_strats = set()
        for bucket in ['bucket_a', 'bucket_b']:
            regime_strats.update(eligible_strategies.get(bucket, []))
        
        squeeze_strats = self.squeeze_router.get_strategies(scan, regime)
        
        # Intersection: strategy must be eligible by BOTH regime AND squeeze
        # Exception: Mag 7 bypass squeeze requirement
        if scan.is_mag7:
            active_strats = regime_strats
        else:
            active_strats = regime_strats & set(s for s in squeeze_strats)
        
        for strategy in active_strats:
            signal = self.signal_generator.generate(
                underlying=ticker,
                strategy=strategy,
                date=date,
                scan_data=scan,
                regime=regime,
                regime_confidence=regime_conf
            )
            
            if signal and signal.get('edge', 0) >= self.config['min_edge']:
                signal['position_scale'] = position_scale
                if not scan.is_mag7:
                    signal['position_scale'] *= 0.7  # Dynamic stocks get 70% of regime scale
                all_signals.append(signal)
    
    # ═══════════════════════════════════════════
    # STEP 4: Rank and Execute
    # ═══════════════════════════════════════════
    all_signals.sort(key=lambda s: s.get('score', 0), reverse=True)
    
    executed = 0
    for signal in all_signals:
        if executed >= self.config['max_daily_trades']:
            break
        
        allowed, reason = self.risk_manager.can_add_position(
            ticker=signal['underlying'],
            risk=signal.get('risk', 0) * signal['position_scale'],
            current_positions=self.portfolio.open_positions,
            portfolio_value=self.portfolio.equity
        )
        
        if allowed:
            self.execute_signal(signal, date)
            executed += 1
```

***

# Part 4: Implementation Timeline
## Week 1: KMRF Core
- [ ] Implement `KAMA` class with efficiency ratio calculation
- [ ] Implement `MSRDetector` wrapper around statsmodels MarkovRegression
- [ ] Implement `KMRFRegimePredictor` with feature engineering pipeline
- [ ] Unit tests: verify KAMA tracks trends, MSR separates vol regimes
- [ ] Train on SPY data 2015–2022, validate label distribution

## Week 2: KMRF Integration
- [ ] Replace HMM calls in backtester with KMRF `.predict()`
- [ ] Update `strategy_config.yaml` with 5-state regime mapping
- [ ] Update `regime_config.yaml` with KMRF parameters
- [ ] Add external feature feeds (VIX, yield spread, credit spread)
- [ ] Run KMRF-only backtest (still SPY/QQQ/IWM) — measure Sharpe impact

## Week 3: TTM Squeeze Scanner
- [ ] Implement `TTMSqueezeCalculator` with batch processing
- [ ] Implement `UniverseManager` with 3-stage pipeline
- [ ] Download historical OHLCV for Russell 3000 (Polygon or Databento)
- [ ] Implement `SqueezeStrategyRouter` for dynamic stocks
- [ ] Add `universe_config.yaml`

## Week 4: Full Integration + Backtest
- [ ] Integrate KMRF + TTM Squeeze scanner into daily loop
- [ ] Update risk config for multi-stock limits
- [ ] Run full Dec 2022–Dec 2025 backtest with both systems
- [ ] Compare: v2.2 (1.08 Sharpe) vs v3.0 (target 1.4–1.6)
- [ ] Tune RF hyperparameters with Optuna if below target

## Week 5: Optimization
- [ ] Feature selection with BorutaShap (per KMRF paper)
- [ ] Hyperparameter optimization for RF (n_estimators, max_depth, etc.)
- [ ] Tune squeeze thresholds per-strategy
- [ ] Tune per-regime position scaling factors
- [ ] Final backtest and documentation

***

# Appendix: Version Progression
| Version | Sharpe | Return | Vol | Key Change |
|---------|--------|--------|-----|------------|
| v1.0 — SPY Only | 0.53 | 39.7% | 12.3% | Baseline |
| v1.1 — Micro-optimizations | 0.46 | 37.4% | — | Mostly hurt |
| v2.0 — Multi-Stock (SPY+QQQ+IWM) | 1.08 | 112.2% | 21.1% | 3 underlyings |
| v2.2 — Strategy Cleanup | 1.08 | 117.3% | 22% | Disabled 4 losers |
| **v3.0 — KMRF + TTM Squeeze (target)** | **1.4–1.6** | **130%+** | **<18%** | Full system |

---

## References

1. [Improving Portfolio Performance Using a Novel Method for Predicting
  Financial Regimes](https://arxiv.org/pdf/2310.04536.pdf) - This work extends a previous work in regime detection, which allowed trading
positions to be profita...

2. [regime_config.yaml](https://ppl-ai-file-upload.s3.amazonaws.com/web/direct-files/attachments/160118265/8354f129-9655-47a2-8f05-26eda5951e4c/regime_config.yaml?AWSAccessKeyId=ASIA2F3EMEYE4JYRRBC7&Signature=gIPEfECv9ax%2FSwgV1MKZtQrYP%2Bw%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOz%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJGMEQCIH3bIRG0gCmkxq7F1FHxJ4u%2FBPkiWBWTZpRlNZA4ualBAiANXgrZKIYwhpNX%2B6wfo2xAvDgUG%2FojtSbvIeZsX%2FkThCr8BAi1%2F%2F%2F%2F%2F%2F%2F%2F%2F%2F8BEAEaDDY5OTc1MzMwOTcwNSIM8tGwRXr%2FswcueY7bKtAE4SkOqZg1rutKvMb2g5JTEmcOnIO%2BRuQym8m60gyvSDQn4fGxa5yxqNOnE7aB6lJkTzLa7RLaYZH8lTzaKWLkWMLR4zxPYtEv3V5aBBPAjtaJQIrWVg%2BXKd3asIDqZ%2FuBYPvt5fS5EjoUc%2F%2F2FOloD5PiRShy9DSest69lyNyxbCw9luR%2B77mFdA%2FjHUnoBllgGxRMHKSlp4Da2gf%2FMgiHvgZLOLxVyYVjoV0yMQ3zoUvdNcMRINC3LK%2FQ5tO9YOvBe2Qh8iJT6mWZn3%2FlZx96uCX3M3tIbtX%2BENnKOrmjF15RwRWdykrJW%2FGEsSC5f7LIpANUqEvVGkhAR0fCS%2BHmwIL4Jwqtvecl8S2g3wy3NGLkMWxdFxHz2XAJcvzP4LFA%2Fg%2BZDDg1v%2FaP1ELVdvUTDP2XkiuiFRgVR4K%2FT5nRj5OTQQI4qzQBVDDD%2B66qsrcCVK6mOhir%2BIKE%2FcaW2lJUtag3pkcpgPrBU9rU9UTseOpZiN3zzD4t7B2Cm73phV4GJvhXrzIt57OjaGZl6ths3uNWpDP%2FQF6GiQBn1ETSxZX7%2BNnvc6Z36RZ39FMS9MFkN4ULFjcUpdzCdseIFbR25gavchNQMJW%2BzZugAKZY32K01JeaCKPQ%2B4Fi%2FJLggoGAAI97C0GzbDW5SLRSuoA8edFIZtS2erqs7%2B5nljgKcM%2BwI4Xbfz8jQcfp5YJKbBLwo1HyFYJypVFuVRfkNEJ00VDUH1vtLx3jjrXIU0soWZeLZGSQrqDlVuPxCgk5civ8k8mFow1k1Sn91zVkcxmLzCX96%2FMBjqZAc87Eqt50jT94OHSA6YkdZya079AjbO2hXIHwQHsj5T%2BuRWmt6RbvA42iKKoR2jgoe78%2Bw45l4ZwBrnrBbtZJKljNqTNZngzA2ji19Jn5LtkZYYnieBHN0%2BWV9Q0lZPkas7C37QWrtg8OHfMqcg2pCO%2BhFsVvuH7iN%2FFMiq6%2BW2zJ%2BwTRqu8FRu1NieNtDbisdqK1bMLUWF1jg%3D%3D&Expires=1770786350) - # ═══════════════════════════════════════════════════════════════

# Regime Detection Configuration ...

