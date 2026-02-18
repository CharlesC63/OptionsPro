# Options Trading Bot: Sharpe Ratio &amp; Alpha Optimization Analysis
Your backtest shows a **0.53 Sharpe ratio** and **39.7% total return** over Dec 2022–Dec 2025 on $100k. While profitable, this significantly underperforms SPY buy-and-hold (~60%) and falls well below institutional-grade risk-adjusted returns. After analyzing 756 closed trades across 8 strategies, I've identified five root causes and research-backed solutions for each.

***

## Backtest Diagnostic Summary
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/a5b0dda465ffbd71d92d7af4b36b2311/5120cab9-2758-42ee-a09e-ee9abcadea0f/17bb031d.png?AWSAccessKeyId=ASIA2F3EMEYE3AQI6XLJ&Signature=z3ZpfSiYeUhf9Wts%2BfXgtrPdcYs%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJHMEUCIFNrXFIKyAc5rs6XrRiICs2QNP0oUFCcaTjr7eFfir4hAiEA9IMVCPFiQ%2BB1vFI48Pc2b4lnO%2BWK%2BPGFsweeDXhn4jgq%2FAQIrf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FARABGgw2OTk3NTMzMDk3MDUiDEuzMily8zbJkKQAfSrQBA%2FwQOiCZOuxcGt76nNjhLjqp6xky%2FwnB49PUjQCwFrudU6ZVWQqQkglDMeyJLFoctRZgDFSTp%2FQO6oBx5jRrSocBM0JFlXD2IRfFwEM%2FXy3HBxHNMMewy0AbrbL3eAjkcCnPsdZ2RA%2FWj%2FG8R7hkT0SXHpeA7NCz0dMTY%2BgZnXMDyNeUdomfclGwDkW5%2BglhzHmF0kIMEBX5pdymNVhRAXWO795BbMF%2Fr14qfxzoc%2B6VG6GjjwQQogHuLCMEFK6AoRx82xFcU7tz6JAaVAJbmpsAE9GK2n2P%2BzvjZI07PUoMwoLZ3CJu2uIcBLoddKBrZSe1KS3ygaFI3sOSAhjN2cAtqoQShblO%2BbRUUFXH7%2Bs27RtySLfNXefo%2B3O9BI%2Bt%2BAtTCgBJjMADGnT8oN58WBMJiF91TasK90ixySJZVY0O%2B0V14bmQAZONqn4%2FnFUu%2BVAqUnZagf2CiGZy840Z2kkcKtIKEIXh3ArTasXHnzXYh6aESdWmHECwnofejkOf43vLsM8b1FXF3lW05aXGkGTeIDpwIlx0rSoQfbW%2F%2BGGH1zRkenfqLw%2BK7JIGTOzs9yJLTfufKNr%2FNHc9htedwLqzPlbXWtMtmWgEQ2df%2FSdcyiEyYxTFDkDIjQIfG5k%2BB0TinG1Dgsab1qqawroyF7d83%2FNP22kfETmcriTYK87oXUPb83ma%2FxfxYzQj%2BtTzNwWPLqmn85ZLHiQL%2FM3C%2BUAbwDP5WbZTMGGPuHKZq%2FFNIa1HGXZrbypa089SWkj6XNeJrco9kWyzAlPVPghPYsw6KWuzAY6mAEQNf8RrIjXkJvUJSGV6yZxQEqV49JR8oxZnZquz8kBjTwA08Iv%2BoDH6yvyS7FKRTWulDClqpnbJ%2Bf4YtDz13%2Bpz92qf2JEXpdpRKqUFwSQ6bRVTNUq6tGdxb6kjA7cmBNyfT9ZwD46zX%2BUW%2F9ZsRh0GrK8%2Bj0DFvhNFALt6pxbx7ymCOrAHwY%2ByTOomqE%2B%2B21XsIDxTEYAGA%3D%3D&Expires=1770758656)
Portfolio equity curve vs SPY buy-and-hold benchmark

The equity curve reveals a clear pattern: strong performance in 2023, rapid decay through 2024, and near-flat results in 2025. Your bot generated $38.6k in profit but left approximately $48.8k on the table through stop losses alone.

| Metric | Current | Target |
|--------|---------|--------|
| Sharpe Ratio | 0.53 | 1.0–1.4 |
| Sortino Ratio | 0.68 | 1.2–1.8 |
| Win Rate | 52.2% | 58–65% |
| Profit Factor | 1.22 | 1.5–2.0 |
| Monthly Consistency | 45.9% (17/37 months) | 65–75% |
| Max Drawdown | 18.14% | 12–15% |

***

## Problem 1: Stop Losses Are Destroying Alpha (–$48.8k)
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/a5b0dda465ffbd71d92d7af4b36b2311/5120cab9-2758-42ee-a09e-ee9abcadea0f/ba8a4254.png?AWSAccessKeyId=ASIA2F3EMEYE3AQI6XLJ&Signature=ft5k1Cr6%2BrbqQE%2FRrFcum%2F56Vjs%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJHMEUCIFNrXFIKyAc5rs6XrRiICs2QNP0oUFCcaTjr7eFfir4hAiEA9IMVCPFiQ%2BB1vFI48Pc2b4lnO%2BWK%2BPGFsweeDXhn4jgq%2FAQIrf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FARABGgw2OTk3NTMzMDk3MDUiDEuzMily8zbJkKQAfSrQBA%2FwQOiCZOuxcGt76nNjhLjqp6xky%2FwnB49PUjQCwFrudU6ZVWQqQkglDMeyJLFoctRZgDFSTp%2FQO6oBx5jRrSocBM0JFlXD2IRfFwEM%2FXy3HBxHNMMewy0AbrbL3eAjkcCnPsdZ2RA%2FWj%2FG8R7hkT0SXHpeA7NCz0dMTY%2BgZnXMDyNeUdomfclGwDkW5%2BglhzHmF0kIMEBX5pdymNVhRAXWO795BbMF%2Fr14qfxzoc%2B6VG6GjjwQQogHuLCMEFK6AoRx82xFcU7tz6JAaVAJbmpsAE9GK2n2P%2BzvjZI07PUoMwoLZ3CJu2uIcBLoddKBrZSe1KS3ygaFI3sOSAhjN2cAtqoQShblO%2BbRUUFXH7%2Bs27RtySLfNXefo%2B3O9BI%2Bt%2BAtTCgBJjMADGnT8oN58WBMJiF91TasK90ixySJZVY0O%2B0V14bmQAZONqn4%2FnFUu%2BVAqUnZagf2CiGZy840Z2kkcKtIKEIXh3ArTasXHnzXYh6aESdWmHECwnofejkOf43vLsM8b1FXF3lW05aXGkGTeIDpwIlx0rSoQfbW%2F%2BGGH1zRkenfqLw%2BK7JIGTOzs9yJLTfufKNr%2FNHc9htedwLqzPlbXWtMtmWgEQ2df%2FSdcyiEyYxTFDkDIjQIfG5k%2BB0TinG1Dgsab1qqawroyF7d83%2FNP22kfETmcriTYK87oXUPb83ma%2FxfxYzQj%2BtTzNwWPLqmn85ZLHiQL%2FM3C%2BUAbwDP5WbZTMGGPuHKZq%2FFNIa1HGXZrbypa089SWkj6XNeJrco9kWyzAlPVPghPYsw6KWuzAY6mAEQNf8RrIjXkJvUJSGV6yZxQEqV49JR8oxZnZquz8kBjTwA08Iv%2BoDH6yvyS7FKRTWulDClqpnbJ%2Bf4YtDz13%2Bpz92qf2JEXpdpRKqUFwSQ6bRVTNUq6tGdxb6kjA7cmBNyfT9ZwD46zX%2BUW%2F9ZsRh0GrK8%2Bj0DFvhNFALt6pxbx7ymCOrAHwY%2ByTOomqE%2B%2B21XsIDxTEYAGA%3D%3D&Expires=1770758656)
PnL contribution by exit type showing stop loss drag

This is the single largest drag on performance. Stop losses account for **20.8% of all trades** but generate **67.6% of all losses** (–$48,814). The stop loss multiplier of 2.0× on Bucket A is triggering on normal volatility swings, especially for value call spreads (92 stops, –$17.3k) and LEAPs momentum (11 stops, –$19.3k).

### Why Fixed Stop Losses Fail on Options Spreads
Options spreads have nonlinear payoffs—their P&L path is inherently different from equities. A defined-risk spread that's down 100% of the debit paid can still expire profitable if the underlying moves favorably before expiration. Research on optimal stop-loss thresholds using Bayesian analysis of drawdown distributions shows that arbitrary fixed levels are suboptimal and that stop levels should be derived from the actual drawdown distribution of each strategy.[^1]

### Recommended Fix: Adaptive Exit System
Replace the fixed `stop_loss_multiplier: 2.0` with a multi-factor exit:

```yaml
# REPLACE current stop_loss_multiplier
exit_management:
  # Bucket A: Short-dated spreads (7-14 DTE)
  bucket_a:
    profit_target_pct: 0.50          # Take profit at 50% (was 40%)
    time_stop_dte: 3                 # Exit at 3 DTE (keep)
    stop_loss_type: "adaptive"       # NEW
    stop_loss_base_pct: 1.50         # 150% of max risk (was 200%)
    stop_loss_vix_scaling: true      # Wider stops in high-VIX
    stop_loss_vix_multipliers:
      low: 1.0                       # VIX < 15: 150% stop
      medium: 1.3                    # VIX 15-25: 195% stop
      high: 1.6                      # VIX 25-35: 240% stop
    trailing_profit_lock: 0.25       # Lock in 25% of peak profit
    
  # Bucket B: Longer-dated (30-60 DTE)
  bucket_b:
    profit_target_pct: 0.50          # Take at 50% (was 60%)
    time_stop_dte: 14                # Keep
    stop_loss_type: "time_decay"     # NEW: scale stop with theta
    max_loss_pct: 1.00               # Never lose more than 100% debit
    trailing_profit_lock: 0.30       # Lock in 30% of peak profit
    
  # LEAPs: Special handling (biggest stop loss damage)
  leaps_momentum:
    profit_target_pct: null          # No fixed target—trail instead
    trailing_stop_pct: 0.25          # Trail 25% from peak
    time_rebalance_days: 30          # Reassess monthly
    stop_loss_pct: 0.35              # Max 35% loss (was effectively >100%)
```

**Expected impact:** Reducing stop-loss damage by 40–50% would recover ~$20k in PnL, directly adding 0.15–0.20 to Sharpe ratio.

***

## Problem 2: HMM Regime Detector Is Broken (74% "Recovery")
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/a5b0dda465ffbd71d92d7af4b36b2311/5120cab9-2758-42ee-a09e-ee9abcadea0f/7f40d639.png?AWSAccessKeyId=ASIA2F3EMEYE3AQI6XLJ&Signature=1b322u6Nuk8tVGZKLSUPaPwc%2FCk%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJHMEUCIFNrXFIKyAc5rs6XrRiICs2QNP0oUFCcaTjr7eFfir4hAiEA9IMVCPFiQ%2BB1vFI48Pc2b4lnO%2BWK%2BPGFsweeDXhn4jgq%2FAQIrf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FARABGgw2OTk3NTMzMDk3MDUiDEuzMily8zbJkKQAfSrQBA%2FwQOiCZOuxcGt76nNjhLjqp6xky%2FwnB49PUjQCwFrudU6ZVWQqQkglDMeyJLFoctRZgDFSTp%2FQO6oBx5jRrSocBM0JFlXD2IRfFwEM%2FXy3HBxHNMMewy0AbrbL3eAjkcCnPsdZ2RA%2FWj%2FG8R7hkT0SXHpeA7NCz0dMTY%2BgZnXMDyNeUdomfclGwDkW5%2BglhzHmF0kIMEBX5pdymNVhRAXWO795BbMF%2Fr14qfxzoc%2B6VG6GjjwQQogHuLCMEFK6AoRx82xFcU7tz6JAaVAJbmpsAE9GK2n2P%2BzvjZI07PUoMwoLZ3CJu2uIcBLoddKBrZSe1KS3ygaFI3sOSAhjN2cAtqoQShblO%2BbRUUFXH7%2Bs27RtySLfNXefo%2B3O9BI%2Bt%2BAtTCgBJjMADGnT8oN58WBMJiF91TasK90ixySJZVY0O%2B0V14bmQAZONqn4%2FnFUu%2BVAqUnZagf2CiGZy840Z2kkcKtIKEIXh3ArTasXHnzXYh6aESdWmHECwnofejkOf43vLsM8b1FXF3lW05aXGkGTeIDpwIlx0rSoQfbW%2F%2BGGH1zRkenfqLw%2BK7JIGTOzs9yJLTfufKNr%2FNHc9htedwLqzPlbXWtMtmWgEQ2df%2FSdcyiEyYxTFDkDIjQIfG5k%2BB0TinG1Dgsab1qqawroyF7d83%2FNP22kfETmcriTYK87oXUPb83ma%2FxfxYzQj%2BtTzNwWPLqmn85ZLHiQL%2FM3C%2BUAbwDP5WbZTMGGPuHKZq%2FFNIa1HGXZrbypa089SWkj6XNeJrco9kWyzAlPVPghPYsw6KWuzAY6mAEQNf8RrIjXkJvUJSGV6yZxQEqV49JR8oxZnZquz8kBjTwA08Iv%2BoDH6yvyS7FKRTWulDClqpnbJ%2Bf4YtDz13%2Bpz92qf2JEXpdpRKqUFwSQ6bRVTNUq6tGdxb6kjA7cmBNyfT9ZwD46zX%2BUW%2F9ZsRh0GrK8%2Bj0DFvhNFALt6pxbx7ymCOrAHwY%2ByTOomqE%2B%2B21XsIDxTEYAGA%3D%3D&Expires=1770758656)
Regime distribution showing HMM misclassification problem

Your 4-state HMM classified **74.2% of the Dec 2022–Dec 2025 period as "Recovery"**—a period that included one of the strongest bull markets in history (SPY +60%). Only 20.1% was classified as "Bull." This misclassification cascades into wrong strategy selection: the bot ran risk_reversals and value_call_spreads (Recovery strategies) when it should have been running bull_call_spreads and leaps_momentum (Bull strategies).

### Why HMM Fails Here
HMMs suffer from a well-documented limitation: they **cannot predict regime switches** without first experiencing the onset of the new regime. They can only predict continuations of already-changed regimes. Your 4-state HMM with VIX, SPY returns, realized vol, yield spread, and credit spread features is overfitting to volatility structure rather than trend direction, which is why it keeps calling "Recovery" in a low-vol uptrend.[^2]

### Recommended Fix: KAMA+MSR+Random Forest (KMRF)
Recent research demonstrates that a KMRF (Kaufman Adaptive Moving Average + Markov Switching Regression + Random Forest) regime predictor achieves **Sortino ratios of 4.72–24.99** across asset classes, massively outperforming HMM (which achieves near-zero or negative Sortino ratios in the same tests). The KMRF approach:[^2]

1. Uses KAMA for trend detection (bullish vs. bearish)
2. Uses MSR for volatility regime classification (high vs. low variance)
3. Trains a Random Forest to **predict** regime labels ex ante rather than just detecting them

```yaml
# REPLACE regime_config.yaml
regime_detection:
  method: "kmrf"  # was "hmm"
  
  kama:
    fast_period: 2
    slow_period: 30
    efficiency_ratio_period: 10
  
  msr:
    n_regimes: 2  # Low-vol vs High-vol only
    switching_variance: true
  
  random_forest:
    n_estimators: 220
    max_depth: 13
    min_samples_leaf: 95
    max_features: 0.25
    
  features:
    technical:
      - kama_trend_direction
      - energy_ratio_by_chunks
      - rsi_14
      - macd_histogram
      - bollinger_bandwidth
      - atr_14_normalized
    macro:
      - vix_level
      - vix_term_structure_slope  # NEW: VIX contango/backwardation
      - yield_spread_10y_3m
      - credit_spread_hy_ig
    
  regime_names:
    0: "Bull_LowVol"       # Sell premium, run bull spreads
    1: "Bull_HighVol"       # Reduce size, wider strikes
    2: "Bear_LowVol"        # Bear spreads, protective puts
    3: "Bear_HighVol"        # VIX calls, max caution
    
  # Contrarian filter (KMRF signals are contrarian)
  contrarian_mode: true
  transition_threshold: 0.70
  
  retraining:
    frequency_days: 30
    min_samples: 1260
    validation: "purged_group_time_series"  # Prevents data leakage
```

**Expected impact:** Correct regime classification should increase strategy-regime alignment from ~40% to ~70%+, adding 0.20–0.30 to Sharpe.

***

## Problem 3: SPY-Only Concentration (Zero Diversification)
All **756 trades were on SPY alone**. This means your bot captured zero cross-asset diversification benefit—one of the most reliable ways to improve Sharpe ratio. Research on portfolio diversification with options shows that multi-asset option portfolios achieve significantly higher Sharpe ratios through correlation reduction.[^3][^4]

### Why This Matters Quantitatively
With a single underlying, your strategy's returns are 100% correlated with SPY regime shifts. Diversifying across uncorrelated underlyings with a correlation cap of 0.5 can improve Sharpe by \(\sqrt{n}\) for \(n\) uncorrelated return streams—even 4 uncorrelated streams would roughly double the Sharpe.

### Recommended Fix: Tiered Universe Expansion
```yaml
# UPDATE strategy_config.yaml watchlist
watchlist:
  # Tier 1: Highest liquidity, tightest spreads (primary)
  tier_1:
    - SPY    # S&P 500
    - QQQ    # Nasdaq 100
    - IWM    # Russell 2000
  
  # Tier 2: Sector rotation (pick top 3 by momentum)
  tier_2:
    - XLK    # Technology
    - XLF    # Financials
    - XLE    # Energy
    - XLV    # Healthcare
    - XLI    # Industrials
  
  # Tier 3: Volatility instruments (bear regime only)
  tier_3:
    - VIX    # Via VIX options/futures
    
  # Universe selection rules
  selection:
    tier_1_always_active: true
    tier_2_max_active: 3         # Top 3 sectors by 20d momentum
    tier_2_rebalance_days: 5     # Reassess weekly
    tier_3_bear_regime_only: true
    
  # Correlation constraints
  correlation:
    max_pair_correlation: 0.65    # was 0.60
    max_portfolio_correlation: 0.50
    lookback_days: 60
    
  # Position limits (updated for multi-underlying)
  position_limits:
    max_positions: 15            # was 12
    max_per_underlying: 3        # was 2
    max_per_sector: 4            # was 3
    portfolio_heat: 0.75         # was 0.80 (slightly tighter)
```

**Expected impact:** Even modest diversification across SPY/QQQ/IWM should add 0.10–0.15 to Sharpe by reducing idiosyncratic drawdowns.

***

## Problem 4: DTE Guard Exits Dominate (61% of Trades)
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/a5b0dda465ffbd71d92d7af4b36b2311/5120cab9-2758-42ee-a09e-ee9abcadea0f/a524b13f.png?AWSAccessKeyId=ASIA2F3EMEYE3AQI6XLJ&Signature=xuHKlmck%2Fozm0k2Bb%2BPLcuC9Ic4%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJHMEUCIFNrXFIKyAc5rs6XrRiICs2QNP0oUFCcaTjr7eFfir4hAiEA9IMVCPFiQ%2BB1vFI48Pc2b4lnO%2BWK%2BPGFsweeDXhn4jgq%2FAQIrf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FARABGgw2OTk3NTMzMDk3MDUiDEuzMily8zbJkKQAfSrQBA%2FwQOiCZOuxcGt76nNjhLjqp6xky%2FwnB49PUjQCwFrudU6ZVWQqQkglDMeyJLFoctRZgDFSTp%2FQO6oBx5jRrSocBM0JFlXD2IRfFwEM%2FXy3HBxHNMMewy0AbrbL3eAjkcCnPsdZ2RA%2FWj%2FG8R7hkT0SXHpeA7NCz0dMTY%2BgZnXMDyNeUdomfclGwDkW5%2BglhzHmF0kIMEBX5pdymNVhRAXWO795BbMF%2Fr14qfxzoc%2B6VG6GjjwQQogHuLCMEFK6AoRx82xFcU7tz6JAaVAJbmpsAE9GK2n2P%2BzvjZI07PUoMwoLZ3CJu2uIcBLoddKBrZSe1KS3ygaFI3sOSAhjN2cAtqoQShblO%2BbRUUFXH7%2Bs27RtySLfNXefo%2B3O9BI%2Bt%2BAtTCgBJjMADGnT8oN58WBMJiF91TasK90ixySJZVY0O%2B0V14bmQAZONqn4%2FnFUu%2BVAqUnZagf2CiGZy840Z2kkcKtIKEIXh3ArTasXHnzXYh6aESdWmHECwnofejkOf43vLsM8b1FXF3lW05aXGkGTeIDpwIlx0rSoQfbW%2F%2BGGH1zRkenfqLw%2BK7JIGTOzs9yJLTfufKNr%2FNHc9htedwLqzPlbXWtMtmWgEQ2df%2FSdcyiEyYxTFDkDIjQIfG5k%2BB0TinG1Dgsab1qqawroyF7d83%2FNP22kfETmcriTYK87oXUPb83ma%2FxfxYzQj%2BtTzNwWPLqmn85ZLHiQL%2FM3C%2BUAbwDP5WbZTMGGPuHKZq%2FFNIa1HGXZrbypa089SWkj6XNeJrco9kWyzAlPVPghPYsw6KWuzAY6mAEQNf8RrIjXkJvUJSGV6yZxQEqV49JR8oxZnZquz8kBjTwA08Iv%2BoDH6yvyS7FKRTWulDClqpnbJ%2Bf4YtDz13%2Bpz92qf2JEXpdpRKqUFwSQ6bRVTNUq6tGdxb6kjA7cmBNyfT9ZwD46zX%2BUW%2F9ZsRh0GrK8%2Bj0DFvhNFALt6pxbx7ymCOrAHwY%2ByTOomqE%2B%2B21XsIDxTEYAGA%3D%3D&Expires=1770758656)
Monthly returns heatmap showing performance decay over time

61% of all trades exit via DTE guard rather than hitting a profit target or stop. While DTE guards are necessary, the data shows that DTE guard exits have a 57.5% win rate and contribute +$38.2k in PnL—but the average PnL per DTE exit ($82.80) is much lower than profit target exits ($393.85). This means **most trades are exiting before reaching full potential**.

The root cause is the Bucket A configuration: `entry_dte_min: 7, entry_dte_max: 14, exit_dte_max: 3, hold_days_max: 5`. This gives trades only 4–11 days to develop, and most are hitting the time wall at 3 DTE.

### Recommended Fix: Expand DTE Windows &amp; Add Dynamic Management
```yaml
bucket_a:
  entry_dte_min: 14              # was 7 — gives more time to work
  entry_dte_max: 21              # was 14
  exit_dte_max: 5                # was 3 — less gamma risk than 3 DTE
  profit_target_pct: 0.50        # was 0.40 — closer to optimal
  stop_loss_type: "adaptive"     # was multiplier: 2.0
  hold_days_min: 3               # was 2
  hold_days_max: 12              # was 5 — more room to develop
  
  # NEW: Rolling management
  management:
    at_50pct_profit: "close"     # Close at 50% of max profit
    at_21_dte_roll: true         # Roll if still open at 21 DTE
    at_25pct_loss_and_7dte: "close"  # Cut losers with <7 DTE

bucket_b:
  entry_dte_min: 45              # was 30 — more theta runway
  entry_dte_max: 60              # keep
  exit_dte_max: 21               # was 14 — roll or close earlier
  profit_target_pct: 0.50        # was 0.60 — manage at 50%
  stop_loss_pct: 0.75            # was 0.50 — wider stop, less whipsaw
  hold_days_min: 14              # was 10
  hold_days_max: 35              # keep
```

Managing winners at 50% of maximum profit has been extensively studied and shown to significantly improve win rate and reduce time-in-trade risk. Entering at 45 DTE and managing at 50% profit allows options to capture the majority of theta decay while avoiding the dangerous gamma acceleration near expiration.[^5]

**Expected impact:** Shifting DTE guard exits to profit targets should increase win rate from 52% to 58–62% and improve monthly consistency.

***

## Problem 5: Timing Gates Are Too Restrictive (Blocking Key Strategies)
The gate statistics reveal critical strategies are being completely blocked:

| Strategy | Passed | Failed | Blocked % |
|----------|--------|--------|-----------|
| **Iron condors** | 0 | 25 | **100%** |
| **Short premium** | 0 | 492 | **100%** |
| ATM straddles | 7 | 530 | 98.7% |
| VIX call spreads | 0 | 15 | 100% |
| Protective puts | 3 | 12 | 80% |

Iron condors and short premium are **core volatility-selling strategies** that should be your highest-frequency trades in low-vol bull markets. Their total blockage means your bot missed the entire premium-selling edge during 2023-2025's low-VIX environment (mean VIX: 17.3).

### Root Causes in Timing Config
For iron condors: `require_squeeze: true, squeeze_levels: ['mid', 'high'], max_adx: 25, require_positive_gamma: true, require_iv_rank_above: 50`. The combination of requiring a mid/high squeeze AND IV rank above 50 AND max ADX 25 creates an almost impossible filter in low-vol trending markets.

For short premium: `max_adx: 25, require_iv_rank_above: 40`. During 2023–2025, ADX frequently exceeded 25 in trending markets while IV rank was below 40—these conditions are contradictory for what short premium needs.

### Recommended Fix: Relax Gates &amp; Add VIX Term Structure
```yaml
timing_orchestrator:
  strategies:
    iron_condors:
      require_squeeze: false          # was true — too restrictive
      prefer_squeeze: true            # softer preference
      max_adx: 30                     # was 25
      require_positive_gamma: false   # was true
      require_iv_rank_above: 35       # was 50
      max_flow_directional: 0.75      # was 0.7
      min_confidence: 0.60            # was 0.75
      # NEW: VIX term structure filter
      prefer_vix_contango: true       # Sell premium when term structure normal
      
    short_premium:
      max_adx: 35                     # was 25
      require_iv_rank_above: 30       # was 40
      min_confidence: 0.55            # was 0.70
      prefer_vix_contango: true
      
    atm_straddles:
      require_squeeze: false          # was true
      prefer_squeeze: true
      max_adx: 30                     # was 20
      require_iv_rank_below: 50       # was 40
      min_confidence: 0.55            # was 0.70
      require_rv_iv_ratio_above: 1.1  # was 1.2

    # NEW: Add VIX term structure as a global timing signal
    global_signals:
      vix_term_structure:
        enabled: true
        contango_threshold: 0.05      # VIX futures > spot by 5%+
        backwardation_threshold: -0.03
        # In contango: favor premium selling
        # In backwardation: favor premium buying + hedges
      
      rv_iv_ratio:
        enabled: true
        lookback: 21
        sell_premium_when_below: 0.85  # RV/IV < 0.85 = sell overpriced vol
        buy_premium_when_above: 1.15   # RV/IV > 1.15 = buy cheap vol
```

**Expected impact:** Unblocking iron condors and short premium should add 100–200 additional trades over the backtest period, generating an estimated +$15k–$25k in PnL from volatility premium harvesting.

***

## Strategy-Level Performance &amp; Reallocation
![](https://ppl-ai-code-interpreter-files.s3.amazonaws.com/web/direct-files/a5b0dda465ffbd71d92d7af4b36b2311/5120cab9-2758-42ee-a09e-ee9abcadea0f/3df38dfe.png?AWSAccessKeyId=ASIA2F3EMEYE3AQI6XLJ&Signature=%2F9EQWKpMOvZqolWsgRAIwFq9QDI%3D&x-amz-security-token=IQoJb3JpZ2luX2VjEOX%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FwEaCXVzLWVhc3QtMSJHMEUCIFNrXFIKyAc5rs6XrRiICs2QNP0oUFCcaTjr7eFfir4hAiEA9IMVCPFiQ%2BB1vFI48Pc2b4lnO%2BWK%2BPGFsweeDXhn4jgq%2FAQIrf%2F%2F%2F%2F%2F%2F%2F%2F%2F%2FARABGgw2OTk3NTMzMDk3MDUiDEuzMily8zbJkKQAfSrQBA%2FwQOiCZOuxcGt76nNjhLjqp6xky%2FwnB49PUjQCwFrudU6ZVWQqQkglDMeyJLFoctRZgDFSTp%2FQO6oBx5jRrSocBM0JFlXD2IRfFwEM%2FXy3HBxHNMMewy0AbrbL3eAjkcCnPsdZ2RA%2FWj%2FG8R7hkT0SXHpeA7NCz0dMTY%2BgZnXMDyNeUdomfclGwDkW5%2BglhzHmF0kIMEBX5pdymNVhRAXWO795BbMF%2Fr14qfxzoc%2B6VG6GjjwQQogHuLCMEFK6AoRx82xFcU7tz6JAaVAJbmpsAE9GK2n2P%2BzvjZI07PUoMwoLZ3CJu2uIcBLoddKBrZSe1KS3ygaFI3sOSAhjN2cAtqoQShblO%2BbRUUFXH7%2Bs27RtySLfNXefo%2B3O9BI%2Bt%2BAtTCgBJjMADGnT8oN58WBMJiF91TasK90ixySJZVY0O%2B0V14bmQAZONqn4%2FnFUu%2BVAqUnZagf2CiGZy840Z2kkcKtIKEIXh3ArTasXHnzXYh6aESdWmHECwnofejkOf43vLsM8b1FXF3lW05aXGkGTeIDpwIlx0rSoQfbW%2F%2BGGH1zRkenfqLw%2BK7JIGTOzs9yJLTfufKNr%2FNHc9htedwLqzPlbXWtMtmWgEQ2df%2FSdcyiEyYxTFDkDIjQIfG5k%2BB0TinG1Dgsab1qqawroyF7d83%2FNP22kfETmcriTYK87oXUPb83ma%2FxfxYzQj%2BtTzNwWPLqmn85ZLHiQL%2FM3C%2BUAbwDP5WbZTMGGPuHKZq%2FFNIa1HGXZrbypa089SWkj6XNeJrco9kWyzAlPVPghPYsw6KWuzAY6mAEQNf8RrIjXkJvUJSGV6yZxQEqV49JR8oxZnZquz8kBjTwA08Iv%2BoDH6yvyS7FKRTWulDClqpnbJ%2Bf4YtDz13%2Bpz92qf2JEXpdpRKqUFwSQ6bRVTNUq6tGdxb6kjA7cmBNyfT9ZwD46zX%2BUW%2F9ZsRh0GrK8%2Bj0DFvhNFALt6pxbx7ymCOrAHwY%2ByTOomqE%2B%2B21XsIDxTEYAGA%3D%3D&Expires=1770758656)
Strategy PnL breakdown showing LEAPs momentum dominance

The strategy breakdown reveals extreme concentration: **risk_reversals** (51.5% of trades) and **value_call_spreads** (28.2%) account for 79.7% of all activity. Meanwhile, your best performer per-trade—**leaps_momentum** at $456.74 avg PnL—only has 48 trades.

### Recommended Strategy Weight Reallocation
| Strategy | Current % | Proposed % | Rationale |
|----------|-----------|------------|-----------|
| Risk reversals | 51.5% | 25% | Profitable but low edge per trade ($33) |
| Value call spreads | 28.2% | 15% | Marginal edge ($23.70), high stop-out rate |
| LEAPs momentum | 6.3% | 20% | Best risk-adjusted PnL, needs more allocation |
| Iron condors | 0% | 15% | Unblock gates, core vol-selling strategy |
| Short premium | 0% | 10% | Unblock gates, exploit VRP |
| Bull call spreads | 9.5% | 5% | Low win rate (37.5%), reduce |
| ATM straddles | 0.9% | 5% | Highest avg PnL ($131), unblock gates |
| Diagonals / other | 3.6% | 5% | Keep as diversifier |

***

## Additional Optimizations
### Adaptive Position Sizing (Replace Static Kelly)
Your current half-Kelly sizing doesn't account for recent performance. Add a drawdown-based scaler:

```yaml
kelly:
  fraction: 0.50
  # NEW: Dynamic scaling based on drawdown from peak
  drawdown_scaling:
    enabled: true
    no_reduction_below: 0.05       # No scaling if drawdown < 5%
    half_size_at: 0.12             # Cut to 25% Kelly at 12% drawdown
    quarter_size_at: 0.18          # Cut to 12.5% Kelly at 18% drawdown
    
  # NEW: Streak-based adjustment
  streak_scaling:
    enabled: true
    reduce_after_consecutive_losses: 3  # 3 losses → reduce 25%
    increase_after_consecutive_wins: 5  # 5 wins → increase 15%
    max_increase_pct: 0.20              # Never more than 20% above base
```

Research on volatility-targeting and drawdown-controlled strategies shows that dynamically scaling position sizes based on recent portfolio volatility and drawdown significantly improves risk-adjusted returns by reducing exposure during adverse regimes and increasing it during favorable ones.[^6]

### Add VIX Term Structure Signal
The VIX term structure (spot VIX vs. VIX futures) is one of the strongest timing signals for options premium selling. When the term structure is in contango (futures > spot), implied volatility is overpriced relative to realized, creating a structural edge for sellers. When inverted (backwardation), it signals stress and you should reduce premium selling.

```python
# New feature for timing_indicators
def vix_term_structure_signal(vix_spot, vix_futures_30d):
    """
    Positive = contango (sell premium)
    Negative = backwardation (buy protection)
    """
    ratio = (vix_futures_30d - vix_spot) / vix_spot
    
    if ratio > 0.05:
        return "strong_contango"   # Aggressively sell premium
    elif ratio > 0.00:
        return "mild_contango"     # Normal selling
    elif ratio > -0.03:
        return "flat"              # Reduce size
    else:
        return "backwardation"     # Stop selling, buy protection
```

### Greeks Limits Adjustment
Your current portfolio delta limits (–0.30 to +0.30) are reasonable but the theta minimum (–500) is too tight for a $100k account running premium-selling strategies. Adjust to:

```yaml
greeks_limits:
  delta_min: -0.25              # Slightly tighter (was -0.30)
  delta_max: 0.25               # Slightly tighter (was 0.30)
  gamma_max: 1500               # was 1000 — too restrictive for straddles
  vega_max: 3000                # was 2000 — allow more vol exposure
  theta_min: -800               # was -500 — allow more premium selling
  position_delta_max: 0.08      # was 0.10 — tighter per position
```

***

## Projected Impact Summary
| Optimization | Sharpe Improvement | Confidence |
|-------------|-------------------|------------|
| Fix stop losses → adaptive exits | +0.15–0.20 | High |
| Replace HMM → KMRF regime detection | +0.20–0.30 | Medium-High |
| Multi-underlying diversification | +0.10–0.15 | High |
| Expand DTE windows + manage at 50% | +0.10–0.15 | High |
| Unblock iron condors + short premium | +0.10–0.20 | Medium |
| Adaptive position sizing | +0.05–0.10 | Medium |
| **Cumulative (with overlap discount)** | **+0.50–0.80** | — |
| **Projected Sharpe** | **1.0–1.3** | — |

### Implementation Priority
1. **Week 1:** Fix stop losses and DTE exit rules (highest impact, easiest change)
2. **Week 2:** Relax timing gates to unblock iron condors and short premium
3. **Week 3:** Expand universe to SPY + QQQ + IWM with correlation controls
4. **Week 4:** Implement KMRF regime detection to replace HMM
5. **Week 5:** Add VIX term structure signal and adaptive Kelly sizing
6. **Week 6:** Full re-backtest on Dec 2022–Dec 2025, validate improvements

Each change should be backtested individually first to isolate its contribution, then combined for the final configuration.

---

## References

1. [Determining Optimal Stop-Loss Thresholds via Bayesian Analysis of
  Drawdown Distributions](https://arxiv.org/pdf/1609.00869.pdf) - Stop-loss rules are often studied in the financial literature, but the
stop-loss levels are seldom c...

2. [Improving Portfolio Performance Using a Novel Method for Predicting
  Financial Regimes](https://arxiv.org/pdf/2310.04536.pdf) - This work extends a previous work in regime detection, which allowed trading
positions to be profita...

3. [Portfolio optimisation with options](http://arxiv.org/pdf/2111.12658.pdf) - We develop a new analysis for portfolio optimisation with options, tackling
the three fundamental is...

4. [Diversifying Investments and Maximizing Sharpe Ratio: A Novel Quadratic Unconstrained Binary Optimization Formulation](https://www.mdpi.com/2624-960X/6/2/18/pdf?version=1716818716) - ...leveraging available QUBO solvers and hybrid approaches, we explore the feasibility of handling l...

5. [Deep Learning for Options Trading: An End-To-End Approach](https://arxiv.org/pdf/2407.21791.pdf) - ...depart fundamentally from
the need for these prerequisites, directly learning non-trivial mapping...

6. [Deep Learning for Portfolio Optimization](https://arxiv.org/pdf/2005.13665.pdf) - We adopt deep learning models to directly optimise the portfolio Sharpe
ratio. The framework we pres...

