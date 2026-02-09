
# COMPLETE DEVELOPMENT & DEPLOYMENT PLAN v3.0
## Institutional-Grade Quantitative Options Trading Bot
### Updated February 8, 2026 — Definitive Version

---

## EXECUTIVE SUMMARY

**Objective:** Build and deploy an automated hierarchical options trading system that generates consistent alpha through regime-adaptive, gamma-aware, timing-filtered options strategies.

**Target Performance:**
- Monthly returns: 8-15%
- Sharpe ratio: 2.3-2.7
- Win rate: 72-80%
- Max drawdown: 22-30%
- Monthly consistency: 80-85% profitable months

---

## UPDATED TECHNOLOGY STACK

### Languages
| Language | Use Case |
|----------|----------|
| **Python 3.11** | Primary (95% of codebase): research, backtesting, ML, execution |
| **SQL** | Database queries for trade journal and analytics |
| **Bash** | Automation scripts, cron jobs, deployment |
| **HCL (Terraform)** | AWS infrastructure-as-code |

### IDE & AI
| Tool | Purpose |
|------|---------|
| **VS Code** | Primary IDE with Python, Jupyter, Docker, Git extensions |
| **Claude Code** | AI-assisted coding, debugging, quant logic |
| **Jupyter Notebooks** | Research, prototyping, analysis |

### Data APIs (Updated)
| API | Purpose | Cost | Priority |
|-----|---------|------|----------|
| **Databento** | Options chains (OPRA), tick data, OHLCV, historical data | Already subscribed | ✅ Have |
| **Alpaca** | Broker execution, paper trading | $0 (paper) | ✅ Day 1 |
| **FRED API** | Yield curves, credit spreads, macro indicators | $0 | ✅ Day 1 |
| **SpotGamma** | Dealer gamma levels, HIRO, call/put walls | $299/mo | Week 3 |
| **ORATS** | IV surfaces, IV rank/percentile, skew, HV forecasts | $99/mo | Week 3 |
| **Unusual Whales** | Options flow sweeps, dark pool, net premium | $48/mo | Week 4 |
| **Finnhub** | Economic calendar, earnings dates | $0 | Week 6 |

### Core Python Libraries
```
# Data & Computation
numpy==1.26.3
pandas==2.1.4
polars==0.20.3          # Fast DataFrames for large datasets
scipy==1.11.4

# Trading & Data
databento==0.34.0       # Primary market data ⭐ UPDATED
alpaca-py==0.8.2        # Broker execution
yfinance==0.2.33        # Backup data source
fredapi==0.5.1          # Economic data

# Options Pricing & Greeks
py_vollib==1.0.3        # Black-Scholes pricing, Greeks, IV
QuantLib==1.33           # Industrial derivatives pricing (optional)

# Technical Analysis
TA-Lib                   # 150+ indicators (RSI, MACD, Bollinger, ATR)

# Machine Learning
scikit-learn==1.4.0
xgboost==2.0.3
tensorflow==2.15.0      # LSTM models
hmmlearn==0.3.2         # Hidden Markov Models
optuna==3.5.0           # Hyperparameter optimization

# Backtesting
backtrader==1.9.78.123

# Visualization
plotly==5.18.0
dash==2.14.2            # Live dashboards
matplotlib==3.8.2
seaborn==0.13.0

# Database
psycopg2-binary==2.9.9
sqlalchemy==2.0.25

# Infrastructure
python-dotenv==1.0.0
pyyaml==6.0.1
requests==2.31.0
aiohttp==3.9.1
boto3==1.34.14          # AWS SDK

# Monitoring & Alerts
twilio==8.11.0          # SMS alerts

# Development & Testing
pytest==7.4.3
pytest-cov==4.1.0
black==23.12.1
flake8==7.0.0
mypy==1.8.0

# Third-Party API Clients
unusualwhales-python-client  # Unusual Whales SDK
```

### Infrastructure
| Tool | Purpose |
|------|---------|
| **Docker + Docker Compose** | Containerization |
| **AWS ECS Fargate** | Serverless container hosting |
| **AWS RDS** | Managed PostgreSQL |
| **AWS S3** | Logs, backups, model artifacts |
| **AWS Secrets Manager** | API key storage |
| **AWS CloudWatch** | Monitoring and alarms |
| **AWS SNS** | Alert notifications |
| **Terraform** | Infrastructure-as-code |
| **GitHub Actions** | CI/CD pipeline |
| **Grafana** | Production dashboards (optional, or use Dash) |

### Monthly Operational Budget
| Item | Cost |
|------|------|
| SpotGamma DIX/GEX | $299 |
| ORATS Delayed API | $99 |
| Unusual Whales | $48 |
| Databento | Already subscribed |
| AWS (ECS + RDS + S3) | $75 |
| Claude API (optional) | $20 |
| **TOTAL** | **~$541/month** |

---

## SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION LAYER                         │
│  ├─ Databento: OPRA options chains, tick data, OHLCV (primary)     │
│  ├─ Alpaca: Broker data feed, paper/live execution                 │
│  ├─ FRED: Yield curves, credit spreads, macro indicators           │
│  ├─ SpotGamma: Gamma levels, HIRO, call/put walls                 │
│  ├─ ORATS: IV surfaces, IV rank, skew, HV forecasts               │
│  ├─ Unusual Whales: Options flow, sweeps, dark pool                │
│  └─ Finnhub: Economic calendar, earnings dates                     │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│                   LAYER 1: REGIME DETECTION                         │
│  HMM Detector → Bull / Volatile / Bear / Recovery                  │
│  Inputs: VIX, SPY returns, realized vol, yield spread, credit      │
│  Output: regime (str), confidence (float), transition probability   │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│              LAYER 1.5: MICROSTRUCTURE ANALYSIS                     │
│  ├─ SpotGamma: Positive/Negative/Neutral gamma regime              │
│  ├─ ORATS: IV rank environment (cheap/fair/expensive)              │
│  └─ Unusual Whales: Institutional flow sentiment                   │
│  Output: gamma_regime, iv_environment, flow_sentiment              │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│              LAYER 1.75: ENTRY TIMING FILTERS                       │
│  ├─ TTM Squeeze Pro: Volatility compression/expansion              │
│  └─ ADX + Volume (10x): Trend strength + institutional volume      │
│  Output: entry_approved (bool), confidence (float), reason (str)   │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│            LAYER 2: SECTOR & FACTOR ALLOCATION                      │
│  Factor Scorer: Momentum, Value, Quality, Low-Vol                  │
│  11 GICS sectors ranked by regime-specific factor weights          │
│  [Optional] LSTM+XGBoost for ML-enhanced predictions               │
│  Output: top_5_sectors, factor_weights, allocation                 │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│              LAYER 3: STRATEGY EXECUTION                            │
│  Bucket A (2-5 days, 7-14 DTE):                                   │
│    Bull call spreads, Iron condors, Bear put spreads, VIX calls    │
│  Bucket B (2-5 weeks, 30-60 DTE):                                 │
│    LEAPS momentum, Gamma scalping, Diagonals, ATM straddles       │
│  Each strategy gated by: regime + gamma + IV rank + flow + timing  │
│  Output: trade_orders[]                                            │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│                RISK MANAGEMENT & EXECUTION                          │
│  ├─ Kelly-VIX Position Sizing (regime + VIX adjusted)              │
│  ├─ Portfolio Greeks Monitor (delta, gamma, vega, theta limits)    │
│  ├─ Drawdown Circuit Breakers (15%/25%/35% thresholds)            │
│  ├─ Event Calendar Filter (FOMC/CPI pause)                        │
│  └─ Alpaca Broker API: Order execution + fills                    │
│  Output: executed_orders[], risk_status                            │
└─────────────────────────────────────────────────────────────────────┘
                                  ↓
┌─────────────────────────────────────────────────────────────────────┐
│              MONITORING & LOGGING                                    │
│  ├─ PostgreSQL: Trade journal, daily performance, positions        │
│  ├─ Dash/Grafana: Real-time dashboard                              │
│  ├─ CloudWatch: System health, infrastructure alarms               │
│  ├─ Twilio/SNS: SMS/email alerts for critical events               │
│  └─ S3: Daily backups, log archives                                │
└─────────────────────────────────────────────────────────────────────┘
```

---

## PROJECT FILE STRUCTURE

```
quant_options_bot/
├── config/
│   ├── regime_config.yaml
│   ├── strategy_config.yaml
│   ├── risk_config.yaml
│   ├── timing_indicators_config.yaml
│   └── api_config.yaml                        # All API endpoints/keys
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── databento_client.py                # ⭐ Primary market data
│   │   ├── market_data.py                     # SPY, VIX, sector ETFs
│   │   ├── options_data.py                    # Option chains via Databento
│   │   ├── economic_data.py                   # FRED indicators
│   │   ├── orats_client.py                    # ⭐ IV surfaces, IV rank
│   │   ├── unusual_whales_client.py           # ⭐ Options flow, sweeps
│   │   ├── event_calendar.py                  # ⭐ FOMC, CPI, earnings
│   │   └── data_cache.py                      # Local caching (Parquet)
│   │
│   ├── layer1_regime/
│   │   ├── __init__.py
│   │   ├── hmm_detector.py                    # 4-state HMM regime model
│   │   └── regime_classifier.py               # Regime labeling logic
│   │
│   ├── layer1_5_microstructure/
│   │   ├── __init__.py
│   │   ├── spotgamma_integration.py           # Gamma levels, HIRO
│   │   ├── gamma_rules.py                     # Gamma regime interpreter
│   │   ├── iv_environment.py                  # ⭐ ORATS IV rank logic
│   │   ├── flow_sentiment.py                  # ⭐ Unusual Whales flow
│   │   └── microstructure_orchestrator.py     # Combines all signals
│   │
│   ├── layer1_75_timing/
│   │   ├── __init__.py
│   │   ├── ttm_squeeze.py                     # TTM Squeeze Pro
│   │   ├── adx_volume_filter.py               # 10x ADX + Volume
│   │   └── timing_orchestrator.py             # Combined filter logic
│   │
│   ├── layer2_allocation/
│   │   ├── __init__.py
│   │   ├── factor_scorer.py                   # Momentum/Value/Quality/LowVol
│   │   ├── sector_rotator.py                  # GICS sector ranking
│   │   ├── ml_factor_predictor.py             # Optional LSTM+XGBoost
│   │   └── portfolio_builder.py               # Final allocation
│   │
│   ├── layer3_execution/
│   │   ├── __init__.py
│   │   ├── strategies/
│   │   │   ├── __init__.py
│   │   │   ├── base_strategy.py               # Abstract base class
│   │   │   ├── bucket_a/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── bull_call_spreads.py
│   │   │   │   ├── bull_put_spreads.py
│   │   │   │   ├── iron_condors.py
│   │   │   │   ├── bear_put_spreads.py
│   │   │   │   └── vix_call_spreads.py
│   │   │   └── bucket_b/
│   │   │       ├── __init__.py
│   │   │       ├── leaps_momentum.py
│   │   │       ├── diagonals.py
│   │   │       ├── gamma_scalping.py
│   │   │       ├── atm_straddles.py
│   │   │       └── value_call_spreads.py
│   │   ├── strategy_selector.py               # Regime→Strategy mapping
│   │   ├── order_manager.py                   # Order lifecycle
│   │   └── position_tracker.py                # Open position management
│   │
│   ├── risk/
│   │   ├── __init__.py
│   │   ├── kelly_vix_sizing.py                # Position sizing
│   │   ├── portfolio_greeks.py                # Greeks aggregation
│   │   ├── drawdown_monitor.py                # DD tracking + breakers
│   │   └── circuit_breakers.py                # Emergency kill switches
│   │
│   ├── backtesting/
│   │   ├── __init__.py
│   │   ├── backtrader_engine.py               # Event-driven engine
│   │   ├── walk_forward.py                    # Walk-forward validation
│   │   ├── performance_analytics.py           # Sharpe, Sortino, etc.
│   │   └── indicator_validation.py            # A/B testing indicators
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py                  # Structured logging
│       ├── notifications.py                   # SMS/email alerts
│       └── database.py                        # PostgreSQL interface
│
├── tests/
│   ├── unit/
│   │   ├── test_databento_client.py
│   │   ├── test_hmm_regime.py
│   │   ├── test_ttm_squeeze.py
│   │   ├── test_adx_filter.py
│   │   ├── test_iv_environment.py
│   │   ├── test_flow_sentiment.py
│   │   ├── test_strategies.py
│   │   └── test_risk.py
│   ├── integration/
│   │   ├── test_full_pipeline.py
│   │   └── test_api_connections.py
│   └── system/
│       └── test_end_to_end.py
│
├── notebooks/
│   ├── 01_regime_detection.ipynb
│   ├── 02_squeeze_analysis.ipynb
│   ├── 03_iv_rank_analysis.ipynb
│   ├── 04_flow_analysis.ipynb
│   └── 05_full_backtest.ipynb
│
├── dashboards/
│   └── live_dashboard.py                      # Plotly Dash app
│
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
│
├── terraform/
│   ├── main.tf
│   ├── variables.tf
│   └── outputs.tf
│
├── scripts/
│   ├── deploy.sh
│   ├── backtest_runner.sh
│   ├── daily_report.py
│   ├── weekly_review.py
│   ├── create_schema.sql
│   └── ingest_spotgamma.sh
│
├── main.py                                    # Primary entry point
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## CONFIGURATION FILES

### config/api_config.yaml
```yaml
# Databento Configuration (Primary Market Data)
databento:
  dataset_equities: "XNAS.ITCH"          # NASDAQ equities
  dataset_options: "OPRA.PILLAR"          # All US equity options
  schema_trades: "trades"
  schema_ohlcv: "ohlcv-1d"
  schema_definition: "definition"         # Options contract definitions
  cache_format: "parquet"

# ORATS Configuration (IV Surfaces & Rank)
orats:
  base_url: "https://api.orats.io/datav2"
  endpoints:
    cores: "/hist/cores"                   # 100+ indicators per stock
    strikes: "/strikes"                    # Option chain with Greeks
    monies: "/monies/implied"              # IV by moneyness
    iv_rank: "/hist/cores"                 # IV rank via cores endpoint
    hv_forecast: "/hist/cores"             # HV forecast fields
  
  # Key fields to extract
  iv_fields:
    - "ivMean30d"                          # 30-day ATM implied vol
    - "iv30dRnk1y"                         # IV rank (1-year)
    - "iv30dPct1y"                         # IV percentile (1-year)
    - "iv30dRnk1m"                         # IV rank (1-month)
    - "orFcst20d"                          # ORATS 20-day HV forecast
    - "orIvFcst20d"                        # ORATS IV forecast
    - "fcstR2"                             # Forecast confidence (R²)
    - "slope"                              # Put/call skew slope
    - "slopeInf"                           # Long-term skew slope
  
  request_limit: 20000                     # Monthly request cap (Delayed)

# Unusual Whales Configuration (Options Flow)
unusual_whales:
  base_url: "https://api.unusualwhales.com"
  endpoints:
    flow: "/api/stock/{ticker}/option-contracts"
    flow_alerts: "/api/option-trades/flow-alerts"
    dark_pool: "/api/stock/{ticker}/volume-by-price-level"
    market_tide: "/api/market/market-tide"
    iv_rank: "/api/stock/{ticker}/iv-rank"
    sector_flow: "/api/etf/sectors"
  
  # Flow filter settings
  flow_filters:
    min_premium: 25000                     # Minimum $25k premium
    min_size: 10                           # Minimum 10 contracts
    sweep_only: false                      # Include blocks too
    
  # Sentiment thresholds
  sentiment:
    strong_bullish: 0.7                    # Net premium score > 0.7
    strong_bearish: -0.7
    neutral_zone: [-0.3, 0.3]

# SpotGamma Configuration
spotgamma:
  data_path: "data/spotgamma"
  fields:
    - "call_wall"
    - "put_wall"
    - "absolute_gamma"
    - "zero_gamma"
    - "gamma_exposure"
    - "hiro"

# Finnhub Configuration (Economic Calendar)
finnhub:
  base_url: "https://finnhub.io/api/v1"
  endpoints:
    economic_calendar: "/calendar/economic"
    earnings_calendar: "/calendar/earnings"
  
  # High-impact events that modify trading behavior
  high_impact_events:
    - "FOMC"
    - "CPI"
    - "NFP"
    - "PPI"
    - "GDP"
    - "Retail Sales"
  
  # How to handle high-impact days
  event_actions:
    FOMC:
      pause_bucket_a: true
      widen_iron_condor_strikes: 1.5       # 50% wider
      reduce_position_size: 0.50
    CPI:
      pause_bucket_a: true
      reduce_position_size: 0.70
    NFP:
      reduce_position_size: 0.70
    earnings:
      block_single_stock_entry: true       # No new positions pre-earnings
      min_days_before: 7
```

### config/regime_config.yaml
```yaml
hmm:
  n_states: 4
  covariance_type: "full"
  n_iter: 100
  random_state: 42

features:
  - vix
  - spy_returns
  - realized_vol_21d
  - yield_spread_10y_3m
  - credit_spread_hy_ig

regime_names:
  0: "Bull"
  1: "Volatile"
  2: "Bear"
  3: "Recovery"

transition_threshold: 0.70
```

### config/strategy_config.yaml
```yaml
bucket_a:
  entry_dte_min: 7
  entry_dte_max: 14
  exit_dte_max: 3
  profit_target_pct: 0.40
  stop_loss_multiplier: 2.0

bucket_b:
  entry_dte_min: 30
  entry_dte_max: 60
  exit_dte_max: 14
  profit_target_pct: 0.60
  stop_loss_pct: 0.50

# Strategy-to-regime mapping
regime_strategies:
  Bull:
    bucket_a: ["bull_call_spreads", "bull_put_spreads"]
    bucket_b: ["leaps_momentum", "diagonals"]
  Volatile:
    bucket_a: ["iron_condors"]
    bucket_b: ["gamma_scalping", "wide_iron_condors"]
  Bear:
    bucket_a: ["bear_put_spreads", "vix_call_spreads"]
    bucket_b: ["protective_puts", "bear_put_diagonals"]
  Recovery:
    bucket_a: ["risk_reversals", "short_premium"]
    bucket_b: ["atm_straddles", "value_call_spreads"]

# IV rank gates (from ORATS)
iv_rank_gates:
  sell_premium_min: 50                     # Only sell when IV rank > 50
  buy_premium_max: 30                      # Only buy when IV rank < 30
  straddle_max: 40                         # Buy straddles when IV cheap
  
# Flow confirmation (from Unusual Whales)
flow_gates:
  directional_min_alignment: 0.5           # Net premium must align
  iron_condor_max_directional: 0.7         # Skip IC if strong flow
```

### config/risk_config.yaml
```yaml
kelly:
  fraction: 0.50
  vix_scaling:
    low: 1.0
    medium: 0.75
    high: 0.50
    extreme: 0.25

position_limits:
  bucket_a_pct: 0.05
  bucket_b_pct: 0.08
  portfolio_heat: 0.80
  max_positions: 12

greeks_limits:
  delta_min: -0.30
  delta_max: 0.30
  gamma_max: 1000
  vega_max: 2000

drawdown:
  warning: 0.15
  critical: 0.25
  ruin: 0.35
```

### config/timing_indicators_config.yaml
```yaml
ttm_squeeze:
  length: 20
  nBB: 2.0
  nK_high: 1.0
  nK_mid: 1.5
  nK_low: 2.0
  min_squeeze_bars: 10
  momentum_threshold_bullish: 0.5
  momentum_threshold_bearish: -0.5

adx_volume:
  dmi_length: 14
  adx_threshold: 20
  adx_strong_trend: 25
  volume_length: 20
  volume_threshold_pct: 50

timing_orchestrator:
  strategies:
    iron_condor:
      require_squeeze: true
      squeeze_levels: ['mid', 'high']
      max_adx: 25
      require_positive_gamma: true
      require_iv_rank_above: 50
      max_flow_directional: 0.7
      min_confidence: 0.75
    
    bull_call_spread:
      prefer_squeeze_fire: true
      min_momentum: 0.3
      min_adx: 15
      require_flow_alignment: true
      min_confidence: 0.70
    
    bear_put_spread:
      prefer_squeeze_fire: true
      max_momentum: -0.3
      min_adx: 15
      require_flow_alignment: true
      min_confidence: 0.70
    
    leaps_momentum:
      require_trend: true
      trend_direction: 'long'
      min_adx: 20
      prefer_10x_confirmation: true
      require_flow_bullish: true
      min_confidence: 0.75
    
    atm_straddle:
      require_squeeze: true
      squeeze_levels: ['mid', 'high']
      max_adx: 20
      require_iv_rank_below: 40
      min_confidence: 0.70
    
    gamma_scalping:
      max_adx: 25
      require_iv_rank_below: 50
      min_confidence: 0.65

features:
  enable_squeeze_filter: true
  enable_adx_filter: true
  enable_iv_rank_gate: true
  enable_flow_confirmation: true
  enable_event_calendar: true
  log_all_timing_decisions: true
  log_rejected_entries: true
```

---

## PHASE 0: ENVIRONMENT SETUP (DAYS 1-3)

### Day 1: Development Tools (4-6 hours)

**Morning: Install VS Code + Extensions**
```bash
# VS Code Extensions
code --install-extension ms-python.python
code --install-extension ms-python.vscode-pylance
code --install-extension ms-toolsai.jupyter
code --install-extension ms-azuretools.vscode-docker
code --install-extension redhat.vscode-yaml
code --install-extension eamodio.gitlens
```

**Afternoon: Python Environment**
```bash
mkdir ~/quant_options_bot && cd ~/quant_options_bot
git init
python3.11 -m venv quant_env
source quant_env/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

**Evening: TA-Lib Installation**
```bash
# macOS
brew install ta-lib && pip install TA-Lib

# Linux
wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz
tar -xzf ta-lib-0.4.0-src.tar.gz && cd ta-lib/
./configure --prefix=/usr && make && sudo make install
cd .. && pip install TA-Lib
```

### Day 2: API Accounts & Connectivity (4-6 hours)

**Morning: Broker Setup**
```python
# .env file
ALPACA_API_KEY=your_paper_key
ALPACA_SECRET_KEY=your_paper_secret
ALPACA_BASE_URL=https://paper-api.alpaca.markets
DATABENTO_API_KEY=your_existing_key
FRED_API_KEY=your_fred_key
ORATS_API_TOKEN=your_orats_token
UW_API_TOKEN=your_unusual_whales_token
FINNHUB_API_KEY=your_finnhub_key
```

**Test All API Connections:**
```python
# scripts/test_all_apis.py
import os
from dotenv import load_dotenv
load_dotenv()

# 1. Test Databento
import databento as db
client = db.Historical(os.getenv("DATABENTO_API_KEY"))
data = client.timeseries.get_range(
    dataset="OPRA.PILLAR",
    symbols="SPY",
    schema="ohlcv-1d",
    start="2025-01-01",
    end="2025-01-10"
)
df = data.to_df()
print(f"✓ Databento: {len(df)} rows of SPY options data")

# 2. Test Alpaca
from alpaca.trading.client import TradingClient
trading = TradingClient(os.getenv('ALPACA_API_KEY'), os.getenv('ALPACA_SECRET_KEY'), paper=True)
account = trading.get_account()
print(f"✓ Alpaca: Account {account.status}, ${float(account.buying_power):,.2f}")

# 3. Test FRED
from fredapi import Fred
fred = Fred(api_key=os.getenv('FRED_API_KEY'))
vix = fred.get_series_latest_release('VIXCLS')
print(f"✓ FRED: VIX = {vix.iloc[-1]:.2f}")

# 4. Test ORATS
import requests
headers = {"Authorization": os.getenv("ORATS_API_TOKEN")}
resp = requests.get("https://api.orats.io/datav2/cores?ticker=SPY", headers=headers)
print(f"✓ ORATS: Status {resp.status_code}, IV data available")

# 5. Test Unusual Whales
from unusualwhales import UnusualWhalesClient
uw_client = UnusualWhalesClient(base_url="https://api.unusualwhales.com", token=os.getenv("UW_API_TOKEN"))
print(f"✓ Unusual Whales: Connected")

# 6. Test Finnhub
resp = requests.get(f"https://finnhub.io/api/v1/calendar/economic?token={os.getenv('FINNHUB_API_KEY')}")
print(f"✓ Finnhub: Status {resp.status_code}")
```

### Day 3: Project Structure + First Commit (2-3 hours)

Create all directories and config files as shown in the file structure above.

```bash
git add .
git commit -m "v0.1.0: Project initialized with full structure and config"
```

---

## PHASE 1: DATA PIPELINE & REGIME DETECTION (WEEKS 1-2)

### Week 1: Databento Integration + Data Pipeline (10-12 hours)

```python
# src/data/databento_client.py
import databento as db
import pandas as pd
from typing import Optional
import os
import logging

logger = logging.getLogger(__name__)

class DatabentoClient:
    """Primary market data client using Databento."""
    
    def __init__(self):
        self.client = db.Historical(os.getenv("DATABENTO_API_KEY"))
    
    def fetch_equity_ohlcv(self, symbol: str, start: str, end: str,
                           schema: str = "ohlcv-1d") -> pd.DataFrame:
        """Fetch daily OHLCV for equities."""
        data = self.client.timeseries.get_range(
            dataset="XNAS.ITCH",
            symbols=symbol,
            schema=schema,
            start=start,
            end=end
        )
        df = data.to_df()
        df = df.rename(columns={'open': 'open', 'high': 'high', 'low': 'low', 'close': 'close', 'volume': 'volume'})
        df['returns'] = df['close'].pct_change()
        logger.info(f"Fetched {len(df)} bars for {symbol}")
        return df
    
    def fetch_options_chain(self, underlying: str, start: str, end: str) -> pd.DataFrame:
        """
        Fetch options chain data from OPRA.
        Returns all strikes, expirations, bids, asks for underlying.
        """
        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=underlying,
            schema="ohlcv-1d",
            start=start,
            end=end,
            stype_in="parent"
        )
        df = data.to_df()
        logger.info(f"Fetched {len(df)} options records for {underlying}")
        return df
    
    def fetch_options_trades(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Fetch tick-level options trades for detailed analysis."""
        data = self.client.timeseries.get_range(
            dataset="OPRA.PILLAR",
            symbols=symbol,
            schema="trades",
            start=start,
            end=end
        )
        return data.to_df()
    
    def fetch_sector_data(self, sectors: list, start: str, end: str) -> dict:
        """Fetch OHLCV for all sector ETFs."""
        import yfinance as yf  # Fallback for sector ETFs
        sector_data = {}
        for etf in sectors:
            ticker = yf.Ticker(etf)
            df = ticker.history(start=start, end=end)
            df['returns'] = df['Close'].pct_change()
            sector_data[etf] = df
        return sector_data
```

```python
# src/data/orats_client.py
import requests
import pandas as pd
import os
import logging

logger = logging.getLogger(__name__)

class ORATSClient:
    """ORATS API client for IV surfaces, IV rank, and HV forecasts."""
    
    def __init__(self):
        self.base_url = "https://api.orats.io/datav2"
        self.token = os.getenv("ORATS_API_TOKEN")
        self.headers = {"Authorization": self.token}
    
    def get_iv_rank(self, ticker: str) -> dict:
        """
        Get IV rank and related metrics for a ticker.
        
        Returns:
            iv_rank_1y: IV rank vs 1-year range (0-100)
            iv_pct_1y: IV percentile vs 1-year (0-100)
            iv_mean_30d: Current 30-day ATM implied vol
            hv_forecast: ORATS 20-day HV forecast
            iv_hv_ratio: IV/HV ratio (>1 = overpriced options)
        """
        resp = requests.get(
            f"{self.base_url}/cores?ticker={ticker}",
            headers=self.headers
        )
        resp.raise_for_status()
        data = resp.json()['data']
        
        return {
            'ticker': ticker,
            'iv_rank_1y': data.get('iv30dRnk1y', 50),
            'iv_pct_1y': data.get('iv30dPct1y', 50),
            'iv_mean_30d': data.get('ivMean30d', 0.20),
            'hv_forecast_20d': data.get('orFcst20d', 0.20),
            'iv_forecast_20d': data.get('orIvFcst20d', 0.20),
            'forecast_r2': data.get('fcstR2', 0),
            'slope': data.get('slope', 0),
            'iv_hv_ratio': data.get('ivMean30d', 0.20) / max(data.get('orFcst20d', 0.20), 0.01)
        }
    
    def get_iv_surface(self, ticker: str) -> pd.DataFrame:
        """Get full IV surface (moneyness x expiration)."""
        resp = requests.get(
            f"{self.base_url}/monies/implied?ticker={ticker}",
            headers=self.headers
        )
        resp.raise_for_status()
        return pd.DataFrame(resp.json()['data'])
    
    def get_option_chain(self, ticker: str) -> pd.DataFrame:
        """Get option chain with Greeks from ORATS."""
        resp = requests.get(
            f"{self.base_url}/strikes?ticker={ticker}",
            headers=self.headers
        )
        resp.raise_for_status()
        return pd.DataFrame(resp.json()['data'])
    
    def is_iv_overpriced(self, ticker: str) -> dict:
        """
        Determine if options are overpriced using ORATS HV forecast.
        Key insight: if IV > HV forecast, options are expensive → sell premium.
        """
        metrics = self.get_iv_rank(ticker)
        
        overpriced = metrics['iv_mean_30d'] > metrics['hv_forecast_20d']
        
        return {
            'overpriced': overpriced,
            'iv': metrics['iv_mean_30d'],
            'hv_forecast': metrics['hv_forecast_20d'],
            'iv_rank': metrics['iv_rank_1y'],
            'recommendation': 'SELL_PREMIUM' if overpriced else 'BUY_PREMIUM',
            'confidence': min(abs(metrics['iv_mean_30d'] - metrics['hv_forecast_20d']) / metrics['iv_mean_30d'], 0.5)
        }
```

```python
# src/data/unusual_whales_client.py
from unusualwhales import UnusualWhalesClient
from unusualwhales.api.stock import get_volume_by_price_level
from unusualwhales.api.options import get_ticker_options_volume
import os
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class UnusualWhalesFlow:
    """Unusual Whales client for options flow and dark pool data."""
    
    def __init__(self):
        self.client = UnusualWhalesClient(
            base_url="https://api.unusualwhales.com",
            token=os.getenv("UW_API_TOKEN")
        )
    
    def get_flow_sentiment(self, ticker: str) -> dict:
        """
        Get net options flow sentiment for a ticker.
        
        Returns:
            net_premium_score: -1 to +1 (bearish to bullish)
            total_call_premium: total $ in calls
            total_put_premium: total $ in puts
            sweep_count: number of sweep orders (urgency indicator)
            recommendation: flow-based trading recommendation
        """
        with self.client as client:
            data = get_ticker_options_volume.sync(
                client=client,
                ticker=ticker,
                date=pd.Timestamp.now().strftime('%Y-%m-%d')
            )
        
        total_call_premium = sum(
            float(d.premium) for d in data.data 
            if d.option_type == 'call'
        ) if data and data.data else 0
        
        total_put_premium = sum(
            float(d.premium) for d in data.data 
            if d.option_type == 'put'
        ) if data and data.data else 0
        
        total = total_call_premium + total_put_premium
        net_premium_score = (total_call_premium - total_put_premium) / total if total > 0 else 0
        
        sweep_count = sum(
            1 for d in data.data 
            if hasattr(d, 'is_sweep') and d.is_sweep
        ) if data and data.data else 0
        
        if net_premium_score > 0.5:
            recommendation = "BULLISH_FLOW"
        elif net_premium_score < -0.5:
            recommendation = "BEARISH_FLOW"
        else:
            recommendation = "NEUTRAL_FLOW"
        
        return {
            'ticker': ticker,
            'net_premium_score': net_premium_score,
            'total_call_premium': total_call_premium,
            'total_put_premium': total_put_premium,
            'sweep_count': sweep_count,
            'recommendation': recommendation
        }
    
    def get_dark_pool_levels(self, ticker: str) -> dict:
        """Get dark pool volume by price level."""
        with self.client as client:
            data = get_volume_by_price_level.sync(
                client=client,
                ticker=ticker,
                date=pd.Timestamp.now().strftime('%Y-%m-%d')
            )
        
        levels = []
        if data and data.data:
            for rec in data.data:
                levels.append({
                    'price': float(rec.price),
                    'lit_volume': int(rec.lit_vol) if rec.lit_vol else 0,
                    'dark_volume': int(rec.off_vol) if rec.off_vol else 0
                })
        
        return {
            'ticker': ticker,
            'levels': sorted(levels, key=lambda x: x['dark_volume'], reverse=True)[:10]
        }
```

```python
# src/data/event_calendar.py
import requests
import os
import pandas as pd
from datetime import datetime, timedelta
import yaml
import logging

logger = logging.getLogger(__name__)

class EventCalendar:
    """Economic calendar and earnings date tracker."""
    
    def __init__(self, config_path: str = "config/api_config.yaml"):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        self.finnhub_key = os.getenv('FINNHUB_API_KEY')
        self.high_impact_events = config['finnhub']['high_impact_events']
        self.event_actions = config['finnhub']['event_actions']
    
    def get_upcoming_events(self, days_ahead: int = 7) -> list:
        """Get high-impact economic events in next N days."""
        start = datetime.now().strftime('%Y-%m-%d')
        end = (datetime.now() + timedelta(days=days_ahead)).strftime('%Y-%m-%d')
        
        resp = requests.get(
            f"https://finnhub.io/api/v1/calendar/economic",
            params={"from": start, "to": end, "token": self.finnhub_key}
        )
        
        events = []
        if resp.status_code == 200:
            for event in resp.json().get('economicCalendar', []):
                if any(hi in event.get('event', '') for hi in self.high_impact_events):
                    events.append({
                        'date': event['date'],
                        'event': event['event'],
                        'impact': event.get('impact', 'medium'),
                        'country': event.get('country', 'US')
                    })
        
        return events
    
    def is_high_impact_day(self) -> dict:
        """Check if today is a high-impact event day."""
        today = datetime.now().strftime('%Y-%m-%d')
        events = self.get_upcoming_events(days_ahead=1)
        
        today_events = [e for e in events if e['date'] == today]
        
        if not today_events:
            return {'is_high_impact': False, 'events': [], 'action': 'NORMAL'}
        
        # Find most restrictive action
        actions = {}
        for event in today_events:
            for key, event_name in [('FOMC', 'FOMC'), ('CPI', 'CPI'), ('NFP', 'NFP')]:
                if key in event['event']:
                    actions = self.event_actions.get(key, {})
                    break
        
        return {
            'is_high_impact': True,
            'events': today_events,
            'action': actions
        }
    
    def get_earnings_dates(self, ticker: str) -> list:
        """Get upcoming earnings dates for a ticker."""
        resp = requests.get(
            f"https://finnhub.io/api/v1/calendar/earnings",
            params={"symbol": ticker, "token": self.finnhub_key}
        )
        
        if resp.status_code == 200:
            return resp.json().get('earningsCalendar', [])
        return []
    
    def is_near_earnings(self, ticker: str, days_buffer: int = 7) -> bool:
        """Check if ticker has earnings within buffer period."""
        earnings = self.get_earnings_dates(ticker)
        for e in earnings:
            earnings_date = datetime.strptime(e['date'], '%Y-%m-%d')
            days_until = (earnings_date - datetime.now()).days
            if 0 <= days_until <= days_buffer:
                return True
        return False
```

### Week 2: HMM Regime Detection (10-12 hours)

```python
# src/layer1_regime/hmm_detector.py
import numpy as np
import pandas as pd
from hmmlearn import hmm
import yaml
import pickle
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class HMMRegimeDetector:
    def __init__(self, config_path: str = "config/regime_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = hmm.GaussianHMM(
            n_components=self.config['hmm']['n_states'],
            covariance_type=self.config['hmm']['covariance_type'],
            n_iter=self.config['hmm']['n_iter'],
            random_state=self.config['hmm']['random_state']
        )
        self.regime_names = self.config['regime_names']
        self.transition_threshold = self.config['transition_threshold']
        self.fitted = False
    
    def fit(self, features: pd.DataFrame) -> 'HMMRegimeDetector':
        """Train HMM on historical features."""
        X = features[self.config['features']].values
        self.model.fit(X)
        self.fitted = True
        self._label_states(features)
        return self
    
    def _label_states(self, features: pd.DataFrame):
        """Assign interpretable labels to HMM states."""
        X = features[self.config['features']].values
        states = self.model.predict(X)
        
        state_characteristics = {}
        for state in range(self.model.n_components):
            mask = states == state
            state_characteristics[state] = {
                'vix_mean': features.loc[mask, 'vix'].mean(),
                'spy_returns_mean': features.loc[mask, 'spy_returns'].mean(),
                'realized_vol_mean': features.loc[mask, 'realized_vol_21d'].mean()
            }
        
        state_labels = {}
        for state, chars in state_characteristics.items():
            if chars['vix_mean'] < 18 and chars['spy_returns_mean'] > 0:
                state_labels[state] = "Bull"
            elif chars['vix_mean'] > 25 and chars['spy_returns_mean'] < -0.001:
                state_labels[state] = "Bear"
            elif chars['vix_mean'] > 22:
                state_labels[state] = "Volatile"
            else:
                state_labels[state] = "Recovery"
        
        self.regime_names = state_labels
        logger.info(f"State labels: {state_labels}")
    
    def predict_regime(self, features: pd.DataFrame) -> Tuple[str, Dict]:
        """Predict current regime with confidence."""
        if not self.fitted:
            raise ValueError("Model not fitted")
        
        X = features[self.config['features']].values
        state = self.model.predict(X)[-1]
        log_prob, posteriors = self.model.score_samples(X)
        current_probs = posteriors[-1]
        
        regime_name = self.regime_names[state]
        confidence = current_probs[state]
        
        metadata = {
            'state': int(state),
            'regime': regime_name,
            'confidence': float(confidence),
            'all_probabilities': {self.regime_names[i]: float(current_probs[i]) 
                                 for i in range(len(current_probs))},
            'high_confidence': confidence > self.transition_threshold
        }
        
        return regime_name, metadata
    
    def save_model(self, path: str):
        with open(path, 'wb') as f:
            pickle.dump({'model': self.model, 'labels': self.regime_names}, f)
    
    def load_model(self, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.regime_names = data['labels']
        self.fitted = True
```

---

## PHASE 1.5: MICROSTRUCTURE LAYER (WEEK 2-3)

### SpotGamma + ORATS + Unusual Whales Orchestration

```python
# src/layer1_5_microstructure/microstructure_orchestrator.py
from typing import Dict
from .spotgamma_integration import SpotGammaAnalyzer
from .iv_environment import IVEnvironmentAnalyzer
from .flow_sentiment import FlowSentimentAnalyzer
import logging

logger = logging.getLogger(__name__)

class MicrostructureOrchestrator:
    """
    Combines SpotGamma (dealer gamma) + ORATS (IV environment) + 
    Unusual Whales (institutional flow) into unified microstructure signal.
    """
    
    def __init__(self):
        self.spotgamma = SpotGammaAnalyzer()
        self.iv_analyzer = IVEnvironmentAnalyzer()
        self.flow_analyzer = FlowSentimentAnalyzer()
    
    def get_full_microstructure(self, ticker: str, current_price: float) -> Dict:
        """
        Get complete microstructure analysis for a ticker.
        
        Returns unified signal combining all three data sources.
        """
        # 1. SpotGamma: Dealer positioning
        gamma_levels = self.spotgamma.load_daily_levels()
        gamma_regime = self.spotgamma.interpret_gamma_regime(gamma_levels, current_price)
        hiro_signal = self.spotgamma.get_hiro_signal(gamma_levels)
        
        # 2. ORATS: IV environment
        iv_data = self.iv_analyzer.get_iv_environment(ticker)
        
        # 3. Unusual Whales: Institutional flow
        flow_data = self.flow_analyzer.get_flow_signal(ticker)
        
        # 4. Synthesize
        synthesis = self._synthesize(gamma_regime, iv_data, flow_data)
        
        return {
            'gamma': gamma_regime,
            'hiro': hiro_signal,
            'iv': iv_data,
            'flow': flow_data,
            'synthesis': synthesis,
            'gamma_levels': gamma_levels
        }
    
    def _synthesize(self, gamma: Dict, iv: Dict, flow: Dict) -> Dict:
        """
        Combine signals into unified recommendation.
        
        Logic Matrix:
        - Positive gamma + High IV rank + Neutral flow → SELL PREMIUM (iron condors)
        - Negative gamma + Low IV rank + Directional flow → BUY PREMIUM (directional)
        - Any gamma + Low IV rank + No flow → BUY STRADDLES (gamma scalping)
        - Positive gamma + Moderate IV + Bullish flow → BULL SPREADS
        """
        gamma_regime = gamma['gamma_regime']
        iv_rank = iv['iv_rank']
        flow_score = flow['net_premium_score']
        
        # Sell premium conditions
        if gamma_regime == 'POSITIVE_GAMMA' and iv_rank > 50 and abs(flow_score) < 0.5:
            return {
                'primary_action': 'SELL_PREMIUM',
                'confidence': 0.85,
                'strategies': ['iron_condors', 'credit_spreads'],
                'reason': f"Positive gamma + IV rank {iv_rank:.0f} + neutral flow"
            }
        
        # Buy premium (directional) conditions
        elif iv_rank < 30 and abs(flow_score) > 0.5:
            direction = 'bullish' if flow_score > 0 else 'bearish'
            strategies = ['bull_call_spreads', 'leaps_momentum'] if direction == 'bullish' else ['bear_put_spreads']
            return {
                'primary_action': f'BUY_{direction.upper()}_PREMIUM',
                'confidence': 0.80,
                'strategies': strategies,
                'reason': f"IV rank {iv_rank:.0f} cheap + {direction} flow ({flow_score:.2f})"
            }
        
        # Gamma scalping conditions
        elif iv_rank < 40 and abs(flow_score) < 0.3:
            return {
                'primary_action': 'BUY_VOLATILITY',
                'confidence': 0.70,
                'strategies': ['atm_straddles', 'gamma_scalping'],
                'reason': f"IV rank {iv_rank:.0f} cheap + neutral flow"
            }
        
        # Directional with flow confirmation
        elif flow_score > 0.5 and gamma_regime != 'NEGATIVE_GAMMA':
            return {
                'primary_action': 'BULL_SPREADS',
                'confidence': 0.75,
                'strategies': ['bull_call_spreads', 'bull_put_spreads'],
                'reason': f"Bullish flow ({flow_score:.2f}) + stable gamma"
            }
        
        elif flow_score < -0.5 and gamma_regime != 'POSITIVE_GAMMA':
            return {
                'primary_action': 'BEAR_SPREADS',
                'confidence': 0.75,
                'strategies': ['bear_put_spreads'],
                'reason': f"Bearish flow ({flow_score:.2f}) + unstable gamma"
            }
        
        else:
            return {
                'primary_action': 'WAIT',
                'confidence': 0.50,
                'strategies': [],
                'reason': "Mixed signals, no clear edge"
            }
```

```python
# src/layer1_5_microstructure/iv_environment.py
from src.data.orats_client import ORATSClient
from typing import Dict
import logging

logger = logging.getLogger(__name__)

class IVEnvironmentAnalyzer:
    """Analyzes IV environment using ORATS data."""
    
    def __init__(self):
        self.orats = ORATSClient()
    
    def get_iv_environment(self, ticker: str) -> Dict:
        """
        Classify the IV environment for strategy selection.
        
        Returns:
            iv_rank: 0-100
            iv_environment: 'cheap', 'fair', 'expensive'
            overpriced: bool (IV > HV forecast)
            sell_premium_signal: bool
            buy_premium_signal: bool
        """
        metrics = self.orats.get_iv_rank(ticker)
        overpriced = self.orats.is_iv_overpriced(ticker)
        
        iv_rank = metrics['iv_rank_1y']
        
        if iv_rank >= 60:
            iv_env = 'expensive'
        elif iv_rank <= 30:
            iv_env = 'cheap'
        else:
            iv_env = 'fair'
        
        return {
            'ticker': ticker,
            'iv_rank': iv_rank,
            'iv_percentile': metrics['iv_pct_1y'],
            'iv_30d': metrics['iv_mean_30d'],
            'hv_forecast': metrics['hv_forecast_20d'],
            'iv_hv_ratio': metrics['iv_hv_ratio'],
            'forecast_confidence': metrics['forecast_r2'],
            'skew_slope': metrics['slope'],
            'iv_environment': iv_env,
            'overpriced': overpriced['overpriced'],
            'sell_premium_signal': iv_rank >= 50 and overpriced['overpriced'],
            'buy_premium_signal': iv_rank <= 30 and not overpriced['overpriced']
        }
```

```python
# src/layer1_5_microstructure/flow_sentiment.py
from src.data.unusual_whales_client import UnusualWhalesFlow
from typing import Dict
import logging

logger = logging.getLogger(__name__)

class FlowSentimentAnalyzer:
    """Analyzes institutional options flow using Unusual Whales."""
    
    def __init__(self):
        self.uw = UnusualWhalesFlow()
    
    def get_flow_signal(self, ticker: str) -> Dict:
        """
        Get institutional flow sentiment for a ticker.
        
        Returns:
            net_premium_score: -1 to +1
            flow_direction: bullish/bearish/neutral
            sweep_urgency: low/medium/high
            confirms_direction: bool (does flow agree with regime?)
        """
        flow = self.uw.get_flow_sentiment(ticker)
        
        score = flow['net_premium_score']
        sweeps = flow['sweep_count']
        
        # Classify flow direction
        if score > 0.5:
            direction = 'bullish'
        elif score < -0.5:
            direction = 'bearish'
        else:
            direction = 'neutral'
        
        # Classify urgency (sweeps = urgency)
        if sweeps >= 10:
            urgency = 'high'
        elif sweeps >= 5:
            urgency = 'medium'
        else:
            urgency = 'low'
        
        return {
            'ticker': ticker,
            'net_premium_score': score,
            'flow_direction': direction,
            'sweep_urgency': urgency,
            'sweep_count': sweeps,
            'total_call_premium': flow['total_call_premium'],
            'total_put_premium': flow['total_put_premium']
        }
```

---

## PHASE 2: SECTOR & FACTOR ALLOCATION (WEEKS 3-6)

Full factor scoring implementation as detailed in previous responses.

Key deliverables:
- `src/layer2_allocation/factor_scorer.py` — Momentum/Value/Quality/Low-Vol scoring for 11 GICS sectors
- `src/layer2_allocation/sector_rotator.py` — Regime-specific sector ranking
- `src/layer2_allocation/portfolio_builder.py` — Final allocation builder
- [Optional] `src/layer2_allocation/ml_factor_predictor.py` — LSTM+XGBoost enhancement

---

## PHASE 3: STRATEGY EXECUTION (WEEKS 6-9)

### Bucket A (2-5 days, 7-14 DTE)
1. **Bull Call Spreads** — ATM + 3-5% OTM short, regime Bull/Recovery
2. **Iron Condors** — 16-delta short strikes, 5-delta wings, Volatile + positive gamma + IV rank > 50
3. **Bear Put Spreads** — ATM + 3-5% OTM short, regime Bear
4. **VIX Call Spreads** — Volatility play, regime Bear/Volatile

### Bucket B (2-5 weeks, 30-60 DTE)
1. **LEAPS Momentum** — 0.70-0.80 delta, top momentum sectors
2. **Gamma Scalping** — ATM straddles, delta-hedged, expect RV > IV
3. **Diagonals** — Long 60 DTE call, short weekly call
4. **ATM Straddles** — Regime transition capture, low IV rank

All strategies receive unified gating:
```python
def should_enter(self, regime, microstructure, timing, sector_rank, event_calendar):
    """Every strategy checks all layers before entry."""
    
    # Layer 1: Regime check
    if regime not in self.allowed_regimes:
        return False, "Wrong regime"
    
    # Layer 1.5: Microstructure check
    if not self._check_microstructure(microstructure):
        return False, "Microstructure rejected"
    
    # Layer 1.75: Timing check
    if not timing['entry_approved']:
        return False, f"Timing rejected: {timing['reason']}"
    
    # Layer 2: Sector check
    if sector_rank > 5:
        return False, f"Sector rank {sector_rank} too low"
    
    # Event calendar check
    if event_calendar['is_high_impact']:
        return False, f"High-impact event: {event_calendar['events']}"
    
    # Earnings check
    if self.event_calendar.is_near_earnings(ticker):
        return False, "Near earnings date"
    
    return True, "All checks passed"
```

---

## PHASE 4: TIMING INDICATORS (WEEKS 9-10)

Full TTM Squeeze Pro + ADX/Volume implementation as detailed in previous responses.

Key files:
- `src/layer1_75_timing/ttm_squeeze.py`
- `src/layer1_75_timing/adx_volume_filter.py`
- `src/layer1_75_timing/timing_orchestrator.py`

---

## PHASE 5: RISK MANAGEMENT (WEEKS 9-10)

Full implementation as detailed in previous responses:
- `src/risk/kelly_vix_sizing.py` — Kelly-VIX hybrid position sizing
- `src/risk/portfolio_greeks.py` — Portfolio-level Greeks aggregation and limits
- `src/risk/drawdown_monitor.py` — Drawdown tracking with circuit breakers
- `src/risk/circuit_breakers.py` — Emergency kill switches

---

## PHASE 6: BACKTESTING (WEEKS 10-11)

Full implementation as detailed in previous responses:
- `src/backtesting/backtrader_engine.py` — Event-driven backtest engine
- `src/backtesting/walk_forward.py` — Walk-forward validation (36-month train / 6-month test)
- `src/backtesting/performance_analytics.py` — Sharpe, Sortino, max DD, win rate
- `src/backtesting/indicator_validation.py` — A/B testing with/without timing indicators

### Validation Criteria
- [ ] Sharpe ratio: 2.3-2.7
- [ ] Win rate: 72-80%
- [ ] Max drawdown: <35%
- [ ] Monthly consistency: >75%
- [ ] Walk-forward results within 20% of in-sample

---

## PHASE 7: PAPER TRADING (WEEKS 12-16)

### Week 12: Launch Paper Trading

```python
# main.py — Complete Trading Bot Entry Point
import logging
import time
from datetime import datetime
from src.data.databento_client import DatabentoClient
from src.data.orats_client import ORATSClient
from src.data.unusual_whales_client import UnusualWhalesFlow
from src.data.event_calendar import EventCalendar
from src.layer1_regime.hmm_detector import HMMRegimeDetector
from src.layer1_5_microstructure.microstructure_orchestrator import MicrostructureOrchestrator
from src.layer1_75_timing.timing_orchestrator import TimingOrchestrator
from src.layer2_allocation.factor_scorer import FactorScorer
from src.risk.kelly_vix_sizing import PositionSizer
from src.risk.portfolio_greeks import GreeksMonitor
from src.risk.drawdown_monitor import DrawdownMonitor
from alpaca.trading.client import TradingClient
import os
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

class LiveTradingBot:
    def __init__(self, paper_trading: bool = True):
        logger.info("Initializing trading bot...")
        
        # Data clients
        self.databento = DatabentoClient()
        self.orats = ORATSClient()
        self.uw_flow = UnusualWhalesFlow()
        self.event_cal = EventCalendar()
        
        # Analysis layers
        self.regime_detector = HMMRegimeDetector()
        self.regime_detector.load_model("models/hmm_model.pkl")
        self.microstructure = MicrostructureOrchestrator()
        self.timing = TimingOrchestrator()
        self.factor_scorer = FactorScorer()
        
        # Risk
        self.position_sizer = PositionSizer()
        self.greeks_monitor = GreeksMonitor()
        self.drawdown_monitor = DrawdownMonitor()
        
        # Broker
        self.broker = TradingClient(
            os.getenv('ALPACA_API_KEY'),
            os.getenv('ALPACA_SECRET_KEY'),
            paper=paper_trading
        )
        
        # State
        self.regime = None
        self.micro_signals = {}
        self.top_sectors = []
        self.positions = []
        self.watchlist_timing = {}
        
        logger.info("✓ Bot initialized successfully")
    
    def morning_routine(self):
        """Pre-market analysis (8:45 AM ET)."""
        logger.info("═══ MORNING ROUTINE ═══")
        
        # 1. Regime
        features = self._build_regime_features()
        self.regime, metadata = self.regime_detector.predict_regime(features)
        logger.info(f"Regime: {self.regime} (conf: {metadata['confidence']:.2f})")
        
        # 2. Event calendar check
        event_status = self.event_cal.is_high_impact_day()
        if event_status['is_high_impact']:
            logger.warning(f"⚠ HIGH IMPACT DAY: {event_status['events']}")
            self.event_override = event_status['action']
        else:
            self.event_override = None
        
        # 3. Microstructure (SPY baseline)
        spy_price = self._get_price('SPY')
        self.micro_signals['SPY'] = self.microstructure.get_full_microstructure('SPY', spy_price)
        logger.info(f"Gamma: {self.micro_signals['SPY']['gamma']['gamma_regime']}")
        logger.info(f"IV Rank: {self.micro_signals['SPY']['iv']['iv_rank']:.0f}")
        logger.info(f"Flow: {self.micro_signals['SPY']['flow']['flow_direction']}")
        logger.info(f"Synthesis: {self.micro_signals['SPY']['synthesis']['primary_action']}")
        
        # 4. Sector rankings
        self.top_sectors = self.factor_scorer.rank_sectors(self.regime)[:5]
        logger.info(f"Top sectors: {[s['sector'] for s in self.top_sectors]}")
        
        # 5. Pre-calculate timing for watchlist
        for symbol in self._get_watchlist():
            df = self._fetch_ohlc(symbol, days=60)
            df = self.timing.squeeze_filter.calculate(df)
            df = self.timing.adx_filter.calculate(df)
            self.watchlist_timing[symbol] = {
                'squeeze': self.timing.squeeze_filter.get_signal(df),
                'adx': self.timing.adx_filter.get_signal(df),
                'df': df
            }
        
        # 6. Sync positions
        self.positions = self._sync_positions()
        
        # 7. Drawdown check
        account = self.broker.get_account()
        dd_status = self.drawdown_monitor.update(float(account.portfolio_value))
        logger.info(f"DD: {dd_status['current_drawdown']:.1%}, Status: {dd_status['status']['level']}")
        
        logger.info("═══ MORNING COMPLETE ═══\n")
    
    def intraday_routine(self):
        """Run every 15 minutes during market hours."""
        self._check_exits()
        self._check_entries()
        self._update_greeks()
    
    def end_of_day_routine(self):
        """Post-market processing (4:30 PM ET)."""
        logger.info("═══ END OF DAY ═══")
        self._update_trade_journal()
        self._generate_daily_report()
        self._backup_to_s3()
        logger.info("═══ EOD COMPLETE ═══")
    
    def run(self):
        """Main trading loop."""
        logger.info("Starting live trading bot...")
        while True:
            now = datetime.now()
            
            if now.hour == 8 and now.minute == 45:
                self.morning_routine()
            
            if 9 <= now.hour < 16 and now.minute % 15 == 0:
                self.intraday_routine()
            
            if now.hour == 16 and now.minute == 30:
                self.end_of_day_routine()
            
            time.sleep(60)

if __name__ == "__main__":
    bot = LiveTradingBot(paper_trading=True)
    bot.run()
```

### Weeks 13-16: Paper Trading Observation

**Daily (15 min):** Check logs, dashboard, positions.

**Weekly Review:**
```python
# scripts/weekly_review.py
# Compare actual vs backtest: Sharpe, win rate, DD, trades
# Flag strategy-level underperformance
# Log parameter adjustments
```

**Success Criteria (4-week paper):**
- [ ] System uptime > 95%
- [ ] Performance vs backtest within 20%
- [ ] All risk limits respected
- [ ] Max drawdown < 30%
- [ ] At least 3/4 weeks profitable

---

## PHASE 8: PRODUCTION DEPLOYMENT (WEEK 17+)

### Docker + AWS

```dockerfile
# docker/Dockerfile
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y build-essential wget && rm -rf /var/lib/apt/lists/*
# Install TA-Lib
RUN wget http://prdownloads.sourceforge.net/ta-lib/ta-lib-0.4.0-src.tar.gz && \
    tar -xzf ta-lib-0.4.0-src.tar.gz && cd ta-lib/ && \
    ./configure --prefix=/usr && make && make install && \
    cd .. && rm -rf ta-lib ta-lib-0.4.0-src.tar.gz
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ ./src/
COPY config/ ./config/
COPY main.py .
RUN mkdir -p logs data/cache models
ENV PYTHONUNBUFFERED=1
HEALTHCHECK --interval=60s --timeout=10s CMD python -c "import sys; sys.exit(0)"
CMD ["python", "main.py"]
```

```yaml
# docker/docker-compose.yml
version: '3.8'
services:
  trading-bot:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    env_file: ../.env
    volumes:
      - ../logs:/app/logs
      - ../data:/app/data
      - ../models:/app/models
    depends_on:
      - postgres
    restart: unless-stopped

  postgres:
    image: postgres:15-alpine
    environment:
      POSTGRES_DB: trading_journal
      POSTGRES_USER: trader
      POSTGRES_PASSWORD: ${DB_PASSWORD}
    volumes:
      - postgres-data:/var/lib/postgresql/data
    ports:
      - "5432:5432"
    restart: unless-stopped

  dashboard:
    build:
      context: ..
      dockerfile: docker/Dockerfile.dashboard
    ports:
      - "8050:8050"
    depends_on:
      - postgres
    restart: unless-stopped

volumes:
  postgres-data:
```

### AWS Terraform Deployment

Full Terraform config from previous responses:
- ECS Cluster + Fargate Task
- ECR Repository
- RDS PostgreSQL
- S3 Bucket (backups)
- CloudWatch Alarms
- SNS Topics (alerts)
- Secrets Manager (API keys)

### Capital Ramp-Up Schedule

| Week | Capital % | Condition |
|------|-----------|-----------|
| 17 | 10% | Launch |
| 18 | 15% | 1 week stable |
| 20 | 25% | 3 weeks stable |
| 24 | 50% | 2 months stable, performance matches paper |
| 32 | 100% | 4 months stable |

---

## COMPLETE WEEK-BY-WEEK CHECKLIST

### Phase 0: Setup (Days 1-3)
- [ ] VS Code + extensions installed
- [ ] Python 3.11 + venv + all dependencies
- [ ] TA-Lib compiled and installed
- [ ] Alpaca paper account created, API tested
- [ ] Databento API connectivity confirmed
- [ ] FRED API key obtained and tested
- [ ] Project structure + Git initialized
- [ ] .env file configured

### Phase 1: Data & Regime (Weeks 1-2)
- [ ] `databento_client.py` — fetches equities + options from Databento
- [ ] `market_data.py` — builds regime feature matrix
- [ ] `options_data.py` — fetches option chains
- [ ] `data_cache.py` — Parquet-based caching
- [ ] All data unit tests passing
- [ ] `hmm_detector.py` — 4-state HMM trained on 5 years
- [ ] Regime labels validated visually (notebook)
- [ ] Regime tests passing

### Phase 1.5: Microstructure (Week 2-3)
- [ ] SpotGamma subscription active ($299/mo)
- [ ] `spotgamma_integration.py` — data ingestion + gamma regime
- [ ] ORATS subscription active ($99/mo)
- [ ] `orats_client.py` — IV rank, surfaces, HV forecast
- [ ] `iv_environment.py` — IV environment classification
- [ ] Unusual Whales subscription active ($48/mo)
- [ ] `unusual_whales_client.py` — flow sentiment, sweeps
- [ ] `flow_sentiment.py` — flow direction + urgency
- [ ] `microstructure_orchestrator.py` — unified signal synthesis
- [ ] `event_calendar.py` — FOMC/CPI/earnings awareness
- [ ] All microstructure tests passing

### Phase 2: Allocation (Weeks 3-6)
- [ ] `factor_scorer.py` — 4 factors for 11 sectors
- [ ] `sector_rotator.py` — regime-specific ranking
- [ ] Sector rotation backtest shows improvement
- [ ] [Optional] LSTM+XGBoost trained

### Phase 3: Strategies (Weeks 6-9)
- [ ] 4 Bucket A strategies coded + tested
- [ ] 4 Bucket B strategies coded + tested
- [ ] All strategies receive unified microstructure + timing gating
- [ ] Individual strategy backtests passing

### Phase 4: Timing Indicators (Weeks 9-10)
- [ ] `ttm_squeeze.py` — squeeze detection + momentum
- [ ] `adx_volume_filter.py` — trend + volume confirmation
- [ ] `timing_orchestrator.py` — strategy-specific timing
- [ ] A/B backtest: +5-10% win rate improvement confirmed

### Phase 5: Risk (Weeks 9-10)
- [ ] `kelly_vix_sizing.py` — position sizing
- [ ] `portfolio_greeks.py` — Greeks limits enforced
- [ ] `drawdown_monitor.py` — circuit breakers working
- [ ] Risk unit tests all passing

### Phase 6: Backtesting (Weeks 10-11)
- [ ] Full system backtest: Sharpe 2.3-2.7
- [ ] Walk-forward validation: OOS within 20%
- [ ] Win rate: 72-80%
- [ ] Max DD: <35%
- [ ] Performance report generated

### Phase 7: Paper Trading (Weeks 12-16)
- [ ] `main.py` orchestrates all layers
- [ ] PostgreSQL database + schema created
- [ ] Dashboard live at localhost:8050
- [ ] Paper trading running 24/5
- [ ] Week 13: System stable, no crashes
- [ ] Week 14: Performance tracking accurate
- [ ] Week 15: Strategy mix validated
- [ ] Week 16: 4-week review passes criteria

### Phase 8: Production (Week 17+)
- [ ] Docker image built and tested locally
- [ ] AWS infrastructure deployed via Terraform
- [ ] Image pushed to ECR
- [ ] ECS service running
- [ ] CloudWatch alarms configured
- [ ] SNS alerts sending
- [ ] Live API keys in Secrets Manager
- [ ] Week 17: 10% capital deployed
- [ ] Week 20: 25% capital
- [ ] Month 2: 50% capital
- [ ] Month 4: 100% capital

---

## ESTIMATED TIME & COST

### Development Time
| Phase | Duration | Hours |
|-------|----------|-------|
| Phase 0: Setup | 3 days | 12-15 |
| Phase 1: Data + Regime | 2 weeks | 20-24 |
| Phase 1.5: Microstructure | 1 week | 10-12 |
| Phase 2: Allocation | 3 weeks | 24-30 |
| Phase 3: Strategies | 3 weeks | 36-45 |
| Phase 4: Timing | 2 weeks | 20-24 |
| Phase 5: Risk | 1 week | 8-10 |
| Phase 6: Backtesting | 2 weeks | 24-30 |
| Phase 7: Paper Setup | 1 week | 12-15 |
| Phase 8: Deployment | 1 week | 12-15 |
| **TOTAL** | **12 weeks** | **178-230 hours** |

### Monthly Operational Cost
| Item | Cost |
|------|------|
| SpotGamma | $299 |
| ORATS Delayed API | $99 |
| Unusual Whales | $48 |
| Databento | Already subscribed |
| AWS (ECS + RDS + S3) | $75 |
| Claude API (optional) | $20 |
| **TOTAL** | **~$541/month** |

### Minimum Capital
- Paper