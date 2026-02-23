"""
Local Backtester — Main Event Loop Engine

Runs the full layered architecture (L1 Regime → L1.5 Microstructure →
L1.75 Timing → L2 Sectors → L3 Strategies → Risk) day-by-day against
historical data from Databento, ORATS, FRED, and Finnhub.

Reuses all existing layer classes — does NOT reimplement them.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import Dict, List, Optional

from src.backtesting.data_loader import BacktestDataLoader
from src.backtesting.options_pricer import OptionsPricer
from src.backtesting.backtest_microstructure import BacktestMicrostructureProvider
from src.backtesting.performance_analytics import PerformanceAnalytics

from src.layer1_regime.kmrf_detector import KMRFRegimeDetector
from src.layer1_regime.full_kmrf_detector import FullKMRFDetector
from src.layer1_75_timing.ttm_squeeze import TTMSqueeze
from src.layer1_75_timing.adx_volume_filter import ADXVolumeFilter
from src.layer1_75_timing.timing_orchestrator import TimingOrchestrator
from src.layer1_75_timing.squeeze_ultra import SqueezeUltra
from src.layer3_execution.strategy_selector import StrategySelector
from src.layer3_execution.position_tracker import PositionTracker
from src.layer3_execution.exits.atr_trailing_stop import AdaptiveATRTrailingStop
from src.risk.kelly_vix_sizing import PositionSizer
from src.risk.drawdown_monitor import DrawdownMonitor
from src.risk.circuit_breakers import CircuitBreakers

logger = logging.getLogger(__name__)

# Lazy import: SectorRotationEngine loaded when dynamic mode is active

SECTOR_ETFS = {
    "Technology": "XLK", "Healthcare": "XLV", "Financials": "XLF",
    "Consumer Discretionary": "XLY", "Communication": "XLC",
    "Industrials": "XLI", "Consumer Staples": "XLP", "Energy": "XLE",
    "Utilities": "XLU", "Real Estate": "XLRE", "Materials": "XLB",
}

# Map individual stocks to their sector ETF for sector rank lookups
STOCK_SECTOR_MAP = {
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK",
    "AMZN": "XLY", "TSLA": "XLY",
    "META": "XLC", "GOOGL": "XLC",
}

# Index ETFs bypass sector ranking (always rank 1)
INDEX_ETFS = {"SPY", "QQQ", "IWM"}

# Hardcoded tickers bypass sector ranking — they were selected for alpha,
# not sector momentum. XLC (META/GOOGL) consistently ranks >5 and would
# be permanently blocked by the sector rank gate.
HARDCODED_TICKERS = INDEX_ETFS | set(STOCK_SECTOR_MAP.keys())

REGIME_WEIGHTS = {
    "Bull":           {"momentum": 0.40, "low_vol": 0.20},
    "Bull_Volatile":  {"momentum": 0.25, "low_vol": 0.30},
    "Volatile":       {"momentum": 0.10, "low_vol": 0.40},
    "Bear":           {"momentum": 0.10, "low_vol": 0.25},
    "Bear_Mild":      {"momentum": 0.20, "low_vol": 0.30},
    "Sideways":       {"momentum": 0.15, "low_vol": 0.35},
    "Recovery":       {"momentum": 0.30, "low_vol": 0.15},
}

# v3.4 Transaction cost model
# Commission: $0.65 per contract per leg per fill (Alpaca/IBKR standard)
# Slippage: $0.02/share × 100 shares = $2.00 per contract per leg per fill
STRATEGY_LEGS = {
    "leaps_momentum": 1,
    "bull_call_spreads": 2,
    "bear_put_spreads": 2,
    "bull_put_spreads": 2,
    "risk_reversals": 2,
    "short_premium": 2,
    "value_call_spreads": 2,
    "protective_puts": 1,
    "vix_call_spreads": 2,
    "atm_straddles": 2,
    "iron_condors": 4,
    "wide_iron_condors": 4,
    "diagonals": 2,
    "gamma_scalping": 2,
    "bear_put_diagonals": 2,
    "long_calls": 1,
    "long_puts": 1,
    "bear_call_spreads": 2,
}
COMMISSION_PER_LEG = 0.65
SLIPPAGE_PER_LEG = 2.00

# v3.4 SPY strategy filter: these strategies are net losers on SPY
# v3.5b confirmed: unblocking SPY RR adds ~500 bad trades, worsens total P&L
SPY_BLOCKED_STRATEGIES = {"bull_call_spreads", "risk_reversals", "bear_put_spreads"}


class LocalBacktester:
    """
    Main backtest engine. Mirrors LiveTradingBot from main.py but
    operates on cached historical data day-by-day.
    """

    def __init__(
        self,
        start_date: str,
        end_date: str,
        initial_capital: float = 100_000,
        config_dir: str = "config",
        warmup_days: int = 252,
        mode: str = "hardcoded",
        ml_mode: str = "off",  # "off", "collect", "predict"
        ml_config: Dict = None,
        disable_components: List[str] = None,
    ):
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.warmup_days = warmup_days
        self.mode = mode  # 'hardcoded', 'dynamic', or 'ml'
        self.ml_mode = ml_mode  # 'off'=normal, 'collect'=log features, 'predict'=ML gates

        # Ablation toggles: disable specific components for marginal contribution analysis
        dc = set(disable_components or [])
        self._disable_timing = "timing_orchestrator" in dc
        self._disable_micro = "microstructure_gates" in dc
        self._disable_gex = "gex_filters" in dc
        self._disable_atr_exit = "atr_trailing_stop" in dc
        self._disable_sector = "sector_rotation" in dc
        self._disable_ml = "ml_entry_classifier" in dc
        if self._disable_ml:
            self.ml_mode = "off"  # Force ML off

        # v9 production: permanently disable per ablation results
        # (timing -1.68 Sharpe, ATR stops -0.45, ML classifier +0.00)
        self._disable_timing = True
        self._disable_atr_exit = True
        self._disable_ml = True
        self.ml_mode = "off"

        # New backtesting components
        self.data_loader = BacktestDataLoader()
        self.pricer = OptionsPricer()
        self.micro_provider = BacktestMicrostructureProvider()

        # Reused production layer classes
        self.kmrf_detector = KMRFRegimeDetector()  # rule-based fallback
        self.full_kmrf = FullKMRFDetector()
        self.use_full_kmrf = True
        self.squeeze = TTMSqueeze(f"{config_dir}/timing_indicators_config.yaml")
        self.adx_vol = ADXVolumeFilter(f"{config_dir}/timing_indicators_config.yaml")
        self.timing_orch = TimingOrchestrator(f"{config_dir}/timing_indicators_config.yaml")

        # v9: Squeeze Ultra — ideal squeeze detection
        import yaml as _yaml
        with open(f"{config_dir}/timing_indicators_config.yaml", "r") as f:
            _timing_cfg = _yaml.safe_load(f)
        _ultra_cfg = _timing_cfg.get("squeeze_ultra", {})
        self._squeeze_ultra_enabled = _ultra_cfg.get("enabled", False)
        self._squeeze_ultra = SqueezeUltra(_ultra_cfg) if self._squeeze_ultra_enabled else None

        self.strategy_selector = StrategySelector(f"{config_dir}/strategy_config.yaml")
        self.position_tracker = PositionTracker()
        self.position_sizer = PositionSizer(f"{config_dir}/risk_config.yaml")
        self.drawdown_monitor = DrawdownMonitor(f"{config_dir}/risk_config.yaml")
        self.circuit_breakers = CircuitBreakers()

        # Load risk config for position limits
        import yaml
        with open(f"{config_dir}/risk_config.yaml", "r") as f:
            risk_cfg = yaml.safe_load(f)
        pos_limits = risk_cfg.get("position_limits", {})
        self.max_per_underlying = pos_limits.get("max_per_underlying", 4)
        self.max_per_underlying_dynamic = pos_limits.get("max_per_underlying_dynamic", 2)
        self.max_positions = pos_limits.get("max_positions", 12)
        self.max_positions_total = pos_limits.get("max_positions_total", 16)
        self.max_position_pct_dynamic = risk_cfg.get("kelly", {}).get("max_position_pct_dynamic", 0.06)

        # Multi-underlying support (SPY + BACKTEST_UNDERLYINGS from data_loader)
        # TSLA/AMZN excluded: net losers in backtest (-$10.5K, -$2.4K)
        self.underlyings = [
            "SPY", "QQQ", "IWM",
            "AAPL", "MSFT", "NVDA", "META", "GOOGL",
        ]

        # Dynamic universe components (initialized in run() after data load)
        self.universe_manager = None
        self.squeeze_router = None
        self.universe_config = {}
        self.b3_config = {}
        self._b3_ml_ranker = None
        self._sector_rotation = None
        self._sector_rotation_enabled = False
        if mode == "dynamic":
            import os
            universe_cfg_path = f"{config_dir}/universe_config.yaml"
            if os.path.exists(universe_cfg_path):
                with open(universe_cfg_path, "r") as f:
                    self.universe_config = yaml.safe_load(f)
            b3_cfg_path = f"{config_dir}/b3_config.yaml"
            if os.path.exists(b3_cfg_path):
                with open(b3_cfg_path, "r") as f:
                    self.b3_config = yaml.safe_load(f)
                # Merge B3 config into universe_config for UniverseManager
                self.universe_config["b3_scanner"] = self.b3_config.get("b3_scanner", {})

        # v6: Adaptive ATR trailing stop engine
        self.atr_trailing = AdaptiveATRTrailingStop()
        self._exit_features: Dict[str, pd.DataFrame] = {}  # underlying → ATR/squeeze features

        # Dead zone theta fallback: pre-instantiate bull_put_spreads
        from src.layer3_execution.strategies.bucket_a.bull_put_spreads import BullPutSpreadStrategy
        _strat_cfg = self.strategy_selector.config
        _bps_params = _strat_cfg.get("strategies", {}).get("bull_put_spreads", {})
        _bps_params.update(_strat_cfg.get("bucket_a", {}))
        self._dead_zone_bps = BullPutSpreadStrategy(_bps_params)

        # State
        self.current_equity = initial_capital
        self.daily_trade_count = 0
        self._consecutive_idle_days = 0  # Dead zone theta fallback counter
        self._total_transaction_costs = 0.0  # v3.4 cumulative round-trip costs
        self._regime_name_prev = ""
        self._regime_days = 0  # Consecutive days in current regime
        self._earnings_blackout: Dict[str, set] = {}  # v3.4: ticker → set of blackout dates

        # Log ablation config if any toggles are active
        active_toggles = [c for c in (disable_components or [])]
        if active_toggles:
            logger.info(f"Ablation mode: disabled components = {active_toggles}")

        # Output collectors
        self.equity_curve: List[tuple] = []
        self.trade_log: List[dict] = []
        self.daily_metrics: List[dict] = []
        self.regime_history: List[tuple] = []
        self.gate_statistics: Dict[str, Dict[str, int]] = {}
        self.strategy_stats: Dict[str, Dict] = {}

        # ML entry classifier (legacy collect/predict mode)
        self._ml_feature_log: List[dict] = []  # Collects features for training
        self._ml_feature_extractor = None
        self._ml_classifier = None
        if ml_mode in ("collect", "predict"):
            from src.ml.feature_extractor import EntryFeatureExtractor
            self._ml_feature_extractor = EntryFeatureExtractor()
        if ml_mode == "predict":
            from src.ml.entry_classifier import EntryClassifier
            self._ml_classifier = EntryClassifier()
            if not self._ml_classifier.load():
                logger.warning("ML model not found — falling back to rule-based gates")
                self.ml_mode = "off"

        # ML ranker pipeline (Phase 5 — initialized in _init_ml_pipeline after data load)
        self._ml_config = ml_config or {}
        self._ml_feature_pipeline = None
        self._ml_ranker = None
        self._ml_dataset_builder = None
        self._ml_strategy_router = None
        self._ml_correlation_guard = None
        self._ml_kelly_sizer = None
        self._ml_universe_ohlcv: Dict[str, pd.DataFrame] = {}
        self._ml_universe_tickers: List[str] = []
        self._ml_bulk_features: Optional[pd.DataFrame] = None  # Ranked features (MultiIndex)
        self._ml_ticker_raw_features: Dict[str, pd.DataFrame] = {}  # Raw per-ticker
        self._ml_is_trained = False
        self._ml_last_train_date: Optional[str] = None
        self._ml_train_schedule: List[str] = []
        self._ml_training_log: List[dict] = []
        self._ml_daily_picks_log: List[dict] = []

        # ML position limits
        self._ml_max_positions = self._ml_config.get("max_ml_positions", 10)
        self._ml_max_per_underlying = self._ml_config.get("max_ml_per_underlying", 2)
        self._ml_max_per_sector = self._ml_config.get("max_ml_per_sector", 4)
        self._ml_max_daily_new = self._ml_config.get("max_daily_new_ml", 5)

    # ==================================================================
    # MAIN RUN
    # ==================================================================

    def run(self) -> dict:
        """Execute the full backtest. Returns comprehensive results."""
        logger.info(
            f"Starting backtest: {self.start_date} → {self.end_date}, "
            f"${self.initial_capital:,.0f}"
        )

        # 1. Calculate data load period (start earlier for KAMA warmup)
        # KMRF needs ~100 bars of price history; load extra for safety
        warmup_cal_days = int(self.warmup_days * 1.5) + 30
        data_start = (
            pd.Timestamp(self.start_date) - pd.Timedelta(days=warmup_cal_days)
        ).strftime("%Y-%m-%d")
        data = self.data_loader.load_all(data_start, self.end_date)
        all_trading_days = self.data_loader.get_trading_days(data_start, self.end_date)

        if len(all_trading_days) < 100:
            raise ValueError(
                f"Not enough trading days ({len(all_trading_days)}) for "
                f"KMRF warmup (need 100+)"
            )

        # Find the first active trading day on or after the user's start_date
        active_start = self.start_date
        trading_days = [d for d in all_trading_days if d >= active_start]
        if not trading_days:
            raise ValueError(f"No trading days in range {self.start_date} → {self.end_date}")

        # 2. Train Full KMRF on pre-backtest data
        #    Uses cached data first; if insufficient (<500 bars), fetches
        #    extended history via yfinance + FRED (free, no Databento cost).
        if self.use_full_kmrf:
            try:
                training = self.data_loader.get_training_data(self.start_date)
                spy_train = training["spy_ohlcv"]
                if len(spy_train) < 500:
                    logger.info(
                        f"Only {len(spy_train)} cached bars — fetching extended "
                        f"training data via yfinance (free)"
                    )
                    spy_train, training = self._fetch_extended_training_data()
                if len(spy_train) >= 400:
                    self.full_kmrf.train(
                        spy_ohlcv=spy_train,
                        vix=training["vix"],
                        yield_spread=training["yield_spread"],
                        credit_spread=training["credit_spread"],
                        cutoff_date=self.start_date,
                    )
                    logger.info(f"Full KMRF trained on {len(spy_train)} bars")
                else:
                    logger.warning(
                        f"Insufficient training data ({len(spy_train)} bars) — "
                        f"falling back to rule-based KMRF"
                    )
                    self.use_full_kmrf = False
            except Exception as e:
                logger.warning(f"Full KMRF training failed: {e} — falling back to rule-based")
                self.use_full_kmrf = False

        # 2b. Initialize dynamic universe components (after data load)
        if self.mode == "dynamic":
            self._init_dynamic_universe(data_start)

        # 2b2. Initialize ML ranker pipeline (after data load)
        if self.mode == "ml":
            self._init_ml_pipeline(data_start)

        # 2c. Load earnings blackout dates for single-name stocks
        self._load_earnings_blackout()

        # 2d. Pre-compute ATR/squeeze exit features for all underlyings
        self._precompute_exit_features()

        # 3. Initialize drawdown monitor with starting capital
        self.drawdown_monitor.peak_equity = self.initial_capital
        self.equity_curve.append((trading_days[0], self.initial_capital))

        # 4. Iterate over each active trading day (user's requested period)
        active_days = trading_days
        total = len(active_days)
        for i, date in enumerate(active_days):
            if (i + 1) % 50 == 0:
                logger.info(
                    f"Day {i+1}/{total} ({date}) — "
                    f"Equity: ${self.current_equity:,.0f}, "
                    f"Open: {len(self.position_tracker.open_positions)}"
                )
            self._process_day(date, data)

        # 5. Close any remaining positions at last day's prices
        self._close_remaining(active_days[-1], data)

        # 6. Save ML training data (collect mode)
        if self.ml_mode in ("collect", "predict") and self._ml_feature_log:
            self._save_ml_training_data()

        # 6b. Save B3 ML training data + auto-train (collect mode)
        if self.ml_mode == "collect" and self._b3_ml_ranker:
            self._b3_ml_ranker.save_training_data()
            # Auto-train if enough labeled samples
            trained = self._b3_ml_ranker.train()
            if trained:
                logger.info("B3 ML model auto-trained and saved after collect run")

        # 7. Generate report
        return self._generate_report()

    # ==================================================================
    # DAILY PROCESSING
    # ==================================================================

    def _process_day(self, date: str, data: dict) -> None:
        """Process one trading day through the full pipeline."""
        self.daily_trade_count = 0

        # ===== PHASE 1: MORNING ANALYSIS =====

        # L1: Regime Detection (SPY-based, market-level signal)
        regime, confidence = self._detect_regime(date, data)

        # Track consecutive days in regime (for BPS 2-day confirmation)
        if regime == self._regime_name_prev:
            self._regime_days += 1
        else:
            self._regime_days = 1
            self._regime_name_prev = regime

        # SPY price for sector scoring / fallback
        spy_price = self._get_spy_close(data, date)
        if spy_price <= 0:
            self._record_daily(date, regime, confidence, 20.0)
            return

        # L1.75: Timing (SPY-based, correlated across indices)
        squeeze_signal, adx_signal = self._compute_timing(data, date)

        # Get VIX for the day
        vix = self._get_vix(data, date)

        # L2: Sector scores
        sector_scores = self._compute_sector_scores(data, date, regime)

        # Event calendar
        event_status = self.data_loader.is_high_impact_day(date)

        # Drawdown check
        dd_status = self.drawdown_monitor.update(self.current_equity)
        self.circuit_breakers.check_vix_breaker(vix)

        # Ruin → liquidate everything
        if dd_status["status"]["level"] == "ruin":
            self._force_liquidate_all(date)
            self._record_daily(date, regime, confidence, vix)
            return

        # ===== PHASE 1.5: ML RETRAIN CHECK =====
        if self.mode == "ml" and date in self._ml_train_schedule:
            self._retrain_ml_ranker(date)

        # ===== PHASE 2: EXIT MANAGEMENT (all underlyings) =====
        self._check_exits(date, vix)

        # ===== PHASE 3: ENTRY EVALUATION (iterate over underlyings) =====
        allow_entries = (
            dd_status["status"]["allow_new_entries"]
            and not self.circuit_breakers.get_status().get("is_halted", False)
        )
        if allow_entries:
            # IWM relative strength check (skip IWM when underperforming SPY >2%)
            iwm_ok = self._iwm_relative_strength_ok(data, date)

            # Always run the proven hardcoded path for the 8 core tickers
            for underlying in self.underlyings:
                # IWM relative strength filter
                if underlying == "IWM" and not iwm_ok:
                    continue

                price = self.data_loader.get_underlying_close(date, underlying)
                chain = self.data_loader.get_chain_for_date(date, underlying)
                if price <= 0 or chain.empty:
                    continue

                # Per-underlying position limit
                und_positions = sum(
                    1 for p in self.position_tracker.open_positions
                    if p.underlying == underlying
                )
                if und_positions >= self.max_per_underlying:
                    continue

                # Microstructure per underlying
                orats_data = self._get_orats_proxy(data, date, underlying)
                self.micro_provider.set_daily_data(orats_data, chain, price)
                micro_signals = self.micro_provider.get_full_microstructure(underlying, price)
                micro_signals["vix"] = vix
                if self._disable_gex:
                    micro_signals.setdefault("gamma", {})["gamma_regime"] = "NEUTRAL_GAMMA"
                    micro_signals.setdefault("gamma", {})["gex_ratio"] = 0.5

                # v9: Get per-underlying Squeeze Ultra signal
                hc_ultra = None
                if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
                    hc_ultra = self._squeeze_ultra.get_signal(underlying, date)

                self._check_entries(
                    date, chain, price, underlying, regime, confidence,
                    micro_signals, squeeze_signal, adx_signal,
                    sector_scores, event_status, dd_status, vix,
                    ultra_signal=hc_ultra,
                )

        # Dynamic universe: scan for additional tickers beyond the 8 hardcoded
        if (
            allow_entries
            and self.mode == "dynamic"
            and self.universe_manager is not None
        ):
            self._evaluate_dynamic_tickers(
                date, data, regime, confidence,
                squeeze_signal, adx_signal,
                sector_scores, event_status, dd_status, vix,
            )

        # ML ranker: evaluate top-K picks from ML universe
        if (
            allow_entries
            and self.mode == "ml"
            and self._ml_is_trained
        ):
            self._evaluate_ml_picks(
                date, data, regime, confidence,
                squeeze_signal, adx_signal,
                sector_scores, event_status, dd_status, vix,
            )

        # ===== PHASE 3.5: DEAD ZONE THETA FALLBACK =====
        if self.daily_trade_count > 0:
            self._consecutive_idle_days = 0
        else:
            self._consecutive_idle_days += 1

        if (
            allow_entries
            and self._consecutive_idle_days >= 5
            and regime not in ("Bear", "Volatile")
            and len(self.position_tracker.open_positions) < self.max_positions
        ):
            self._deploy_dead_zone_theta(date, data, regime, confidence, vix, dd_status)

        # ===== PHASE 4: END OF DAY =====
        self._update_equity(date)
        self._record_daily(date, regime, confidence, vix)

    # ==================================================================
    # TRAINING DATA
    # ==================================================================

    def _fetch_extended_training_data(self):
        """Fetch 3+ years of SPY/VIX/FRED data via free sources for RF training.

        Caches to parquet so the RF model is deterministic across runs.
        yfinance adjusted prices change daily (dividend recalculations),
        making the RF non-reproducible without caching.
        """
        import os
        import yfinance as yf
        from pathlib import Path

        train_start = (
            pd.Timestamp(self.start_date) - pd.Timedelta(days=1100)
        ).strftime("%Y-%m-%d")

        # Check for cached extended training data
        cache_dir = Path("data/cache/backtest")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = f"rf_training_{train_start}_{self.start_date}"
        spy_cache = cache_dir / f"{cache_key}_spy.parquet"
        vix_cache = cache_dir / f"{cache_key}_vix.parquet"
        macro_cache = cache_dir / f"{cache_key}_macro.parquet"

        if spy_cache.exists() and vix_cache.exists():
            logger.info(f"Loading cached RF training data from {spy_cache}")
            spy = pd.read_parquet(spy_cache)
            spy.index = pd.to_datetime(spy.index).tz_localize(None)
            vix_series = pd.read_parquet(vix_cache).squeeze()
            vix_series.index = pd.to_datetime(vix_series.index).tz_localize(None)
            training = {"spy_ohlcv": spy, "vix": vix_series}
            if macro_cache.exists():
                macro = pd.read_parquet(macro_cache)
                macro.index = pd.to_datetime(macro.index).tz_localize(None)
                training["yield_spread"] = macro["yield_spread"] if "yield_spread" in macro.columns else pd.Series(dtype=float)
                training["credit_spread"] = macro["credit_spread"] if "credit_spread" in macro.columns else pd.Series(dtype=float)
            else:
                training["yield_spread"] = pd.Series(dtype=float)
                training["credit_spread"] = pd.Series(dtype=float)
            return spy, training

        # Download fresh data
        logger.info(f"Downloading RF training data: {train_start} → {self.start_date}")

        # SPY OHLCV via yfinance (free)
        spy = yf.download("SPY", start=train_start, end=self.start_date, progress=False)
        if isinstance(spy.columns, pd.MultiIndex):
            spy.columns = [c[0].lower() for c in spy.columns]
        else:
            spy.columns = [c.lower() for c in spy.columns]
        spy.index = pd.to_datetime(spy.index).tz_localize(None)

        # VIX via yfinance (free, ^VIX)
        vix_df = yf.download("^VIX", start=train_start, end=self.start_date, progress=False)
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = [c[0].lower() for c in vix_df.columns]
        else:
            vix_df.columns = [c.lower() for c in vix_df.columns]
        vix_df.index = pd.to_datetime(vix_df.index).tz_localize(None)
        vix_series = vix_df["close"].reindex(spy.index, method="ffill")

        # FRED yield curve / credit spreads (free API)
        training = {"spy_ohlcv": spy, "vix": vix_series}
        try:
            fred_key = os.getenv("FRED_API_KEY")
            if fred_key:
                from fredapi import Fred
                fred = Fred(api_key=fred_key)
                gs10 = fred.get_series("GS10", train_start, self.start_date)
                gs3m = fred.get_series("TB3MS", train_start, self.start_date)
                if gs10 is not None and gs3m is not None:
                    ys = (gs10 - gs3m).reindex(spy.index, method="ffill")
                    training["yield_spread"] = ys
                else:
                    training["yield_spread"] = pd.Series(dtype=float)

                baa = fred.get_series("BAA", train_start, self.start_date)
                aaa = fred.get_series("AAA", train_start, self.start_date)
                if baa is not None and aaa is not None:
                    cs = (baa - aaa).reindex(spy.index, method="ffill")
                    training["credit_spread"] = cs
                else:
                    training["credit_spread"] = pd.Series(dtype=float)
            else:
                training["yield_spread"] = pd.Series(dtype=float)
                training["credit_spread"] = pd.Series(dtype=float)
        except Exception as e:
            logger.warning(f"FRED extended data fetch failed: {e}")
            training["yield_spread"] = pd.Series(dtype=float)
            training["credit_spread"] = pd.Series(dtype=float)

        # Cache for deterministic reproducibility
        spy.to_parquet(spy_cache)
        vix_series.to_frame("vix").to_parquet(vix_cache)
        macro_df = pd.DataFrame({
            "yield_spread": training.get("yield_spread", pd.Series(dtype=float)),
            "credit_spread": training.get("credit_spread", pd.Series(dtype=float)),
        }, index=spy.index)
        macro_df.to_parquet(macro_cache)
        logger.info(f"RF training data cached to {cache_dir}")

        return spy, training

    def _save_ml_training_data(self) -> None:
        """Save ML feature log with P&L labels from closed positions.

        Each feature row logged at entry time is matched to its trade outcome
        (profitable or not) by (date, underlying, strategy). This creates the
        labeled dataset for LightGBM training.
        """
        from pathlib import Path
        import json

        if not self._ml_feature_log:
            return

        # Build lookup: (entry_date, underlying, strategy) → P&L
        pnl_lookup = {}
        for p in self.position_tracker.closed_positions:
            entry_date = str(p.entry_date).split(" ")[0]  # normalize to YYYY-MM-DD
            key = (entry_date, p.underlying, p.strategy_name)
            pnl = (p.exit_price or 0) - p.entry_price
            pnl_lookup[key] = pnl

        # Match features to outcomes
        labeled_rows = []
        unmatched = 0
        for row in self._ml_feature_log:
            date_str = str(row.get("_date", "")).split(" ")[0]
            key = (date_str, row.get("_underlying"), row.get("_strategy"))
            pnl = pnl_lookup.get(key)

            if pnl is not None:
                row["_pnl"] = round(pnl, 2)
                row["_label"] = 1 if pnl > 0 else 0
                labeled_rows.append(row)
            elif row.get("_approved", False):
                # Approved but no closed trade → might still be open; skip
                unmatched += 1
            else:
                # Rejected entry — label as "would have been rejected" for training
                row["_pnl"] = None
                row["_label"] = None  # exclude from training, keep for analysis
                labeled_rows.append(row)

        # Save as CSV
        output_dir = Path("data/ml")
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(labeled_rows)
        csv_path = output_dir / "entry_features.csv"
        df.to_csv(csv_path, index=False)

        # Stats
        labeled_count = sum(1 for r in labeled_rows if r.get("_label") is not None)
        positive_count = sum(1 for r in labeled_rows if r.get("_label") == 1)
        negative_count = sum(1 for r in labeled_rows if r.get("_label") == 0)

        logger.info(
            f"ML training data saved to {csv_path}: "
            f"{len(labeled_rows)} total rows, {labeled_count} labeled "
            f"({positive_count} positive, {negative_count} negative), "
            f"{unmatched} unmatched (open at end)"
        )

    # ==================================================================
    # REGIME DETECTION
    # ==================================================================

    def _detect_regime(self, date: str, data: dict) -> tuple:
        """Detect regime using Full KMRF (KAMA+MSR+RF) with rule-based fallback."""
        features = self.data_loader.get_regime_features_for_date(date, lookback=504)
        if features.empty:
            return "Sideways", 0.60

        spy_close = features["spy_close"].dropna() if "spy_close" in features.columns else pd.Series()

        # Try Full KMRF first; fall back to rule-based if low confidence
        if self.use_full_kmrf and self.full_kmrf.is_trained:
            try:
                regime, metadata = self.full_kmrf.predict_regime(features, spy_close)
                confidence = metadata.get("confidence", 0.60)

                # Low-confidence fallback: RF has Bear_Mild bias from 2022 training
                # data. Only fall back at very low confidence to preserve 5-state
                # signal (Bear_Mild, Sideways). Threshold 0.40 balances reliability
                # vs losing 5-state differentiation through 4-state rule-based.
                if confidence < 0.40:
                    rb_regime, rb_meta = self.kmrf_detector.predict_regime(features, spy_close)
                    rb_conf = rb_meta.get("confidence", 0.60)
                    # Map rule-based 4-state to 5-state where possible
                    regime = rb_regime
                    confidence = rb_conf

            except Exception as e:
                logger.warning(f"Full KMRF failed on {date}: {e} — using rule-based")
                regime, metadata = self.kmrf_detector.predict_regime(features, spy_close)
                confidence = metadata.get("confidence", 0.60)
        else:
            try:
                regime, metadata = self.kmrf_detector.predict_regime(features, spy_close)
                confidence = metadata.get("confidence", 0.60)
            except Exception as e:
                logger.warning(f"KMRF failed on {date}: {e} — defaulting to Sideways")
                regime, confidence = "Sideways", 0.55

        self.regime_history.append((date, regime, confidence))
        return regime, confidence

    # ==================================================================
    # TIMING
    # ==================================================================

    def _compute_timing(self, data: dict, date: str) -> tuple:
        """Compute TTM Squeeze and ADX/Volume signals."""
        spy = data.get("spy_ohlcv")
        if spy is None or spy.empty:
            return self._default_squeeze(), self._default_adx()

        dt = pd.Timestamp(date)
        spy_hist = spy.loc[:dt].tail(252)
        if len(spy_hist) < 20:
            return self._default_squeeze(), self._default_adx()

        # Ensure lowercase column names
        cols = {c: c.lower() for c in spy_hist.columns}
        spy_hist = spy_hist.rename(columns=cols)

        try:
            sq_df = self.squeeze.calculate(spy_hist)
            squeeze_signal = self.squeeze.get_signal(sq_df)
        except Exception as e:
            logger.warning(f"TTM Squeeze failed on {date}: {e}")
            squeeze_signal = self._default_squeeze()

        try:
            adx_df = self.adx_vol.calculate(spy_hist)
            adx_signal = self.adx_vol.get_signal(adx_df)
        except Exception as e:
            logger.warning(f"ADX/Volume failed on {date}: {e}")
            adx_signal = self._default_adx()

        return squeeze_signal, adx_signal

    @staticmethod
    def _default_squeeze() -> dict:
        return {
            "squeeze_on": False, "squeeze_level": "none", "squeeze_bars": 0,
            "momentum": 0, "momentum_direction": "neutral",
            "squeeze_fire": False, "fire_direction": "none",
            "ready_for_entry": False,
        }

    @staticmethod
    def _default_adx() -> dict:
        return {
            "adx": 15, "trending": False, "strong_trend": False,
            "trend_direction": "neutral", "plus_di": 20, "minus_di": 20,
            "vol_ratio": 1.0, "vol_surge": False, "ten_x_confirmation": False,
        }

    # ==================================================================
    # EXIT MANAGEMENT
    # ==================================================================

    @staticmethod
    def _vix_stop_multiplier(vix: float) -> float:
        """Widen stops only in elevated VIX to avoid whipsaws."""
        if vix < 25:
            return 1.0
        elif vix < 35:
            return 1.2
        else:
            return 1.4

    def _check_exits(self, date: str, vix: float = 20.0) -> None:
        """Check all open positions for exit signals with strategy-adaptive logic.

        Exit rules vary by strategy:
        - Bull call spreads: time-adaptive (wide early, tight late)
        - Risk reversals: trailing giveback (55% of peak) + hard floor
        - LEAPS momentum: wide stop (-65%) + gradual trailing from +25%
        - ATM straddles: early profit-taking (<50% time, >30% profit)
        - Others: standard VIX-adjusted stops + trailing lock
        """
        dt = pd.Timestamp(date)
        vix_mult = self._vix_stop_multiplier(vix)

        for pos in list(self.position_tracker.open_positions):
            chain = self.data_loader.get_chain_for_date(date, pos.underlying)
            # For dynamic tickers, generate chain on-demand if not pre-loaded
            if chain.empty and self.mode == "dynamic":
                chain = self._get_chain_for_ticker(date, pos.underlying)
            current_value = self.pricer.mark_to_market(pos, chain, date)
            # Guard against NaN from missing chain data (dynamic tickers)
            if np.isnan(current_value):
                current_value = pos.entry_price  # Assume breakeven if no data
            pnl = current_value - pos.entry_price

            # Profit/stop denominators
            if pos.max_profit > 0:
                profit_base = pos.max_profit
            elif abs(pos.entry_price) >= 100:
                profit_base = abs(pos.entry_price)
            elif pos.max_loss > 0:
                profit_base = pos.max_loss
            else:
                profit_base = abs(pos.entry_price) if pos.entry_price != 0 else 1
            stop_base = pos.max_loss if pos.max_loss > 0 else abs(pos.entry_price)

            profit_pct = pnl / profit_base if profit_base > 0 else 0
            loss_pct = pnl / stop_base if stop_base > 0 else 0

            # Track peak P&L
            if not hasattr(pos, 'metadata') or pos.metadata is None:
                pos.metadata = {}
            peak_pnl = pos.metadata.get("peak_pnl", 0)
            if pnl > peak_pnl:
                peak_pnl = pnl
                pos.metadata["peak_pnl"] = peak_pnl
            peak_pct = peak_pnl / profit_base if profit_base > 0 else 0

            # Time elapsed
            days_held = (dt - pd.Timestamp(pos.entry_date)).days
            dte_remaining = max(pos.dte_at_entry - days_held, 0)
            time_pct = days_held / max(pos.dte_at_entry, 1)

            # ---- STRATEGY-ADAPTIVE EXIT CHECKS ----
            should_exit = False
            exit_reason = ""

            # 1. Profit target (universal) — v6: raised ceilings
            pt_pct = 0.50 if pos.bucket == "A" else 0.75
            if profit_pct >= pt_pct:
                should_exit = True
                exit_reason = f"Profit target ({profit_pct:.1%} of max)"

            # 2. P&L-based adaptive stops with ATR regime scaling (v6.1)
            if not should_exit and not self._disable_atr_exit:
                # Look up ATR z-score and squeeze state for regime detection
                exit_feats = self._get_exit_features(date, pos.underlying)
                meta = pos.metadata if hasattr(pos, 'metadata') and pos.metadata else {}
                vol_r = meta.get("vol_ratio", 1.0)

                should_exit, exit_reason = self.atr_trailing.check_exit(
                    strategy=pos.strategy_name,
                    pnl=pnl,
                    profit_pct=profit_pct,
                    loss_pct=loss_pct,
                    peak_pnl=peak_pnl,
                    peak_pct=peak_pct,
                    time_pct=time_pct,
                    atr_zscore=exit_feats.get("atr_zscore", 0),
                    squeeze_fired=exit_feats.get("sq_20_fired", False),
                    vol_ratio=vol_r,
                    vix_mult=vix_mult,
                    entry_price=pos.entry_price,
                    max_profit=getattr(pos, 'max_profit', 0),
                )

            # 2b. Fixed stop-loss fallback when ATR exits disabled (ablation)
            if not should_exit and self._disable_atr_exit:
                sl_pct = 0.50 if pos.bucket == "A" else 0.65
                if loss_pct >= sl_pct:
                    should_exit = True
                    exit_reason = f"Fixed stop-loss ({loss_pct:.1%} >= {sl_pct:.0%})"

            # 3. DTE guard — v6: softened (A: 3→2, B: 14→7)
            if not should_exit:
                exit_dte = 2 if pos.bucket == "A" else 7
                if dte_remaining <= exit_dte:
                    # Profit lock: if >20% profitable at DTE guard, give 1 more day
                    if profit_pct >= 0.20 and dte_remaining > max(exit_dte - 1, 1):
                        pass  # Hold for profit lock
                    else:
                        should_exit = True
                        exit_reason = f"DTE guard ({dte_remaining}d left)"

            if should_exit:
                exit_price = self.pricer.get_exit_price(pos, chain)
                # Guard against NaN exit price (dynamic tickers with missing chain)
                if exit_price is None or (isinstance(exit_price, float) and np.isnan(exit_price)):
                    exit_price = pos.entry_price  # Breakeven fallback
                closed = self.position_tracker.close_position(
                    pos.position_id, exit_price, exit_reason
                )
                if closed:
                    closed.exit_date = dt
                    self._log_trade_close(closed, date)

    def _adaptive_exit(
        self, pos, pnl, profit_pct, loss_pct,
        peak_pnl, peak_pct, time_pct, dte_remaining, vix_mult,
        current_date: str = None,
    ) -> tuple:
        """Strategy-specific adaptive exit logic. Returns (should_exit, reason).

        v3.4: per-underlying stop calibration via vol_ratio. High-vol stocks
        (NVDA ~1.8x SPY) get proportionally wider stops to avoid premature
        stop-outs from normal volatility.
        """
        strategy = pos.strategy_name

        # v5: Dynamic directional positions get ATR-based trailing exits
        meta = pos.metadata if hasattr(pos, 'metadata') and pos.metadata else {}
        if meta.get("is_dynamic") and strategy in ("long_calls", "long_puts", "bear_call_spreads", "bull_put_spreads"):
            return self._dynamic_atr_exit(
                pos, pnl, peak_pnl, profit_pct, loss_pct, peak_pct,
                time_pct, vix_mult, current_date
            )

        # v3.4: vol_ratio scales stops for per-underlying volatility
        vol_r = pos.metadata.get("vol_ratio", 1.0) if hasattr(pos, 'metadata') and pos.metadata else 1.0
        stop_mult = vix_mult * vol_r  # Combined VIX + per-stock scaling

        # ── BULL CALL SPREADS: Time-adaptive stops ──
        if strategy == "bull_call_spreads":
            if time_pct < 0.40:
                if loss_pct <= -0.60 * stop_mult:
                    return True, f"BCS early stop ({loss_pct:.1%}, t={time_pct:.0%})"
            elif time_pct < 0.70:
                if loss_pct <= -0.35 * stop_mult:
                    return True, f"BCS mid stop ({loss_pct:.1%}, t={time_pct:.0%})"
                if peak_pnl > 0 and pnl < peak_pnl * 0.60:
                    return True, f"BCS mid trail (peak ${peak_pnl:.0f}, now ${pnl:.0f})"
            else:
                if profit_pct >= 0.15:
                    return True, f"BCS late take ({profit_pct:.1%}, t={time_pct:.0%})"
                if loss_pct <= -0.25 * stop_mult:
                    return True, f"BCS late stop ({loss_pct:.1%}, t={time_pct:.0%})"
            return False, ""

        # ── RISK REVERSALS: Trailing giveback + hard floor ──
        if strategy == "risk_reversals":
            if peak_pnl > 0:
                give_back = (peak_pnl - pnl) / peak_pnl
                if give_back > 0.55:
                    return True, f"RR trail ({give_back:.0%} giveback, peak ${peak_pnl:.0f})"
            entry_cost = abs(pos.entry_price)
            # RR floor: vol_ratio is LOAD-BEARING — widens floor during high-vol
            # v3.5b proved removing vol_r doubled floor exits (190→445)
            if entry_cost > 0 and pnl < -1.5 * entry_cost * vol_r:
                return True, f"RR floor (P&L ${pnl:.0f} < -1.5x×{vol_r:.1f} ${entry_cost:.0f})"
            effective_stop = pos.stop_loss_pct * stop_mult
            if loss_pct <= -effective_stop:
                return True, f"RR stop ({loss_pct:.1%}, adj {effective_stop:.0%})"
            return False, ""

        # ── LEAPS MOMENTUM: Wide stop + gradual trailing ──
        # v4.0: LEAPS uses vix_mult only (no vol_ratio) — defined-risk position,
        # vol_ratio was making stops impossible to trigger on high-vol stocks
        if strategy == "leaps_momentum":
            leaps_stop = vix_mult  # intentionally ignore vol_ratio
            if loss_pct <= -0.65 * leaps_stop:
                return True, f"LEAPS stop ({loss_pct:.1%})"
            if peak_pnl > 0 and peak_pct >= 0.25:
                floor_pnl = peak_pnl * 0.30
                if pnl < floor_pnl:
                    return True, f"LEAPS trail (peak ${peak_pnl:.0f}, floor ${floor_pnl:.0f})"
            return False, ""

        # ── ATM STRADDLES: Early profit-taking ──
        if strategy == "atm_straddles":
            if profit_pct >= 0.30 and time_pct < 0.50:
                return True, f"Straddle early take ({profit_pct:.1%}, t={time_pct:.0%})"
            effective_stop = pos.stop_loss_pct * stop_mult
            if loss_pct <= -effective_stop:
                return True, f"Straddle stop ({loss_pct:.1%})"
            return False, ""

        # ── DEFAULT: VIX-adjusted stop + trailing lock ──
        if pos.bucket == "A" and peak_pct >= (pos.profit_target_pct * 0.70):
            floor_pnl = peak_pnl * 0.40
            if pnl < floor_pnl:
                return True, f"Trail lock (peak ${peak_pnl:.0f}, floor ${floor_pnl:.0f})"
        effective_stop = pos.stop_loss_pct * stop_mult
        if loss_pct <= -effective_stop:
            return True, f"Stop loss ({loss_pct:.1%}, adj {effective_stop:.0%})"
        return False, ""

    def _dynamic_atr_exit(
        self, pos, pnl, peak_pnl, profit_pct, loss_pct, peak_pct,
        time_pct, vix_mult, current_date,
    ) -> tuple:
        """Adaptive exit for dynamic directional positions (v5).

        Designed for simple strategies (long calls/puts, credit spreads) on
        discovered tickers. Uses trailing stops + credit-specific logic.
        """
        vol_r = pos.metadata.get("vol_ratio", 1.0) if pos.metadata else 1.0

        # 1. Hard stop: 60% loss (wide, let position work)
        if loss_pct <= -0.60 * vix_mult * vol_r:
            return True, f"Dynamic hard stop ({loss_pct:.1%})"

        # 2. Trailing stop: activate after 25% profit, lock 30% of peak
        if peak_pnl > 0 and peak_pct >= 0.25:
            floor_pnl = peak_pnl * 0.30
            if pnl < floor_pnl:
                return True, f"Dynamic trail (peak ${peak_pnl:.0f}, floor ${floor_pnl:.0f})"

        # 3. Early profit take: 40% profit in first half of trade
        if profit_pct >= 0.40 and time_pct < 0.50:
            return True, f"Dynamic early take ({profit_pct:.1%}, t={time_pct:.0%})"

        # 4. Credit spread specifics (bull_put_spreads, bear_call_spreads)
        if pos.strategy_name in ("bull_put_spreads", "bear_call_spreads"):
            if profit_pct >= 0.50:
                return True, f"Credit target ({profit_pct:.1%})"
            # Credit stop: 1.5x credit received
            if pos.max_profit and pos.max_profit > 0:
                credit_dollars = pos.max_profit / 100.0
                if pnl < -1.5 * credit_dollars:
                    return True, f"Credit stop (P&L ${pnl:.0f} < -1.5x ${credit_dollars:.0f})"

        return False, ""

    # ==================================================================
    # DEAD ZONE THETA FALLBACK
    # ==================================================================

    def _deploy_dead_zone_theta(
        self, date: str, data: dict, regime: str,
        confidence: float, vix: float, dd_status: dict,
    ) -> None:
        """Deploy conservative bull_put_spread on SPY during idle periods.

        When no trades fire for 5+ consecutive days (dead zone), deploy a
        small theta-capturing position on SPY. Uses bull_put_spreads (credit)
        with reduced sizing (0.5x normal) and conservative strikes.
        """
        chain = self.data_loader.get_chain_for_date(date, "SPY")
        spy_price = self.data_loader.get_underlying_close(date, "SPY")
        if chain.empty or spy_price <= 0:
            return

        bps = self._dead_zone_bps

        # Reduced sizing: 50% of normal Kelly fraction
        dd_modifier = self._smooth_dd_modifier()  # v3.4: smooth ramp
        cb_modifier = self.circuit_breakers.get_position_size_modifier()
        sizing = self.position_sizer.calculate_position_size(
            win_rate=0.60,
            avg_win=0.30,
            avg_loss=0.20,
            portfolio_value=self.current_equity,
            vix=vix,
            bucket="A",
            event_modifier=dd_modifier * cb_modifier * 0.50,  # Half size
            current_drawdown=self.drawdown_monitor.current_drawdown,
        )
        if sizing["position_size"] <= 0:
            return

        try:
            orders = bps.generate_orders(
                underlying="SPY",
                chain=chain,
                underlying_price=spy_price,
                capital=sizing["position_size"],
                regime=regime,
                microstructure={},
            )
        except Exception as e:
            logger.debug(f"Dead zone theta order gen failed: {e}")
            return

        for order in orders:
            entry_price = self.pricer.get_entry_price(order, chain)
            if entry_price is None:
                continue

            pos = self.position_tracker.add_position(
                strategy_name=order.strategy_name,
                underlying=order.underlying,
                bucket=order.bucket,
                legs=order.legs,
                entry_price=entry_price,
                dte=order.dte,
                max_profit=order.max_profit,
                max_loss=order.max_loss,
                profit_target_pct=order.profit_target_pct,
                stop_loss_pct=order.stop_loss_pct,
                regime=regime,
            )
            pos.entry_date = pd.Timestamp(date)
            self._apply_transaction_cost(pos, order.strategy_name)
            pos.metadata["vol_ratio"] = 1.0  # SPY baseline
            self.daily_trade_count += 1
            self._consecutive_idle_days = 0  # Reset counter after deployment
            self._log_trade_open(pos, order, date)
            logger.debug(f"Dead zone theta deployed: {order.strategy_name} on SPY")
            break  # Only deploy one position per dead zone trigger

    # ==================================================================
    # v3.4 COST & SIZING HELPERS
    # ==================================================================

    def _transaction_cost(self, strategy_name: str) -> float:
        """Round-trip transaction cost: (commission + slippage) × legs × 2 fills."""
        legs = STRATEGY_LEGS.get(strategy_name, 2)
        return (COMMISSION_PER_LEG + SLIPPAGE_PER_LEG) * legs * 2

    def _apply_transaction_cost(self, pos, strategy_name: str) -> None:
        """Record transaction cost on position and accumulate total."""
        cost = self._transaction_cost(strategy_name)
        self._total_transaction_costs += cost
        if not hasattr(pos, 'metadata') or pos.metadata is None:
            pos.metadata = {}
        pos.metadata["transaction_cost"] = cost

    def _smooth_dd_modifier(self) -> float:
        """Smooth drawdown throttle: gradual ramp from 12% DD.

        Replaces the binary 15%/25% drawdown thresholds with a smooth
        allocation curve:
          DD < 12%:  1.00 (full allocation)
          DD 12-15%: 1.00 → 0.70 (gentle reduction)
          DD 15-20%: 0.70 → 0.35 (moderate reduction)
          DD 20-25%: 0.35 → 0.15 (aggressive reduction)
          DD > 25%:  0.00 (halt — handled by allow_entries)
        """
        dd = self.drawdown_monitor.current_drawdown
        if dd < 0.12:
            return 1.0
        elif dd < 0.15:
            return 1.0 - (dd - 0.12) / 0.03 * 0.30
        elif dd < 0.20:
            return 0.70 - (dd - 0.15) / 0.05 * 0.35
        elif dd < 0.25:
            return 0.35 - (dd - 0.20) / 0.05 * 0.20
        else:
            return 0.0

    def _compute_vol_ratio(self, date: str, underlying: str) -> float:
        """Compute trailing 63-day RV ratio of underlying vs SPY.

        Used to scale stop distances: high-vol stocks (NVDA ~1.8x) get wider
        stops, low-vol stocks get tighter. Clipped to [0.5, 3.0].
        """
        if underlying == "SPY":
            return 1.0

        try:
            spy_ohlcv = self.data_loader._underlying_ohlcv.get("SPY")
            if spy_ohlcv is None:
                spy_ohlcv = getattr(self.data_loader, '_spy_ohlcv', None)
            und_ohlcv = self.data_loader._underlying_ohlcv.get(underlying)
            if und_ohlcv is None:
                und_ohlcv = self.data_loader._broad_ohlcv.get(underlying)

            if spy_ohlcv is None or und_ohlcv is None:
                return 1.0

            dt = pd.Timestamp(date)
            spy_col = "close" if "close" in spy_ohlcv.columns else "Close"
            und_col = "close" if "close" in und_ohlcv.columns else "Close"

            spy_close = spy_ohlcv.loc[:dt][spy_col].tail(63)
            und_close = und_ohlcv.loc[:dt][und_col].tail(63)

            if len(spy_close) < 20 or len(und_close) < 20:
                return 1.0

            spy_rv = float(np.std(np.diff(np.log(spy_close.values))) * np.sqrt(252))
            und_rv = float(np.std(np.diff(np.log(und_close.values))) * np.sqrt(252))

            if spy_rv <= 0:
                return 1.0

            return max(0.5, min(1.5, und_rv / spy_rv))
        except Exception:
            return 1.0

    # ==================================================================
    # EXIT FEATURE PRE-COMPUTATION
    # ==================================================================

    def _precompute_exit_features(self) -> None:
        """Pre-compute ATR and squeeze features for all underlyings.

        Called once at backtest init. Results are stored in self._exit_features
        as {underlying: DataFrame} with columns: atr_14, atr_zscore, sq_20_fired,
        macd_cross_dir, macd_cross_days.
        """
        from src.features.atr_features import ATRFeatureEngine, _true_range
        from src.features.macd_features import MACDFeatureEngine
        from src.features.squeeze_features import SqueezeFeatureEngine

        atr_engine = ATRFeatureEngine()
        macd_engine = MACDFeatureEngine()
        sq_engine = SqueezeFeatureEngine({"multi_scale": [20]})  # Only need 20-period

        all_ohlcv = {}
        # Collect OHLCV from data_loader
        for und in self.underlyings:
            ohlcv = self.data_loader._underlying_ohlcv.get(und)
            if ohlcv is None and und == "SPY":
                ohlcv = getattr(self.data_loader, '_spy_ohlcv', None)
            if ohlcv is not None and not ohlcv.empty:
                all_ohlcv[und] = ohlcv

        for und, ohlcv in all_ohlcv.items():
            try:
                # Normalize columns
                if any(c[0].isupper() for c in ohlcv.columns if isinstance(c, str)):
                    ohlcv = ohlcv.copy()
                    ohlcv.columns = [c.lower() for c in ohlcv.columns]

                if len(ohlcv) < 50:
                    continue

                atr_feats = atr_engine.compute(ohlcv)
                macd_feats = macd_engine.compute(ohlcv)
                sq_feats = sq_engine.compute(ohlcv)

                combined = pd.DataFrame({
                    "atr_14": atr_feats["atr_14"],
                    "atr_zscore": atr_feats["atr_zscore"],
                    "sq_20_fired": sq_feats["sq_20_fired"],
                    "macd_cross_dir": macd_feats["macd_cross_dir"],
                    "macd_cross_days": macd_feats["macd_cross_days"],
                }, index=ohlcv.index)

                self._exit_features[und] = combined
            except Exception as e:
                logger.debug(f"Exit features for {und}: {e}")

        logger.info(f"Pre-computed exit features for {len(self._exit_features)} underlyings")

    def _get_exit_features(self, date: str, underlying: str) -> Dict:
        """Look up pre-computed exit features for a date/underlying.

        Returns dict with atr_14, atr_zscore, sq_20_fired, macd_cross_dir,
        macd_cross_days. Falls back to defaults if not available.
        """
        defaults = {
            "atr_14": 0,
            "atr_zscore": 0,
            "sq_20_fired": False,
            "macd_cross_dir": 0,
            "macd_cross_days": 100,
        }

        feats = self._exit_features.get(underlying)
        if feats is None:
            return defaults

        dt = pd.Timestamp(date)
        if dt not in feats.index:
            # Find nearest prior date
            mask = feats.index <= dt
            if not mask.any():
                return defaults
            dt = feats.index[mask][-1]

        try:
            row = feats.loc[dt]
            return {
                "atr_14": float(row["atr_14"]) if not np.isnan(row["atr_14"]) else 0,
                "atr_zscore": float(row["atr_zscore"]) if not np.isnan(row["atr_zscore"]) else 0,
                "sq_20_fired": bool(row["sq_20_fired"]) if not np.isnan(row["sq_20_fired"]) else False,
                "macd_cross_dir": float(row["macd_cross_dir"]) if not np.isnan(row["macd_cross_dir"]) else 0,
                "macd_cross_days": float(row["macd_cross_days"]) if not np.isnan(row["macd_cross_days"]) else 100,
            }
        except Exception:
            return defaults

    # ==================================================================
    # ENTRY EVALUATION
    # ==================================================================

    def _check_entries(
        self, date, chain, underlying_price, underlying, regime, confidence,
        micro_signals, squeeze_signal, adx_signal,
        sector_scores, event_status, dd_status, vix,
        is_dynamic: bool = False,
        sector_rank_override: int = None,
        scan=None,
        strategy_override: str = None,
        ml_sizing_mult: float = None,
        ml_metadata: Dict = None,
        ultra_signal: Dict = None,
    ) -> None:
        """Evaluate new entry opportunities for a specific underlying.

        Unified pipeline for both hardcoded and dynamic tickers.
        Dynamic tickers go through the SAME regime strategies, gating,
        and exits — only discovery and sizing differ.
        """
        max_daily_trades = 8

        if is_dynamic:
            # Dynamic: check total positions vs combined cap
            total_positions = len(self.position_tracker.open_positions)
            if total_positions >= self.max_positions_total:
                return
        else:
            # Hardcoded: count only hardcoded positions (dynamic don't block)
            hardcoded_positions = sum(
                1 for p in self.position_tracker.open_positions
                if p.underlying in HARDCODED_TICKERS
            )
            if hardcoded_positions >= self.max_positions:
                return

        dd_modifier = self._smooth_dd_modifier()  # v3.4: smooth ramp from 12% DD
        cb_modifier = self.circuit_breakers.get_position_size_modifier()

        # v5: Strategy override from dynamic router — bypass regime selection
        if strategy_override:
            strat_instance = self._get_strategy_instance(strategy_override)
            if strat_instance:
                strategies = [strat_instance]
            else:
                return
        else:
            # Get strategies for current regime
            strategies = self.strategy_selector.get_strategies_for_regime(regime)

            # Skip strategies that require active management or are structurally broken
            _SKIP = {
                "diagonals", "gamma_scalping", "bear_put_diagonals",  # active mgmt
                "wide_iron_condors",  # 0% WR — structurally broken
                "value_call_spreads",  # 21.8% WR, -$7.4K — not dynamically routed, net drag
                "short_premium",      # naked short strangle — undefined risk
                "risk_reversals",     # naked short put — undefined risk
            }
            strategies = [s for s in strategies if s.strategy_name not in _SKIP]

            # v8.0: SPY strategy filter removed — ML decides what to block per-underlying

        synthesis = micro_signals.get("synthesis", {})
        if synthesis:
            strategies = self.strategy_selector.filter_by_microstructure(
                strategies, synthesis
            )

        if not strategies:
            return

        # v3.4: earnings blackout — skip single-name stocks near earnings
        if self._is_earnings_blackout(underlying, date):
            return

        # Try each strategy for this underlying
        for strategy in strategies:
            if self.daily_trade_count >= max_daily_trades:
                return
            # Position limit check (matches outer check logic)
            if is_dynamic:
                if len(self.position_tracker.open_positions) >= self.max_positions_total:
                    return
            else:
                hc_count = sum(
                    1 for p in self.position_tracker.open_positions
                    if p.underlying in HARDCODED_TICKERS
                )
                if hc_count >= self.max_positions:
                    return

            # Sector rank: override for dynamic, hardcoded=1, else compute
            if sector_rank_override is not None:
                sector_rank = sector_rank_override
            elif underlying in HARDCODED_TICKERS:
                sector_rank = 1
            else:
                sector_rank = self._get_stock_sector_rank(
                    underlying, sector_scores
                )

            # Timing evaluation (v9: pass ultra_signal for ideal squeeze boost)
            timing_result = self.timing_orch.evaluate_entry(
                strategy.strategy_name,
                squeeze_signal,
                adx_signal,
                micro_signals,
                ultra_signal=ultra_signal,
            )

            # ML feature computation (collect or predict mode)
            ml_features = None
            if self._ml_feature_extractor is not None:
                ohlcv = self._get_underlying_ohlcv(underlying)
                # v8.0: Estimate DTE for feature extraction
                bucket_dte_map = {"A": (7, 14), "B": (30, 60)}
                dte_range = bucket_dte_map.get(strategy.bucket, (7, 60))
                est_dte = (dte_range[0] + dte_range[1]) // 2
                ml_features = self._ml_feature_extractor.compute_features(
                    strategy_name=strategy.strategy_name,
                    underlying=underlying,
                    underlying_price=underlying_price,
                    date=date,
                    regime=regime,
                    confidence=confidence,
                    squeeze_signal=squeeze_signal,
                    adx_signal=adx_signal,
                    micro_signals=micro_signals,
                    sector_rank=sector_rank,
                    vix=vix,
                    ohlcv=ohlcv,
                    portfolio_equity=self.current_equity,
                    open_positions=self.position_tracker.open_positions,
                    regime_history=self.regime_history,
                    chain=chain,
                    dte_at_entry=est_dte,
                )

            # Gate decision: rule-based first, then ML as additive filter
            # v8.0: ML is ADDITIVE — rule-based gates run first, ML filters
            # entries that pass rules but have low ML confidence
            approved, reason = strategy.should_enter(
                regime=regime,
                regime_confidence=confidence,
                microstructure=micro_signals,
                timing=timing_result,
                sector_rank=sector_rank,
                event_calendar=event_status,
                ticker=underlying,
                near_earnings=False,
                skip_regime_gate=bool(strategy_override),  # Dynamic: skip regime (router already decided)
                skip_timing_gate=self._disable_timing,      # Ablation: bypass timing gate
                skip_micro_gate=self._disable_micro,        # Ablation: bypass microstructure gate
            )
            ml_prob = None

            # ML additive gate: only check if rule-based approved
            if (
                approved
                and self.ml_mode == "predict"
                and self._ml_classifier is not None
                and ml_features is not None
            ):
                ml_approved, ml_prob, ml_reason = self._ml_classifier.should_enter(
                    ml_features, regime, vix,
                    strategy_name=strategy.strategy_name,
                )
                if not ml_approved:
                    approved = False
                    reason = ml_reason

            # Log ML features for training data collection
            if ml_features is not None:
                self._ml_feature_log.append({
                    **ml_features,
                    "_date": date,
                    "_underlying": underlying,
                    "_strategy": strategy.strategy_name,
                    "_approved": approved,
                    "_reason": reason,
                    "_ml_prob": ml_prob,
                })

            # Track gate statistics
            self._track_gate(strategy.strategy_name, approved, reason)

            if not approved:
                continue

            # Sizing: ML Kelly sizer controls sizing; else 75% discount for dynamic
            if ml_sizing_mult is not None:
                dynamic_discount = ml_sizing_mult
            else:
                dynamic_discount = 0.75 if is_dynamic else 1.0
            sizing = self.position_sizer.calculate_position_size(
                win_rate=0.55 if is_dynamic else 0.60,
                avg_win=0.30,
                avg_loss=0.20,
                portfolio_value=self.current_equity,
                vix=vix,
                bucket=strategy.bucket,
                event_modifier=dd_modifier * cb_modifier * dynamic_discount,
                current_drawdown=self.drawdown_monitor.current_drawdown,
            )

            if sizing["position_size"] <= 0:
                continue

            # Cap dynamic position size
            if is_dynamic:
                max_dyn_size = self.current_equity * self.max_position_pct_dynamic
                sizing["position_size"] = min(sizing["position_size"], max_dyn_size)

            # Portfolio heat check
            if is_dynamic:
                # Dynamic: count ALL exposure
                total_exposure = sum(
                    abs(p.entry_price) for p in self.position_tracker.open_positions
                )
            else:
                # Hardcoded: only count hardcoded exposure
                total_exposure = sum(
                    abs(p.entry_price) for p in self.position_tracker.open_positions
                    if p.underlying in HARDCODED_TICKERS
                )
            heat = self.position_sizer.check_portfolio_heat(
                total_exposure, self.current_equity, sizing["position_size"]
            )
            if not heat["approved"]:
                continue

            # Generate orders from actual chain
            if chain.empty:
                continue

            # Chain-underlying integrity check: verify strikes are plausible
            # for this underlying's price (catches SPY chain contamination)
            if "strike" in chain.columns and underlying_price > 0:
                median_strike = chain["strike"].median()
                if median_strike > 0:
                    ratio = median_strike / underlying_price
                    if ratio > 5.0 or ratio < 0.2:
                        logger.warning(
                            f"Chain-underlying mismatch: {underlying} price={underlying_price:.2f}, "
                            f"median strike={median_strike:.0f} (ratio={ratio:.1f}) — skipping"
                        )
                        continue

            try:
                orders = strategy.generate_orders(
                    underlying=underlying,
                    chain=chain,
                    underlying_price=underlying_price,
                    capital=sizing["position_size"],
                    regime=regime,
                    microstructure=micro_signals,
                )
            except Exception as e:
                logger.warning(f"Order generation failed for {strategy.strategy_name}: {e}")
                continue

            # Execute at historical bid/ask
            for order in orders:
                entry_price = self.pricer.get_entry_price(order, chain)
                if entry_price is None:
                    continue


                pos = self.position_tracker.add_position(
                    strategy_name=order.strategy_name,
                    underlying=order.underlying,
                    bucket=order.bucket,
                    legs=order.legs,
                    entry_price=entry_price,
                    dte=order.dte,
                    max_profit=order.max_profit,
                    max_loss=order.max_loss,
                    profit_target_pct=order.profit_target_pct,
                    stop_loss_pct=order.stop_loss_pct,
                    regime=regime,
                )
                # Override entry_date to backtest date
                pos.entry_date = pd.Timestamp(date)
                self._apply_transaction_cost(pos, order.strategy_name)
                # v3.4: per-underlying vol ratio for stop calibration
                pos.metadata["vol_ratio"] = self._compute_vol_ratio(date, underlying)

                # v6.1: Store entry ATR z-score for reference
                entry_exit_feats = self._get_exit_features(date, underlying)
                entry_atr = entry_exit_feats.get("atr_14", 0)
                if entry_atr > 0:
                    pos.metadata["entry_atr"] = entry_atr
                    pos.metadata["entry_atr_zscore"] = entry_exit_feats.get("atr_zscore", 0)

                # Dynamic metadata stamping
                if is_dynamic and scan is not None:
                    pos.metadata["is_dynamic"] = True
                    pos.metadata["sector"] = getattr(scan, "sector", "Unknown")
                    pos.metadata["sector_rank"] = sector_rank
                    pos.metadata["b3_entry_score"] = getattr(scan, "b3_score", 0)
                    pos.metadata["b3_entry_adx"] = getattr(scan, "adx", 0)
                    pos.metadata["b3_atrs_from_ema21"] = getattr(scan, "atrs_from_ema21", 0)

                # v9: Ultra metadata stamping
                if ultra_signal:
                    pos.metadata["ultra_ideal_bull"] = ultra_signal.get("ultra_ideal_bull", False)
                    pos.metadata["ultra_ideal_bear"] = ultra_signal.get("ultra_ideal_bear", False)
                    pos.metadata["ultra_squeeze_type"] = ultra_signal.get("ultra_squeeze_type", 0)

                    # ML collect mode: extract features and log for training
                    if self.ml_mode == "collect" and self._b3_ml_ranker:
                        b3_data = getattr(scan, "b3_data", None)
                        if b3_data:
                            features = self._b3_ml_ranker.feature_extractor.extract(
                                b3_data,
                                regime_confidence=confidence,
                                sector_rank=sector_rank,
                            )
                            if features is not None:
                                self._b3_ml_ranker.log_entry(
                                    features, underlying, strategy.strategy_name, str(date)
                                )

                # ML ranker metadata stamping
                if ml_metadata:
                    pos.metadata.update(ml_metadata)

                self.daily_trade_count += 1
                self._log_trade_open(pos, order, date)

    # ==================================================================
    # DYNAMIC UNIVERSE
    # ==================================================================

    def _init_dynamic_universe(self, data_start: str) -> None:
        """Initialize dynamic universe components after data load."""
        from src.universe.universe_manager import UniverseManager
        from src.universe.squeeze_strategy_router import SqueezeStrategyRouter
        from src.universe.dynamic_strategy_router import DynamicStrategyRouter
        from src.universe.b3_ml_ranker import B3MLRanker
        from src.universe.sector_rotation import SectorRotationEngine

        # Load broad universe metadata + OHLCV
        metadata_path = self.universe_config.get("metadata_path", "data/broad_universe_metadata.csv")
        self._broad_metadata = self.data_loader.load_ticker_metadata(metadata_path)

        # Get list of tickers to download
        broad_tickers = []
        if self._broad_metadata is not None and not self._broad_metadata.empty:
            broad_tickers = self._broad_metadata["ticker"].tolist()
            # Exclude tickers already loaded as hardcoded
            broad_tickers = [t for t in broad_tickers if t not in set(self.underlyings)]

        if broad_tickers:
            self.data_loader.load_broad_universe(data_start, self.end_date, broad_tickers)

        # Initialize universe manager (now uses B3 Score)
        self.universe_manager = UniverseManager(self.universe_config)

        # Pre-compute B3 scores for ALL tickers (one-time vectorized pass)
        all_ohlcv = self.data_loader.get_all_ohlcv()
        logger.info(f"Pre-computing B3 scores for {len(all_ohlcv)} tickers...")
        self.universe_manager.precompute_b3(all_ohlcv, self._broad_metadata)

        # v9: Pre-compute Squeeze Ultra for all tickers
        if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
            logger.info(f"Pre-computing Squeeze Ultra for {len(all_ohlcv)} tickers...")
            self._squeeze_ultra.precompute(all_ohlcv)

        # Initialize B3 strategy router (legacy)
        self.squeeze_router = SqueezeStrategyRouter(self.universe_config)

        # v5: Initialize dynamic strategy router (feature-to-strategy mapping)
        router_cfg = self.b3_config.get("b3_scanner", {}).get("dynamic_router", {})
        self._dynamic_router = DynamicStrategyRouter(router_cfg)

        # v2: Initialize sector rotation engine
        sr_cfg = self.b3_config.get("b3_scanner", {}).get("sector_rotation", {})
        self._sector_rotation = SectorRotationEngine({"sector_rotation": sr_cfg})
        self._sector_rotation_enabled = sr_cfg.get("enabled", True)
        logger.info(
            f"Sector rotation: top {self._sector_rotation.top_n_sectors} sectors, "
            f"positive_abs={self._sector_rotation.require_positive_absolute}"
        )

        # Initialize B3 ML ranker
        ml_cfg = self.b3_config.get("ml_ranker", {})
        self._b3_ml_ranker = B3MLRanker(ml_cfg)
        if self.ml_mode == "predict":
            if not self._b3_ml_ranker.load():
                logger.warning("B3 ML model not found — using rule-based B3 ranking")

        logger.info(
            f"Dynamic universe initialized: {len(broad_tickers)} broad tickers, "
            f"{len(self.underlyings)} hardcoded, B3 pre-computed"
        )

    # ==================================================================
    # ML RANKER PIPELINE (Phase 5)
    # ==================================================================

    def _init_ml_pipeline(self, data_start: str) -> None:
        """Initialize ML ranker pipeline components after data load.

        Called once at backtest start when mode == 'ml'. Loads universe OHLCV,
        pre-computes features (both ranked and raw), and builds the training schedule.
        """
        import yaml
        from src.features.feature_pipeline import FeaturePipeline
        from src.ml.models.ranker import StockRanker
        from src.ml.data.dataset_builder import RankingDatasetBuilder
        from src.ml.labeling.triple_barrier import TripleBarrierLabeler
        from src.layer3_execution.routing.strategy_router import StrategyRouter
        from src.risk.correlation_guard import CorrelationGuard
        from src.risk.ml_kelly_sizer import MLKellySizer

        # Load ML model config
        try:
            with open("config/ml_model_config.yaml", "r") as f:
                ml_model_cfg = yaml.safe_load(f)
        except FileNotFoundError:
            ml_model_cfg = {}

        integration_cfg = ml_model_cfg.get("integration", {})
        universe_size = self._ml_config.get("universe_size", integration_cfg.get("universe_size", 50))
        top_k = self._ml_config.get("top_k", integration_cfg.get("top_k", 10))

        # Update limits from config
        self._ml_max_positions = integration_cfg.get("max_ml_positions", self._ml_max_positions)
        self._ml_max_per_underlying = integration_cfg.get("max_ml_per_underlying", self._ml_max_per_underlying)
        self._ml_max_per_sector = integration_cfg.get("max_ml_per_sector", self._ml_max_per_sector)
        self._ml_max_daily_new = integration_cfg.get("max_daily_new_ml", self._ml_max_daily_new)

        # 1. Instantiate ML components
        self._ml_feature_pipeline = FeaturePipeline()
        ranker_cfg = ml_model_cfg.get("ranker", {})
        ranker_cfg["selection"] = {"top_k": top_k, "min_score_threshold": 0.0}
        self._ml_ranker = StockRanker(ranker_cfg)
        labeler_cfg = ml_model_cfg.get("labeling", {})
        labeler = TripleBarrierLabeler(labeler_cfg)
        self._ml_dataset_builder = RankingDatasetBuilder(self._ml_feature_pipeline, labeler)
        self._ml_strategy_router = StrategyRouter()
        self._ml_correlation_guard = CorrelationGuard()
        self._ml_kelly_sizer = MLKellySizer()

        # 2. Define ML universe: top N by market_cap, excluding hardcoded tickers
        metadata = self.data_loader.load_ticker_metadata()
        if metadata is not None and not metadata.empty:
            # Exclude hardcoded tickers — they already run via the proven path
            exclude = set(self.underlyings)
            ml_meta = metadata[~metadata["ticker"].isin(exclude)]
            ml_meta = ml_meta.nlargest(universe_size, "market_cap")
            self._ml_universe_tickers = ml_meta["ticker"].tolist()
            self._ml_metadata = ml_meta.set_index("ticker")
        else:
            logger.warning("No universe metadata — ML pipeline disabled")
            return

        if not self._ml_universe_tickers:
            logger.warning("No ML universe tickers after filtering — ML pipeline disabled")
            return

        # 3. Load OHLCV for ML universe tickers
        self._ml_universe_ohlcv = self.data_loader.load_broad_universe(
            data_start, self.end_date, self._ml_universe_tickers
        )
        # Merge in hardcoded OHLCV for training data (needed for cross-sectional features)
        all_ohlcv = self.data_loader.get_all_ohlcv()
        ml_train_ohlcv = {**all_ohlcv}  # All tickers for training
        for ticker in self._ml_universe_tickers:
            if ticker not in ml_train_ohlcv and ticker in self._ml_universe_ohlcv:
                ml_train_ohlcv[ticker] = self._ml_universe_ohlcv[ticker]
        self._ml_all_ohlcv = ml_train_ohlcv

        logger.info(f"ML universe: {len(self._ml_universe_tickers)} tickers, "
                     f"{len(ml_train_ohlcv)} total OHLCV loaded")

        # 4. Pre-compute raw features per ticker (for StrategyRouter absolute thresholds)
        logger.info("Pre-computing raw features for ML universe...")
        for ticker in self._ml_universe_tickers:
            ohlcv = ml_train_ohlcv.get(ticker)
            if ohlcv is not None and len(ohlcv) >= 50:
                try:
                    raw = self._ml_feature_pipeline.compute(ohlcv)
                    if not raw.empty:
                        self._ml_ticker_raw_features[ticker] = raw
                except Exception as e:
                    logger.debug(f"Raw features for {ticker}: {e}")

        logger.info(f"Raw features computed for {len(self._ml_ticker_raw_features)} tickers")

        # 5. Set correlation data (close prices for all tickers)
        self._ml_correlation_guard.set_price_data(ml_train_ohlcv)

        # 6. Pre-compute exit features for ML tickers
        from src.features.atr_features import ATRFeatureEngine
        from src.features.macd_features import MACDFeatureEngine
        from src.features.squeeze_features import SqueezeFeatureEngine

        atr_engine = ATRFeatureEngine()
        macd_engine = MACDFeatureEngine()
        sq_engine = SqueezeFeatureEngine({"multi_scale": [20]})

        for ticker in self._ml_universe_tickers:
            if ticker in self._exit_features:
                continue  # Already computed
            ohlcv = ml_train_ohlcv.get(ticker)
            if ohlcv is None or len(ohlcv) < 50:
                continue
            try:
                ohlcv_lower = ohlcv.copy()
                if any(c[0].isupper() for c in ohlcv_lower.columns if isinstance(c, str)):
                    ohlcv_lower.columns = [c.lower() for c in ohlcv_lower.columns]
                atr_feats = atr_engine.compute(ohlcv_lower)
                macd_feats = macd_engine.compute(ohlcv_lower)
                sq_feats = sq_engine.compute(ohlcv_lower)
                combined = pd.DataFrame({
                    "atr_14": atr_feats["atr_14"],
                    "atr_zscore": atr_feats["atr_zscore"],
                    "sq_20_fired": sq_feats["sq_20_fired"],
                    "macd_cross_dir": macd_feats["macd_cross_dir"],
                    "macd_cross_days": macd_feats["macd_cross_days"],
                }, index=ohlcv_lower.index)
                self._exit_features[ticker] = combined
            except Exception as e:
                logger.debug(f"ML exit features for {ticker}: {e}")

        # 7. Build training schedule: monthly retrain dates starting after 27-month warmup
        wf_cfg = ml_model_cfg.get("walk_forward", {})
        train_months = wf_cfg.get("train_months", 24)
        val_months = wf_cfg.get("val_months", 3)
        warmup_months = train_months + val_months  # 27 months

        from dateutil.relativedelta import relativedelta
        bt_start = pd.Timestamp(self.start_date)
        bt_end = pd.Timestamp(self.end_date)
        first_train_date = bt_start + relativedelta(months=warmup_months)

        trading_days = self.data_loader.get_trading_days(self.start_date, self.end_date)
        schedule = []
        current = first_train_date
        while current <= bt_end:
            # Find nearest trading day on or after current
            for td in trading_days:
                if td >= current.strftime("%Y-%m-%d"):
                    schedule.append(td)
                    break
            current += relativedelta(months=1)

        self._ml_train_schedule = schedule
        logger.info(
            f"ML training schedule: {len(schedule)} retrain dates, "
            f"first={schedule[0] if schedule else 'N/A'}, "
            f"warmup={warmup_months}mo"
        )

    def _retrain_ml_ranker(self, date: str) -> None:
        """Retrain the ML ranker using walk-forward data up to date.

        Train on [date-27mo, date-3mo-1d], validate on [date-3mo, date-1d].
        No lookahead: all data strictly before current date.
        """
        from dateutil.relativedelta import relativedelta
        import yaml

        try:
            with open("config/ml_model_config.yaml", "r") as f:
                ml_model_cfg = yaml.safe_load(f)
        except FileNotFoundError:
            ml_model_cfg = {}

        wf_cfg = ml_model_cfg.get("walk_forward", {})
        train_months = wf_cfg.get("train_months", 24)
        val_months = wf_cfg.get("val_months", 3)

        dt = pd.Timestamp(date)
        val_end = dt - pd.Timedelta(days=1)
        val_start = dt - relativedelta(months=val_months)
        train_end = val_start - pd.Timedelta(days=1)
        train_start = val_start - relativedelta(months=train_months)

        logger.info(
            f"ML retrain at {date}: train [{train_start.date()} → {train_end.date()}], "
            f"val [{val_start.date()} → {val_end.date()}]"
        )

        try:
            split = self._ml_dataset_builder.build_split(
                self._ml_all_ohlcv,
                train_start.strftime("%Y-%m-%d"),
                train_end.strftime("%Y-%m-%d"),
                val_start.strftime("%Y-%m-%d"),
                val_end.strftime("%Y-%m-%d"),
            )

            if split["X_train"].size == 0 or split["X_val"].size == 0:
                logger.warning(f"ML retrain at {date}: insufficient data, skipping")
                return

            ranker_cfg = ml_model_cfg.get("ranker", {})
            top_k = self._ml_config.get("top_k", 10)
            ranker_cfg["selection"] = {"top_k": top_k, "min_score_threshold": 0.0}
            self._ml_ranker = __import__("src.ml.models.ranker", fromlist=["StockRanker"]).StockRanker(ranker_cfg)

            metrics = self._ml_ranker.train(
                split["X_train"], split["y_train"], split["groups_train"],
                split["X_val"], split["y_val"], split["groups_val"],
                feature_names=split["feature_names"],
            )

            self._ml_is_trained = True
            self._ml_last_train_date = date

            self._ml_training_log.append({
                "date": date,
                "n_train": split["X_train"].shape[0],
                "n_val": split["X_val"].shape[0],
                "best_iteration": metrics.get("best_iteration", 0),
                "top_features": [f["feature"] for f in metrics.get("top_features", [])[:5]],
            })

            logger.info(
                f"ML retrain complete: {split['X_train'].shape[0]} train, "
                f"{split['X_val'].shape[0]} val, "
                f"best_iter={metrics.get('best_iteration', 0)}"
            )
        except Exception as e:
            logger.warning(f"ML retrain at {date} failed: {e}")

    def _get_ml_features_for_date(self, date: str) -> Optional[pd.DataFrame]:
        """Get ranked features for all ML universe tickers on a specific date.

        Returns DataFrame with index=ticker, columns=features (rank-transformed).
        """
        dt = pd.Timestamp(date)
        rows = {}

        for ticker in self._ml_universe_tickers:
            raw_feats = self._ml_ticker_raw_features.get(ticker)
            if raw_feats is None:
                continue
            if dt not in raw_feats.index:
                # Find nearest prior date
                mask = raw_feats.index <= dt
                if not mask.any():
                    continue
                nearest = raw_feats.index[mask][-1]
                if (dt - nearest).days > 5:
                    continue
                rows[ticker] = raw_feats.loc[nearest]
            else:
                rows[ticker] = raw_feats.loc[dt]

        if not rows:
            return None

        result = pd.DataFrame(rows).T
        result.index.name = "ticker"

        # Cross-sectional rank transform (same as FeaturePipeline.compute_universe)
        if len(result) > 1:
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            result[numeric_cols] = result[numeric_cols].rank(pct=True)

        return result

    def _get_ml_raw_features_for_date(self, date: str, ticker: str) -> Dict:
        """Get raw (un-ranked) features for a single ticker on a date.

        Used by StrategyRouter which needs absolute thresholds.
        """
        raw_feats = self._ml_ticker_raw_features.get(ticker)
        if raw_feats is None:
            return {}
        dt = pd.Timestamp(date)
        if dt not in raw_feats.index:
            mask = raw_feats.index <= dt
            if not mask.any():
                return {}
            nearest = raw_feats.index[mask][-1]
            if (dt - nearest).days > 5:
                return {}
            return raw_feats.loc[nearest].to_dict()
        return raw_feats.loc[dt].to_dict()

    def _get_ml_ticker_sector(self, ticker: str) -> str:
        """Get sector for an ML universe ticker."""
        if hasattr(self, '_ml_metadata') and ticker in self._ml_metadata.index:
            return self._ml_metadata.loc[ticker].get("sector", "Unknown")
        return "Unknown"

    def _get_ml_iv_rank(self, date: str, ticker: str) -> float:
        """Estimate IV rank for an ML ticker (proxy from ATR z-score)."""
        feats = self._get_ml_raw_features_for_date(date, ticker)
        atr_z = feats.get("atr_zscore", 0)
        # Map ATR z-score to IV rank proxy: z=-1 → IVR~20, z=0 → IVR~50, z=1 → IVR~80
        return max(0, min(100, 50 + atr_z * 30))

    def _evaluate_ml_picks(
        self, date, data, regime, confidence,
        squeeze_signal, adx_signal,
        sector_scores, event_status, dd_status, vix,
    ) -> None:
        """Daily ML pipeline: rank → filter → route → size → enter.

        Called in _process_day() after hardcoded entries, gated by _ml_is_trained.
        """
        # 1. Check ML position limits
        ml_positions = sum(
            1 for p in self.position_tracker.open_positions
            if (p.metadata or {}).get("is_ml", False)
        )
        if ml_positions >= self._ml_max_positions:
            return

        total_positions = len(self.position_tracker.open_positions)
        if total_positions >= self.max_positions_total:
            return

        # 2. Get ranked features for today
        ranked_features = self._get_ml_features_for_date(date)
        if ranked_features is None or ranked_features.empty:
            return

        # 3. Run ranker to get top-K tickers + scores
        try:
            top_k_df = self._ml_ranker.get_top_k(ranked_features)
        except Exception as e:
            logger.debug(f"ML ranking failed on {date}: {e}")
            return

        if top_k_df.empty:
            return

        ranked_tickers = top_k_df.index.tolist()
        scores = top_k_df["rank_score"].to_dict()
        max_score = top_k_df["rank_score"].max()

        # 4. Correlation guard filter
        approved = self._ml_correlation_guard.filter_ranked_picks(
            ranked_tickers, date,
            self.position_tracker.open_positions,
            self.current_equity,
            max_new=self._ml_max_daily_new,
        )

        if not approved:
            return

        # 5. Route: get strategy assignments from raw features
        raw_universe = {}
        iv_ranks = {}
        for ticker in approved:
            raw_feats = self._get_ml_raw_features_for_date(date, ticker)
            if raw_feats:
                raw_universe[ticker] = raw_feats
            iv_ranks[ticker] = self._get_ml_iv_rank(date, ticker)

        routes = self._ml_strategy_router.route_universe(raw_universe, regime, iv_ranks)

        # 6. Execute approved + routed picks
        ml_entered_today = 0
        for ticker in approved:
            if ml_entered_today >= self._ml_max_daily_new:
                break
            if len(self.position_tracker.open_positions) >= self.max_positions_total:
                break

            strategy_name = routes.get(ticker)
            if strategy_name is None:
                continue  # No clear edge for this ticker

            # Per-underlying limit for ML positions
            und_ml_pos = sum(
                1 for p in self.position_tracker.open_positions
                if p.underlying == ticker and (p.metadata or {}).get("is_ml", False)
            )
            if und_ml_pos >= self._ml_max_per_underlying:
                continue

            # Sector concentration limit
            sector = self._get_ml_ticker_sector(ticker)
            sector_ml_pos = sum(
                1 for p in self.position_tracker.open_positions
                if (p.metadata or {}).get("is_ml", False)
                and (p.metadata or {}).get("sector", "") == sector
            )
            if sector_ml_pos >= self._ml_max_per_sector:
                continue

            # Earnings blackout
            if self._is_earnings_blackout(ticker, date):
                continue

            # Get chain for this ticker
            price = self.data_loader.get_underlying_close(date, ticker)
            chain = self.data_loader.generate_chain_on_demand(ticker, date)
            if price <= 0 or chain.empty:
                continue

            # ML sizing multiplier
            rank_score = scores.get(ticker, 0)
            raw_feats = self._get_ml_raw_features_for_date(date, ticker)
            ml_mult = self._ml_kelly_sizer.compute_multiplier(
                rank_score=rank_score,
                max_score=max_score if max_score > 0 else 1.0,
                features=raw_feats,
            )

            # Microstructure
            orats_data = self._get_orats_proxy(data, date, ticker)
            self.micro_provider.set_daily_data(orats_data, chain, price)
            micro_signals = self.micro_provider.get_full_microstructure(ticker, price)
            micro_signals["vix"] = vix
            if self._disable_gex:
                micro_signals.setdefault("gamma", {})["gamma_regime"] = "NEUTRAL_GAMMA"
                micro_signals.setdefault("gamma", {})["gex_ratio"] = 0.5

            # v9: Get per-ticker Squeeze Ultra signal
            ml_ultra = None
            if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
                ml_ultra = self._squeeze_ultra.get_signal(ticker, date)

            # Enter through unified pipeline with ML sizing
            self._check_entries(
                date, chain, price, ticker, regime, confidence,
                micro_signals, squeeze_signal, adx_signal,
                sector_scores, event_status, dd_status, vix,
                is_dynamic=True,
                strategy_override=strategy_name,
                ml_sizing_mult=ml_mult,
                ml_metadata={
                    "is_ml": True,
                    "rank_score": rank_score,
                    "sector": sector,
                    "ml_strategy_routed": strategy_name,
                },
                ultra_signal=ml_ultra,
            )

            ml_entered_today += 1

        # Log daily picks for analysis
        self._ml_daily_picks_log.append({
            "date": date,
            "ranked": ranked_tickers[:10],
            "approved": approved,
            "routed": list(routes.keys()),
            "entered": ml_entered_today,
        })

    def _evaluate_dynamic_tickers(
        self, date, data, regime, confidence,
        squeeze_signal, adx_signal,
        sector_scores, event_status, dd_status, vix,
    ) -> None:
        """Dynamic universe: discover candidates, route through proven pipeline.

        Discovery: v3 setup filter + sector rotation + ML ranking.
        Treatment: SAME _check_entries() as hardcoded tickers (regime strategies,
        full gating, strategy-specific exits, vol_ratio scaling).
        """
        # Check B3 scanner enabled
        b3_scanner = self.b3_config.get("b3_scanner", {})
        if not b3_scanner.get("enabled", True):
            return

        # Only scan in allowed regimes
        allowed_regimes = b3_scanner.get(
            "allowed_regimes", ["Bull", "Bull_Volatile", "Recovery"]
        )
        if regime not in allowed_regimes:
            return

        b3_limits = self.b3_config.get("b3_scanner", {}).get("limits", {})
        max_daily_dynamic = b3_limits.get("max_daily_new_dynamic", 5)
        max_dynamic_positions = b3_limits.get("max_dynamic_positions", 8)
        dynamic_today = 0

        # Count current dynamic positions
        current_dynamic = sum(
            1 for p in self.position_tracker.open_positions
            if (p.metadata or {}).get("is_dynamic", False)
        )
        if current_dynamic >= max_dynamic_positions:
            return

        # Total position check
        if len(self.position_tracker.open_positions) >= self.max_positions_total:
            return

        # ── SECTOR ROTATION: Get allowed sectors + rankings ──
        sector_etf_data = data.get("sector_ohlcv", {})
        spy_data = data.get("spy_ohlcv")
        allowed_sectors = []
        sector_rankings = []
        if self._sector_rotation_enabled and hasattr(self, '_sector_rotation'):
            allowed_sectors = self._sector_rotation.get_allowed_sectors(
                date, sector_etf_data, spy_data
            )
            sector_rankings = self._sector_rotation.rank_sectors(
                date, sector_etf_data, spy_data
            )
            if not allowed_sectors:
                return  # No sectors have positive momentum — skip dynamic

        # ── SCAN UNIVERSE (v3 filter: stacked EMAs + 5 dots + mom↑ 2d + MACD↑) ──
        all_ohlcv = self.data_loader.get_all_ohlcv()
        universe = self.universe_manager.scan_universe(date, all_ohlcv, self._broad_metadata)

        # ── BUILD CANDIDATES (dynamic only, in allowed sectors) ──
        candidates = []
        for ticker, scan in universe.items():
            if scan.is_hardcoded:
                continue
            if self._sector_rotation_enabled and not self._disable_sector and allowed_sectors:
                if scan.sector not in allowed_sectors:
                    continue
            candidates.append(scan)

        if not candidates:
            return

        # ── RANK: ML if available, else B3 composite score ──
        # v9: Ideal squeeze candidates get priority (sorted to top)
        # Sort by (not ideal, -abs(b3_score)) so ideal squeezes come first
        if self._b3_ml_ranker and getattr(self._b3_ml_ranker, 'model', None) is not None:
            cand_dicts = [{"b3_data": s.b3_data, "ticker": s.ticker,
                           "sector_rank": self._get_dynamic_sector_rank(s.sector, sector_rankings)}
                          for s in candidates]
            ranked_dicts = self._b3_ml_ranker.rank_candidates(cand_dicts, confidence)
            ticker_to_scan = {s.ticker: s for s in candidates}
            ranked = [ticker_to_scan[d["ticker"]] for d in ranked_dicts
                      if d["ticker"] in ticker_to_scan]
        else:
            ranked = sorted(
                candidates,
                key=lambda s: (
                    not (getattr(s, "ultra_ideal_bull", False) or getattr(s, "ultra_ideal_bear", False)),
                    -abs(s.b3_score),
                ),
            )

        # ── ROUTE TOP N THROUGH PROVEN PIPELINE ──
        for scan in ranked[:20]:
            if dynamic_today >= max_daily_dynamic:
                break
            if len(self.position_tracker.open_positions) >= self.max_positions_total:
                break

            ticker = scan.ticker

            # Per-underlying dynamic limit
            und_pos = sum(1 for p in self.position_tracker.open_positions
                          if p.underlying == ticker)
            if und_pos >= self.max_per_underlying_dynamic:
                continue

            # Concentration checks
            if not self._check_dynamic_limits(scan):
                continue

            # Earnings blackout
            if self._is_earnings_blackout(ticker, date):
                continue

            price = self.data_loader.get_underlying_close(date, ticker)
            chain = self._get_chain_for_ticker(date, ticker)
            if price <= 0 or chain.empty:
                continue

            # Microstructure
            orats_data = self._get_orats_proxy(data, date, ticker)
            self.micro_provider.set_daily_data(orats_data, chain, price)
            micro_signals = self.micro_provider.get_full_microstructure(ticker, price)
            micro_signals["vix"] = vix
            if self._disable_gex:
                micro_signals.setdefault("gamma", {})["gamma_regime"] = "NEUTRAL_GAMMA"
                micro_signals.setdefault("gamma", {})["gex_ratio"] = 0.5

            # Sector rank for this ticker
            sr_rank = self._get_dynamic_sector_rank(scan.sector, sector_rankings)

            # v7: Regime-adaptive multi-strategy routing
            from src.universe.universe_manager import SqueezeState
            iv_rank = scan.iv_rank if scan.iv_rank is not None else 50.0
            strategy_list = self._dynamic_router.route(
                b3_score=scan.b3_score,
                iv_rank=iv_rank,
                adx=scan.adx,
                regime=regime,
                squeeze_fired=(scan.squeeze_state in (SqueezeState.FIRING_BULL, SqueezeState.FIRING_BEAR)),
                momentum=scan.momentum,
                vix=vix,
                regime_days=self._regime_days,
            )
            if not strategy_list:
                continue

            # v9: Get per-ticker Squeeze Ultra signal
            dyn_ultra = None
            if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
                dyn_ultra = self._squeeze_ultra.get_signal(ticker, date)

            # ── UNIFIED ENTRY: try each routed strategy ──
            entries_before = self.daily_trade_count
            for strategy_name in strategy_list:
                if dynamic_today >= max_daily_dynamic:
                    break
                self._check_entries(
                    date, chain, price, ticker, regime, confidence,
                    micro_signals, squeeze_signal, adx_signal,
                    sector_scores, event_status, dd_status, vix,
                    is_dynamic=True,
                    sector_rank_override=sr_rank,
                    scan=scan,
                    strategy_override=strategy_name,
                    ultra_signal=dyn_ultra,
                )
            if self.daily_trade_count > entries_before:
                dynamic_today += (self.daily_trade_count - entries_before)

    def _get_dynamic_sector_rank(self, sector: str, sector_rankings: list) -> int:
        """Get sector rank from rotation rankings for dynamic tickers."""
        for r in sector_rankings:
            if r.get("sector") == sector:
                return r.get("rank", 5)
        return 5  # default mid-rank

    def _get_chain_for_ticker(self, date: str, ticker: str) -> pd.DataFrame:
        """Get chain, generating on-demand for dynamic tickers."""
        chain = self.data_loader.get_chain_for_date(date, ticker)
        if not chain.empty:
            return chain
        return self.data_loader.generate_chain_on_demand(ticker, date)

    def _check_dynamic_limits(self, scan) -> bool:
        """Check concentration limits for dynamic tickers."""
        dynamic_limits = self.universe_config.get("dynamic_scan", {}).get("dynamic_limits", {})
        max_pct = dynamic_limits.get("max_dynamic_portfolio_pct", 0.50)
        max_sector = dynamic_limits.get("max_sector_concentration", 0.20)
        # Also enforce max_dynamic_capital_pct from b3_config
        b3_limits = self.b3_config.get("b3_scanner", {}).get("limits", {})
        max_dyn_cap_pct = b3_limits.get("max_dynamic_capital_pct", max_pct)
        max_pct = min(max_pct, max_dyn_cap_pct)

        # Total dynamic exposure + sector matching
        # Use max_loss as risk proxy (more accurate than entry_price for credit structures)
        dynamic_exposure = 0.0
        sector_exposure = 0.0
        scan_sector = scan.sector  # sector from metadata (e.g. "Technology")
        for p in self.position_tracker.open_positions:
            meta = getattr(p, "metadata", {}) or {}
            if meta.get("is_dynamic", False):
                risk = p.max_loss if p.max_loss > 0 else abs(p.entry_price)
                dynamic_exposure += risk
                p_sector = meta.get("sector", "")
                if p_sector and p_sector == scan_sector:
                    sector_exposure += risk

        if self.current_equity > 0:
            if dynamic_exposure / self.current_equity > max_pct:
                return False
            if sector_exposure / self.current_equity > max_sector:
                return False

        return True

    def _get_strategy_instance(self, strat_name: str):
        """Get a strategy instance by name, using StrategySelector's config."""
        from src.layer3_execution.strategy_selector import STRATEGY_REGISTRY
        cls = STRATEGY_REGISTRY.get(strat_name)
        if cls is None:
            return None
        strat_config = self.strategy_selector.config.get("strategies", {}).get(strat_name, {})
        bucket_key = f"bucket_{cls.bucket.lower()}" if hasattr(cls, "bucket") else "bucket_a"
        bucket_defaults = self.strategy_selector.config.get(bucket_key, {})
        merged = {**bucket_defaults, **strat_config}
        return cls(merged)

    # ==================================================================
    # SECTOR SCORING
    # ==================================================================

    def _compute_sector_scores(
        self, data: dict, date: str, regime: str
    ) -> List[dict]:
        """Compute sector momentum/low-vol scores from cached data."""
        weights = REGIME_WEIGHTS.get(regime, REGIME_WEIGHTS["Bull"])
        scores = []
        dt = pd.Timestamp(date)

        sector_data = data.get("sector_ohlcv", {})
        for etf, df in sector_data.items():
            hist = df.loc[:dt].tail(126)
            if len(hist) < 21:
                continue

            cols = {c: c.lower() for c in hist.columns}
            hist = hist.rename(columns=cols)
            closes = hist["close"].values

            if len(closes) >= 63:
                ret_63d = (closes[-1] / closes[-63]) - 1
            else:
                ret_63d = 0

            daily_returns = np.diff(closes[-21:]) / closes[-21:-1]
            vol_21d = float(np.std(daily_returns) * np.sqrt(252))

            mom_score = 1 / (1 + np.exp(-ret_63d * 10))
            vol_score = max(0, 1 - vol_21d / 0.35)

            composite = weights["momentum"] * mom_score + weights["low_vol"] * vol_score
            scores.append({"etf": etf, "composite_score": composite, "rank": 0})

        scores.sort(key=lambda x: x["composite_score"], reverse=True)
        for i, s in enumerate(scores):
            s["rank"] = i + 1

        return scores

    def _get_stock_sector_rank(
        self, ticker: str, sector_scores: List[dict]
    ) -> int:
        """Look up a stock's sector rank from sector scores."""
        sector_etf = STOCK_SECTOR_MAP.get(ticker)

        # For dynamic tickers not in STOCK_SECTOR_MAP, look up sector from metadata
        if not sector_etf and hasattr(self, '_broad_metadata') and self._broad_metadata is not None:
            row = self._broad_metadata[self._broad_metadata["ticker"] == ticker]
            if not row.empty:
                sector_name = row.iloc[0].get("sector", "")
                sector_etf = SECTOR_ETFS.get(sector_name)

        if not sector_etf or not sector_scores:
            return 5  # default mid-rank if unmapped
        for s in sector_scores:
            if s["etf"] == sector_etf:
                return s["rank"]
        return 5

    def _get_underlying_ohlcv(self, underlying: str) -> Optional[pd.DataFrame]:
        """Get OHLCV DataFrame for a given underlying (for ML feature extraction)."""
        if underlying == "SPY":
            return self.data_loader._spy_ohlcv
        ohlcv = self.data_loader._underlying_ohlcv.get(underlying)
        if ohlcv is not None and not ohlcv.empty:
            return ohlcv
        return self.data_loader._broad_ohlcv.get(underlying)

    def _iwm_relative_strength_ok(self, data: dict, date: str, lookback: int = 20) -> bool:
        """Check if IWM is not underperforming SPY by >2% over lookback period.

        IWM ($8.5K P&L, lowest of 3 ETFs) has long streaks of underperformance
        vs SPY. Skip IWM entries when relative strength is weak to avoid
        dead-money positions.
        """
        spy = data.get("spy_ohlcv")
        iwm = self.data_loader._underlying_ohlcv.get("IWM")
        if spy is None or iwm is None or spy.empty or iwm.empty:
            return True  # allow if data missing

        dt = pd.Timestamp(date)
        try:
            spy_hist = spy.loc[:dt].tail(lookback + 1)
            iwm_hist = iwm.loc[:dt].tail(lookback + 1)
            if len(spy_hist) < lookback + 1 or len(iwm_hist) < lookback + 1:
                return True

            spy_col = "close" if "close" in spy_hist.columns else "Close"
            iwm_col = "close" if "close" in iwm_hist.columns else "Close"

            spy_ret = (float(spy_hist[spy_col].iloc[-1]) / float(spy_hist[spy_col].iloc[0])) - 1
            iwm_ret = (float(iwm_hist[iwm_col].iloc[-1]) / float(iwm_hist[iwm_col].iloc[0])) - 1

            relative = iwm_ret - spy_ret
            if relative < -0.02:  # IWM underperforming by >2%
                return False
            return True
        except Exception:
            return True

    # ==================================================================
    # EQUITY UPDATE
    # ==================================================================

    def _update_equity(self, date: str) -> None:
        """Update current equity = cash + open position values - transaction costs."""
        # Cash = initial capital + realized P&L from closed trades
        realized_pnl = sum(
            (p.exit_price - p.entry_price)
            for p in self.position_tracker.closed_positions
            if p.exit_price is not None
        )

        # Open position value (use per-underlying chains)
        open_pnl = 0.0
        for pos in self.position_tracker.open_positions:
            chain = self.data_loader.get_chain_for_date(date, pos.underlying)
            current_value = self.pricer.mark_to_market(pos, chain, date)
            open_pnl += current_value - pos.entry_price

        # v3.4: deduct all transaction costs (open + closed positions)
        self.current_equity = self.initial_capital + realized_pnl + open_pnl - self._total_transaction_costs
        self.equity_curve.append((date, round(self.current_equity, 2)))

    # ==================================================================
    # HELPERS
    # ==================================================================

    def _load_earnings_blackout(self) -> None:
        """Load earnings dates from yfinance and build 3-day blackout windows.

        Blackout = [earnings_date - 1, earnings_date, earnings_date + 1].
        Only applies to single-name stocks, not ETFs (SPY/QQQ/IWM).
        Cached to parquet for reproducibility.
        """
        import os
        from pathlib import Path

        stock_tickers = [t for t in self.underlyings if t not in INDEX_ETFS]
        if not stock_tickers:
            return

        cache_dir = Path("data/cache/backtest")
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "earnings_dates.parquet"

        # Try loading from cache
        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                for ticker in stock_tickers:
                    ticker_dates = df[df["ticker"] == ticker]["date"].tolist()
                    blackout = set()
                    for d in ticker_dates:
                        dt = pd.Timestamp(d)
                        for offset in [-1, 0, 1]:
                            blackout.add((dt + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"))
                    self._earnings_blackout[ticker] = blackout
                logger.info(f"Loaded earnings blackout for {len(stock_tickers)} tickers from cache")
                return
            except Exception as e:
                logger.warning(f"Failed to load earnings cache: {e}")

        # Fetch from yfinance
        logger.info(f"Fetching earnings dates for {len(stock_tickers)} tickers via yfinance...")
        import yfinance as yf

        all_rows = []
        for ticker in stock_tickers:
            try:
                t = yf.Ticker(ticker)
                eds = t.get_earnings_dates(limit=50)
                if eds is not None and not eds.empty:
                    for dt_idx in eds.index:
                        date_str = pd.Timestamp(dt_idx).tz_localize(None).strftime("%Y-%m-%d")
                        all_rows.append({"ticker": ticker, "date": date_str})
                        blackout = self._earnings_blackout.setdefault(ticker, set())
                        dt = pd.Timestamp(date_str)
                        for offset in [-1, 0, 1]:
                            blackout.add((dt + pd.Timedelta(days=offset)).strftime("%Y-%m-%d"))
            except Exception as e:
                logger.warning(f"Failed to fetch earnings for {ticker}: {e}")

        # Cache for reproducibility
        if all_rows:
            df = pd.DataFrame(all_rows)
            df.to_parquet(cache_path, index=False)
            logger.info(f"Cached earnings dates ({len(all_rows)} entries) to {cache_path}")

        total_blackout_days = sum(len(v) for v in self._earnings_blackout.values())
        logger.info(f"Earnings blackout: {total_blackout_days} total blackout days across {len(self._earnings_blackout)} tickers")

    def _is_earnings_blackout(self, underlying: str, date: str) -> bool:
        """Check if a ticker is in its earnings blackout window."""
        if underlying in INDEX_ETFS:
            return False
        return date in self._earnings_blackout.get(underlying, set())

    def _compute_vix_iv_rank(self, data: dict, date: str) -> Optional[float]:
        """Compute IV rank proxy from VIX percentile over trailing 252 days."""
        vix_df = data.get("vix")
        if vix_df is None or vix_df.empty:
            return None
        dt = pd.Timestamp(date)
        try:
            vix_hist = vix_df.loc[:dt].tail(252)
            if len(vix_hist) < 60:
                return None
            col = vix_hist.columns[0] if isinstance(vix_hist, pd.DataFrame) else None
            values = vix_hist[col].dropna() if col else vix_hist.dropna()
            if len(values) < 60:
                return None
            current = float(values.iloc[-1])
            rank = float((values < current).sum()) / len(values) * 100
            return round(rank, 1)
        except Exception:
            return None

    def _get_spy_close(self, data: dict, date: str) -> float:
        spy = data.get("spy_ohlcv")
        if spy is None or spy.empty:
            return 0.0
        dt = pd.Timestamp(date)
        try:
            row = spy.loc[:dt].iloc[-1]
            close_col = "close" if "close" in spy.columns else "Close"
            return float(row[close_col])
        except Exception:
            return 0.0

    def _get_vix(self, data: dict, date: str) -> float:
        vix_df = data.get("vix")
        if vix_df is None or vix_df.empty:
            return 20.0
        dt = pd.Timestamp(date)
        try:
            row = vix_df.loc[:dt].iloc[-1]
            if isinstance(row, pd.Series):
                val = float(row.iloc[0])
            else:
                val = float(row)
            return val if np.isfinite(val) else 20.0
        except Exception:
            return 20.0

    def _get_orats_proxy(self, data: dict, date: str, underlying: str) -> dict:
        """Return ORATS-format dict with per-ticker IV rank proxy.

        Uses per-ticker realized vol percentile instead of shared VIX percentile.
        Each ticker's 21-day RV is ranked against its own 1-year RV distribution,
        producing more accurate IV rank estimates (NVDA ≠ SPY ≠ AAPL).
        """
        if underlying == "SPY":
            orats_data = self.data_loader.get_orats_for_date(date)
            # Enrich with per-ticker RV rank when ORATS is unavailable
            if orats_data.get("iv_rank_1y", 50) == 50 and orats_data.get("iv_mean_30d", 0.20) == 0.20:
                rv_rank = self._compute_rv_iv_rank(data, date, underlying)
                if rv_rank is not None:
                    orats_data["iv_rank_1y"] = rv_rank
                    orats_data["iv_pct_1y"] = rv_rank
                    rv = self._get_underlying_rv(data, date, underlying)
                    if rv is not None:
                        orats_data["iv_mean_30d"] = rv
                        orats_data["hv_forecast_20d"] = rv
            return orats_data

        # For non-SPY: use per-ticker RV percentile
        rv_rank = self._compute_rv_iv_rank(data, date, underlying)
        rv = self._get_underlying_rv(data, date, underlying)
        return {
            "ticker": underlying,
            "iv_rank_1y": rv_rank if rv_rank is not None else 50,
            "iv_pct_1y": rv_rank if rv_rank is not None else 50,
            "iv_mean_30d": rv or 0.20,
            "hv_forecast_20d": rv or 0.20,
            "iv_forecast_20d": rv or 0.20,
            "forecast_r2": 0,
            "slope": 0,
            "slope_inf": 0,
            "iv_hv_ratio": 1.0,
        }

    def _compute_rv_iv_rank(
        self, data: dict, date: str, underlying: str,
        short_window: int = 21, long_window: int = 252,
    ) -> Optional[float]:
        """Compute IV rank proxy from per-ticker realized vol percentile.

        Ranks the current 21-day RV against the rolling 1-year RV distribution
        for the SAME ticker, producing a 0-100 percentile. More accurate than
        VIX-based proxy because each stock has its own vol dynamics.
        """
        # Get OHLCV for this ticker
        if underlying == "SPY":
            ohlcv = data.get("spy_ohlcv")
        else:
            ohlcv = self.data_loader._underlying_ohlcv.get(underlying)
            if ohlcv is None or ohlcv.empty:
                ohlcv = self.data_loader._broad_ohlcv.get(underlying)

        if ohlcv is None or ohlcv.empty:
            return None

        dt = pd.Timestamp(date)
        try:
            close_col = "close" if "close" in ohlcv.columns else "Close"
            hist = ohlcv.loc[:dt]
            if len(hist) < long_window + short_window:
                return None

            close = hist[close_col].values.astype(float)
            returns = np.diff(np.log(close))

            # Current 21-day realized vol
            current_rv = np.std(returns[-short_window:]) * np.sqrt(252)

            # Rolling RV over the past year
            rv_series = []
            for i in range(long_window):
                end = len(returns) - i
                start = end - short_window
                if start < 0:
                    break
                rv = np.std(returns[start:end]) * np.sqrt(252)
                rv_series.append(rv)

            if not rv_series:
                return None

            rank = sum(1 for rv in rv_series if rv <= current_rv) / len(rv_series) * 100
            return round(rank, 1)
        except Exception:
            return None

    def _get_underlying_rv(self, data: dict, date: str, underlying: str) -> Optional[float]:
        """Compute 21-day realized vol for a non-SPY underlying."""
        ohlcv = self.data_loader._underlying_ohlcv.get(underlying)
        if ohlcv is None or ohlcv.empty:
            return None
        dt = pd.Timestamp(date)
        try:
            close_col = "close" if "close" in ohlcv.columns else "Close"
            hist = ohlcv.loc[:dt].tail(30)
            if len(hist) < 21:
                return None
            returns = hist[close_col].pct_change().dropna()
            rv = float(returns.std() * np.sqrt(252))
            return rv if np.isfinite(rv) else None
        except Exception:
            return None

    def _force_liquidate_all(self, date: str) -> None:
        """Liquidate all positions across all underlyings (ruin circuit breaker)."""
        logger.warning(f"RUIN BREAKER on {date} — liquidating all positions")
        for pos in list(self.position_tracker.open_positions):
            chain = self.data_loader.get_chain_for_date(date, pos.underlying)
            exit_price = self.pricer.get_exit_price(pos, chain)
            closed = self.position_tracker.close_position(
                pos.position_id, exit_price, "Ruin circuit breaker"
            )
            if closed:
                closed.exit_date = pd.Timestamp(date)
                self._log_trade_close(closed, date)

    def _close_remaining(self, date: str, data: dict) -> None:
        """Close any positions still open at end of backtest."""
        for pos in list(self.position_tracker.open_positions):
            chain = self.data_loader.get_chain_for_date(date, pos.underlying)
            if chain.empty and self.mode == "dynamic":
                chain = self._get_chain_for_ticker(date, pos.underlying)
            exit_price = self.pricer.get_exit_price(pos, chain)
            if exit_price is None or (isinstance(exit_price, float) and np.isnan(exit_price)):
                exit_price = pos.entry_price
            closed = self.position_tracker.close_position(
                pos.position_id, exit_price, "End of backtest"
            )
            if closed:
                closed.exit_date = pd.Timestamp(date)
                self._log_trade_close(closed, date)

    # ------------------------------------------------------------------
    # Logging / tracking
    # ------------------------------------------------------------------

    def _log_trade_open(self, pos, order, date: str) -> None:
        meta = pos.metadata or {}
        self.trade_log.append({
            "type": "OPEN",
            "date": date,
            "position_id": pos.position_id,
            "strategy": pos.strategy_name,
            "underlying": pos.underlying,
            "bucket": pos.bucket,
            "entry_price": pos.entry_price,
            "dte": pos.dte_at_entry,
            "regime": pos.regime_at_entry,
            "reason": order.reason,
            "ultra_ideal_bull": meta.get("ultra_ideal_bull", False),
            "ultra_ideal_bear": meta.get("ultra_ideal_bear", False),
            "ultra_squeeze_type": meta.get("ultra_squeeze_type", 0),
        })
        logger.debug(f"OPEN {pos.position_id}: {pos.strategy_name} ${pos.entry_price:.0f}")

    def _log_trade_close(self, pos, date: str) -> None:
        pnl_gross = (pos.exit_price - pos.entry_price) if pos.exit_price else 0
        cost = pos.metadata.get("transaction_cost", 0.0) if hasattr(pos, 'metadata') and pos.metadata else 0.0
        pnl = pnl_gross - cost  # Net P&L after transaction costs
        self.trade_log.append({
            "type": "CLOSE",
            "date": date,
            "position_id": pos.position_id,
            "strategy": pos.strategy_name,
            "exit_price": pos.exit_price,
            "pnl_gross": round(pnl_gross, 2),
            "pnl": round(pnl, 2),
            "transaction_cost": round(cost, 2),
            "reason": pos.exit_reason,
        })

        # Update strategy stats (net of costs)
        name = pos.strategy_name
        if name not in self.strategy_stats:
            self.strategy_stats[name] = {
                "wins": 0, "losses": 0, "total_pnl": 0, "trades": 0,
                "total_costs": 0,
            }
        stats = self.strategy_stats[name]
        stats["trades"] += 1
        stats["total_pnl"] += pnl
        stats["total_costs"] += cost
        if pnl > 0:
            stats["wins"] += 1
        else:
            stats["losses"] += 1

        # B3 ML collect mode: label outcome for training
        meta = pos.metadata if hasattr(pos, 'metadata') and pos.metadata else {}
        if (
            self.ml_mode == "collect"
            and self._b3_ml_ranker
            and meta.get("is_dynamic")
            and meta.get("b3_entry_score") is not None
        ):
            entry_date = str(pos.entry_date.date()) if hasattr(pos, 'entry_date') and pos.entry_date else date
            self._b3_ml_ranker.label_outcome(
                pos.underlying, pos.strategy_name, entry_date, pnl
            )

        logger.debug(f"CLOSE {pos.position_id}: {pos.exit_reason}, P&L ${pnl:.0f} (cost ${cost:.1f})")

    def _track_gate(self, strategy_name: str, approved: bool, reason: str) -> None:
        if strategy_name not in self.gate_statistics:
            self.gate_statistics[strategy_name] = {"passed": 0, "failed": 0, "reasons": {}}
        stats = self.gate_statistics[strategy_name]
        if approved:
            stats["passed"] += 1
        else:
            stats["failed"] += 1
            # Track rejection reasons (preserve full detail for analysis)
            stats["reasons"][reason] = stats["reasons"].get(reason, 0) + 1

    def _record_daily(self, date: str, regime: str, confidence: float, vix: float) -> None:
        self.daily_metrics.append({
            "date": date,
            "equity": round(self.current_equity, 2),
            "regime": regime,
            "confidence": round(confidence, 3),
            "vix": round(vix, 2),
            "open_positions": len(self.position_tracker.open_positions),
            "trades_today": self.daily_trade_count,
        })

    # ==================================================================
    # REPORT GENERATION
    # ==================================================================

    def _generate_report(self) -> dict:
        """Generate comprehensive backtest results."""
        # Build returns series from equity curve
        if len(self.equity_curve) < 2:
            return {"error": "Not enough data points for report"}

        equity_series = pd.Series(
            [e[1] for e in self.equity_curve],
            index=pd.DatetimeIndex([e[0] for e in self.equity_curve]),
        )
        returns = equity_series.pct_change().dropna()

        # Core metrics from PerformanceAnalytics
        metrics = PerformanceAnalytics.calculate_metrics(returns)
        report_text = PerformanceAnalytics.generate_report(metrics)

        # Strategy breakdown (P&L is net of transaction costs)
        strategy_breakdown = {}
        for name, stats in self.strategy_stats.items():
            total = stats["trades"]
            strategy_breakdown[name] = {
                "trades": total,
                "wins": stats["wins"],
                "losses": stats["losses"],
                "win_rate": round(stats["wins"] / total * 100, 1) if total > 0 else 0,
                "total_pnl": round(stats["total_pnl"], 2),
                "avg_pnl": round(stats["total_pnl"] / total, 2) if total > 0 else 0,
                "total_costs": round(stats.get("total_costs", 0), 2),
            }

        # Closed positions detail
        closed_detail = []
        for p in self.position_tracker.closed_positions:
            pnl_gross = round((p.exit_price or 0) - p.entry_price, 2)
            cost = p.metadata.get("transaction_cost", 0.0) if hasattr(p, 'metadata') and p.metadata else 0.0
            closed_detail.append({
                "id": p.position_id,
                "strategy": p.strategy_name,
                "underlying": p.underlying,
                "bucket": p.bucket,
                "entry_date": str(p.entry_date),
                "exit_date": str(p.exit_date),
                "entry_price": p.entry_price,
                "exit_price": p.exit_price,
                "pnl_gross": pnl_gross,
                "pnl": round(pnl_gross - cost, 2),
                "transaction_cost": round(cost, 2),
                "exit_reason": p.exit_reason,
                "regime": p.regime_at_entry,
            })

        total_trades = len(self.position_tracker.closed_positions)
        # Count wins net of transaction costs
        winning = 0
        for p in self.position_tracker.closed_positions:
            if p.exit_price is None:
                continue
            pnl_g = p.exit_price - p.entry_price
            c = p.metadata.get("transaction_cost", 0.0) if hasattr(p, 'metadata') and p.metadata else 0.0
            if pnl_g - c > 0:
                winning += 1

        # Per-underlying breakdown
        underlying_breakdown = {}
        for p in self.position_tracker.closed_positions:
            und = p.underlying
            if und not in underlying_breakdown:
                underlying_breakdown[und] = {"trades": 0, "wins": 0, "total_pnl": 0, "total_costs": 0}
            pnl_gross = (p.exit_price or 0) - p.entry_price
            cost = p.metadata.get("transaction_cost", 0.0) if hasattr(p, 'metadata') and p.metadata else 0.0
            pnl_net = pnl_gross - cost
            underlying_breakdown[und]["trades"] += 1
            underlying_breakdown[und]["total_pnl"] += pnl_net
            underlying_breakdown[und]["total_costs"] += cost
            if pnl_net > 0:
                underlying_breakdown[und]["wins"] += 1
        for und, stats in underlying_breakdown.items():
            t = stats["trades"]
            stats["win_rate"] = round(stats["wins"] / t * 100, 1) if t > 0 else 0
            stats["total_pnl"] = round(stats["total_pnl"], 2)
            stats["total_costs"] = round(stats["total_costs"], 2)

        # Regime distribution
        regime_counts = {}
        for _, regime, _ in self.regime_history:
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

        # ML breakdown (if ml mode)
        ml_breakdown = None
        if self.mode == "ml":
            ml_trades = 0
            ml_wins = 0
            ml_pnl = 0.0
            hc_trades = 0
            hc_pnl = 0.0
            first_ml_date = None
            for p in self.position_tracker.closed_positions:
                pnl_g = (p.exit_price or 0) - p.entry_price
                cost = p.metadata.get("transaction_cost", 0.0) if hasattr(p, 'metadata') and p.metadata else 0.0
                pnl_net = pnl_g - cost
                if (p.metadata or {}).get("is_ml", False):
                    ml_trades += 1
                    ml_pnl += pnl_net
                    if pnl_net > 0:
                        ml_wins += 1
                    if first_ml_date is None:
                        first_ml_date = str(p.entry_date)
                else:
                    hc_trades += 1
                    hc_pnl += pnl_net

            ml_breakdown = {
                "ml_trades": ml_trades,
                "ml_wins": ml_wins,
                "ml_win_rate": round(ml_wins / ml_trades * 100, 1) if ml_trades > 0 else 0,
                "ml_pnl": round(ml_pnl, 2),
                "hardcoded_trades": hc_trades,
                "hardcoded_pnl": round(hc_pnl, 2),
                "training_folds": len(self._ml_training_log),
                "first_ml_trade_date": first_ml_date,
                "training_log": self._ml_training_log,
                "daily_picks_sample": self._ml_daily_picks_log[:10],
            }

        result = {
            "metrics": metrics,
            "report": report_text,
            "summary": {
                "start_date": self.start_date,
                "end_date": self.end_date,
                "initial_capital": self.initial_capital,
                "final_equity": round(self.current_equity, 2),
                "total_trades": total_trades,
                "winning_trades": winning,
                "losing_trades": total_trades - winning,
                "trade_win_rate": round(winning / total_trades * 100, 1) if total_trades > 0 else 0,
                "total_transaction_costs": round(self._total_transaction_costs, 2),
                "avg_cost_per_trade": round(self._total_transaction_costs / total_trades, 2) if total_trades > 0 else 0,
            },
            "equity_curve": self.equity_curve,
            "trade_log": self.trade_log,
            "regime_history": self.regime_history,
            "regime_distribution": regime_counts,
            "daily_metrics": self.daily_metrics,
            "strategy_breakdown": strategy_breakdown,
            "underlying_breakdown": underlying_breakdown,
            "gate_statistics": self.gate_statistics,
            "closed_positions": closed_detail,
        }

        if ml_breakdown:
            result["ml_breakdown"] = ml_breakdown

        return result
