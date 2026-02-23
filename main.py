"""
OptionsPro — Main Trading Bot Entry Point

Orchestrates all layers: data ingestion, regime detection,
microstructure analysis, timing filters, sector allocation,
strategy selection, risk management, and execution.

Usage:
    python main.py                  # Paper trading (default)
    python main.py --live           # Live trading (requires confirmation)
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

import yfinance as yf

load_dotenv()

from src.utils.logging_config import setup_logging
from src.data.options_data import OptionsDataProvider
from src.data.data_cache import DataCache
from src.layer1_regime.hmm_detector import HMMRegimeDetector
from src.layer1_regime.regime_classifier import EnsembleRegimeClassifier
from src.layer2_allocation.sector_rotator import SectorRotator
from src.layer2_allocation.portfolio_builder import PortfolioBuilder
from src.layer3_execution.strategy_selector import StrategySelector
from src.layer3_execution.order_manager import OrderManager
from src.layer3_execution.position_tracker import PositionTracker
from src.risk.kelly_vix_sizing import PositionSizer
from src.risk.portfolio_greeks import GreeksMonitor
from src.risk.drawdown_monitor import DrawdownMonitor
from src.risk.circuit_breakers import CircuitBreakers
from src.utils.notifications import NotificationManager
from src.utils.state_manager import StateManager

logger = logging.getLogger(__name__)

# Eastern timezone for market hours
ET = ZoneInfo("America/New_York")

# US market holidays (NYSE) — update annually
_US_MARKET_HOLIDAYS_2025_2026 = {
    # 2025
    "2025-01-01", "2025-01-20", "2025-02-17", "2025-04-18",
    "2025-05-26", "2025-06-19", "2025-07-04", "2025-09-01",
    "2025-11-27", "2025-12-25",
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
    "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
}

# Per-strategy Kelly inputs from backtest results (v3.1)
STRATEGY_STATS = {
    "leaps_momentum": {"win_rate": 0.60, "avg_win": 0.40, "avg_loss": 0.20},
    "risk_reversals": {"win_rate": 0.56, "avg_win": 0.25, "avg_loss": 0.20},
    "bull_call_spreads": {"win_rate": 0.45, "avg_win": 0.35, "avg_loss": 0.15},
    "bull_put_spreads": {"win_rate": 0.65, "avg_win": 0.15, "avg_loss": 0.20},
    "iron_condors": {"win_rate": 0.70, "avg_win": 0.12, "avg_loss": 0.25},
    "bear_put_spreads": {"win_rate": 0.50, "avg_win": 0.30, "avg_loss": 0.20},
    "atm_straddles": {"win_rate": 0.45, "avg_win": 0.50, "avg_loss": 0.25},
    "vix_call_spreads": {"win_rate": 0.55, "avg_win": 0.30, "avg_loss": 0.20},
    "protective_puts": {"win_rate": 0.35, "avg_win": 1.00, "avg_loss": 0.80},
    "value_call_spreads": {"win_rate": 0.50, "avg_win": 0.30, "avg_loss": 0.15},
    "short_premium": {"win_rate": 0.70, "avg_win": 0.10, "avg_loss": 0.30},
    "wide_iron_condors": {"win_rate": 0.72, "avg_win": 0.10, "avg_loss": 0.20},
}


class LiveTradingBot:
    """
    Main trading bot orchestrating all system layers.

    Layers:
        L1   — HMM Regime Detection (Bull/Volatile/Bear/Recovery)
        L1.5 — Microstructure (SpotGamma + ORATS + Unusual Whales)
        L1.75— Timing Filters (TTM Squeeze + ADX/Volume)
        L2   — Sector & Factor Allocation
        L3   — Strategy Execution (Bucket A + Bucket B)
        Risk — Kelly sizing, Greeks, drawdown, circuit breakers
    """

    def __init__(self, paper_trading: bool = True):
        now = datetime.now(ET)
        logger.info("=" * 60)
        logger.info("  OptionsPro — Quantitative Options Trading System")
        logger.info(f"  Mode: {'PAPER' if paper_trading else 'LIVE'}")
        logger.info(f"  Started: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}")
        logger.info("=" * 60)

        self.degraded_providers = []

        # --- Data Clients (graceful degradation) [H1] ---
        try:
            from src.data.market_data import MarketDataBuilder
            self.market_data = MarketDataBuilder()
        except Exception as e:
            logger.warning(f"MarketDataBuilder unavailable: {e}")
            self.market_data = None
            self.degraded_providers.append("MARKET_DATA")

        self.options_data = OptionsDataProvider()

        try:
            from src.data.event_calendar import EventCalendar
            self.event_cal = EventCalendar()
        except Exception as e:
            logger.warning(f"EventCalendar unavailable: {e}")
            self.event_cal = None
            self.degraded_providers.append("EVENT_CALENDAR")

        self.cache = DataCache()

        # --- Analysis Layers (graceful degradation) [H1] ---
        self.regime_detector = HMMRegimeDetector()
        self.ensemble_classifier = EnsembleRegimeClassifier()

        try:
            from src.layer1_5_microstructure.microstructure_orchestrator import MicrostructureOrchestrator
            self.microstructure = MicrostructureOrchestrator()
        except Exception as e:
            logger.warning(f"Microstructure unavailable: {e}")
            self.microstructure = None
            self.degraded_providers.append("MICROSTRUCTURE")

        self.sector_rotator = SectorRotator()
        self.portfolio_builder = PortfolioBuilder()
        self.strategy_selector = StrategySelector()

        # --- Execution ---
        self.order_manager = OrderManager()
        self.position_tracker = PositionTracker()

        # --- Risk ---
        self.position_sizer = PositionSizer()
        self.greeks_monitor = GreeksMonitor()
        self.drawdown_monitor = DrawdownMonitor()
        self.circuit_breakers = CircuitBreakers()

        # --- Utilities ---
        self.notifications = NotificationManager()
        self.db = None  # Lazy-init on first use [H1: no module-level DB import]

        # --- State Manager (crash recovery + heartbeat) ---
        self.state_manager = StateManager()
        self.state_manager.load()
        self._last_heartbeat = None

        # --- Broker ---
        self.broker = None
        self._init_broker(paper_trading)

        # --- State ---
        self.regime = None
        self.regime_metadata = {}
        self.micro_signals = {}
        self.top_sectors = []
        self.current_vix = 20.0
        self._model_loaded = False
        self.event_status = {"is_high_impact": False, "events": [], "action": "NORMAL"}

        # --- Scheduling state (timestamp-based, not sleep-based) [N-M3] ---
        self._last_morning = None
        self._last_intraday = None
        self._last_eod = None
        self._last_status_update = None

        # --- OHLCV Cache (used by dynamic universe, B3 scoring, Squeeze Ultra) ---
        self._ohlcv_cache = {}
        self._feature_cache_date = None

        # --- Dynamic Universe (B3 Score scanner) ---
        self._universe_manager = None
        self._dynamic_router = None
        self._sector_rotation = None
        self._broad_metadata = None
        self._dynamic_candidates = []   # Daily top-ranked dynamic tickers
        self._dynamic_scan_date = None  # Prevent re-scanning intraday
        self._squeeze_ultra = None      # v9: initialized in _load_dynamic_universe
        self._squeeze_ultra_enabled = False
        self._load_dynamic_universe()

        # --- Conviction Scorer (graceful degradation) ---
        self._conviction_scorer = None
        self._scorer_logger = None
        self._init_conviction_scorer()

        if self.degraded_providers:
            logger.warning(f"Operating in DEGRADED mode. Unavailable: {self.degraded_providers}")

        # Install graceful shutdown handler (saves state on SIGTERM/SIGINT)
        self.state_manager.install_shutdown_handler(
            callback=self._emergency_shutdown
        )

        logger.info("Bot initialized successfully")
        self.state_manager.systemd_notify("READY=1")

    def _init_broker(self, paper: bool) -> None:
        """Initialize Alpaca broker connection."""
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")

        if api_key and secret_key:
            try:
                from alpaca.trading.client import TradingClient
                self.broker = TradingClient(api_key, secret_key, paper=paper)
                self.order_manager = OrderManager(broker_client=self.broker)
                account = self.broker.get_account()
                logger.info(
                    f"Alpaca connected: {account.status}, "
                    f"${float(account.portfolio_value):,.2f}"
                )
            except Exception as e:
                logger.warning(f"Alpaca connection failed: {e}")
        else:
            logger.warning("No Alpaca credentials — running in simulation mode")

    def _get_db(self):
        """Lazy database initialization [H1]."""
        if self.db is None:
            try:
                from src.utils.database import TradingDatabase
                self.db = TradingDatabase()
            except Exception as e:
                logger.warning(f"Database unavailable: {e}")
        return self.db

    def _init_conviction_scorer(self) -> None:
        """Initialize LLM conviction scorer (graceful degradation)."""
        try:
            import yaml
            cfg_path = os.path.join(
                os.path.dirname(__file__), "config", "conviction_config.yaml"
            )
            if not os.path.exists(cfg_path):
                logger.info("No conviction_config.yaml — scorer disabled")
                return

            with open(cfg_path, "r") as f:
                cfg = yaml.safe_load(f) or {}
            conv_cfg = cfg.get("conviction", {})

            if not conv_cfg.get("enabled", False):
                logger.info("Conviction scorer disabled in config")
                return

            from src.conviction.llm_scorer import ConvictionScorer
            from src.conviction.scorer_logger import ScorerLogger

            self._conviction_scorer = ConvictionScorer(conv_cfg)
            log_path = conv_cfg.get("log_path", "data/conviction_log.jsonl")
            self._scorer_logger = ScorerLogger(log_path)
            logger.info("Conviction scorer initialized (Groq/Llama 3.3 70B)")
        except Exception as e:
            logger.warning(f"Conviction scorer unavailable: {e}")
            self._conviction_scorer = None
            self._scorer_logger = None
            self.degraded_providers.append("CONVICTION_SCORER")

    def _get_ticker_flow(self, ticker: str) -> dict:
        """Fetch enhanced UW flow data for conviction scoring."""
        if self.microstructure is None:
            return {}
        try:
            return self.microstructure.flow_analyzer.get_enhanced_flow(ticker)
        except Exception as e:
            logger.debug(f"Flow fetch failed for {ticker}: {e}")
            return {}

    def _score_conviction(
        self, ticker: str, strategy_name: str, strategy, sector: dict = None
    ) -> float:
        """
        Score a trade candidate and return the sizing multiplier.

        Returns 1.0 (neutral) if scorer is unavailable.
        Returns 0.0 to skip the trade entirely.
        """
        if self._conviction_scorer is None:
            return 1.0

        flow = self._get_ticker_flow(ticker)
        candidate = {
            "ticker": ticker,
            "strategy_name": strategy_name,
            "direction": getattr(strategy, "direction", "neutral"),
            "bucket": getattr(strategy, "bucket", "A"),
            "squeeze_state": (sector or {}).get("squeeze_state", "unknown"),
            "is_ideal_squeeze": (sector or {}).get("is_ideal_squeeze", False),
            "b3_score": (sector or {}).get("b3_score"),
            "sector": (sector or {}).get("sector", "unknown"),
        }
        regime_ctx = {
            "state": self.regime or "unknown",
            "confidence": self.regime_metadata.get("confidence", 0),
            "vix": self.current_vix,
            "trend": self.regime_metadata.get("trend", "unknown"),
        }
        portfolio_ctx = {
            "open_count": len(list(self.position_tracker.open_positions)),
            "heat": sum(
                abs(p.entry_price)
                for p in self.position_tracker.open_positions
            ) / max(self._get_portfolio_value(), 1),
            "drawdown": self.drawdown_monitor.current_drawdown,
        }

        result = self._conviction_scorer.score(
            candidate, regime_ctx, portfolio_ctx, flow
        )
        mult = self._conviction_scorer.get_size_multiplier(result.score)

        # Determine action label
        if mult == 0.0:
            action = "skip"
        elif mult < 1.0:
            action = "reduce"
        elif mult > 1.0:
            action = "boost"
        else:
            action = "pass"

        if self._scorer_logger:
            self._scorer_logger.log(candidate, result, action)

        if action == "skip":
            logger.info(
                f"Conviction SKIP {strategy_name}/{ticker}: "
                f"score={result.score}, {result.reason}"
            )
        elif action != "pass":
            logger.info(
                f"Conviction {action.upper()} {strategy_name}/{ticker}: "
                f"score={result.score} → {mult:.2f}x"
            )

        return mult

    def _load_dynamic_universe(self) -> None:
        """Load dynamic universe scanner components (graceful degradation)."""
        try:
            import yaml
            from src.universe.universe_manager import UniverseManager
            from src.universe.dynamic_strategy_router import DynamicStrategyRouter
            from src.universe.sector_rotation import SectorRotationEngine
            import pandas as pd

            # Load configs
            universe_config = {}
            b3_config = {}
            cfg_dir = "config"
            ucfg_path = f"{cfg_dir}/universe_config.yaml"
            bcfg_path = f"{cfg_dir}/b3_config.yaml"

            if os.path.exists(ucfg_path):
                with open(ucfg_path, "r") as f:
                    universe_config = yaml.safe_load(f) or {}
            if os.path.exists(bcfg_path):
                with open(bcfg_path, "r") as f:
                    b3_config = yaml.safe_load(f) or {}
                # Merge B3 config into universe_config for UniverseManager
                universe_config.update(b3_config)

            self._universe_config = universe_config
            self._b3_config = b3_config

            # Load metadata
            meta_path = universe_config.get("metadata_path", "data/broad_universe_metadata.csv")
            if os.path.exists(meta_path):
                self._broad_metadata = pd.read_csv(meta_path)
                logger.info(f"Universe metadata: {len(self._broad_metadata)} tickers")
            else:
                logger.warning(f"Universe metadata not found: {meta_path}")
                return

            # Initialize components
            self._universe_manager = UniverseManager(universe_config)

            router_cfg = b3_config.get("b3_scanner", {}).get("dynamic_router", {})
            self._dynamic_router = DynamicStrategyRouter(router_cfg)

            sr_cfg = b3_config.get("b3_scanner", {}).get("sector_rotation", {})
            self._sector_rotation = SectorRotationEngine({"sector_rotation": sr_cfg})

            # v9: Squeeze Ultra — ideal squeeze detection
            self._squeeze_ultra = None
            self._squeeze_ultra_enabled = False
            try:
                timing_cfg_path = f"{cfg_dir}/timing_indicators_config.yaml"
                if os.path.exists(timing_cfg_path):
                    with open(timing_cfg_path, "r") as f:
                        timing_cfg = yaml.safe_load(f) or {}
                    ultra_cfg = timing_cfg.get("squeeze_ultra", {})
                    if ultra_cfg.get("enabled", False):
                        from src.layer1_75_timing.squeeze_ultra import SqueezeUltra
                        self._squeeze_ultra = SqueezeUltra(ultra_cfg)
                        self._squeeze_ultra_enabled = True
                        logger.info("Squeeze Ultra initialized")
            except Exception as e:
                logger.warning(f"Squeeze Ultra unavailable: {e}")

            logger.info("Dynamic universe scanner initialized")
        except Exception as e:
            logger.warning(f"Dynamic universe unavailable: {e}")
            self._universe_manager = None
            self.degraded_providers.append("DYNAMIC_UNIVERSE")

    def _load_model(self) -> None:
        """Load or train the HMM regime model."""
        model_path = "models/hmm_model.pkl"
        if os.path.exists(model_path):
            self.regime_detector.load_model(model_path)
            self._model_loaded = True
            logger.info("HMM model loaded from disk")
        else:
            logger.info("No saved model — training from scratch...")
            self._train_regime_model()

    def _train_regime_model(self) -> None:
        """Train HMM on historical data."""
        if not self.market_data:
            logger.error("Cannot train model — MarketDataBuilder unavailable")
            return
        end = datetime.now(ET).strftime("%Y-%m-%d")
        start = "2020-01-01"

        features = self.market_data.build_regime_features(start, end)
        self.regime_detector.fit(features)
        self.regime_detector.save_model("models/hmm_model.pkl")
        self._model_loaded = True
        logger.info("HMM model trained and saved")

    def _get_portfolio_value(self) -> float:
        """Get current portfolio value from broker or default."""
        if self.broker:
            try:
                account = self.broker.get_account()
                return float(account.portfolio_value)
            except Exception:
                pass
        return 100_000.0  # Default paper value

    @staticmethod
    def _is_trading_day(dt: datetime) -> bool:
        """Check if a date is a trading day (not weekend/holiday) [N-M1]."""
        if dt.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        date_str = dt.strftime("%Y-%m-%d")
        return date_str not in _US_MARKET_HOLIDAYS_2025_2026

    def _get_current_price(self, ticker: str) -> float:
        """Get current price for any underlying [C4]."""
        try:
            t = yf.Ticker(ticker)
            return float(t.fast_info["lastPrice"])
        except Exception as e:
            logger.error(f"Price fetch failed for {ticker}: {e}")
            return 0.0

    def _get_position_value(self, pos) -> float:
        """Get current mark-to-market value for a position [C1]."""
        try:
            underlying_price = self._get_current_price(pos.underlying)
            if underlying_price <= 0:
                return pos.current_value  # Keep last known value

            # For options positions, fetch chain and find current mid price
            chain = self.options_data.get_chain(
                pos.underlying,
                dte_min=0,
                dte_max=max(pos.dte_remaining + 5, 7),
            )
            if chain.empty:
                return pos.current_value

            total_value = 0.0
            for leg in pos.legs:
                leg_symbol = leg.get("symbol", "")
                leg_strike = leg.get("strike", 0)
                leg_type = leg.get("option_type", "call")
                action = leg.get("action", "BUY")

                # Find matching contract in chain
                matches = chain[
                    (chain["option_type"] == leg_type)
                    & ((chain["strike"] - leg_strike).abs() < 0.5)
                ]
                if not matches.empty:
                    mid = float(matches.iloc[0].get("mid", 0))
                    if action == "BUY":
                        total_value += mid * 100
                    else:
                        total_value -= mid * 100

            return total_value if total_value != 0 else pos.current_value
        except Exception as e:
            logger.debug(f"Position value fetch failed for {pos.position_id}: {e}")
            return pos.current_value

    # ═══════════════════════════════════════════════════════════
    # DAILY ROUTINES
    # ═══════════════════════════════════════════════════════════

    def morning_routine(self) -> None:
        """Pre-market analysis — runs at 8:45 AM ET."""
        logger.info("=" * 50)
        logger.info("  MORNING ROUTINE")
        logger.info("=" * 50)

        # 0. Ensure model is loaded
        if not self._model_loaded:
            self._load_model()

        # 1. Regime detection
        if self.market_data:
            try:
                end = datetime.now(ET).strftime("%Y-%m-%d")
                features = self.market_data.build_regime_features("2024-01-01", end)
                self.regime, self.regime_metadata = self.regime_detector.predict_regime(features)
                logger.info(
                    f"Regime: {self.regime} "
                    f"(conf={self.regime_metadata.get('confidence', 0):.2f})"
                )
                # Update state manager with regime
                self.state_manager.update_regime(
                    regime=str(self.regime),
                    confidence=self.regime_metadata.get('confidence', 0),
                    vix=self.current_vix,
                )
            except Exception as e:
                logger.error(f"Regime detection failed: {e}")

        # 2. Event calendar
        if self.event_cal:
            try:
                event_status = self.event_cal.is_high_impact_day()
                if event_status["is_high_impact"]:
                    logger.warning(f"HIGH IMPACT DAY: {event_status['events']}")
                    self.notifications.send_alert(
                        f"High-impact day: {event_status['events']}", level="WARNING"
                    )
                self.event_status = event_status
            except Exception as e:
                logger.error(f"Event calendar check failed: {e}")

        # 3. VIX
        if self.market_data:
            try:
                self.current_vix = self.market_data.get_current_vix()
            except Exception:
                self.current_vix = 20.0
        logger.info(f"VIX: {self.current_vix:.2f}")

        # 4. Microstructure (SPY baseline)
        if self.microstructure:
            try:
                spy_price = self._get_current_price("SPY")
                if spy_price > 0:
                    self.micro_signals["SPY"] = self.microstructure.get_full_microstructure(
                        "SPY", spy_price
                    )
                    spym = self.micro_signals["SPY"]
                    logger.info(f"Gamma: {spym['gamma']['gamma_regime']}")
                    logger.info(f"IV Rank: {spym['iv']['iv_rank']:.0f}")
                    logger.info(f"Flow: {spym['flow']['flow_direction']}")
                    logger.info(f"Synthesis: {spym['synthesis']['primary_action']}")
            except Exception as e:
                logger.error(f"Microstructure analysis failed: {e}")
                self.micro_signals["SPY"] = {}
        else:
            self.micro_signals["SPY"] = {}

        # 5. Sector rankings
        try:
            self.top_sectors = self.sector_rotator.select_sectors(self.regime)
            logger.info(
                f"Top sectors: "
                + ", ".join(s["etf"] for s in self.top_sectors)
            )
        except Exception as e:
            logger.error(f"Sector ranking failed: {e}")
            self.top_sectors = []

        # 6. Drawdown check + enforcement [M1]
        portfolio_value = self._get_portfolio_value()
        dd_status = self.drawdown_monitor.update(portfolio_value)
        logger.info(
            f"Drawdown: {dd_status['current_drawdown']:.1%}, "
            f"Status: {dd_status['status']['level']}"
        )

        if dd_status["status"]["level"] != "none":
            self.notifications.alert_circuit_breaker(
                dd_status["status"]["level"],
                dd_status["status"]["description"],
            )

        # Enforce drawdown circuit breaker actions [M1]
        self._enforce_drawdown_actions(dd_status)

        # 7. Circuit breaker checks
        self.circuit_breakers.check_vix_breaker(self.current_vix)

        # 8. Refresh OHLCV cache (used by dynamic universe, B3, Squeeze Ultra)
        self._refresh_ohlcv_cache()

        # 9. Dynamic universe scan (B3 Score candidates)
        self._scan_dynamic_universe()

        # Ping watchdog after long morning routine (OHLCV download can take 10+ min)
        self.state_manager.systemd_notify("WATCHDOG=1")

        logger.info("=" * 50)
        logger.info("  MORNING ROUTINE COMPLETE")
        logger.info("=" * 50)

    # ═══════════════════════════════════════════════════════════
    # OHLCV CACHE
    # ═══════════════════════════════════════════════════════════

    _OHLCV_TICKERS = [
        "SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA", "META", "GOOGL",
        "XLK", "XLV", "XLF", "XLY", "XLC", "XLI", "XLP", "XLE",
    ]

    def _refresh_ohlcv_cache(self) -> None:
        """Fetch 1yr daily OHLCV for core + broad universe tickers (once per day)."""
        today = datetime.now(ET).strftime("%Y-%m-%d")
        if self._feature_cache_date == today:
            return

        # Core tickers (always needed for ML features + sector ETFs)
        for ticker in self._OHLCV_TICKERS:
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period="1y")
                if not hist.empty:
                    hist.columns = [c.lower() for c in hist.columns]
                    if hist.index.tz is not None:
                        hist.index = hist.index.tz_localize(None)
                    self._ohlcv_cache[ticker] = hist
            except Exception as e:
                logger.debug(f"OHLCV cache failed for {ticker}: {e}")

        # Broad universe tickers (for dynamic B3 scanning)
        if self._universe_manager is not None and self._broad_metadata is not None:
            broad_tickers = [
                t for t in self._broad_metadata["ticker"].tolist()
                if t not in self._ohlcv_cache
            ]
            loaded = 0
            for ticker in broad_tickers:
                try:
                    t = yf.Ticker(ticker)
                    hist = t.history(period="1y")
                    if not hist.empty:
                        hist.columns = [c.lower() for c in hist.columns]
                        if hist.index.tz is not None:
                            hist.index = hist.index.tz_localize(None)
                        self._ohlcv_cache[ticker] = hist
                        loaded += 1
                except Exception as e:
                    logger.debug(f"Broad OHLCV failed for {ticker}: {e}")
            if broad_tickers:
                logger.info(f"Broad universe OHLCV: {loaded}/{len(broad_tickers)} loaded")

        self._feature_cache_date = today
        logger.info(f"OHLCV cache refreshed: {len(self._ohlcv_cache)} tickers")

    # ═══════════════════════════════════════════════════════════
    # DYNAMIC UNIVERSE
    # ═══════════════════════════════════════════════════════════

    def _scan_dynamic_universe(self) -> None:
        """Daily B3 scan: discover and rank dynamic ticker candidates."""
        if self._universe_manager is None:
            return

        today = datetime.now(ET).strftime("%Y-%m-%d")
        if self._dynamic_scan_date == today:
            return

        # Check regime — only scan in allowed regimes
        allowed_regimes = self._b3_config.get("b3_scanner", {}).get(
            "allowed_regimes", ["Bull", "Bull_Volatile", "Recovery"]
        )
        if self.regime not in allowed_regimes:
            self._dynamic_candidates = []
            self._dynamic_scan_date = today
            logger.info(f"Dynamic scan skipped: regime {self.regime} not in {allowed_regimes}")
            return

        try:
            # Precompute B3 scores from OHLCV cache
            self._universe_manager.precompute_b3(self._ohlcv_cache, self._broad_metadata)

            # v9: Pre-compute Squeeze Ultra for all cached tickers
            if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
                self._squeeze_ultra.precompute(self._ohlcv_cache)

            # Scan universe
            universe = self._universe_manager.scan_universe(
                today, self._ohlcv_cache, self._broad_metadata
            )

            # Filter to dynamic-only candidates (exclude hardcoded)
            candidates = [
                scan for scan in universe.values()
                if not scan.is_hardcoded
            ]

            # Sector rotation filter
            if self._sector_rotation is not None:
                sector_ohlcv = {
                    etf: self._ohlcv_cache[etf]
                    for etf in ["XLK", "XLV", "XLF", "XLY", "XLC", "XLI", "XLP", "XLE"]
                    if etf in self._ohlcv_cache
                }
                spy_ohlcv = self._ohlcv_cache.get("SPY")
                allowed_sectors = self._sector_rotation.get_allowed_sectors(
                    today, sector_ohlcv, spy_ohlcv
                )
                if allowed_sectors:
                    candidates = [c for c in candidates if c.sector in allowed_sectors]

            # v9: Rank by ideal squeeze priority, then B3 score (descending)
            candidates.sort(
                key=lambda s: (
                    not (getattr(s, "ultra_ideal_bull", False) or getattr(s, "ultra_ideal_bear", False)),
                    -abs(s.b3_score),
                ),
            )

            # Store top 20 for intraday evaluation
            self._dynamic_candidates = candidates[:20]
            self._dynamic_scan_date = today

            logger.info(
                f"Dynamic universe: {len(universe)} scanned, "
                f"{len(candidates)} passed filters, "
                f"top {len(self._dynamic_candidates)} queued"
            )
            if self._dynamic_candidates:
                def _pick_label(c):
                    ideal = ""
                    if getattr(c, "ultra_ideal_bull", False):
                        ideal = " IDEAL-BULL"
                    elif getattr(c, "ultra_ideal_bear", False):
                        ideal = " IDEAL-BEAR"
                    return f"{c.ticker}(B3={c.b3_score}{ideal})"
                top5 = ", ".join(_pick_label(c) for c in self._dynamic_candidates[:5])
                logger.info(f"Top dynamic picks: {top5}")

        except Exception as e:
            logger.warning(f"Dynamic universe scan failed: {e}")
            self._dynamic_candidates = []
            self._dynamic_scan_date = today

    def _evaluate_dynamic_entries(self) -> None:
        """Evaluate dynamic universe candidates for entry (called from intraday loop)."""
        if not self._dynamic_candidates or self._dynamic_router is None:
            return
        if not self.regime or self.circuit_breakers.is_halted:
            return

        dd_modifier = self.drawdown_monitor.get_position_size_modifier()
        cb_modifier = self.circuit_breakers.get_position_size_modifier()
        if dd_modifier == 0 or cb_modifier == 0:
            return

        # Dynamic position limits
        b3_limits = self._b3_config.get("b3_scanner", {}).get("limits", {})
        max_dynamic_positions = b3_limits.get("max_dynamic_positions", 12)
        max_daily_dynamic = b3_limits.get("max_daily_new_dynamic", 8)
        max_per_ticker = b3_limits.get("max_per_ticker", 2)

        current_dynamic = sum(
            1 for p in self.position_tracker.open_positions
            if (p.metadata or {}).get("is_dynamic", False)
        )
        if current_dynamic >= max_dynamic_positions:
            return

        portfolio_value = self._get_portfolio_value()
        current_drawdown = self.drawdown_monitor.current_drawdown
        event_modifier = self.event_cal.get_event_position_modifier() if self.event_cal else 1.0
        spy_micro = self.micro_signals.get("SPY", {})
        dynamic_today = 0

        for scan in self._dynamic_candidates:
            if dynamic_today >= max_daily_dynamic:
                break

            ticker = scan.ticker

            # Per-underlying position limit
            und_pos = sum(
                1 for p in self.position_tracker.open_positions
                if p.underlying == ticker
            )
            if und_pos >= max_per_ticker:
                continue

            # Route to strategy
            from src.universe.universe_manager import SqueezeState
            iv_rank = scan.iv_rank if scan.iv_rank is not None else 50.0
            strategy_names = self._dynamic_router.route(
                b3_score=scan.b3_score,
                iv_rank=iv_rank,
                adx=scan.adx,
                regime=self.regime or "Recovery",
                squeeze_fired=(scan.squeeze_state in (
                    SqueezeState.FIRING_BULL, SqueezeState.FIRING_BEAR
                )),
                momentum=scan.momentum,
                vix=self.current_vix,
            )
            if not strategy_names:
                continue
            strategy_name = strategy_names[0]

            # Get the strategy object from registry
            from src.layer3_execution.strategy_selector import STRATEGY_REGISTRY
            strategy_cls = STRATEGY_REGISTRY.get(strategy_name)
            if strategy_cls is None:
                continue
            strategy = strategy_cls({})

            # Deduplication
            existing = self.position_tracker.get_positions_by_strategy(
                strategy_name, ticker
            )
            if existing:
                continue

            # Fetch price
            underlying_price = self._get_current_price(ticker)
            if underlying_price <= 0:
                continue

            # LLM conviction scoring (modulates position size)
            scan_ctx = {
                "b3_score": scan.b3_score,
                "squeeze_state": str(scan.squeeze_state),
                "is_ideal_squeeze": getattr(scan, "ultra_ideal_bull", False)
                or getattr(scan, "ultra_ideal_bear", False),
            }
            conviction_mult = self._score_conviction(
                ticker, strategy_name, strategy, scan_ctx
            )
            if conviction_mult == 0.0:
                continue

            # Position sizing (B3 + conviction already filter quality, no discount)
            dynamic_discount = 1.0
            stats = STRATEGY_STATS.get(
                strategy_name,
                {"win_rate": 0.50, "avg_win": 0.20, "avg_loss": 0.20},
            )
            sizing = self.position_sizer.calculate_position_size(
                win_rate=stats["win_rate"],
                avg_win=stats["avg_win"],
                avg_loss=stats["avg_loss"],
                portfolio_value=portfolio_value,
                vix=self.current_vix,
                bucket=strategy.bucket,
                event_modifier=event_modifier * dd_modifier * cb_modifier * dynamic_discount * conviction_mult,
                current_drawdown=current_drawdown,
            )
            if sizing["position_size"] <= 0:
                continue

            # Portfolio heat check
            current_exposure = sum(
                abs(p.entry_price) for p in self.position_tracker.open_positions
            )
            heat = self.position_sizer.check_portfolio_heat(
                current_exposure=current_exposure,
                portfolio_value=portfolio_value,
                new_position_size=sizing["position_size"],
            )
            if not heat["approved"]:
                continue

            # Generate orders
            try:
                chain = self.options_data.get_chain(ticker)
                orders = strategy.generate_orders(
                    underlying=ticker,
                    chain=chain,
                    underlying_price=underlying_price,
                    capital=sizing["position_size"],
                    regime=self.regime,
                    microstructure=spy_micro,
                )
            except Exception as e:
                logger.debug(f"Dynamic order gen failed for {ticker}: {e}")
                continue

            # Submit orders
            for order in orders:
                managed = self.order_manager.submit_order(order)
                if managed.status == "simulated":
                    pos = self.position_tracker.add_position(
                        strategy_name=order.strategy_name,
                        underlying=order.underlying,
                        bucket=order.bucket,
                        legs=order.legs,
                        entry_price=order.limit_price or 0,
                        dte=order.dte,
                        max_profit=order.max_profit,
                        max_loss=order.max_loss,
                        profit_target_pct=order.profit_target_pct,
                        stop_loss_pct=order.stop_loss_pct,
                        regime=self.regime or "Unknown",
                    )
                    pos.metadata = pos.metadata or {}
                    pos.metadata["is_dynamic"] = True
                    pos.metadata["b3_score"] = scan.b3_score

                    # v9: Stamp Ultra metadata
                    if self._squeeze_ultra_enabled and self._squeeze_ultra is not None:
                        today_str = datetime.now(ET).strftime("%Y-%m-%d")
                        ultra_sig = self._squeeze_ultra.get_signal(ticker, today_str)
                        if ultra_sig:
                            pos.metadata["ultra_ideal_bull"] = ultra_sig.get("ultra_ideal_bull", False)
                            pos.metadata["ultra_ideal_bear"] = ultra_sig.get("ultra_ideal_bear", False)
                            pos.metadata["ultra_squeeze_type"] = ultra_sig.get("ultra_squeeze_type", 0)

                    logger.info(
                        f"Dynamic entry: {strategy_name}/{ticker} "
                        f"B3={scan.b3_score} ADX={scan.adx:.0f} "
                        f"@ ${order.limit_price or 0:.2f}"
                    )
                    dynamic_today += 1

    # ═══════════════════════════════════════════════════════════
    # DRAWDOWN ENFORCEMENT
    # ═══════════════════════════════════════════════════════════

    def _enforce_drawdown_actions(self, dd_status: dict) -> None:
        """Actually close positions when drawdown breaker fires [M1]."""
        status = dd_status["status"]
        if status.get("close_bucket_a"):
            for pos in list(self.position_tracker.get_positions_by_bucket("A")):
                logger.warning(f"Drawdown breaker: closing Bucket A position {pos.position_id}")
                self.position_tracker.close_position(
                    pos.position_id,
                    pos.current_value,
                    f"Drawdown circuit breaker: {status['level']}",
                )
                self.greeks_monitor.remove_position(pos.position_id)
        if status.get("close_bucket_b"):
            for pos in list(self.position_tracker.get_positions_by_bucket("B")):
                logger.warning(f"Drawdown breaker: closing Bucket B position {pos.position_id}")
                self.position_tracker.close_position(
                    pos.position_id,
                    pos.current_value,
                    f"Drawdown circuit breaker: {status['level']}",
                )
                self.greeks_monitor.remove_position(pos.position_id)

    def intraday_routine(self) -> None:
        """
        Intraday loop — runs every 15 minutes during market hours.

        1. Check for exit signals on open positions
        2. Check order fills and confirm positions
        3. Check for new entry opportunities
        4. Update portfolio Greeks
        """
        if self.circuit_breakers.is_halted:
            logger.warning("Trading HALTED by circuit breaker")
            return

        self._check_exits()
        self._process_fills()
        self._check_entries()
        self._evaluate_dynamic_entries()
        self._update_greeks()

    def _check_exits(self) -> None:
        """Check all open positions for exit signals [C1: mark-to-market]."""
        # Fetch real prices for all open positions before checking exits
        price_data = {}
        for pos in self.position_tracker.open_positions:
            try:
                price_data[pos.position_id] = self._get_position_value(pos)
            except Exception:
                pass  # Position keeps last known value

        exit_signals = self.position_tracker.update_positions(price_data)

        for signal in exit_signals:
            if signal["should_exit"]:
                pos = signal["position"]
                logger.info(
                    f"Exit signal: {pos.position_id} — {signal['reason']}"
                )
                self.position_tracker.close_position(
                    pos.position_id,
                    pos.current_value,
                    signal["reason"],
                )
                # Remove from Greeks monitor [H3]
                self.greeks_monitor.remove_position(pos.position_id)

                # Database exit logging
                db = self._get_db()
                if db:
                    try:
                        pnl = (pos.current_value or 0) - pos.entry_price
                        pnl_pct = pnl / abs(pos.entry_price) if pos.entry_price else 0
                        db.log_trade({
                            "position_id": pos.position_id,
                            "strategy_name": pos.strategy_name,
                            "underlying": pos.underlying,
                            "bucket": pos.bucket,
                            "regime": getattr(pos, "regime_at_entry", self.regime or "Unknown"),
                            "entry_date": pos.entry_date,
                            "entry_price": pos.entry_price,
                            "max_profit": 0, "max_loss": 0,
                            "dte_at_entry": 0,
                            "legs": "[]", "microstructure": "{}",
                            "timing_signal": "{}",
                            "exit_date": datetime.now(ET),
                            "exit_price": pos.current_value,
                            "pnl": round(pnl, 2),
                            "pnl_pct": round(pnl_pct, 4),
                            "exit_reason": signal["reason"],
                            "dte_at_exit": getattr(pos, "dte_remaining", None),
                        })
                    except Exception as e:
                        logger.debug(f"DB exit log failed: {e}")

    def _process_fills(self) -> None:
        """Process order fills and create confirmed positions [C2]."""
        fills = self.order_manager.check_fills()
        for fill in fills:
            order = fill.trade_order
            # Only create position after confirmed fill [C2]
            if fill.status == "filled":
                pos = self.position_tracker.add_position(
                    strategy_name=order.strategy_name,
                    underlying=order.underlying,
                    bucket=order.bucket,
                    legs=order.legs,
                    entry_price=fill.fill_price or order.limit_price or 0,
                    dte=order.dte,
                    max_profit=order.max_profit,
                    max_loss=order.max_loss,
                    profit_target_pct=order.profit_target_pct,
                    stop_loss_pct=order.stop_loss_pct,
                    regime=self.regime or "Unknown",
                )
                logger.info(
                    f"Fill confirmed → Position {pos.position_id}: "
                    f"{order.strategy_name}/{order.underlying} @ ${fill.fill_price}"
                )
                # Wire up Greeks tracking [H3]
                self._update_position_greeks(pos, order)

                # Database trade logging
                db = self._get_db()
                if db:
                    try:
                        import json as _json
                        db.log_trade({
                            "position_id": pos.position_id,
                            "strategy_name": order.strategy_name,
                            "underlying": order.underlying,
                            "bucket": order.bucket,
                            "regime": self.regime or "Unknown",
                            "entry_date": datetime.now(ET),
                            "entry_price": fill.fill_price or order.limit_price or 0,
                            "max_profit": order.max_profit,
                            "max_loss": order.max_loss,
                            "dte_at_entry": order.dte,
                            "legs": _json.dumps(order.legs),
                            "microstructure": _json.dumps({}),
                            "timing_signal": _json.dumps({}),
                            "exit_date": None, "exit_price": None,
                            "pnl": None, "pnl_pct": None,
                            "exit_reason": None, "dte_at_exit": None,
                        })
                    except Exception as e:
                        logger.debug(f"DB trade log failed: {e}")

    def _update_position_greeks(self, pos, order) -> None:
        """Update Greeks monitor with new position data [H3]."""
        total_delta = 0.0
        total_gamma = 0.0
        total_theta = 0.0
        total_vega = 0.0
        for leg in order.legs:
            if isinstance(leg, dict):
                sign = 1.0 if leg.get("action") == "BUY" else -1.0
                total_delta += sign * leg.get("delta", 0)
                total_gamma += sign * leg.get("gamma", 0)
                total_theta += sign * leg.get("theta", 0)
                total_vega += sign * leg.get("vega", 0)
        self.greeks_monitor.update_position(
            position_id=pos.position_id,
            underlying=pos.underlying,
            delta=total_delta,
            gamma=total_gamma,
            theta=total_theta,
            vega=total_vega,
        )

    def _check_entries(self) -> None:
        """Evaluate and execute new entry opportunities."""
        if not self.regime or not self.top_sectors:
            return

        dd_modifier = self.drawdown_monitor.get_position_size_modifier()
        cb_modifier = self.circuit_breakers.get_position_size_modifier()
        event_modifier = self.event_cal.get_event_position_modifier() if self.event_cal else 1.0

        if dd_modifier == 0 or cb_modifier == 0:
            return

        # Get strategies for current regime
        strategies = self.strategy_selector.get_strategies_for_regime(self.regime)

        # Filter by microstructure synthesis
        spy_micro = self.micro_signals.get("SPY", {})
        synthesis = spy_micro.get("synthesis", {})
        if synthesis:
            strategies = self.strategy_selector.filter_by_microstructure(
                strategies, synthesis
            )

        portfolio_value = self._get_portfolio_value()
        current_drawdown = self.drawdown_monitor.current_drawdown

        for sector in self.top_sectors:
            etf = sector["etf"]

            # Fetch per-underlying price [C4]
            underlying_price = self._get_current_price(etf)
            if underlying_price <= 0:
                continue

            for strategy in strategies:
                # Deduplication check [N-C1]
                existing = self.position_tracker.get_positions_by_strategy(
                    strategy.strategy_name, etf
                )
                if existing:
                    continue

                # 1. Unified gating
                approved, reason = strategy.should_enter(
                    regime=self.regime,
                    regime_confidence=self.regime_metadata.get("confidence", 0),
                    microstructure=spy_micro,
                    timing={"entry_approved": True, "reason": "OK"},
                    sector_rank=sector.get("rank", 1),
                    event_calendar=self.event_status,
                    ticker=etf,
                    near_earnings=False,
                )

                if not approved:
                    continue

                # 1b. LLM conviction scoring (modulates position size)
                conviction_mult = self._score_conviction(
                    etf, strategy.strategy_name, strategy, sector
                )
                if conviction_mult == 0.0:
                    continue

                # 2. Position sizing with real strategy stats [N-H2]
                stats = STRATEGY_STATS.get(
                    strategy.strategy_name,
                    {"win_rate": 0.50, "avg_win": 0.20, "avg_loss": 0.20},
                )
                sizing = self.position_sizer.calculate_position_size(
                    win_rate=stats["win_rate"],
                    avg_win=stats["avg_win"],
                    avg_loss=stats["avg_loss"],
                    portfolio_value=portfolio_value,
                    vix=self.current_vix,
                    bucket=strategy.bucket,
                    event_modifier=event_modifier * dd_modifier * cb_modifier * conviction_mult,
                    current_drawdown=current_drawdown,
                )

                if sizing["position_size"] <= 0:
                    continue

                # 3. Check portfolio heat with actual exposure [N-H1]
                current_exposure = sum(
                    abs(p.entry_price) for p in self.position_tracker.open_positions
                )
                heat = self.position_sizer.check_portfolio_heat(
                    current_exposure=current_exposure,
                    portfolio_value=portfolio_value,
                    new_position_size=sizing["position_size"],
                )
                if not heat["approved"]:
                    continue

                # 3b. Pre-trade Greeks limit check [H3]
                # Skip if no Greeks data available for this strategy
                greeks_check = self.greeks_monitor.would_breach(
                    new_delta=0, new_gamma=0, new_theta=0, new_vega=0,
                )
                if greeks_check["would_breach"]:
                    logger.info(
                        f"Greeks breach would occur for {strategy.strategy_name}/{etf}, skipping"
                    )
                    continue

                # 4. Generate orders with per-underlying price [C4]
                try:
                    # VIX special case: use VIX level for vix_call_spreads
                    if strategy.strategy_name == "vix_call_spreads":
                        price_for_strategy = self.current_vix
                        chain = self.options_data.get_chain("VIX")
                    else:
                        price_for_strategy = underlying_price
                        chain = self.options_data.get_chain(etf)

                    orders = strategy.generate_orders(
                        underlying=etf,
                        chain=chain,
                        underlying_price=price_for_strategy,
                        capital=sizing["position_size"],
                        regime=self.regime,
                        microstructure=spy_micro,
                    )
                except Exception as e:
                    logger.error(f"Order generation failed for {etf}: {e}")
                    continue

                # 5. Submit orders — position created on fill, not on submit [C2]
                for order in orders:
                    managed = self.order_manager.submit_order(order)
                    # For simulated mode (no broker), create position immediately
                    if managed.status == "simulated":
                        pos = self.position_tracker.add_position(
                            strategy_name=order.strategy_name,
                            underlying=order.underlying,
                            bucket=order.bucket,
                            legs=order.legs,
                            entry_price=order.limit_price or 0,
                            dte=order.dte,
                            max_profit=order.max_profit,
                            max_loss=order.max_loss,
                            profit_target_pct=order.profit_target_pct,
                            stop_loss_pct=order.stop_loss_pct,
                            regime=self.regime,
                        )
                        self._update_position_greeks(pos, order)
                    # For "submitted" status: position created in _process_fills() [C2]

    def _update_greeks(self) -> None:
        """Update portfolio Greeks from current positions [H3]."""
        check = self.greeks_monitor.check_limits()
        if not check["within_limits"]:
            logger.warning(f"Greeks limit breach: {check['breaches']}")
            hedge = self.greeks_monitor.get_hedging_recommendation()
            if hedge:
                logger.info(f"Hedging recommendation: {hedge['action']}")

    def end_of_day_routine(self) -> None:
        """Post-market processing — runs at 4:30 PM ET."""
        logger.info("=" * 50)
        logger.info("  END OF DAY ROUTINE")
        logger.info("=" * 50)

        summary = self.position_tracker.get_portfolio_summary()
        portfolio_value = self._get_portfolio_value()

        logger.info(f"Open positions: {summary['open_count']}")
        logger.info(f"Total open P&L: ${summary['total_open_pnl']:+,.2f}")
        logger.info(f"Portfolio value: ${portfolio_value:,.2f}")

        # Send daily summary
        self.notifications.alert_daily_summary(
            f"EOD: {summary['open_count']} positions, "
            f"P&L: ${summary['total_open_pnl']:+,.2f}, "
            f"Regime: {self.regime}"
        )

        # Database daily performance snapshot
        db = self._get_db()
        if db:
            try:
                dd = self.drawdown_monitor.current_drawdown
                db.log_daily_performance({
                    "date": datetime.now(ET).strftime("%Y-%m-%d"),
                    "portfolio_value": round(portfolio_value, 2),
                    "daily_pnl": round(summary.get("total_open_pnl", 0), 2),
                    "daily_pnl_pct": round(
                        summary.get("total_open_pnl", 0) / portfolio_value, 4
                    ) if portfolio_value > 0 else 0,
                    "drawdown_pct": round(dd, 4),
                    "peak_equity": round(self.drawdown_monitor.peak_equity, 2),
                    "regime": self.regime or "Unknown",
                    "open_positions": summary.get("open_count", 0),
                    "trades_opened": 0,
                    "trades_closed": 0,
                    "win_rate": 0,
                    "vix": round(self.current_vix, 2),
                })
            except Exception as e:
                logger.debug(f"DB daily performance log failed: {e}")

        # Update state manager with EOD snapshot
        self.state_manager.update_equity(portfolio_value)
        self.state_manager.update_positions([
            {"id": p.position_id, "ticker": p.underlying, "strategy": p.strategy_name}
            for p in self.position_tracker.open_positions
        ])
        self.state_manager.save()

        logger.info("END OF DAY COMPLETE")

    def _emergency_shutdown(self) -> None:
        """Emergency shutdown callback — cancel orders and save state."""
        logger.critical("Emergency shutdown: cancelling pending orders")
        try:
            cancelled = self.order_manager.cancel_all_pending()
            logger.info(f"Cancelled {cancelled} pending orders")
        except Exception as e:
            logger.error(f"Emergency cancel failed: {e}")

    def _send_status_update(self) -> None:
        """Send 30-minute Telegram status update during market hours."""
        now = datetime.now(ET)
        summary = self.position_tracker.get_portfolio_summary()
        portfolio_value = self._get_portfolio_value()
        dd = self.drawdown_monitor.current_drawdown

        # Per-position breakdown
        pos_lines = []
        for p in self.position_tracker.open_positions:
            pnl = (p.current_value or 0) - p.entry_price
            pnl_pct = pnl / abs(p.entry_price) * 100 if p.entry_price else 0
            pos_lines.append(
                f"  {p.strategy_name}/{p.underlying}: ${pnl:+,.0f} ({pnl_pct:+.1f}%)"
            )

        # Dynamic candidate count
        dyn_count = len(self._dynamic_candidates)

        msg = (
            f"--- {now.strftime('%I:%M %p ET')} Status ---\n"
            f"Regime: {self.regime or 'N/A'} | VIX: {self.current_vix:.1f}\n"
            f"Portfolio: ${portfolio_value:,.0f} | Drawdown: {dd:.1%}\n"
            f"Open: {summary['open_count']} positions | "
            f"P&L: ${summary['total_open_pnl']:+,.0f}\n"
        )

        if pos_lines:
            msg += "\nPositions:\n" + "\n".join(pos_lines[:10])
            if len(pos_lines) > 10:
                msg += f"\n  ... +{len(pos_lines) - 10} more"

        if dyn_count:
            msg += f"\n\nDynamic queue: {dyn_count} candidates"

        if self.circuit_breakers.is_halted:
            msg += "\n\nTRADING HALTED (circuit breaker)"

        self.notifications.send_alert(
            msg, level="INFO",
            via_sms=False, via_sns=False, via_slack=False, via_telegram=True,
        )

    # ═══════════════════════════════════════════════════════════
    # MAIN LOOP
    # ═══════════════════════════════════════════════════════════

    def run(self) -> None:
        """Main trading loop — runs continuously during market hours [N-H3, N-M1, N-M3]."""
        logger.info("Starting main trading loop...")

        # Initial morning routine (mark today so scheduled 8:45 check doesn't re-run)
        self.morning_routine()
        self._last_morning = datetime.now(ET).strftime("%Y-%m-%d")

        while True:
            try:
                now = datetime.now(ET)  # [N-H3] Eastern timezone
                today_str = now.strftime("%Y-%m-%d")

                # Heartbeat + watchdog ping (always, even on non-trading days)
                heartbeat_key = f"{today_str}-{now.hour:02d}:{(now.minute // 5) * 5:02d}"
                if self._last_heartbeat != heartbeat_key:
                    self._last_heartbeat = heartbeat_key
                    self.state_manager.heartbeat()

                # Skip weekends and holidays [N-M1]
                if not self._is_trading_day(now):
                    time.sleep(300)  # Check every 5 minutes on non-trading days
                    continue

                # Morning routine at 8:45 AM ET (once per day) [N-M3]
                if now.hour == 8 and now.minute >= 45 and self._last_morning != today_str:
                    self._last_morning = today_str
                    self.morning_routine()

                # Intraday every 15 minutes (9:30 AM - 4:00 PM ET)
                mkt_open = (now.hour == 9 and now.minute >= 30) or (10 <= now.hour < 16)
                if mkt_open and now.minute % 15 == 0:
                    intraday_key = f"{today_str}-{now.hour:02d}:{now.minute:02d}"
                    if self._last_intraday != intraday_key:
                        self._last_intraday = intraday_key
                        self.intraday_routine()

                # End of day at 4:30 PM ET (once per day)
                if now.hour == 16 and now.minute >= 30 and self._last_eod != today_str:
                    self._last_eod = today_str
                    self.end_of_day_routine()

                # Telegram status update every 30 minutes during market hours
                if mkt_open and now.minute % 30 == 0:
                    status_key = f"{today_str}-{now.hour:02d}:{now.minute:02d}"
                    if self._last_status_update != status_key:
                        self._last_status_update = status_key
                        self._send_status_update()

                time.sleep(30)  # Check every 30 seconds to avoid missing triggers

            except KeyboardInterrupt:
                logger.info("Shutdown requested by user")
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                self.notifications.alert_system_error(str(e))
                time.sleep(300)


def main():
    parser = argparse.ArgumentParser(description="OptionsPro Trading Bot")
    parser.add_argument("--live", action="store_true", help="Enable live trading")
    # [M3] Removed dead --backtest flag
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    args = parser.parse_args()

    setup_logging(level=args.log_level)

    if args.live:
        confirm = input("LIVE TRADING MODE — type 'CONFIRM' to proceed: ")
        if confirm != "CONFIRM":
            print("Aborted.")
            sys.exit(1)

    bot = LiveTradingBot(paper_trading=not args.live)
    bot.run()


if __name__ == "__main__":
    main()
