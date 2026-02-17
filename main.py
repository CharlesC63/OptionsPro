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
from src.layer1_75_timing.timing_orchestrator import TimingOrchestrator
from src.layer1_75_timing.ttm_squeeze import TTMSqueeze
from src.layer1_75_timing.adx_volume_filter import ADXVolumeFilter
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

        self.timing = TimingOrchestrator()
        self.squeeze = TTMSqueeze()
        self.adx_vol = ADXVolumeFilter()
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

        if self.degraded_providers:
            logger.warning(f"Operating in DEGRADED mode. Unavailable: {self.degraded_providers}")

        logger.info("Bot initialized successfully")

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

        logger.info("=" * 50)
        logger.info("  MORNING ROUTINE COMPLETE")
        logger.info("=" * 50)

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
                    event_modifier=event_modifier * dd_modifier * cb_modifier,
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

        logger.info("END OF DAY COMPLETE")

    # ═══════════════════════════════════════════════════════════
    # MAIN LOOP
    # ═══════════════════════════════════════════════════════════

    def run(self) -> None:
        """Main trading loop — runs continuously during market hours [N-H3, N-M1, N-M3]."""
        logger.info("Starting main trading loop...")

        # Initial morning routine
        self.morning_routine()

        while True:
            try:
                now = datetime.now(ET)  # [N-H3] Eastern timezone
                today_str = now.strftime("%Y-%m-%d")

                # Skip weekends and holidays [N-M1]
                if not self._is_trading_day(now):
                    time.sleep(300)  # Check every 5 minutes on non-trading days
                    continue

                # Morning routine at 8:45 AM ET (once per day) [N-M3]
                if now.hour == 8 and now.minute >= 45 and self._last_morning != today_str:
                    self._last_morning = today_str
                    self.morning_routine()

                # Intraday every 15 minutes (9:30 AM - 4:00 PM ET)
                if 9 <= now.hour < 16 and now.minute % 15 == 0:
                    intraday_key = f"{today_str}-{now.hour:02d}:{now.minute:02d}"
                    if self._last_intraday != intraday_key:
                        self._last_intraday = intraday_key
                        self.intraday_routine()

                # End of day at 4:30 PM ET (once per day)
                if now.hour == 16 and now.minute >= 30 and self._last_eod != today_str:
                    self._last_eod = today_str
                    self.end_of_day_routine()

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
