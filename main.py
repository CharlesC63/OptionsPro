"""
OptionsPro — Main Trading Bot Entry Point

Orchestrates all layers: data ingestion, regime detection,
microstructure analysis, timing filters, sector allocation,
strategy selection, risk management, and execution.

Usage:
    python main.py                  # Paper trading (default)
    python main.py --live           # Live trading (requires confirmation)
    python main.py --backtest       # Run backtesting mode
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

from src.utils.logging_config import setup_logging
from src.data.market_data import MarketDataBuilder
from src.data.options_data import OptionsDataProvider
from src.data.event_calendar import EventCalendar
from src.data.data_cache import DataCache
from src.layer1_regime.hmm_detector import HMMRegimeDetector
from src.layer1_regime.regime_classifier import EnsembleRegimeClassifier
from src.layer1_5_microstructure.microstructure_orchestrator import MicrostructureOrchestrator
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
from src.utils.database import TradingDatabase

logger = logging.getLogger(__name__)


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
        logger.info("=" * 60)
        logger.info("  OptionsPro — Quantitative Options Trading System")
        logger.info(f"  Mode: {'PAPER' if paper_trading else 'LIVE'}")
        logger.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 60)

        # --- Data Clients ---
        self.market_data = MarketDataBuilder()
        self.options_data = OptionsDataProvider()
        self.event_cal = EventCalendar()
        self.cache = DataCache()

        # --- Analysis Layers ---
        self.regime_detector = HMMRegimeDetector()
        self.ensemble_classifier = EnsembleRegimeClassifier()
        self.microstructure = MicrostructureOrchestrator()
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
        self.db = None  # Lazy-init on first use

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
        end = datetime.now().strftime("%Y-%m-%d")
        start = "2020-01-01"  # 5+ years of data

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

    # ═══════════════════════════════════════════════════════════
    # DAILY ROUTINES
    # ═══════════════════════════════════════════════════════════

    def morning_routine(self) -> None:
        """
        Pre-market analysis — runs at 8:45 AM ET.

        1. Load/refresh regime model
        2. Detect current regime
        3. Check event calendar
        4. Run microstructure analysis (SPY baseline)
        5. Rank sectors
        6. Pre-calculate timing for watchlist
        7. Sync positions
        8. Check drawdown
        """
        logger.info("=" * 50)
        logger.info("  MORNING ROUTINE")
        logger.info("=" * 50)

        # 0. Ensure model is loaded
        if not self._model_loaded:
            self._load_model()

        # 1. Regime detection
        end = datetime.now().strftime("%Y-%m-%d")
        features = self.market_data.build_regime_features("2024-01-01", end)
        self.regime, self.regime_metadata = self.regime_detector.predict_regime(features)
        logger.info(
            f"Regime: {self.regime} "
            f"(conf={self.regime_metadata['confidence']:.2f})"
        )

        # 2. Event calendar
        event_status = self.event_cal.is_high_impact_day()
        if event_status["is_high_impact"]:
            logger.warning(f"HIGH IMPACT DAY: {event_status['events']}")
            self.notifications.send_alert(
                f"High-impact day: {event_status['events']}", level="WARNING"
            )
        self.event_status = event_status

        # 3. VIX
        try:
            self.current_vix = self.market_data.get_current_vix()
        except Exception:
            self.current_vix = 20.0
        logger.info(f"VIX: {self.current_vix:.2f}")

        # 4. Microstructure (SPY baseline)
        try:
            spy_price = self.market_data.get_current_spy_price()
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

        # 6. Drawdown check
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

        # 7. Circuit breaker checks
        self.circuit_breakers.check_vix_breaker(self.current_vix)

        logger.info("=" * 50)
        logger.info("  MORNING ROUTINE COMPLETE")
        logger.info("=" * 50)

    def intraday_routine(self) -> None:
        """
        Intraday loop — runs every 15 minutes during market hours.

        1. Check for exit signals on open positions
        2. Check for new entry opportunities
        3. Update portfolio Greeks
        4. Check circuit breakers
        """
        if self.circuit_breakers.is_halted:
            logger.warning("Trading HALTED by circuit breaker")
            return

        self._check_exits()
        self._check_entries()
        self._update_greeks()

        # Check order fills
        fills = self.order_manager.check_fills()
        for fill in fills:
            logger.info(f"Fill: {fill.trade_order.strategy_name} @ ${fill.fill_price}")

    def _check_exits(self) -> None:
        """Check all open positions for exit signals."""
        exit_signals = self.position_tracker.update_positions({})

        for signal in exit_signals:
            if signal["should_exit"]:
                pos = signal["position"]
                logger.info(
                    f"Exit signal: {pos.position_id} — {signal['reason']}"
                )
                # In production, submit closing orders here
                self.position_tracker.close_position(
                    pos.position_id,
                    pos.current_value,
                    signal["reason"],
                )

    def _check_entries(self) -> None:
        """Evaluate and execute new entry opportunities."""
        if not self.regime or not self.top_sectors:
            return

        dd_modifier = self.drawdown_monitor.get_position_size_modifier()
        cb_modifier = self.circuit_breakers.get_position_size_modifier()
        event_modifier = self.event_cal.get_event_position_modifier()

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

        for sector in self.top_sectors:
            etf = sector["etf"]

            for strategy in strategies:
                # 1. Unified gating
                approved, reason = strategy.should_enter(
                    regime=self.regime,
                    regime_confidence=self.regime_metadata.get("confidence", 0),
                    microstructure=spy_micro,
                    timing={"entry_approved": True, "reason": "OK"},  # Simplified for now
                    sector_rank=sector.get("rank", 1),
                    event_calendar=self.event_status,
                    ticker=etf,
                    near_earnings=False,
                )

                if not approved:
                    continue

                # 2. Position sizing
                sizing = self.position_sizer.calculate_position_size(
                    win_rate=0.75,
                    avg_win=0.30,
                    avg_loss=0.15,
                    portfolio_value=portfolio_value,
                    vix=self.current_vix,
                    bucket=strategy.bucket,
                    event_modifier=event_modifier * dd_modifier * cb_modifier,
                )

                if sizing["position_size"] <= 0:
                    continue

                # 3. Check portfolio heat
                heat = self.position_sizer.check_portfolio_heat(
                    current_exposure=len(self.position_tracker.open_positions) * sizing["position_size"],
                    portfolio_value=portfolio_value,
                    new_position_size=sizing["position_size"],
                )
                if not heat["approved"]:
                    continue

                # 4. Generate orders
                try:
                    chain = self.options_data.get_chain(etf)
                    spy_price = self.market_data.get_current_spy_price()
                    orders = strategy.generate_orders(
                        underlying=etf,
                        chain=chain,
                        underlying_price=spy_price,
                        capital=sizing["position_size"],
                        regime=self.regime,
                        microstructure=spy_micro,
                    )
                except Exception as e:
                    logger.error(f"Order generation failed for {etf}: {e}")
                    continue

                # 5. Submit orders
                for order in orders:
                    managed = self.order_manager.submit_order(order)
                    if managed.status in ("submitted", "simulated"):
                        self.position_tracker.add_position(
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

    def _update_greeks(self) -> None:
        """Update portfolio Greeks from current positions."""
        check = self.greeks_monitor.check_limits()
        if not check["within_limits"]:
            logger.warning(f"Greeks limit breach: {check['breaches']}")
            hedge = self.greeks_monitor.get_hedging_recommendation()
            if hedge:
                logger.info(f"Hedging recommendation: {hedge['action']}")

    def end_of_day_routine(self) -> None:
        """
        Post-market processing — runs at 4:30 PM ET.

        1. Update trade journal
        2. Generate daily report
        3. Log daily performance
        """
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
        """Main trading loop — runs continuously during market hours."""
        logger.info("Starting main trading loop...")

        # Initial morning routine
        self.morning_routine()

        while True:
            try:
                now = datetime.now()

                # Morning routine at 8:45 AM
                if now.hour == 8 and now.minute == 45:
                    self.morning_routine()

                # Intraday every 15 minutes (9:30 AM - 4:00 PM)
                if 9 <= now.hour < 16 and now.minute % 15 == 0:
                    self.intraday_routine()

                # End of day at 4:30 PM
                if now.hour == 16 and now.minute == 30:
                    self.end_of_day_routine()

                time.sleep(60)

            except KeyboardInterrupt:
                logger.info("Shutdown requested by user")
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)
                self.notifications.alert_system_error(str(e))
                time.sleep(300)  # Wait 5 minutes before retry


def main():
    parser = argparse.ArgumentParser(description="OptionsPro Trading Bot")
    parser.add_argument("--live", action="store_true", help="Enable live trading")
    parser.add_argument("--backtest", action="store_true", help="Run backtest mode")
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
