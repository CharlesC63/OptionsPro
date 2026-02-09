"""
Backtrader Engine — Event-Driven Backtesting

Integrates the full layered system with backtrader for
historical backtesting with realistic execution simulation.
"""

import backtrader as bt
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional
from datetime import datetime

from src.layer1_regime.hmm_detector import HMMRegimeDetector
from src.layer1_75_timing.ttm_squeeze import TTMSqueeze
from src.layer1_75_timing.adx_volume_filter import ADXVolumeFilter

logger = logging.getLogger(__name__)


class OptionsBacktestStrategy(bt.Strategy):
    """
    Backtrader strategy implementing the full layered architecture.

    This strategy wraps the HMM regime detector, timing filters,
    and strategy selection logic within backtrader's event-driven framework.
    """

    params = dict(
        regime_lookback=252,
        rebalance_frequency=5,  # days between rebalancing
        max_positions=12,
        profit_target=0.40,
        stop_loss=0.50,
    )

    def __init__(self):
        self.squeeze = TTMSqueeze()
        self.adx_vol = ADXVolumeFilter()
        self.trade_log = []
        self.bar_count = 0

    def next(self):
        self.bar_count += 1

        # Skip until we have enough data
        if self.bar_count < self.params.regime_lookback:
            return

        # Check existing positions for exits
        for trade in self.broker.positions:
            # Position management logic here
            pass

        # Rebalance check
        if self.bar_count % self.params.rebalance_frequency != 0:
            return

        # Entry logic would integrate all layers here
        # This is the framework — implement with full regime data

    def notify_trade(self, trade):
        if trade.isclosed:
            self.trade_log.append({
                "entry_date": bt.num2date(trade.dtopen),
                "exit_date": bt.num2date(trade.dtclose),
                "pnl": trade.pnl,
                "pnl_pct": trade.pnlcomm / abs(trade.price) if trade.price else 0,
            })


class BacktestEngine:
    """Manages backtest execution and result analysis."""

    def __init__(self, initial_cash: float = 100_000):
        self.initial_cash = initial_cash

    def run_backtest(
        self,
        data: pd.DataFrame,
        strategy_class=OptionsBacktestStrategy,
        params: Optional[Dict] = None,
    ) -> Dict:
        """
        Run a complete backtest.

        Args:
            data: OHLCV DataFrame with DatetimeIndex
            strategy_class: Backtrader strategy to use
            params: Strategy parameters override

        Returns:
            Results dict with performance metrics
        """
        cerebro = bt.Cerebro()

        # Add strategy
        if params:
            cerebro.addstrategy(strategy_class, **params)
        else:
            cerebro.addstrategy(strategy_class)

        # Add data feed
        bt_data = bt.feeds.PandasData(
            dataname=data,
            datetime=None,
            open="Open",
            high="High",
            low="Low",
            close="Close",
            volume="Volume",
        )
        cerebro.adddata(bt_data)

        # Broker settings
        cerebro.broker.setcash(self.initial_cash)
        cerebro.broker.setcommission(commission=0.001)

        # Add analyzers
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name="trades")
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")

        # Run
        logger.info("Starting backtest...")
        results = cerebro.run()
        strat = results[0]

        # Extract results
        sharpe = strat.analyzers.sharpe.get_analysis()
        drawdown = strat.analyzers.drawdown.get_analysis()
        trades = strat.analyzers.trades.get_analysis()
        returns = strat.analyzers.returns.get_analysis()

        final_value = cerebro.broker.getvalue()

        return {
            "initial_cash": self.initial_cash,
            "final_value": round(final_value, 2),
            "total_return": round((final_value / self.initial_cash - 1) * 100, 2),
            "sharpe_ratio": sharpe.get("sharperatio", 0),
            "max_drawdown": drawdown.get("max", {}).get("drawdown", 0),
            "total_trades": trades.get("total", {}).get("total", 0),
            "won": trades.get("won", {}).get("total", 0),
            "lost": trades.get("lost", {}).get("total", 0),
            "win_rate": (
                trades.get("won", {}).get("total", 0)
                / max(trades.get("total", {}).get("total", 1), 1)
                * 100
            ),
            "trade_log": strat.trade_log,
        }
