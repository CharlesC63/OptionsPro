"""
Indicator Validation — A/B Testing Framework

Compares system performance with and without specific indicators
(TTM Squeeze, ADX/Volume, IV rank gates, flow confirmation)
to quantify their incremental value.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List
from copy import deepcopy

from src.backtesting.backtrader_engine import BacktestEngine
from src.backtesting.performance_analytics import PerformanceAnalytics

logger = logging.getLogger(__name__)


class IndicatorValidator:
    """
    A/B testing framework for timing indicators.

    Runs backtests with and without each indicator to measure
    the incremental improvement in win rate, Sharpe, and P&L.
    """

    def __init__(self):
        self.engine = BacktestEngine()
        self.analytics = PerformanceAnalytics()

    def validate_indicator(
        self,
        data: pd.DataFrame,
        indicator_name: str,
        base_params: Dict,
        enhanced_params: Dict,
    ) -> Dict:
        """
        Run A/B test: base system vs. system with indicator.

        Args:
            data: Backtest data
            indicator_name: Name of indicator being tested
            base_params: Parameters without the indicator
            enhanced_params: Parameters with the indicator enabled

        Returns:
            Comparison metrics
        """
        logger.info(f"Validating indicator: {indicator_name}")

        # Run base backtest (without indicator)
        base_result = self.engine.run_backtest(data, params=base_params)

        # Run enhanced backtest (with indicator)
        enhanced_result = self.engine.run_backtest(data, params=enhanced_params)

        # Compare
        comparison = {
            "indicator": indicator_name,
            "base": {
                "total_return": base_result.get("total_return", 0),
                "sharpe": base_result.get("sharpe_ratio", 0),
                "win_rate": base_result.get("win_rate", 0),
                "max_dd": base_result.get("max_drawdown", 0),
                "trades": base_result.get("total_trades", 0),
            },
            "enhanced": {
                "total_return": enhanced_result.get("total_return", 0),
                "sharpe": enhanced_result.get("sharpe_ratio", 0),
                "win_rate": enhanced_result.get("win_rate", 0),
                "max_dd": enhanced_result.get("max_drawdown", 0),
                "trades": enhanced_result.get("total_trades", 0),
            },
            "improvement": {
                "return_delta": (
                    enhanced_result.get("total_return", 0)
                    - base_result.get("total_return", 0)
                ),
                "sharpe_delta": (
                    (enhanced_result.get("sharpe_ratio", 0) or 0)
                    - (base_result.get("sharpe_ratio", 0) or 0)
                ),
                "win_rate_delta": (
                    enhanced_result.get("win_rate", 0)
                    - base_result.get("win_rate", 0)
                ),
                "trades_filtered": (
                    base_result.get("total_trades", 0)
                    - enhanced_result.get("total_trades", 0)
                ),
            },
        }

        # Log results
        imp = comparison["improvement"]
        logger.info(
            f"[{indicator_name}] "
            f"Return: {imp['return_delta']:+.2f}%, "
            f"Sharpe: {imp['sharpe_delta']:+.2f}, "
            f"Win Rate: {imp['win_rate_delta']:+.1f}%, "
            f"Trades Filtered: {imp['trades_filtered']}"
        )

        return comparison

    def run_full_validation(
        self,
        data: pd.DataFrame,
        base_params: Dict,
    ) -> List[Dict]:
        """
        Run validation for all indicators.

        Tests each indicator independently to isolate its contribution.
        """
        indicators = [
            {
                "name": "TTM Squeeze",
                "param_key": "enable_squeeze_filter",
            },
            {
                "name": "ADX/Volume",
                "param_key": "enable_adx_filter",
            },
            {
                "name": "IV Rank Gate",
                "param_key": "enable_iv_rank_gate",
            },
            {
                "name": "Flow Confirmation",
                "param_key": "enable_flow_confirmation",
            },
        ]

        results = []
        for ind in indicators:
            enhanced = deepcopy(base_params)
            enhanced[ind["param_key"]] = True

            disabled = deepcopy(base_params)
            disabled[ind["param_key"]] = False

            result = self.validate_indicator(
                data, ind["name"], disabled, enhanced
            )
            results.append(result)

        return results
