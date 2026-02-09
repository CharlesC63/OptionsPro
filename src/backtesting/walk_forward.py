"""
Walk-Forward Validation — Rolling Train/Test Backtesting

Implements walk-forward analysis with 36-month training windows
and 6-month test windows to validate out-of-sample performance.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List
from datetime import datetime, timedelta

from src.backtesting.backtrader_engine import BacktestEngine
from src.backtesting.performance_analytics import PerformanceAnalytics

logger = logging.getLogger(__name__)


class WalkForwardValidator:
    """
    Walk-forward validation with configurable windows.

    Default: 36-month train, 6-month test, rolling forward by 6 months.
    """

    def __init__(
        self,
        train_months: int = 36,
        test_months: int = 6,
        step_months: int = 6,
    ):
        self.train_months = train_months
        self.test_months = test_months
        self.step_months = step_months
        self.engine = BacktestEngine()
        self.analytics = PerformanceAnalytics()

    def run_walk_forward(
        self,
        data: pd.DataFrame,
        strategy_class=None,
        params: Dict = None,
    ) -> Dict:
        """
        Run walk-forward validation across the full data period.

        Returns aggregated out-of-sample performance metrics.
        """
        results = []
        dates = data.index

        total_months = (dates[-1].year - dates[0].year) * 12 + (dates[-1].month - dates[0].month)
        min_required = self.train_months + self.test_months

        if total_months < min_required:
            raise ValueError(
                f"Need {min_required} months of data, got {total_months}"
            )

        # Generate windows
        current_start = dates[0]
        window_id = 0

        while True:
            train_end = current_start + pd.DateOffset(months=self.train_months)
            test_start = train_end
            test_end = test_start + pd.DateOffset(months=self.test_months)

            if test_end > dates[-1]:
                break

            # Train window
            train_data = data[current_start:train_end]
            test_data = data[test_start:test_end]

            if len(train_data) < 100 or len(test_data) < 20:
                current_start += pd.DateOffset(months=self.step_months)
                continue

            logger.info(
                f"Window {window_id}: "
                f"Train [{current_start.date()} → {train_end.date()}], "
                f"Test [{test_start.date()} → {test_end.date()}]"
            )

            # Run backtest on test data
            # In production, train model on train_data, test on test_data
            result = self.engine.run_backtest(test_data, strategy_class, params)
            result["window_id"] = window_id
            result["train_start"] = str(current_start.date())
            result["train_end"] = str(train_end.date())
            result["test_start"] = str(test_start.date())
            result["test_end"] = str(test_end.date())
            results.append(result)

            current_start += pd.DateOffset(months=self.step_months)
            window_id += 1

        # Aggregate results
        return self._aggregate_results(results)

    def _aggregate_results(self, results: List[Dict]) -> Dict:
        """Aggregate walk-forward window results."""
        if not results:
            return {"error": "No windows completed"}

        returns = [r["total_return"] for r in results]
        sharpes = [r.get("sharpe_ratio", 0) for r in results if r.get("sharpe_ratio")]
        win_rates = [r.get("win_rate", 0) for r in results]
        max_dds = [r.get("max_drawdown", 0) for r in results]

        return {
            "windows_completed": len(results),
            "avg_return": round(np.mean(returns), 2),
            "std_return": round(np.std(returns), 2),
            "min_return": round(min(returns), 2),
            "max_return": round(max(returns), 2),
            "avg_sharpe": round(np.mean(sharpes), 2) if sharpes else 0,
            "avg_win_rate": round(np.mean(win_rates), 1),
            "worst_drawdown": round(max(max_dds), 2) if max_dds else 0,
            "profitable_windows": sum(1 for r in returns if r > 0),
            "profitable_pct": round(sum(1 for r in returns if r > 0) / len(returns) * 100, 1),
            "window_details": results,
        }
