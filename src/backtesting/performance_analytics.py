"""
Performance Analytics — Sharpe, Sortino, Calmar, Win Rate

Comprehensive performance measurement and reporting for
backtests and live trading.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class PerformanceAnalytics:
    """Calculates performance metrics for trading systems."""

    @staticmethod
    def calculate_metrics(
        returns: pd.Series,
        risk_free_rate: float = 0.05,
        periods_per_year: int = 252,
    ) -> Dict:
        """
        Calculate comprehensive performance metrics.

        Args:
            returns: Series of period returns
            risk_free_rate: Annual risk-free rate
            periods_per_year: Trading periods per year (252 for daily)

        Returns:
            Dict of performance metrics
        """
        if returns.empty or len(returns) < 2:
            return {"error": "Insufficient data"}

        # Clean data
        returns = returns.dropna()
        rf_per_period = risk_free_rate / periods_per_year
        excess_returns = returns - rf_per_period

        # Basic stats
        total_return = (1 + returns).prod() - 1
        ann_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1
        ann_vol = returns.std() * np.sqrt(periods_per_year)

        # Sharpe Ratio
        sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0

        # Sortino Ratio (only downside deviation)
        downside = returns[returns < 0]
        downside_dev = downside.std() * np.sqrt(periods_per_year) if len(downside) > 0 else 0.01
        sortino = (ann_return - risk_free_rate) / downside_dev

        # Max Drawdown
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdowns = (cumulative - running_max) / running_max
        max_dd = abs(drawdowns.min())

        # Calmar Ratio
        calmar = ann_return / max_dd if max_dd > 0 else 0

        # Win/loss stats
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        win_rate = len(wins) / len(returns) if len(returns) > 0 else 0
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0
        profit_factor = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")

        # Consistency
        monthly_returns = returns.resample("ME").sum() if hasattr(returns.index, "freq") else returns
        profitable_months = (monthly_returns > 0).sum()
        total_months = len(monthly_returns)
        monthly_consistency = profitable_months / total_months if total_months > 0 else 0

        return {
            "total_return": round(total_return * 100, 2),
            "annualized_return": round(ann_return * 100, 2),
            "annualized_volatility": round(ann_vol * 100, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),
            "max_drawdown": round(max_dd * 100, 2),
            "win_rate": round(win_rate * 100, 1),
            "avg_win": round(avg_win * 100, 3),
            "avg_loss": round(avg_loss * 100, 3),
            "profit_factor": round(profit_factor, 2),
            "total_trades": len(returns),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "monthly_consistency": round(monthly_consistency * 100, 1),
            "profitable_months": profitable_months,
            "total_months": total_months,
        }

    @staticmethod
    def generate_report(metrics: Dict) -> str:
        """Generate a formatted performance report."""
        lines = [
            "=" * 50,
            "  PERFORMANCE REPORT",
            "=" * 50,
            f"  Total Return:         {metrics.get('total_return', 0):>8.2f}%",
            f"  Annualized Return:    {metrics.get('annualized_return', 0):>8.2f}%",
            f"  Annualized Vol:       {metrics.get('annualized_volatility', 0):>8.2f}%",
            "",
            f"  Sharpe Ratio:         {metrics.get('sharpe_ratio', 0):>8.2f}",
            f"  Sortino Ratio:        {metrics.get('sortino_ratio', 0):>8.2f}",
            f"  Calmar Ratio:         {metrics.get('calmar_ratio', 0):>8.2f}",
            "",
            f"  Max Drawdown:         {metrics.get('max_drawdown', 0):>8.2f}%",
            f"  Win Rate:             {metrics.get('win_rate', 0):>8.1f}%",
            f"  Profit Factor:        {metrics.get('profit_factor', 0):>8.2f}",
            "",
            f"  Total Trades:         {metrics.get('total_trades', 0):>8d}",
            f"  Winners:              {metrics.get('winning_trades', 0):>8d}",
            f"  Losers:               {metrics.get('losing_trades', 0):>8d}",
            f"  Monthly Consistency:  {metrics.get('monthly_consistency', 0):>8.1f}%",
            "=" * 50,
        ]
        return "\n".join(lines)
