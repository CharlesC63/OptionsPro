"""
Drawdown Monitor — Peak Equity Tracking & Circuit Breakers

Monitors portfolio drawdown from peak equity and triggers
progressively restrictive circuit breakers at configured thresholds.
"""

import yaml
import logging
from datetime import datetime, timedelta
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class DrawdownMonitor:
    """
    Tracks drawdown from peak equity and manages circuit breakers.

    Thresholds:
        15% — Warning: reduce position sizes by 50%
        25% — Critical: close all Bucket A, halt new entries
        35% — Ruin: liquidate everything, full stop
    """

    def __init__(self, config_path: str = "config/risk_config.yaml"):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        dd_config = config["drawdown"]
        self.warning_threshold = dd_config["warning"]
        self.critical_threshold = dd_config["critical"]
        self.ruin_threshold = dd_config["ruin"]
        self.warning_reduction = dd_config["warning_reduction"]
        self.cooldown_days = dd_config["cooldown_days"]

        daily = config.get("daily_limits", {})
        self.max_daily_loss_pct = daily.get("max_daily_loss_pct", 0.05)

        self.peak_equity = 0.0
        self.current_equity = 0.0
        self.current_drawdown = 0.0
        self._circuit_breaker_level = "none"
        self._breaker_triggered_at: Optional[datetime] = None
        self._daily_start_equity = 0.0
        self._daily_start_date: Optional[datetime] = None

    def update(self, equity: float) -> Dict:
        """
        Update with current portfolio equity value.

        Returns drawdown status and any triggered circuit breakers.
        """
        self.current_equity = equity

        # Track daily start
        now = datetime.now()
        if self._daily_start_date is None or self._daily_start_date.date() != now.date():
            self._daily_start_equity = equity
            self._daily_start_date = now

        # Update peak
        if equity > self.peak_equity:
            self.peak_equity = equity

        # Calculate drawdown
        if self.peak_equity > 0:
            self.current_drawdown = (self.peak_equity - equity) / self.peak_equity
        else:
            self.current_drawdown = 0.0

        # Daily loss
        daily_loss = 0.0
        if self._daily_start_equity > 0:
            daily_loss = (self._daily_start_equity - equity) / self._daily_start_equity

        # Determine circuit breaker level
        prev_level = self._circuit_breaker_level
        status = self._evaluate_breaker()

        # Log level changes
        if status["level"] != prev_level and status["level"] != "none":
            logger.warning(
                f"Circuit breaker triggered: {status['level'].upper()} "
                f"(DD={self.current_drawdown:.1%})"
            )
            self._breaker_triggered_at = now

        return {
            "current_equity": round(equity, 2),
            "peak_equity": round(self.peak_equity, 2),
            "current_drawdown": round(self.current_drawdown, 4),
            "daily_loss": round(daily_loss, 4),
            "daily_loss_breach": daily_loss > self.max_daily_loss_pct,
            "status": status,
        }

    def _evaluate_breaker(self) -> Dict:
        """Evaluate which circuit breaker level is active."""
        if self.current_drawdown >= self.ruin_threshold:
            self._circuit_breaker_level = "ruin"
            return {
                "level": "ruin",
                "action": "LIQUIDATE_ALL",
                "description": (
                    f"Ruin threshold breached ({self.current_drawdown:.1%}). "
                    f"Liquidate all positions immediately."
                ),
                "position_size_modifier": 0.0,
                "allow_new_entries": False,
                "close_bucket_a": True,
                "close_bucket_b": True,
            }

        if self.current_drawdown >= self.critical_threshold:
            self._circuit_breaker_level = "critical"
            return {
                "level": "critical",
                "action": "CLOSE_BUCKET_A_HALT",
                "description": (
                    f"Critical threshold breached ({self.current_drawdown:.1%}). "
                    f"Close Bucket A, halt new entries."
                ),
                "position_size_modifier": 0.0,
                "allow_new_entries": False,
                "close_bucket_a": True,
                "close_bucket_b": False,
            }

        if self.current_drawdown >= self.warning_threshold:
            self._circuit_breaker_level = "warning"
            return {
                "level": "warning",
                "action": "REDUCE_SIZE",
                "description": (
                    f"Warning threshold breached ({self.current_drawdown:.1%}). "
                    f"Reducing position sizes by {self.warning_reduction:.0%}."
                ),
                "position_size_modifier": 1 - self.warning_reduction,
                "allow_new_entries": True,
                "close_bucket_a": False,
                "close_bucket_b": False,
            }

        self._circuit_breaker_level = "none"
        return {
            "level": "none",
            "action": "NORMAL",
            "description": f"Normal operation (DD={self.current_drawdown:.1%})",
            "position_size_modifier": 1.0,
            "allow_new_entries": True,
            "close_bucket_a": False,
            "close_bucket_b": False,
        }

    def is_in_cooldown(self) -> bool:
        """Check if we're in a cooldown period after a circuit breaker."""
        if self._breaker_triggered_at is None:
            return False

        cooldown = self.cooldown_days.get(self._circuit_breaker_level, 0)
        elapsed = (datetime.now() - self._breaker_triggered_at).days
        return elapsed < cooldown

    def get_position_size_modifier(self) -> float:
        """Get the current position size modifier (0-1)."""
        status = self._evaluate_breaker()
        return status["position_size_modifier"]

    def reset_peak(self, new_peak: float) -> None:
        """Manually reset peak equity (use with caution)."""
        self.peak_equity = new_peak
        logger.info(f"Peak equity reset to ${new_peak:,.2f}")
