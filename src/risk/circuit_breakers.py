"""
Circuit Breakers — Emergency Kill Switches

Provides emergency controls that can immediately halt trading,
liquidate positions, or reduce exposure. These are the last
line of defense in the risk management chain.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CircuitBreakers:
    """
    Emergency kill switches for the trading system.

    Breakers:
        1. Drawdown breaker — triggered by DrawdownMonitor
        2. Daily loss breaker — max daily loss exceeded
        3. Volatility breaker — VIX spike above extreme threshold
        4. System health breaker — API failures, data staleness
        5. Manual kill switch — operator override
    """

    def __init__(self):
        self._kill_switch = False
        self._active_breakers: Dict[str, Dict] = {}
        self._breaker_history: List[Dict] = []

    @property
    def is_halted(self) -> bool:
        """Check if any breaker has halted trading."""
        return self._kill_switch or any(
            b.get("halt_trading", False)
            for b in self._active_breakers.values()
        )

    def trigger_breaker(
        self,
        breaker_name: str,
        reason: str,
        halt_trading: bool = False,
        close_positions: bool = False,
        reduce_size_pct: Optional[float] = None,
    ) -> None:
        """
        Trigger a circuit breaker.

        Args:
            breaker_name: Identifier for the breaker
            reason: Why it was triggered
            halt_trading: Stop all new entries
            close_positions: Liquidate open positions
            reduce_size_pct: Reduce position sizes by this percentage
        """
        breaker = {
            "name": breaker_name,
            "reason": reason,
            "triggered_at": datetime.now().isoformat(),
            "halt_trading": halt_trading,
            "close_positions": close_positions,
            "reduce_size_pct": reduce_size_pct,
        }

        self._active_breakers[breaker_name] = breaker
        self._breaker_history.append(breaker)

        level = "CRITICAL" if halt_trading or close_positions else "WARNING"
        logger.warning(
            f"[{level}] Circuit breaker triggered: {breaker_name} — {reason}"
        )

    def reset_breaker(self, breaker_name: str) -> bool:
        """Reset (deactivate) a specific circuit breaker."""
        if breaker_name in self._active_breakers:
            del self._active_breakers[breaker_name]
            logger.info(f"Circuit breaker reset: {breaker_name}")
            return True
        return False

    def activate_kill_switch(self, reason: str = "Manual kill switch") -> None:
        """
        Activate the master kill switch — halts ALL trading immediately.
        Requires manual reset.
        """
        self._kill_switch = True
        self.trigger_breaker(
            "KILL_SWITCH",
            reason,
            halt_trading=True,
            close_positions=True,
        )
        logger.critical(f"KILL SWITCH ACTIVATED: {reason}")

    def deactivate_kill_switch(self) -> None:
        """Manually deactivate the kill switch."""
        self._kill_switch = False
        self.reset_breaker("KILL_SWITCH")
        logger.info("Kill switch deactivated")

    def check_vix_breaker(self, vix: float, threshold: float = 40) -> bool:
        """Trigger breaker if VIX exceeds extreme threshold."""
        if vix >= threshold:
            self.trigger_breaker(
                "VIX_EXTREME",
                f"VIX at {vix:.1f} >= {threshold}",
                halt_trading=True,
                reduce_size_pct=0.75,
            )
            return True
        else:
            self.reset_breaker("VIX_EXTREME")
            return False

    def check_daily_loss(
        self, daily_pnl_pct: float, threshold: float = -0.05
    ) -> bool:
        """Trigger breaker if daily loss exceeds threshold."""
        if daily_pnl_pct <= threshold:
            self.trigger_breaker(
                "DAILY_LOSS",
                f"Daily loss {daily_pnl_pct:.1%} <= {threshold:.1%}",
                halt_trading=True,
            )
            return True
        else:
            self.reset_breaker("DAILY_LOSS")
            return False

    def check_system_health(
        self, api_errors: int, data_age_seconds: int, max_errors: int = 5, max_age: int = 300
    ) -> bool:
        """Trigger breaker if system health is degraded."""
        if api_errors >= max_errors:
            self.trigger_breaker(
                "SYSTEM_HEALTH",
                f"{api_errors} API errors in window",
                halt_trading=True,
            )
            return True

        if data_age_seconds > max_age:
            self.trigger_breaker(
                "STALE_DATA",
                f"Data is {data_age_seconds}s old (max {max_age}s)",
                halt_trading=True,
            )
            return True

        self.reset_breaker("SYSTEM_HEALTH")
        self.reset_breaker("STALE_DATA")
        return False

    def get_position_size_modifier(self) -> float:
        """Get aggregate position size modifier from all active breakers."""
        modifier = 1.0
        for breaker in self._active_breakers.values():
            if breaker.get("halt_trading"):
                return 0.0
            if breaker.get("reduce_size_pct"):
                modifier *= 1 - breaker["reduce_size_pct"]
        return max(modifier, 0.0)

    def get_status(self) -> Dict:
        """Get current status of all circuit breakers."""
        return {
            "kill_switch": self._kill_switch,
            "is_halted": self.is_halted,
            "active_breakers": list(self._active_breakers.keys()),
            "breaker_details": self._active_breakers,
            "position_size_modifier": self.get_position_size_modifier(),
            "total_triggers": len(self._breaker_history),
        }
