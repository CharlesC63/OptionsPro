"""
Circuit Breakers — Emergency Kill Switches

Provides emergency controls that can immediately halt trading,
liquidate positions, or reduce exposure. These are the last
line of defense in the risk management chain.

Includes:
  - Portfolio-level breakers (drawdown, daily loss, VIX, system health)
  - Per-strategy breakers (trailing P&L, win rate)
  - Intraday crash breaker (SPY drop >3% from open)
"""

import logging
from collections import defaultdict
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


class StrategyBreaker:
    """
    Per-strategy circuit breaker based on trailing trade performance.

    Disables a strategy when:
      1. Trailing N-trade cumulative P&L drops below threshold
      2. Trailing N-trade win rate drops below minimum

    Auto-resets after cooldown_trades more trades in other strategies,
    or manually via reset().
    """

    def __init__(
        self,
        max_trailing_loss: float = -5000,
        window_trades: int = 20,
        min_win_rate: float = 0.25,
        min_trades_to_evaluate: int = 10,
    ):
        self.max_trailing_loss = max_trailing_loss
        self.window_trades = window_trades
        self.min_win_rate = min_win_rate
        self.min_trades_to_evaluate = min_trades_to_evaluate

        self._trailing_pnl: Dict[str, List[float]] = defaultdict(list)
        self._disabled: Dict[str, str] = {}  # strategy -> reason
        self._trigger_history: List[Dict] = []

    def record_trade(self, strategy: str, pnl: float) -> None:
        """Record a completed trade's P&L for a strategy."""
        self._trailing_pnl[strategy].append(pnl)
        if len(self._trailing_pnl[strategy]) > self.window_trades:
            self._trailing_pnl[strategy].pop(0)

        # Check if strategy should be disabled
        self._evaluate(strategy)

    def is_disabled(self, strategy: str) -> bool:
        """Check if a strategy is currently disabled."""
        return strategy in self._disabled

    def get_disable_reason(self, strategy: str) -> str:
        """Get the reason a strategy was disabled."""
        return self._disabled.get(strategy, "")

    def reset(self, strategy: str) -> None:
        """Manually re-enable a disabled strategy."""
        if strategy in self._disabled:
            logger.info(f"Strategy breaker reset: {strategy}")
            del self._disabled[strategy]

    def reset_all(self) -> None:
        """Reset all strategy breakers."""
        self._disabled.clear()

    def _evaluate(self, strategy: str) -> None:
        """Evaluate whether a strategy should be disabled."""
        pnls = self._trailing_pnl[strategy]
        if len(pnls) < self.min_trades_to_evaluate:
            return

        total_pnl = sum(pnls)
        wins = sum(1 for p in pnls if p > 0)
        win_rate = wins / len(pnls)

        # Check trailing P&L threshold
        if total_pnl < self.max_trailing_loss:
            reason = (
                f"Trailing {len(pnls)}-trade P&L = ${total_pnl:,.0f} "
                f"< ${self.max_trailing_loss:,.0f}"
            )
            self._disable(strategy, reason)
            return

        # Check win rate threshold
        if win_rate < self.min_win_rate:
            reason = (
                f"Trailing {len(pnls)}-trade WR = {win_rate:.1%} "
                f"< {self.min_win_rate:.0%}"
            )
            self._disable(strategy, reason)
            return

        # If previously disabled but now within thresholds, auto-reset
        if strategy in self._disabled:
            logger.info(f"Strategy breaker auto-reset: {strategy} (performance recovered)")
            del self._disabled[strategy]

    def _disable(self, strategy: str, reason: str) -> None:
        """Disable a strategy."""
        if strategy not in self._disabled:
            logger.warning(f"Strategy breaker triggered: {strategy} — {reason}")
            self._trigger_history.append({
                "strategy": strategy,
                "reason": reason,
                "triggered_at": datetime.now().isoformat(),
            })
        self._disabled[strategy] = reason

    def get_status(self) -> Dict:
        """Get current status of all strategy breakers."""
        return {
            "disabled_strategies": dict(self._disabled),
            "trailing_pnl": {
                k: {"trades": len(v), "total_pnl": sum(v),
                     "win_rate": sum(1 for p in v if p > 0) / len(v) if v else 0}
                for k, v in self._trailing_pnl.items()
            },
            "total_triggers": len(self._trigger_history),
        }


class CrashBreaker:
    """
    Intraday crash breaker — halts all new entries when SPY drops
    significantly from the open.

    Resets at the start of each trading day.
    """

    def __init__(self, drop_threshold_pct: float = 0.03):
        self.drop_threshold_pct = drop_threshold_pct
        self._spy_open: Optional[float] = None
        self._current_date: Optional[str] = None
        self._is_triggered = False
        self._trigger_history: List[Dict] = []

    def set_daily_open(self, spy_open: float, date: str) -> None:
        """Set SPY's opening price for the day. Call at market open."""
        if date != self._current_date:
            self._current_date = date
            self._spy_open = spy_open
            self._is_triggered = False

    def check(self, spy_current: float) -> bool:
        """
        Check if SPY has crashed from the open.

        Returns True if trading should be halted.
        """
        if self._spy_open is None or self._spy_open <= 0:
            return False

        drop_pct = (self._spy_open - spy_current) / self._spy_open
        if drop_pct >= self.drop_threshold_pct and not self._is_triggered:
            self._is_triggered = True
            self._trigger_history.append({
                "date": self._current_date,
                "spy_open": self._spy_open,
                "spy_current": spy_current,
                "drop_pct": drop_pct,
                "triggered_at": datetime.now().isoformat(),
            })
            logger.critical(
                f"CRASH BREAKER: SPY down {drop_pct:.1%} from open "
                f"(${self._spy_open:.2f} → ${spy_current:.2f})"
            )

        return self._is_triggered

    @property
    def is_triggered(self) -> bool:
        return self._is_triggered

    def get_status(self) -> Dict:
        return {
            "is_triggered": self._is_triggered,
            "spy_open": self._spy_open,
            "current_date": self._current_date,
            "drop_threshold_pct": self.drop_threshold_pct,
            "total_triggers": len(self._trigger_history),
        }
