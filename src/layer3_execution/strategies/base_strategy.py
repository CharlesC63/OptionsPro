"""
Base Strategy — Abstract Base Class for All Options Strategies

Every strategy (Bucket A and Bucket B) inherits from this base class.
Provides the unified gating pipeline that checks all layers before
allowing entry.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class TradeOrder:
    """Represents a single leg or multi-leg options trade order."""

    strategy_name: str
    underlying: str
    legs: List[Dict]  # [{symbol, action, quantity, order_type, limit_price}, ...]
    order_type: str  # 'market', 'limit', 'net_debit', 'net_credit'
    limit_price: Optional[float] = None
    bucket: str = "A"  # 'A' or 'B'
    dte: int = 0
    max_loss: float = 0.0
    max_profit: float = 0.0
    profit_target_pct: float = 0.40
    stop_loss_pct: float = 0.50
    regime: str = ""
    confidence: float = 0.0
    reason: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)


class BaseStrategy(ABC):
    """
    Abstract base class for all options strategies.

    Subclasses must implement:
        - generate_orders(): build trade orders from chain data
        - _check_microstructure(): strategy-specific microstructure validation
        - allowed_regimes: list of regimes where this strategy is active
        - strategy_name: identifier string
        - bucket: 'A' or 'B'
    """

    strategy_name: str = "base"
    bucket: str = "A"
    allowed_regimes: List[str] = []

    def __init__(self, config: Dict):
        self.config = config

    def should_enter(
        self,
        regime: str,
        regime_confidence: float,
        microstructure: Dict,
        timing: Dict,
        sector_rank: int,
        event_calendar: Dict,
        ticker: str,
        near_earnings: bool = False,
        skip_regime_gate: bool = False,
        skip_timing_gate: bool = False,
        skip_micro_gate: bool = False,
    ) -> Tuple[bool, str]:
        """
        Unified gating pipeline — checks ALL layers before entry.

        Args:
            skip_regime_gate: If True, bypass the regime check. Used for
                squeeze-driven entries on dynamic tickers where the squeeze
                state already determines directional conviction.
            skip_timing_gate: If True, bypass the timing check. Used for
                ML-routed entries where the ML ranker's 68 features already
                encode timing signals (squeeze, MACD, ATR, momentum).
            skip_micro_gate: If True, bypass the microstructure check. Used
                for ablation studies to measure microstructure gate contribution.

        Returns:
            (approved: bool, reason: str)
        """
        # Layer 1: Regime check
        if not skip_regime_gate and regime not in self.allowed_regimes:
            return False, f"Regime {regime} not in {self.allowed_regimes}"

        if regime_confidence < 0.40:
            return False, f"Regime confidence {regime_confidence:.2f} too low"

        # Layer 1.5: Microstructure check
        if not skip_micro_gate:
            micro_ok, micro_reason = self._check_microstructure(microstructure)
            if not micro_ok:
                return False, f"Microstructure rejected: {micro_reason}"

        # Layer 1.75: Timing check
        if not skip_timing_gate and not timing.get("entry_approved", False):
            return False, f"Timing rejected: {timing.get('reason', 'unknown')}"

        # Layer 2: Sector rank check
        if sector_rank > 7:
            return False, f"Sector rank {sector_rank} too low (>7)"

        # Event calendar check
        if event_calendar.get("is_high_impact", False):
            events = event_calendar.get("events", [])
            action = event_calendar.get("action", {})
            if isinstance(action, dict) and action.get("pause_bucket_a") and self.bucket == "A":
                return False, f"Bucket A paused for event: {events}"

        # Earnings check
        if near_earnings:
            return False, "Near earnings date — blocking single-stock entry"

        return True, "All checks passed"

    @abstractmethod
    def _check_microstructure(self, microstructure: Dict) -> Tuple[bool, str]:
        """Strategy-specific microstructure validation."""
        pass

    @abstractmethod
    def generate_orders(
        self,
        underlying: str,
        chain: "pd.DataFrame",
        underlying_price: float,
        capital: float,
        regime: str,
        microstructure: Dict,
    ) -> List[TradeOrder]:
        """Generate specific trade orders from option chain data."""
        pass

    def check_exit(
        self,
        position: Dict,
        current_pnl_pct: float,
        dte_remaining: int,
    ) -> Tuple[bool, str]:
        """
        Check if an open position should be exited.

        Standard exit rules:
            - Profit target hit
            - Stop loss hit
            - DTE approaching expiration
        """
        profit_target = position.get("profit_target_pct", self.config.get("profit_target_pct", 0.40))
        stop_loss = position.get("stop_loss_pct", self.config.get("stop_loss_pct", 0.50))
        exit_dte = self.config.get("exit_dte_max", 3)

        if current_pnl_pct >= profit_target:
            return True, f"Profit target hit ({current_pnl_pct:.1%} >= {profit_target:.1%})"

        if current_pnl_pct <= -stop_loss:
            return True, f"Stop loss hit ({current_pnl_pct:.1%} <= -{stop_loss:.1%})"

        if dte_remaining <= exit_dte:
            return True, f"DTE {dte_remaining} <= exit threshold {exit_dte}"

        return False, "Hold"
