"""
Position Tracker — Open Position Management

Tracks all open options positions, monitors P&L, DTE,
and generates exit signals based on strategy rules.
"""

import logging
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Represents an open options position."""

    position_id: str
    strategy_name: str
    underlying: str
    bucket: str
    legs: List[Dict]
    entry_price: float
    entry_date: datetime
    dte_at_entry: int
    max_profit: float
    max_loss: float
    profit_target_pct: float
    stop_loss_pct: float
    regime_at_entry: str
    current_value: float = 0.0
    current_pnl: float = 0.0
    current_pnl_pct: float = 0.0
    dte_remaining: int = 0
    status: str = "open"  # open, closing, closed
    exit_reason: Optional[str] = None
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    metadata: Dict = field(default_factory=dict)


class PositionTracker:
    """Tracks and manages all open options positions."""

    def __init__(self):
        self.open_positions: List[Position] = []
        self.closed_positions: List[Position] = []
        self._next_id = 1

    def add_position(
        self,
        strategy_name: str,
        underlying: str,
        bucket: str,
        legs: List[Dict],
        entry_price: float,
        dte: int,
        max_profit: float,
        max_loss: float,
        profit_target_pct: float,
        stop_loss_pct: float,
        regime: str,
        metadata: Dict = None,
    ) -> Position:
        """Register a new open position."""
        pos = Position(
            position_id=f"POS-{self._next_id:04d}",
            strategy_name=strategy_name,
            underlying=underlying,
            bucket=bucket,
            legs=legs,
            entry_price=entry_price,
            entry_date=datetime.now(),
            dte_at_entry=dte,
            max_profit=max_profit,
            max_loss=max_loss,
            profit_target_pct=profit_target_pct,
            stop_loss_pct=stop_loss_pct,
            regime_at_entry=regime,
            dte_remaining=dte,
            metadata=metadata or {},
        )
        self._next_id += 1
        self.open_positions.append(pos)

        logger.info(
            f"Position opened: {pos.position_id} — "
            f"{strategy_name} on {underlying}, "
            f"${entry_price:.2f}, {dte} DTE"
        )
        return pos

    def update_positions(self, price_data: Dict[str, float]) -> List[Dict]:
        """
        Update all open positions with current market data.

        Args:
            price_data: {position_id: current_value}

        Returns:
            List of exit signals
        """
        exit_signals = []

        for pos in self.open_positions:
            if pos.position_id in price_data:
                pos.current_value = price_data[pos.position_id]
                pos.current_pnl = pos.current_value - pos.entry_price
                pos.current_pnl_pct = (
                    pos.current_pnl / abs(pos.entry_price)
                    if pos.entry_price != 0
                    else 0
                )

            # Update DTE
            days_held = (datetime.now() - pos.entry_date).days
            pos.dte_remaining = max(pos.dte_at_entry - days_held, 0)

            # Check exit conditions
            exit_signal = self._check_exit(pos)
            if exit_signal["should_exit"]:
                exit_signals.append(exit_signal)

        return exit_signals

    def _check_exit(self, pos: Position) -> Dict:
        """Check if a position should be exited."""
        # Profit target
        if pos.current_pnl_pct >= pos.profit_target_pct:
            return {
                "should_exit": True,
                "position": pos,
                "reason": f"Profit target hit: {pos.current_pnl_pct:.1%}",
                "priority": "normal",
            }

        # Stop loss
        if pos.current_pnl_pct <= -pos.stop_loss_pct:
            return {
                "should_exit": True,
                "position": pos,
                "reason": f"Stop loss hit: {pos.current_pnl_pct:.1%}",
                "priority": "urgent",
            }

        # DTE expiration guard
        exit_dte = 3 if pos.bucket == "A" else 14
        if pos.dte_remaining <= exit_dte:
            return {
                "should_exit": True,
                "position": pos,
                "reason": f"DTE guard: {pos.dte_remaining} days remaining",
                "priority": "normal",
            }

        return {"should_exit": False, "position": pos}

    def close_position(
        self, position_id: str, exit_price: float, reason: str
    ) -> Optional[Position]:
        """Mark a position as closed."""
        for pos in self.open_positions:
            if pos.position_id == position_id:
                pos.status = "closed"
                pos.exit_price = exit_price
                pos.exit_reason = reason
                pos.exit_date = datetime.now()
                pos.current_pnl = exit_price - pos.entry_price

                self.open_positions.remove(pos)
                self.closed_positions.append(pos)

                logger.info(
                    f"Position closed: {pos.position_id} — "
                    f"P&L: ${pos.current_pnl:.2f} ({reason})"
                )
                return pos

        logger.warning(f"Position {position_id} not found")
        return None

    def get_portfolio_summary(self) -> Dict:
        """Get summary of all positions."""
        total_pnl = sum(p.current_pnl for p in self.open_positions)
        bucket_a = [p for p in self.open_positions if p.bucket == "A"]
        bucket_b = [p for p in self.open_positions if p.bucket == "B"]

        return {
            "open_count": len(self.open_positions),
            "closed_count": len(self.closed_positions),
            "bucket_a_count": len(bucket_a),
            "bucket_b_count": len(bucket_b),
            "total_open_pnl": round(total_pnl, 2),
            "positions": [
                {
                    "id": p.position_id,
                    "strategy": p.strategy_name,
                    "underlying": p.underlying,
                    "bucket": p.bucket,
                    "pnl": round(p.current_pnl, 2),
                    "pnl_pct": round(p.current_pnl_pct, 4),
                    "dte": p.dte_remaining,
                }
                for p in self.open_positions
            ],
        }

    def remove_position(self, position_id: str) -> bool:
        """Remove a position (cancelled/expired order, never filled)."""
        for pos in self.open_positions:
            if pos.position_id == position_id:
                self.open_positions.remove(pos)
                logger.info(f"Position removed (order cancelled): {position_id}")
                return True
        return False

    def get_positions_by_underlying(self, underlying: str) -> List[Position]:
        """Get all open positions for a specific underlying."""
        return [p for p in self.open_positions if p.underlying == underlying]

    def get_positions_by_strategy(
        self, strategy_name: str, underlying: str
    ) -> List[Position]:
        """Get open positions for a specific strategy+underlying combination."""
        return [
            p for p in self.open_positions
            if p.strategy_name == strategy_name and p.underlying == underlying
        ]

    def get_positions_by_bucket(self, bucket: str) -> List[Position]:
        """Get all open positions for a specific bucket."""
        return [p for p in self.open_positions if p.bucket == bucket]
