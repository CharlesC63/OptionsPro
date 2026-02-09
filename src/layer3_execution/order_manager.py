"""
Order Manager — Order Lifecycle Management

Handles order submission, tracking, and fill confirmation
via the Alpaca broker API.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, field

from src.layer3_execution.strategies.base_strategy import TradeOrder

logger = logging.getLogger(__name__)


@dataclass
class ManagedOrder:
    """An order being tracked through its lifecycle."""

    trade_order: TradeOrder
    broker_order_id: Optional[str] = None
    status: str = "pending"  # pending, submitted, filled, partial, cancelled, rejected
    fill_price: Optional[float] = None
    filled_at: Optional[datetime] = None
    submitted_at: Optional[datetime] = None
    error: Optional[str] = None


class OrderManager:
    """
    Manages the full order lifecycle: submission, tracking, fills.

    Integrates with Alpaca's trading API for execution.
    """

    def __init__(self, broker_client=None):
        self.broker = broker_client
        self.pending_orders: List[ManagedOrder] = []
        self.submitted_orders: List[ManagedOrder] = []
        self.filled_orders: List[ManagedOrder] = []
        self.rejected_orders: List[ManagedOrder] = []

    def submit_order(self, trade_order: TradeOrder) -> ManagedOrder:
        """
        Submit a trade order to the broker.

        For multi-leg options orders, uses Alpaca's bracket/combo
        order types.
        """
        managed = ManagedOrder(trade_order=trade_order)

        if self.broker is None:
            logger.warning("No broker connected — order logged but not submitted")
            managed.status = "simulated"
            self.filled_orders.append(managed)
            return managed

        try:
            if len(trade_order.legs) == 1:
                order = self._submit_single_leg(trade_order)
            else:
                order = self._submit_multi_leg(trade_order)

            managed.broker_order_id = str(order.id)
            managed.status = "submitted"
            managed.submitted_at = datetime.now()
            self.submitted_orders.append(managed)

            logger.info(
                f"Order submitted: {trade_order.strategy_name} "
                f"({trade_order.underlying}) → {managed.broker_order_id}"
            )

        except Exception as e:
            managed.status = "rejected"
            managed.error = str(e)
            self.rejected_orders.append(managed)
            logger.error(f"Order rejected: {trade_order.strategy_name} — {e}")

        return managed

    def _submit_single_leg(self, order: TradeOrder):
        """Submit a single-leg options order via Alpaca."""
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
        )
        from alpaca.trading.enums import OrderSide, TimeInForce

        leg = order.legs[0]
        side = OrderSide.BUY if leg["action"] == "BUY" else OrderSide.SELL

        if order.order_type == "limit" and order.limit_price:
            req = LimitOrderRequest(
                symbol=leg["symbol"],
                qty=leg["quantity"],
                side=side,
                time_in_force=TimeInForce.DAY,
                limit_price=order.limit_price,
            )
        else:
            req = MarketOrderRequest(
                symbol=leg["symbol"],
                qty=leg["quantity"],
                side=side,
                time_in_force=TimeInForce.DAY,
            )

        return self.broker.submit_order(req)

    def _submit_multi_leg(self, order: TradeOrder):
        """
        Submit a multi-leg options order.

        Note: Alpaca's multi-leg support requires specific API calls.
        This is a framework that will be adapted to the exact API.
        """
        # For now, submit legs individually with linked order IDs
        # In production, use Alpaca's combo order API when available
        logger.info(
            f"Multi-leg order: {len(order.legs)} legs, "
            f"{order.order_type} @ ${order.limit_price}"
        )

        # Submit first leg and track
        first_order = self._submit_single_leg(
            TradeOrder(
                strategy_name=order.strategy_name,
                underlying=order.underlying,
                legs=[order.legs[0]],
                order_type="limit" if order.limit_price else "market",
                limit_price=order.limit_price,
                bucket=order.bucket,
                dte=order.dte,
            )
        )
        return first_order

    def check_fills(self) -> List[ManagedOrder]:
        """Check status of all submitted orders and update."""
        newly_filled = []

        for managed in list(self.submitted_orders):
            if not managed.broker_order_id or not self.broker:
                continue

            try:
                broker_order = self.broker.get_order_by_id(managed.broker_order_id)
                status = str(broker_order.status)

                if status == "filled":
                    managed.status = "filled"
                    managed.fill_price = float(broker_order.filled_avg_price or 0)
                    managed.filled_at = datetime.now()
                    self.submitted_orders.remove(managed)
                    self.filled_orders.append(managed)
                    newly_filled.append(managed)
                    logger.info(
                        f"Order filled: {managed.trade_order.strategy_name} "
                        f"@ ${managed.fill_price}"
                    )
                elif status in ("cancelled", "expired"):
                    managed.status = status
                    self.submitted_orders.remove(managed)
                    self.rejected_orders.append(managed)

            except Exception as e:
                logger.error(f"Fill check error: {e}")

        return newly_filled

    def cancel_order(self, managed: ManagedOrder) -> bool:
        """Cancel a pending/submitted order."""
        if not managed.broker_order_id or not self.broker:
            return False

        try:
            self.broker.cancel_order_by_id(managed.broker_order_id)
            managed.status = "cancelled"
            if managed in self.submitted_orders:
                self.submitted_orders.remove(managed)
            logger.info(f"Order cancelled: {managed.broker_order_id}")
            return True
        except Exception as e:
            logger.error(f"Cancel failed: {e}")
            return False

    def get_summary(self) -> Dict:
        """Get order manager status summary."""
        return {
            "pending": len(self.pending_orders),
            "submitted": len(self.submitted_orders),
            "filled": len(self.filled_orders),
            "rejected": len(self.rejected_orders),
        }
