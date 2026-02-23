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

    MAX_DAY_TRADES = 2  # Stay under PDT threshold (3 in 5 rolling days)

    def __init__(self, broker_client=None):
        self.broker = broker_client
        self.pending_orders: List[ManagedOrder] = []
        self.submitted_orders: List[ManagedOrder] = []
        self.filled_orders: List[ManagedOrder] = []
        self.rejected_orders: List[ManagedOrder] = []
        self._multi_leg_orders: Dict[str, List[str]] = {}  # primary_id → [all leg order IDs]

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

        # Pre-check account state to avoid spamming rejected orders
        try:
            acct = self.broker.get_account()

            # Day trade limit — stay under PDT threshold
            dt_count = int(acct.daytrade_count or 0)
            if dt_count >= self.MAX_DAY_TRADES:
                managed.status = "rejected"
                managed.error = (
                    f"Day trade limit reached: {dt_count}/{self.MAX_DAY_TRADES} "
                    f"(PDT protection)"
                )
                self.rejected_orders.append(managed)
                logger.warning(
                    f"Skipping {trade_order.strategy_name}/{trade_order.underlying}: {managed.error}"
                )
                return managed

            # Buying power check
            if trade_order.max_loss > 0:
                buying_power = float(acct.options_buying_power)
                if buying_power < trade_order.max_loss:
                    managed.status = "rejected"
                    managed.error = (
                        f"Insufficient buying power: ${buying_power:,.2f} "
                        f"< ${trade_order.max_loss:,.2f} required"
                    )
                    self.rejected_orders.append(managed)
                    logger.warning(
                        f"Skipping {trade_order.strategy_name}/{trade_order.underlying}: {managed.error}"
                    )
                    return managed
        except Exception as e:
            logger.debug(f"Account pre-check failed, proceeding: {e}")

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
        # Strip Polygon "O:" prefix — Alpaca uses bare OCC symbols
        symbol = leg["symbol"]
        if symbol.startswith("O:"):
            symbol = symbol[2:]

        if order.order_type == "limit" and order.limit_price:
            req = LimitOrderRequest(
                symbol=symbol,
                qty=leg["quantity"],
                side=side,
                time_in_force=TimeInForce.DAY,
                limit_price=order.limit_price,
            )
        else:
            req = MarketOrderRequest(
                symbol=symbol,
                qty=leg["quantity"],
                side=side,
                time_in_force=TimeInForce.DAY,
            )

        return self.broker.submit_order(req)

    def _submit_multi_leg(self, order: TradeOrder):
        """
        Submit a multi-leg options order using Alpaca's native MLEG order class.

        All legs are submitted atomically as a single spread order,
        ensuring the short leg is recognized as covered.
        """
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            OptionLegRequest,
        )
        from alpaca.trading.enums import (
            OrderClass,
            OrderSide,
            TimeInForce,
            PositionIntent,
        )

        logger.info(
            f"Multi-leg order: {len(order.legs)} legs, "
            f"{order.order_type} @ ${order.limit_price}"
        )

        # Build OptionLegRequest for each leg
        alpaca_legs = []
        # Use first leg's quantity as the spread quantity
        spread_qty = order.legs[0].get("quantity", 1)

        for leg in order.legs:
            symbol = leg["symbol"]
            if symbol.startswith("O:"):
                symbol = symbol[2:]

            side = OrderSide.BUY if leg["action"] == "BUY" else OrderSide.SELL
            position_intent = (
                PositionIntent.BUY_TO_OPEN
                if leg["action"] == "BUY"
                else PositionIntent.SELL_TO_OPEN
            )
            # ratio_qty: ratio relative to spread_qty (usually 1 for standard spreads)
            ratio_qty = leg.get("quantity", 1) / spread_qty if spread_qty else 1

            alpaca_legs.append(
                OptionLegRequest(
                    symbol=symbol,
                    ratio_qty=ratio_qty,
                    side=side,
                    position_intent=position_intent,
                )
            )

        # Submit as atomic multi-leg order
        # net_debit/net_credit spreads must use limit orders for proper margin calc
        has_limit = order.order_type in ("limit", "net_debit", "net_credit") and order.limit_price is not None
        if has_limit:
            req = LimitOrderRequest(
                qty=spread_qty,
                time_in_force=TimeInForce.DAY,
                limit_price=order.limit_price,
                order_class=OrderClass.MLEG,
                legs=alpaca_legs,
            )
        else:
            req = MarketOrderRequest(
                qty=spread_qty,
                time_in_force=TimeInForce.DAY,
                order_class=OrderClass.MLEG,
                legs=alpaca_legs,
            )

        return self.broker.submit_order(req)

    def _cancel_submitted_legs(self, submitted_legs: list) -> None:
        """Cancel all submitted legs when a multi-leg order partially fails."""
        for leg_order in submitted_legs:
            try:
                self.broker.cancel_order_by_id(str(leg_order.id))
                logger.info(f"Cancelled partial leg: {leg_order.id}")
            except Exception as e:
                logger.error(f"Failed to cancel partial leg {leg_order.id}: {e}")

    def check_fills(self) -> List[ManagedOrder]:
        """Check status of all submitted orders and update.

        For multi-leg orders, only marks as filled when ALL legs are filled.
        If any leg is cancelled/expired, cancels remaining legs.
        """
        newly_filled = []

        for managed in list(self.submitted_orders):
            if not managed.broker_order_id or not self.broker:
                continue

            try:
                # Check if this is a multi-leg order
                leg_ids = self._multi_leg_orders.get(managed.broker_order_id)
                if leg_ids and len(leg_ids) > 1:
                    all_filled, any_failed = self._check_multi_leg_fills(leg_ids)
                    if any_failed:
                        # Cancel remaining legs and mark as rejected
                        self._cancel_remaining_legs(leg_ids)
                        managed.status = "rejected"
                        managed.error = "Multi-leg partial fill — remaining legs cancelled"
                        self.submitted_orders.remove(managed)
                        self.rejected_orders.append(managed)
                        del self._multi_leg_orders[managed.broker_order_id]
                        logger.warning(
                            f"Multi-leg order {managed.broker_order_id} partially failed, "
                            f"cancelled remaining legs"
                        )
                    elif all_filled:
                        managed.status = "filled"
                        managed.fill_price = float(
                            self.broker.get_order_by_id(managed.broker_order_id).filled_avg_price or 0
                        )
                        managed.filled_at = datetime.now()
                        self.submitted_orders.remove(managed)
                        self.filled_orders.append(managed)
                        newly_filled.append(managed)
                        del self._multi_leg_orders[managed.broker_order_id]
                        logger.info(
                            f"Multi-leg order filled: {managed.trade_order.strategy_name} "
                            f"({len(leg_ids)} legs) @ ${managed.fill_price}"
                        )
                    # else: still pending, check next cycle
                else:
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

    def _check_multi_leg_fills(self, leg_ids: List[str]) -> tuple:
        """Check fill status of all legs in a multi-leg order.

        Returns (all_filled: bool, any_failed: bool).
        """
        all_filled = True
        any_failed = False
        for leg_id in leg_ids:
            try:
                leg_order = self.broker.get_order_by_id(leg_id)
                status = str(leg_order.status)
                if status != "filled":
                    all_filled = False
                if status in ("cancelled", "expired", "rejected"):
                    any_failed = True
            except Exception:
                all_filled = False
        return all_filled, any_failed

    def _cancel_remaining_legs(self, leg_ids: List[str]) -> None:
        """Cancel any unfilled legs in a multi-leg order."""
        for leg_id in leg_ids:
            try:
                leg_order = self.broker.get_order_by_id(leg_id)
                if str(leg_order.status) not in ("filled", "cancelled", "expired"):
                    self.broker.cancel_order_by_id(leg_id)
                    logger.info(f"Cancelled unfilled leg: {leg_id}")
            except Exception as e:
                logger.error(f"Failed to cancel leg {leg_id}: {e}")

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

    def cancel_all_pending(self) -> int:
        """Cancel all pending/submitted orders. Returns count of orders cancelled."""
        cancelled = 0
        for managed in list(self.submitted_orders):
            if self.cancel_order(managed):
                cancelled += 1
        for managed in list(self.pending_orders):
            managed.status = "cancelled"
            cancelled += 1
        self.pending_orders.clear()
        logger.info(f"cancel_all_pending: cancelled {cancelled} orders")
        return cancelled

    def get_summary(self) -> Dict:
        """Get order manager status summary."""
        return {
            "pending": len(self.pending_orders),
            "submitted": len(self.submitted_orders),
            "filled": len(self.filled_orders),
            "rejected": len(self.rejected_orders),
        }
