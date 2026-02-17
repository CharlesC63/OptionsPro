"""
Value Call Spread — Bucket B (30-60 DTE)

Debit call spread on value sectors during Recovery regime.
Targets sectors with high value scores and bullish flow.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class ValueCallSpreadStrategy(BaseStrategy):
    strategy_name = "value_call_spreads"
    bucket = "B"
    allowed_regimes = ["Bear_Mild", "Recovery", "Bull"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.40,
            "delta_long": 0.50,
            "delta_short": 0.30,
            "width": 5,
            "min_value_score": 0.6,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if iv_rank > 65:
            return False, f"IV rank {iv_rank:.0f} too expensive"
        if flow_dir == "bearish":
            return False, "Bearish flow — skip value call spread"

        return True, "OK"

    def generate_orders(
        self,
        underlying: str,
        chain: pd.DataFrame,
        underlying_price: float,
        capital: float,
        regime: str,
        microstructure: Dict,
    ) -> List[TradeOrder]:
        if chain.empty:
            return []

        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        calls = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "call")
        ]
        if calls.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = calls.iloc[(calls["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        calls = calls[calls["dte"] == best_dte].sort_values("strike")

        # Long: ATM
        long_leg = calls.iloc[(calls["strike"] - underlying_price).abs().argsort().iloc[0]]

        # Short: OTM by width
        short_target = float(long_leg["strike"]) + self.config["width"]
        short_candidates = calls[calls["strike"] >= short_target]
        if short_candidates.empty:
            return []
        short_leg = short_candidates.iloc[0]

        debit = float(long_leg.get("mid", 0)) - float(short_leg.get("mid", 0))
        width = float(short_leg["strike"] - long_leg["strike"])
        max_profit = width - debit

        if debit <= 0 or max_profit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "call",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(debit, 2),
            bucket="B",
            dte=int(best_dte),
            max_loss=round(debit * 100, 2),
            max_profit=round(max_profit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Value call spread {long_leg['strike']}/{short_leg['strike']} "
                   f"for ${debit:.2f}, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
