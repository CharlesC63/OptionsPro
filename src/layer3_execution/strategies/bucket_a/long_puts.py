"""
Long Puts — Bucket A (7-14 DTE)

Single-leg ATM put for strong bear setups with low IV.
Simple directional bet with large downside profit potential and defined risk.
Used by dynamic scanner router when B3 <= -6, IV < 40, ADX >= 25.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class LongPutStrategy(BaseStrategy):
    strategy_name = "long_puts"
    bucket = "A"
    allowed_regimes = ["Bear", "Bear_Mild", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.50,
            "target_delta": -0.50,
            "min_delta": -0.60,
            "max_delta": -0.40,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if iv_rank > 50:
            return False, f"IV rank {iv_rank:.0f} too expensive for long put"
        if flow_dir == "bullish":
            return False, "Bullish flow contradicts long put"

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
        puts = chain[
            (chain["dte"] >= dte_min) & (chain["dte"] <= dte_max) & (chain["option_type"] == "put")
        ]
        if puts.empty:
            return []

        # Select expiration closest to midpoint
        target_dte = (dte_min + dte_max) // 2
        best_dte = puts.iloc[(puts["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        puts = puts[puts["dte"] == best_dte].sort_values("strike", ascending=False)

        # Find ATM strike (~-0.50 delta)
        has_delta = "delta" in puts.columns and puts["delta"].notna().any()
        if has_delta:
            target = self.config["target_delta"]
            valid = puts[puts["delta"].notna()].copy()
            valid["delta_diff"] = abs(valid["delta"] - target)
            best = valid.loc[valid["delta_diff"].idxmin()]
        else:
            # ATM: closest to current price
            best = puts.iloc[(puts["strike"] - underlying_price).abs().argsort().iloc[0]]

        debit = float(best.get("mid", best.get("ask", 0)))
        if debit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(best.get("symbol", "")),
                    "strike": float(best["strike"]),
                    "expiration": str(best.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="limit",
            limit_price=round(debit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(debit * 100, 2),
            max_profit=0,  # Large downside potential
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Long put {best['strike']}P for ${debit:.2f}, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
