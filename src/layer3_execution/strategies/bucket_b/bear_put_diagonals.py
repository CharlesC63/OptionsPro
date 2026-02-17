"""
Bear Put Diagonal — Bucket B (30-60 DTE long, 5-10 DTE short)

Buys longer-dated ITM put, sells shorter-dated OTM put against it.
Captures theta from the short leg while maintaining bearish exposure.
Used in Bear regime.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class BearPutDiagonalStrategy(BaseStrategy):
    strategy_name = "bear_put_diagonals"
    bucket = "B"
    allowed_regimes = ["Bear", "Bear_Mild", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.40,
            "long_itm_pct": 0.02,  # 2% ITM for long put
            "short_otm_pct": 0.03, # 3% OTM for short put
            "short_dte_min": 5,
            "short_dte_max": 10,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if flow_dir == "bullish":
            return False, "Bullish flow contradicts bear put diagonal"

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

        # Long leg: 30-60 DTE put (slightly ITM)
        long_dte_min = self.config["entry_dte_min"]
        long_dte_max = self.config["entry_dte_max"]
        long_puts = chain[
            (chain["dte"] >= long_dte_min)
            & (chain["dte"] <= long_dte_max)
            & (chain["option_type"] == "put")
        ]

        # Short leg: 5-10 DTE put (OTM)
        short_dte_min = self.config["short_dte_min"]
        short_dte_max = self.config["short_dte_max"]
        short_puts = chain[
            (chain["dte"] >= short_dte_min)
            & (chain["dte"] <= short_dte_max)
            & (chain["option_type"] == "put")
        ]

        if long_puts.empty or short_puts.empty:
            return []

        # Long: ITM put (~0.60 delta)
        long_dte = long_puts["dte"].max()
        long_exp = long_puts[long_puts["dte"] == long_dte].sort_values("strike", ascending=False)
        long_target = underlying_price * (1 + self.config["long_itm_pct"])
        long_leg = long_exp.iloc[(long_exp["strike"] - long_target).abs().argsort().iloc[0]]

        # Short: OTM put
        short_dte = short_puts["dte"].min()
        short_exp = short_puts[short_puts["dte"] == short_dte].sort_values("strike", ascending=False)
        short_target = underlying_price * (1 - self.config["short_otm_pct"])
        short_leg = short_exp.iloc[(short_exp["strike"] - short_target).abs().argsort().iloc[0]]

        long_debit = float(long_leg.get("mid", long_leg.get("ask", 0)))
        short_credit = float(short_leg.get("mid", short_leg.get("bid", 0)))
        net_debit = long_debit - short_credit

        if net_debit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(long_leg.get("symbol", "")),
                    "strike": float(long_leg["strike"]),
                    "expiration": str(long_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_leg.get("symbol", "")),
                    "strike": float(short_leg["strike"]),
                    "expiration": str(short_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(net_debit, 2),
            bucket="B",
            dte=int(long_dte),
            max_loss=round(net_debit * 100, 2),
            max_profit=0,  # Complex payoff
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Bear put diagonal {long_leg['strike']}P({long_dte}d)/"
                   f"{short_leg['strike']}P({short_dte}d) "
                   f"for ${net_debit:.2f} net debit",
            metadata={"short_dte": int(short_dte), "long_dte": int(long_dte)},
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
