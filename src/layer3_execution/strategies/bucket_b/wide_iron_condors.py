"""
Wide Iron Condor — Bucket B (30-60 DTE)

Like standard iron condors but with wider wings and longer DTE.
Sells ~10-delta strangles with 5-delta wings.
Used in Volatile regime for higher probability of profit
with more time for theta decay.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class WideIronCondorStrategy(BaseStrategy):
    strategy_name = "wide_iron_condors"
    bucket = "B"
    allowed_regimes = ["Sideways", "Volatile", "Recovery"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.50,
            "call_otm_pct": 0.07,  # 7% OTM (wider than standard IC)
            "put_otm_pct": 0.07,
            "width": 10,           # $10 wide wings (wider than standard $5)
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_score = abs(micro.get("flow", {}).get("net_premium_score", 0))
        gamma = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank < 40:
            return False, f"IV rank {iv_rank:.0f} too low for premium selling"
        if flow_score > 0.7:
            return False, f"Flow too directional ({flow_score:.2f}) for wide IC"
        if gamma == "NEGATIVE_GAMMA":
            return False, "Negative gamma — amplified moves risk"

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
        eligible = chain[(chain["dte"] >= dte_min) & (chain["dte"] <= dte_max)]
        if eligible.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = eligible.iloc[(eligible["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        exp_chain = eligible[eligible["dte"] == best_dte]

        calls = exp_chain[exp_chain["option_type"] == "call"].sort_values("strike")
        puts = exp_chain[exp_chain["option_type"] == "put"].sort_values("strike", ascending=False)

        if calls.empty or puts.empty:
            return []

        width = self.config["width"]

        # Short call: 5% OTM
        short_call_target = underlying_price * (1 + self.config["call_otm_pct"])
        short_call = calls.iloc[(calls["strike"] - short_call_target).abs().argsort().iloc[0]]

        # Long call: wing
        long_call_target = short_call["strike"] + width
        long_call_candidates = calls[calls["strike"] >= long_call_target]
        if long_call_candidates.empty:
            return []
        long_call = long_call_candidates.iloc[0]

        # Short put: 5% OTM
        short_put_target = underlying_price * (1 - self.config["put_otm_pct"])
        short_put = puts.iloc[(puts["strike"] - short_put_target).abs().argsort().iloc[0]]

        # Long put: wing
        long_put_target = short_put["strike"] - width
        long_put_candidates = puts[puts["strike"] <= long_put_target]
        if long_put_candidates.empty:
            return []
        long_put = long_put_candidates.iloc[0]

        # Calculate credit
        call_credit = float(short_call.get("mid", 0)) - float(long_call.get("mid", 0))
        put_credit = float(short_put.get("mid", 0)) - float(long_put.get("mid", 0))
        total_credit = call_credit + put_credit
        max_loss = width - total_credit

        if total_credit <= 0:
            return []

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(short_call.get("symbol", "")),
                    "strike": float(short_call["strike"]),
                    "expiration": str(short_call.get("expiration", "")),
                    "option_type": "call",
                    "action": "SELL",
                    "quantity": 1,
                },
                {
                    "symbol": str(long_call.get("symbol", "")),
                    "strike": float(long_call["strike"]),
                    "expiration": str(long_call.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(short_put.get("symbol", "")),
                    "strike": float(short_put["strike"]),
                    "expiration": str(short_put.get("expiration", "")),
                    "option_type": "put",
                    "action": "SELL",
                    "quantity": 1,
                },
                {
                    "symbol": str(long_put.get("symbol", "")),
                    "strike": float(long_put["strike"]),
                    "expiration": str(long_put.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="net_credit",
            limit_price=round(total_credit, 2),
            bucket="B",
            dte=int(best_dte),
            max_loss=round(max_loss * 100, 2),
            max_profit=round(total_credit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Wide IC {long_put['strike']}/{short_put['strike']}-"
                   f"{short_call['strike']}/{long_call['strike']} "
                   f"for ${total_credit:.2f} credit, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
