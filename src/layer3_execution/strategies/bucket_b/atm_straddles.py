"""
ATM Straddle — Bucket B (30-60 DTE)

Buys ATM call + ATM put to capture large moves in either direction.
Used during regime transitions or when expecting RV > IV.
Requires low IV rank (cheap vol) and squeeze conditions.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class ATMStraddleStrategy(BaseStrategy):
    strategy_name = "atm_straddles"
    bucket = "B"
    allowed_regimes = ["Sideways", "Recovery", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 0.30,
            "stop_loss_pct": 0.30,
            "max_iv_rank": 40,
            "min_expected_move_ratio": 1.2,
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        gamma_regime = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank > self.config["max_iv_rank"]:
            return False, f"IV rank {iv_rank:.0f} too high for buying straddles"
        # Positive gamma = low realized vol — straddles need big moves
        if gamma_regime == "POSITIVE_GAMMA":
            return False, "Positive gamma — suppressed realized vol hurts straddles"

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
        puts = exp_chain[exp_chain["option_type"] == "put"].sort_values("strike")

        if calls.empty or puts.empty:
            return []

        # ATM strike
        atm_call = calls.iloc[(calls["strike"] - underlying_price).abs().argsort().iloc[0]]
        atm_put = puts.iloc[(puts["strike"] - float(atm_call["strike"])).abs().argsort().iloc[0]]

        call_price = float(atm_call.get("mid", atm_call.get("ask", 0)))
        put_price = float(atm_put.get("mid", atm_put.get("ask", 0)))
        total_debit = call_price + put_price

        if total_debit <= 0:
            return []

        # Expected move = straddle price as % of underlying
        expected_move_pct = total_debit / underlying_price

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(atm_call.get("symbol", "")),
                    "strike": float(atm_call["strike"]),
                    "expiration": str(atm_call.get("expiration", "")),
                    "option_type": "call",
                    "action": "BUY",
                    "quantity": 1,
                },
                {
                    "symbol": str(atm_put.get("symbol", "")),
                    "strike": float(atm_put["strike"]),
                    "expiration": str(atm_put.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(total_debit, 2),
            bucket="B",
            dte=int(best_dte),
            max_loss=round(total_debit * 100, 2),
            max_profit=0,  # Unlimited
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"ATM straddle {atm_call['strike']} for ${total_debit:.2f}, "
                   f"{best_dte} DTE, implied move {expected_move_pct:.1%}",
            metadata={"expected_move_pct": expected_move_pct},
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
