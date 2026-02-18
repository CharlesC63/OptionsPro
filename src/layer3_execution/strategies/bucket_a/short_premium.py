"""
Short Premium (Short Strangle) — Bucket A (7-14 DTE)

Sells OTM call and OTM put. Collects theta decay.
Used in Recovery regime when IV is elevated and market
is expected to stabilize (range-bound).
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)


class ShortPremiumStrategy(BaseStrategy):
    strategy_name = "short_premium"
    bucket = "A"
    allowed_regimes = ["Sideways", "Bear_Mild", "Recovery", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 7,
            "entry_dte_max": 14,
            "exit_dte_max": 3,
            "profit_target_pct": 0.50,
            "stop_loss_pct": 0.50,
            "call_otm_pct": 0.03,  # 3% OTM
            "put_otm_pct": 0.03,
            "min_iv_rank": 40,     # Aligned with timing config (was 50 — double-gate conflict)
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_score = abs(micro.get("flow", {}).get("net_premium_score", 0))
        gamma = micro.get("gamma", {}).get("gamma_regime", "NEUTRAL_GAMMA")

        if iv_rank < self.config["min_iv_rank"]:
            return False, f"IV rank {iv_rank:.0f} too low for premium selling"
        if flow_score > 0.7:
            return False, f"Flow too directional ({flow_score:.2f}) for short strangle"
        # Only reject extreme negative gamma (strong dealer hedging amplification)
        gamma_ratio = micro.get("gamma", {}).get("gex_ratio", 0.5)
        if gamma == "NEGATIVE_GAMMA" and gamma_ratio < 0.35:
            return False, f"Extreme negative gamma (ratio {gamma_ratio:.2f}) — amplified moves risk"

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

        # Short call: OTM
        call_target = underlying_price * (1 + self.config["call_otm_pct"])
        short_call = calls.iloc[(calls["strike"] - call_target).abs().argsort().iloc[0]]

        # Short put: OTM
        put_target = underlying_price * (1 - self.config["put_otm_pct"])
        short_put = puts.iloc[(puts["strike"] - put_target).abs().argsort().iloc[0]]

        call_credit = float(short_call.get("mid", 0))
        put_credit = float(short_put.get("mid", 0))
        total_credit = call_credit + put_credit

        if total_credit <= 0:
            return []

        # Removed allowed_underlyings restriction — dynamic router handles eligibility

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
                    "symbol": str(short_put.get("symbol", "")),
                    "strike": float(short_put["strike"]),
                    "expiration": str(short_put.get("expiration", "")),
                    "option_type": "put",
                    "action": "SELL",
                    "quantity": 1,
                },
            ],
            order_type="net_credit",
            limit_price=round(total_credit, 2),
            bucket="A",
            dte=int(best_dte),
            max_loss=round(underlying_price * 100, 2),  # Undefined risk, use price as proxy
            max_profit=round(total_credit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Short strangle -{short_put['strike']}P/-{short_call['strike']}C "
                   f"for ${total_credit:.2f} credit, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
