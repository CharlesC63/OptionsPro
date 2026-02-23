"""
Protective Put — Bucket B (30-60 DTE)

Buys OTM puts as portfolio insurance. Used in Bear regime
to hedge downside risk. Defined risk — max loss is premium paid.

Only deployed on index ETFs (SPY, QQQ, IWM) as portfolio-level hedges.
"""

import pandas as pd
import logging
from typing import Dict, List, Tuple

from src.layer3_execution.strategies.base_strategy import BaseStrategy, TradeOrder

logger = logging.getLogger(__name__)

# Only hedge via index ETFs — not individual dynamic tickers
_HEDGE_UNDERLYINGS = {"SPY", "QQQ", "IWM"}


class ProtectivePutStrategy(BaseStrategy):
    strategy_name = "protective_puts"
    bucket = "B"
    allowed_regimes = ["Bear", "Bear_Mild", "Volatile"]

    def __init__(self, config: Dict = None):
        defaults = {
            "entry_dte_min": 30,
            "entry_dte_max": 60,
            "exit_dte_max": 14,
            "profit_target_pct": 1.00,  # 100% — let winners run in a crash
            "stop_loss_pct": 0.60,      # Tighter stop (was 0.80 — never triggered)
            "otm_pct": 0.05,            # 5% OTM
            "max_debit_pct": 0.02,      # max 2% of capital per contract
            "daily_bleed_budget_pct": 0.0020,  # max -0.20% NAV/day in PP premiums
        }
        if config:
            defaults.update(config)
        super().__init__(defaults)
        # Track daily spend for bleed budget
        self._daily_spend: float = 0.0
        self._last_spend_date: str = ""

    def _check_microstructure(self, micro: Dict) -> Tuple[bool, str]:
        iv_rank = micro.get("iv", {}).get("iv_rank", 50)
        flow_dir = micro.get("flow", {}).get("flow_direction", "neutral")

        if iv_rank > 80:
            return False, f"IV rank {iv_rank:.0f} too expensive for protective puts"
        if flow_dir == "bullish":
            return False, "Strong bullish flow — protective put unnecessary"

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

        # Only deploy on index ETFs as portfolio-level hedges
        if underlying not in _HEDGE_UNDERLYINGS:
            return []

        dte_min = self.config["entry_dte_min"]
        dte_max = self.config["entry_dte_max"]
        puts = chain[
            (chain["dte"] >= dte_min)
            & (chain["dte"] <= dte_max)
            & (chain["option_type"] == "put")
        ]
        if puts.empty:
            return []

        target_dte = (dte_min + dte_max) // 2
        best_dte = puts.iloc[(puts["dte"] - target_dte).abs().argsort().iloc[0]]["dte"]
        puts = puts[puts["dte"] == best_dte].sort_values("strike", ascending=False)

        # OTM put
        target_strike = underlying_price * (1 - self.config["otm_pct"])
        put_leg = puts.iloc[(puts["strike"] - target_strike).abs().argsort().iloc[0]]

        debit = float(put_leg.get("mid", put_leg.get("ask", 0)))
        if debit <= 0:
            return []

        # Check max debit constraint
        max_debit = capital * self.config["max_debit_pct"]
        if debit * 100 > max_debit:
            return []

        # Daily bleed budget: limit total PP spend per day to avoid premium drain
        from datetime import datetime
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._last_spend_date:
            self._daily_spend = 0.0
            self._last_spend_date = today

        daily_budget = capital * self.config["daily_bleed_budget_pct"]
        if self._daily_spend + debit * 100 > daily_budget:
            logger.info(
                f"PP bleed budget exceeded: spent ${self._daily_spend:.0f} + "
                f"${debit * 100:.0f} > ${daily_budget:.0f} daily budget"
            )
            return []

        # Track spend
        self._daily_spend += debit * 100

        order = TradeOrder(
            strategy_name=self.strategy_name,
            underlying=underlying,
            legs=[
                {
                    "symbol": str(put_leg.get("symbol", "")),
                    "strike": float(put_leg["strike"]),
                    "expiration": str(put_leg.get("expiration", "")),
                    "option_type": "put",
                    "action": "BUY",
                    "quantity": 1,
                },
            ],
            order_type="net_debit",
            limit_price=round(debit, 2),
            bucket="B",
            dte=int(best_dte),
            max_loss=round(debit * 100, 2),
            max_profit=round(float(put_leg["strike"]) * 100 - debit * 100, 2),
            profit_target_pct=self.config["profit_target_pct"],
            stop_loss_pct=self.config["stop_loss_pct"],
            regime=regime,
            reason=f"Protective put {put_leg['strike']}P for ${debit:.2f}, {best_dte} DTE",
        )

        logger.info(f"Generated: {order.reason}")
        return [order]
