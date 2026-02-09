"""
IV Environment Analyzer — ORATS-Powered IV Classification

Classifies the implied volatility environment (cheap / fair / expensive)
using ORATS IV rank, IV percentile, and HV forecast data.
"""

import logging
from typing import Dict

from src.data.orats_client import ORATSClient

logger = logging.getLogger(__name__)


class IVEnvironmentAnalyzer:
    """Analyzes IV environment using ORATS data for strategy gating."""

    def __init__(self):
        self.orats = ORATSClient()

    def get_iv_environment(self, ticker: str) -> Dict:
        """
        Classify the IV environment for strategy selection.

        Returns:
            iv_rank: 0-100
            iv_environment: 'cheap', 'fair', 'expensive'
            overpriced: bool (IV > HV forecast)
            sell_premium_signal: bool
            buy_premium_signal: bool
        """
        metrics = self.orats.get_iv_rank(ticker)
        overpriced_info = self.orats.is_iv_overpriced(ticker)

        iv_rank = metrics["iv_rank_1y"]

        if iv_rank >= 60:
            iv_env = "expensive"
        elif iv_rank <= 30:
            iv_env = "cheap"
        else:
            iv_env = "fair"

        result = {
            "ticker": ticker,
            "iv_rank": iv_rank,
            "iv_percentile": metrics["iv_pct_1y"],
            "iv_30d": metrics["iv_mean_30d"],
            "hv_forecast": metrics["hv_forecast_20d"],
            "iv_forecast": metrics["iv_forecast_20d"],
            "iv_hv_ratio": metrics["iv_hv_ratio"],
            "forecast_confidence": metrics["forecast_r2"],
            "skew_slope": metrics["slope"],
            "iv_environment": iv_env,
            "overpriced": overpriced_info["overpriced"],
            "sell_premium_signal": iv_rank >= 50 and overpriced_info["overpriced"],
            "buy_premium_signal": iv_rank <= 30 and not overpriced_info["overpriced"],
        }

        logger.info(
            f"IV Environment [{ticker}]: rank={iv_rank:.0f}, "
            f"env={iv_env}, overpriced={overpriced_info['overpriced']}"
        )
        return result

    def get_iv_regime_action(self, ticker: str) -> Dict:
        """
        Get IV-based trading action recommendation.

        Actions:
            SELL_PREMIUM: IV is high and overpriced → credit strategies
            BUY_PREMIUM: IV is low and underpriced → debit strategies
            NEUTRAL: IV is fairly priced → no strong signal
        """
        env = self.get_iv_environment(ticker)

        if env["sell_premium_signal"]:
            return {
                "action": "SELL_PREMIUM",
                "confidence": min(env["iv_rank"] / 100, 0.90),
                "strategies": ["iron_condors", "credit_spreads", "short_strangles"],
                "reason": (
                    f"IV rank {env['iv_rank']:.0f} expensive, "
                    f"IV/HV ratio {env['iv_hv_ratio']:.2f}"
                ),
            }
        elif env["buy_premium_signal"]:
            return {
                "action": "BUY_PREMIUM",
                "confidence": min((100 - env["iv_rank"]) / 100, 0.85),
                "strategies": ["straddles", "debit_spreads", "leaps"],
                "reason": (
                    f"IV rank {env['iv_rank']:.0f} cheap, "
                    f"IV/HV ratio {env['iv_hv_ratio']:.2f}"
                ),
            }
        else:
            return {
                "action": "NEUTRAL",
                "confidence": 0.50,
                "strategies": [],
                "reason": f"IV rank {env['iv_rank']:.0f} fairly priced",
            }
