"""
Timing Orchestrator — Strategy-Specific Entry Timing

Combines TTM Squeeze Pro + ADX/Volume signals with microstructure
context (gamma, IV rank, flow) to produce per-strategy entry decisions.

Each strategy has specific timing requirements defined in
config/timing_indicators_config.yaml.
"""

import yaml
import logging
from typing import Dict, Optional

from src.layer1_75_timing.ttm_squeeze import TTMSqueeze
from src.layer1_75_timing.adx_volume_filter import ADXVolumeFilter

logger = logging.getLogger(__name__)


class TimingOrchestrator:
    """
    Produces go/no-go timing decisions for each strategy,
    incorporating squeeze state, ADX/volume, and microstructure context.
    """

    # v9: Strategy sets for Squeeze Ultra boost
    BULL_BOOST_STRATEGIES = {
        "long_calls", "bull_call_spreads", "leaps_momentum", "atm_straddles",
    }
    BEAR_BOOST_STRATEGIES = {
        "long_puts", "bear_put_spreads", "bear_call_spreads",
        "protective_puts", "atm_straddles",
    }

    def __init__(self, config_path: str = "config/timing_indicators_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.squeeze_filter = TTMSqueeze(config_path)
        self.adx_filter = ADXVolumeFilter(config_path)
        self.strategy_rules = self.config["timing_orchestrator"]["strategies"]
        self.features = self.config["features"]

        # v9: Squeeze Ultra config
        self.ultra_cfg = self.config.get("squeeze_ultra", {})
        self._ultra_enabled = self.ultra_cfg.get("enabled", False)

    def evaluate_entry(
        self,
        strategy_name: str,
        squeeze_signal: Dict,
        adx_signal: Dict,
        microstructure: Optional[Dict] = None,
        ultra_signal: Optional[Dict] = None,
    ) -> Dict:
        """
        Evaluate whether entry timing is approved for a specific strategy.

        Args:
            strategy_name: e.g., 'iron_condor', 'bull_call_spread'
            squeeze_signal: output from TTMSqueeze.get_signal()
            adx_signal: output from ADXVolumeFilter.get_signal()
            microstructure: optional output from MicrostructureOrchestrator
            ultra_signal: optional output from SqueezeUltra (v9)

        Returns:
            entry_approved: bool
            confidence: float (0-1)
            reason: str
            details: dict of individual checks
        """
        rules = self.strategy_rules.get(strategy_name)
        if rules is None:
            logger.warning(f"No timing rules for {strategy_name}, defaulting to approved")
            return {
                "entry_approved": True,
                "confidence": 0.60,
                "reason": "No timing rules defined",
                "details": {},
            }

        checks = {}
        confidence_factors = []
        reject_reasons = []
        min_confidence = rules.get("min_confidence", 0.65)

        # --- Squeeze checks ---
        if self.features.get("enable_squeeze_filter", True):
            if rules.get("require_squeeze"):
                allowed_levels = rules.get("squeeze_levels", ["mid", "high"])
                squeeze_ok = (
                    squeeze_signal["squeeze_on"]
                    and squeeze_signal["squeeze_level"] in allowed_levels
                )
                checks["squeeze"] = squeeze_ok
                if squeeze_ok:
                    # Higher squeeze level = higher confidence
                    level_boost = {"low": 0.05, "mid": 0.10, "high": 0.15}
                    confidence_factors.append(
                        0.70 + level_boost.get(squeeze_signal["squeeze_level"], 0)
                    )
                else:
                    reject_reasons.append(
                        f"Squeeze required ({allowed_levels}), "
                        f"got {squeeze_signal['squeeze_level']}"
                    )

            if rules.get("prefer_squeeze"):
                allowed_levels = rules.get("squeeze_levels", ["mid", "high"])
                squeeze_match = (
                    squeeze_signal["squeeze_on"]
                    and squeeze_signal["squeeze_level"] in allowed_levels
                )
                checks["prefer_squeeze"] = squeeze_match
                if squeeze_match:
                    level_boost = {"low": 0.00, "mid": 0.05, "high": 0.15}
                    confidence_factors.append(
                        0.75 + level_boost.get(squeeze_signal["squeeze_level"], 0)
                    )
                else:
                    confidence_factors.append(0.55)

            if rules.get("prefer_squeeze_fire"):
                if squeeze_signal["squeeze_fire"]:
                    checks["squeeze_fire"] = True
                    confidence_factors.append(0.85)
                else:
                    checks["squeeze_fire"] = False
                    confidence_factors.append(0.60)

            if rules.get("min_momentum") is not None:
                mom_ok = squeeze_signal["momentum"] >= rules["min_momentum"]
                checks["momentum"] = mom_ok
                if not mom_ok:
                    reject_reasons.append(
                        f"Momentum {squeeze_signal['momentum']:.2f} "
                        f"< min {rules['min_momentum']}"
                    )

            if rules.get("max_momentum") is not None:
                mom_ok = squeeze_signal["momentum"] <= rules["max_momentum"]
                checks["momentum"] = mom_ok
                if not mom_ok:
                    reject_reasons.append(
                        f"Momentum {squeeze_signal['momentum']:.2f} "
                        f"> max {rules['max_momentum']}"
                    )

        # --- ADX checks ---
        if self.features.get("enable_adx_filter", True):
            if rules.get("min_adx") is not None:
                adx_ok = adx_signal["adx"] >= rules["min_adx"]
                checks["min_adx"] = adx_ok
                if not adx_ok:
                    reject_reasons.append(
                        f"ADX {adx_signal['adx']:.1f} < min {rules['min_adx']}"
                    )

            if rules.get("max_adx") is not None:
                adx_ok = adx_signal["adx"] <= rules["max_adx"]
                checks["max_adx"] = adx_ok
                if not adx_ok:
                    reject_reasons.append(
                        f"ADX {adx_signal['adx']:.1f} > max {rules['max_adx']}"
                    )

            if rules.get("require_trend"):
                trend_dir = rules.get("trend_direction", "long")
                expected = "bullish" if trend_dir == "long" else "bearish"
                trend_ok = adx_signal["trend_direction"] == expected and adx_signal["trending"]
                checks["trend"] = trend_ok
                if not trend_ok:
                    reject_reasons.append(
                        f"Expected {expected} trend, got {adx_signal['trend_direction']}"
                    )

            if rules.get("prefer_10x_confirmation") and adx_signal["ten_x_confirmation"]:
                confidence_factors.append(0.90)

        # --- VIX level check ---
        if rules.get("min_vix") is not None:
            current_vix = 0
            if microstructure:
                current_vix = microstructure.get("vix", 0)
            vix_ok = current_vix >= rules["min_vix"]
            checks["min_vix"] = vix_ok
            if not vix_ok:
                reject_reasons.append(
                    f"VIX {current_vix:.1f} < min {rules['min_vix']}"
                )

        # --- Microstructure checks ---
        if microstructure and self.features.get("enable_iv_rank_gate", True):
            iv_data = microstructure.get("iv", {})

            if rules.get("require_iv_rank_above") is not None:
                iv_ok = iv_data.get("iv_rank", 50) >= rules["require_iv_rank_above"]
                checks["iv_rank_above"] = iv_ok
                if not iv_ok:
                    reject_reasons.append(
                        f"IV rank {iv_data.get('iv_rank', 0):.0f} "
                        f"< required {rules['require_iv_rank_above']}"
                    )

            if rules.get("require_iv_rank_below") is not None:
                iv_ok = iv_data.get("iv_rank", 50) <= rules["require_iv_rank_below"]
                checks["iv_rank_below"] = iv_ok
                if not iv_ok:
                    reject_reasons.append(
                        f"IV rank {iv_data.get('iv_rank', 0):.0f} "
                        f"> max {rules['require_iv_rank_below']}"
                    )

        if microstructure and self.features.get("enable_flow_confirmation", True):
            flow_data = microstructure.get("flow", {})

            if rules.get("require_flow_alignment"):
                flow_score = flow_data.get("net_premium_score", 0)
                # Accept neutral flow (within ±0.1) as non-contradictory
                if abs(flow_score) < 0.1:
                    flow_ok = True  # neutral flow doesn't contradict
                elif squeeze_signal.get("momentum", 0) > 0:
                    flow_ok = flow_score > -0.1  # not strongly bearish
                else:
                    flow_ok = flow_score < 0.1   # not strongly bullish
                checks["flow_alignment"] = flow_ok
                if not flow_ok:
                    reject_reasons.append("Flow does not align with momentum direction")

            if rules.get("require_flow_bullish"):
                flow_ok = flow_data.get("flow_direction") == "bullish"
                checks["flow_bullish"] = flow_ok
                if not flow_ok:
                    reject_reasons.append("Bullish flow required but not present")

            if rules.get("max_flow_directional") is not None:
                flow_score = abs(flow_data.get("net_premium_score", 0))
                flow_ok = flow_score <= rules["max_flow_directional"]
                checks["max_flow_directional"] = flow_ok
                if not flow_ok:
                    reject_reasons.append(
                        f"Flow too directional ({flow_score:.2f}) for this strategy"
                    )

        if microstructure and rules.get("require_positive_gamma"):
            gamma = microstructure.get("gamma", {})
            gamma_ok = gamma.get("gamma_regime") == "POSITIVE_GAMMA"
            checks["positive_gamma"] = gamma_ok
            if not gamma_ok:
                reject_reasons.append(
                    f"Positive gamma required, got {gamma.get('gamma_regime')}"
                )

        # --- v9: Squeeze Ultra confidence boost/penalty ---
        ultra_boost = 0.0
        if self._ultra_enabled and ultra_signal:
            boost_cfg = self.ultra_cfg.get("boost", {})
            if ultra_signal.get("ultra_ideal_bull") and strategy_name in self.BULL_BOOST_STRATEGIES:
                ultra_boost = boost_cfg.get("confidence_add", 0.12)
                checks["ultra_ideal_bull"] = True
            elif ultra_signal.get("ultra_ideal_bear") and strategy_name in self.BEAR_BOOST_STRATEGIES:
                ultra_boost = boost_cfg.get("confidence_add", 0.12)
                checks["ultra_ideal_bear"] = True
            elif ultra_signal.get("ultra_squeeze_on", False):
                pass  # squeeze on but not ideal: no boost, no penalty
            else:
                ultra_boost = boost_cfg.get("no_squeeze_confidence_penalty", -0.05)

        # --- Final decision ---
        all_hard_checks_pass = all(
            v for k, v in checks.items()
            if k not in ("squeeze_fire", "prefer_squeeze", "ultra_ideal_bull", "ultra_ideal_bear")
        )

        if confidence_factors:
            avg_confidence = sum(confidence_factors) / len(confidence_factors)
        else:
            avg_confidence = 0.65

        # Apply Ultra boost after averaging
        avg_confidence += ultra_boost

        entry_approved = all_hard_checks_pass and avg_confidence >= min_confidence

        if reject_reasons:
            reason = "; ".join(reject_reasons)
        elif entry_approved:
            reason = "All timing checks passed"
        else:
            reason = f"Confidence {avg_confidence:.2f} below minimum {min_confidence}"

        result = {
            "entry_approved": entry_approved,
            "confidence": avg_confidence,
            "reason": reason,
            "details": checks,
        }

        if self.features.get("log_all_timing_decisions", True):
            status = "APPROVED" if entry_approved else "REJECTED"
            logger.info(f"Timing [{strategy_name}]: {status} — {reason}")

        return result
