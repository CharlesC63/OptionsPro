"""
B3 Strategy Router — Maps B3 Score + Squeeze States to Strategies

Routes ScanResult from the UniverseManager to appropriate strategy
names based on B3 Score, squeeze state, ADX, and ticker classification.

For hardcoded tickers: B3 supplements regime-based routing.
For dynamic tickers: B3 Score is the primary routing signal.
"""

import logging
from typing import List

from src.universe.universe_manager import ScanResult, SqueezeState

logger = logging.getLogger(__name__)

# Mag 5 tickers eligible for LEAPs and other long-dated strategies
MAG_5 = {"AAPL", "MSFT", "NVDA", "META", "GOOGL"}
INDEX_ETFS = {"SPY", "QQQ", "IWM"}


class SqueezeStrategyRouter:
    """
    Routes B3 scan results to strategy names.

    v2 Tiered routing for dynamic tickers:
      Tier 1: B3 >= 13, ADX >= 25, sector rank <= 2 → leaps_momentum
      Tier 2: B3 >= 10, ADX >= 20 → bull_call_spreads
      Tier 3: B3 >= 8,  ADX >= 16 → risk_reversals

    Hardcoded tickers: keep full regime-based routing from existing pipeline.
    """

    def __init__(self, universe_config: dict):
        self.config = universe_config

        # B3 routing thresholds (v2: tiered)
        b3_cfg = universe_config.get("b3_scanner", {})
        routing = b3_cfg.get("routing", {})

        # Tier 1: LEAPS (highest conviction)
        t1 = routing.get("tier1", {})
        self.tier1_b3_min = t1.get("b3_min", 13)
        self.tier1_adx_min = t1.get("adx_min", 25)
        self.tier1_sector_max = t1.get("sector_max_rank", 2)

        # Tier 2: Bull Call Spreads
        t2 = routing.get("tier2", {})
        self.tier2_b3_min = t2.get("b3_min", 10)
        self.tier2_adx_min = t2.get("adx_min", 20)

        # Tier 3: Risk Reversals (lowest tier)
        t3 = routing.get("tier3", {})
        self.tier3_b3_min = t3.get("b3_min", 8)
        self.tier3_adx_min = t3.get("adx_min", 16)

        # Entry proximity filter
        entry_cfg = b3_cfg.get("entry", {})
        self.max_atrs_from_ema21 = entry_cfg.get("max_atrs_from_ema21", 2.0)

        # Legacy squeeze params for backward compat
        self.sq_cfg = universe_config.get("dynamic_scan", {}).get("ttm_squeeze", {})
        self.min_bars_straddle = self.sq_cfg.get("min_squeeze_bars_straddle", 15)
        self.min_bars_condor = self.sq_cfg.get("min_squeeze_bars_condor", 6)
        self.min_bars_firing = self.sq_cfg.get("min_squeeze_bars_firing", 6)

    def get_strategies_for_scan(
        self, scan: ScanResult, regime: str, sector_rank: int = 99
    ) -> List[str]:
        """
        Return list of strategy names appropriate for this scan result.

        Dynamic tickers: B3 tiered routing (sector-aware).
        Hardcoded tickers: legacy squeeze + regime routing.

        Args:
            scan: ScanResult from UniverseManager (with B3 fields)
            regime: Current market regime (e.g., "Bull", "Sideways")
            sector_rank: Sector rotation rank (1=best, 11=worst)

        Returns:
            List of strategy name strings
        """
        # ────────────────────────────────────────────
        # DYNAMIC TICKERS: B3 Score-based tiered routing
        # ────────────────────────────────────────────
        if not scan.is_hardcoded:
            return self._route_dynamic_b3(scan, regime, sector_rank)

        # ────────────────────────────────────────────
        # HARDCODED TICKERS: Existing regime + squeeze routing
        # ────────────────────────────────────────────
        return self._route_hardcoded(scan, regime)

    def _route_dynamic_b3(self, scan: ScanResult, regime: str, sector_rank: int = 99) -> List[str]:
        """v3 tiered strategy routing for dynamic tickers.

        v9: Ideal squeeze bull takes priority — bumps to Tier 1.
        v3 gate: scan.v3_setup (stacked EMAs + 5 dots + mom↑ 2d + MACD↑)
        Tiered routing by B3 score + ADX:
          Tier 1: B3 >= 13, ADX >= 25, sector rank <= 2 → leaps_momentum
          Tier 2: B3 >= 10, ADX >= 20 → bull_call_spreads
          Tier 3: B3 >= 8,  ADX >= 16 → risk_reversals
        """
        strategies = []

        # Only route in bull-ish regimes
        if regime not in ("Bull", "Bull_Volatile", "Recovery"):
            return strategies

        # v9: Ideal squeeze bull — bypass v3_setup gate, bump to Tier 1
        if scan.ultra_ideal_bull:
            atrs = scan.atrs_from_ema21
            if atrs <= self.max_atrs_from_ema21:
                strategies.append("bull_call_spreads")
                if scan.b3_score >= self.tier1_b3_min and scan.adx >= self.tier1_adx_min:
                    strategies.append("leaps_momentum")
                strategies.append("atm_straddles")
                return strategies

        # v3: Strict setup gate (replaces B3 threshold)
        if not scan.v3_setup:
            return strategies

        # EMA21 proximity check (buy the pullback, don't chase)
        atrs = scan.atrs_from_ema21
        if atrs > self.max_atrs_from_ema21:
            return strategies

        adx = scan.adx

        # Tier 1: LEAPS momentum (highest conviction)
        if (scan.b3_score >= self.tier1_b3_min
                and adx >= self.tier1_adx_min
                and sector_rank <= self.tier1_sector_max):
            strategies.append("leaps_momentum")

        # Tier 2: Bull Call Spreads
        if scan.b3_score >= self.tier2_b3_min and adx >= self.tier2_adx_min:
            strategies.append("bull_call_spreads")

        # Tier 3: Risk Reversals (lower cost, defined risk)
        if scan.b3_score >= self.tier3_b3_min and adx >= self.tier3_adx_min:
            strategies.append("risk_reversals")

        return strategies

    @staticmethod
    def _dedupe(strategies: List[str]) -> List[str]:
        """Remove duplicate strategy names while preserving order."""
        seen = set()
        result = []
        for s in strategies:
            if s not in seen:
                seen.add(s)
                result.append(s)
        return result

    def _route_hardcoded(self, scan: ScanResult, regime: str) -> List[str]:
        """Legacy squeeze + regime routing for hardcoded tickers.

        v9: Ideal squeeze takes priority over legacy SqueezeState routing.
        """
        strategies = []

        # ---- v9: IDEAL SQUEEZE (Bullish) — highest priority ----
        if scan.ultra_ideal_bull and regime in ("Bull", "Bull_Volatile", "Recovery"):
            strategies.append("bull_call_spreads")
            if scan.ticker in MAG_5:
                strategies.append("leaps_momentum")
            strategies.append("atm_straddles")
            # Include index hedge strategies
            if scan.ticker in INDEX_ETFS and regime in ("Bull", "Recovery"):
                strategies.append("value_call_spreads")
            return self._dedupe(strategies)

        # ---- v9: IDEAL SQUEEZE (Bearish) — highest priority ----
        if scan.ultra_ideal_bear and regime in ("Bear", "Bear_Mild", "Volatile"):
            strategies.append("bear_put_spreads")
            strategies.append("bear_call_spreads")
            strategies.append("atm_straddles")
            if scan.ticker in INDEX_ETFS:
                strategies.append("protective_puts")
            return self._dedupe(strategies)

        # ---- SQUEEZE FIRING (Bullish) ----
        if scan.squeeze_state == SqueezeState.FIRING_BULL:
            if scan.squeeze_bars >= self.min_bars_firing:
                strategies.append("bull_call_spreads")
                if scan.adx > 25:
                    strategies.append("risk_reversals")
                if scan.ticker in MAG_5:
                    strategies.append("leaps_momentum")
                if scan.adx > 20 and scan.momentum_increasing:
                    strategies.append("diagonals")

        # ---- SQUEEZE FIRING (Bearish) ----
        elif scan.squeeze_state == SqueezeState.FIRING_BEAR:
            if scan.squeeze_bars >= self.min_bars_firing:
                strategies.append("bear_put_spreads")
                if scan.adx > 25:
                    strategies.append("risk_reversals")
                if scan.adx > 20:
                    strategies.append("bear_put_diagonals")

        # ---- HIGH SQUEEZE ----
        elif scan.squeeze_state == SqueezeState.HIGH:
            if scan.squeeze_bars >= self.min_bars_straddle:
                if scan.iv_rank is not None and scan.iv_rank < 40:
                    strategies.append("atm_straddles")
                    strategies.append("gamma_scalping")
            if (
                scan.iv_rank is not None
                and scan.iv_rank > 50
                and scan.adx < 25
                and scan.squeeze_bars >= self.min_bars_condor
            ):
                strategies.append("iron_condors")

        # ---- MID SQUEEZE ----
        elif scan.squeeze_state == SqueezeState.MID:
            if scan.iv_rank is not None and scan.iv_rank > 40 and scan.adx < 30:
                strategies.append("short_premium")
            if scan.iv_rank is not None and scan.iv_rank > 35 and scan.adx < 25:
                strategies.append("wide_iron_condors")

        # ---- LOW SQUEEZE ----
        elif scan.squeeze_state == SqueezeState.LOW:
            if regime in ("Bull", "Recovery", "Bull_Volatile"):
                strategies.append("value_call_spreads")

        # ---- Hardcoded bonus strategies ----
        if regime in ("Bull", "Recovery"):
            if "value_call_spreads" not in strategies:
                strategies.append("value_call_spreads")
        if scan.ticker in INDEX_ETFS:
            if regime in ("Volatile", "Bear"):
                strategies.append("vix_call_spreads")
            if regime == "Bear":
                strategies.append("protective_puts")

        return strategies
