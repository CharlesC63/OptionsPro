"""
P&L-Based Adaptive Trailing Stop — Volatility-regime-aware exits for options.

Key insight: Options P&L is non-linear (delta-weighted, time-decaying).
Price-based ATR stops on the underlying cut winners short and whipsaw losers.
P&L-based stops operate in the domain where options positions actually live.

ATR z-score regime scaling dynamically adjusts P&L stop widths per underlying:
  - Low vol (ATR z < -0.5): tighter stops (0.85×) — calm market, less room needed
  - Mid vol (-0.5 ≤ z ≤ 0.5): baseline (1.0×)
  - High vol (z > 0.5): wider stops (1.20×) — more whipsaw, let position breathe
  - Squeeze fire: widest (1.30×) — breakout needs extra room

Strategy profiles define per-strategy exit parameters (proven values from v5.1/v6.0):
  - hard_stop: Maximum loss % before forced exit
  - trail_activation: Peak profit % to activate trailing
  - trail_floor: Lock this fraction of peak P&L once trailing
  - time_stops: Time-adaptive stop tightening schedule
  - early_take / early_take_time: Early profit-taking thresholds

Three-layer stop scaling:
  final_stop = base_stop × regime_mult(ATR z-score) × vix_mult × vol_ratio
  - vix_mult: macro market-wide (VIX level)
  - vol_ratio: per-stock cross-sectional (NVDA ~1.8× SPY)
  - regime_mult: per-stock temporal (current vs own history)
"""

import logging
from typing import Dict, Tuple

logger = logging.getLogger(__name__)


# ── Strategy exit profiles (proven values from v5.1/v6.0 backtest) ──

STRATEGY_PROFILES = {
    "leaps_momentum": {
        "hard_stop": -0.65,
        "trail_activation": 0.25,     # Activate trail at 25% peak profit
        "trail_floor": 0.30,          # Lock 30% of peak P&L
        "early_take": None,
        "early_take_time": None,
        "time_stops": None,
        "use_vol_ratio": False,       # v4.0 finding: defined-risk, no vol_ratio
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "bull_call_spreads": {
        "hard_stop": -0.60,
        "trail_activation": 0.15,
        "trail_floor": 0.60,          # Lock 60% of peak (40% giveback)
        "early_take": 0.15,           # Late take: 15% profit after 70% time
        "early_take_time": 0.70,      # Threshold = "after this time_pct"
        "time_stops": {
            0.40: -0.60,              # First 40%: wide -60% stop
            0.70: -0.35,              # 40-70%: tighten to -35%
            1.00: -0.25,              # 70-100%: tightest -25%
        },
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "risk_reversals": {
        "hard_stop": -0.50,
        "trail_activation": 0.10,
        "trail_floor": 0.45,          # Lock 45% of peak (55% giveback)
        "early_take": None,
        "early_take_time": None,
        "time_stops": None,
        "use_vol_ratio": True,        # LOAD-BEARING: widens floor in high-vol (v3.5b)
        "entry_cost_floor_mult": 1.5, # Floor at -1.5× entry cost
        "credit_stop_mult": None,
    },
    "atm_straddles": {
        "hard_stop": -0.30,           # Matches strategy stop_loss_pct=0.30
        "trail_activation": 0.20,
        "trail_floor": 0.40,
        "early_take": 0.30,           # Early take at 30% profit
        "early_take_time": 0.50,      # In first half of trade
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "bull_put_spreads": {
        "hard_stop": -0.60,
        "trail_activation": 0.20,
        "trail_floor": 0.40,
        "early_take": None,
        "early_take_time": None,
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "vix_call_spreads": {
        "hard_stop": -0.50,
        "trail_activation": 0.20,
        "trail_floor": 0.40,
        "early_take": None,
        "early_take_time": None,
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "bear_put_spreads": {
        "hard_stop": -0.50,
        "trail_activation": 0.20,
        "trail_floor": 0.40,
        "early_take": None,
        "early_take_time": None,
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "iron_condors": {
        "hard_stop": -1.00,           # Max 1x credit loss
        "trail_activation": 0.30,
        "trail_floor": 0.50,
        "early_take": 0.50,           # Take profit at 50% of max credit
        "early_take_time": None,      # Any time (not time-gated)
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": 2.0,      # Stop at 2× credit received
    },
    # Dynamic scanner strategies (v5)
    "long_calls": {
        "hard_stop": -0.60,
        "trail_activation": 0.25,
        "trail_floor": 0.30,
        "early_take": 0.40,
        "early_take_time": 0.50,
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "long_puts": {
        "hard_stop": -0.60,
        "trail_activation": 0.25,
        "trail_floor": 0.30,
        "early_take": 0.40,
        "early_take_time": 0.50,
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": None,
    },
    "bear_call_spreads": {
        "hard_stop": -0.60,
        "trail_activation": 0.20,
        "trail_floor": 0.40,
        "early_take": 0.50,           # Credit target: 50% of max profit
        "early_take_time": None,      # Any time (not time-gated)
        "time_stops": None,
        "use_vol_ratio": True,
        "entry_cost_floor_mult": None,
        "credit_stop_mult": 1.5,      # Stop at 1.5× credit received
    },
}

DEFAULT_PROFILE = {
    "hard_stop": -0.50,
    "trail_activation": 0.20,
    "trail_floor": 0.40,
    "early_take": None,
    "early_take_time": None,
    "time_stops": None,
    "use_vol_ratio": True,
    "entry_cost_floor_mult": None,
    "credit_stop_mult": None,
}


class AdaptiveATRTrailingStop:
    """P&L-based adaptive trailing stop with ATR z-score regime scaling."""

    def __init__(self, config: Dict = None):
        cfg = config or {}
        regime_cfg = cfg.get("regime_multipliers", {})
        self.mult_low_vol = regime_cfg.get("low_vol", 0.85)
        self.mult_mid_vol = regime_cfg.get("mid_vol", 1.00)
        self.mult_high_vol = regime_cfg.get("high_vol", 1.20)
        self.mult_squeeze_fire = regime_cfg.get("squeeze_fire", 1.30)

        # Load custom strategy profiles (merge with defaults)
        custom_profiles = cfg.get("strategy_profiles", {})
        self.profiles = {**STRATEGY_PROFILES}
        for name, overrides in custom_profiles.items():
            if name in self.profiles:
                self.profiles[name] = {**self.profiles[name], **overrides}
            else:
                self.profiles[name] = {**DEFAULT_PROFILE, **overrides}

    def get_regime_multiplier(
        self, atr_zscore: float, squeeze_fired: bool = False,
    ) -> float:
        """Compute volatility regime multiplier from ATR z-score.

        For P&L-based stops (inverted from price-based):
        - High vol → wider stops (mult > 1.0) — more whipsaw expected
        - Low vol → tighter stops (mult < 1.0) — calm market
        - Squeeze fire → widest — breakout needs room
        """
        if squeeze_fired:
            return self.mult_squeeze_fire
        elif atr_zscore > 0.5:
            return self.mult_high_vol
        elif atr_zscore < -0.5:
            return self.mult_low_vol
        else:
            return self.mult_mid_vol

    def check_exit(
        self,
        strategy: str,
        pnl: float,
        profit_pct: float,
        loss_pct: float,
        peak_pnl: float,
        peak_pct: float,
        time_pct: float,
        atr_zscore: float = 0.0,
        squeeze_fired: bool = False,
        vol_ratio: float = 1.0,
        vix_mult: float = 1.0,
        entry_price: float = 0.0,
        max_profit: float = 0.0,
    ) -> Tuple[bool, str]:
        """Check P&L-based exit conditions with ATR regime scaling.

        Args:
            strategy: Strategy name (e.g. "leaps_momentum")
            pnl: Current P&L in dollars
            profit_pct: P&L / profit_base (positive = profitable)
            loss_pct: P&L / stop_base (negative = losing)
            peak_pnl: Best P&L seen in dollars
            peak_pct: peak_pnl / profit_base
            time_pct: Fraction of DTE elapsed (0 to 1)
            atr_zscore: Current ATR z-score for regime detection
            squeeze_fired: Whether squeeze just fired on underlying
            vol_ratio: Per-stock volatility ratio vs SPY
            vix_mult: VIX-based macro stop multiplier
            entry_price: Position entry price (for RR floor)
            max_profit: Max profit potential (for credit stop)

        Returns:
            (should_exit, reason)
        """
        profile = self.profiles.get(strategy, DEFAULT_PROFILE)

        # Three-layer stop scaling
        regime_mult = self.get_regime_multiplier(atr_zscore, squeeze_fired)
        if profile.get("use_vol_ratio", True):
            stop_scale = regime_mult * vix_mult * vol_ratio
        else:
            stop_scale = regime_mult * vix_mult  # LEAPS: no vol_ratio

        # ── 1. Time-adaptive stops (BCS and similar) ──
        time_stops = profile.get("time_stops")
        if time_stops:
            return self._check_time_adaptive(
                strategy, profile, time_stops, stop_scale,
                pnl, profit_pct, loss_pct, peak_pnl, peak_pct, time_pct,
            )

        # ── 2. Hard stop (universal) ──
        hard_stop = profile.get("hard_stop", -0.50)
        effective_stop = hard_stop * stop_scale
        if loss_pct <= effective_stop:
            return True, (
                f"{strategy} stop ({loss_pct:.1%}, "
                f"adj {effective_stop:.0%})"
            )

        # ── 3. Entry cost floor (risk_reversals) ──
        entry_cost_floor = profile.get("entry_cost_floor_mult")
        if entry_cost_floor and entry_price != 0:
            cost = abs(entry_price)
            # vol_ratio is LOAD-BEARING for RR floor (v3.5b finding)
            floor_val = -entry_cost_floor * cost * vol_ratio
            if cost > 0 and pnl < floor_val:
                return True, (
                    f"{strategy} floor "
                    f"(P&L ${pnl:.0f} < -{entry_cost_floor}x"
                    f"×{vol_ratio:.1f} ${cost:.0f})"
                )

        # ── 4. Credit stop (bear_call_spreads, etc.) ──
        credit_stop = profile.get("credit_stop_mult")
        if credit_stop and max_profit and max_profit > 0:
            credit_dollars = max_profit / 100.0
            if pnl < -credit_stop * credit_dollars:
                return True, (
                    f"{strategy} credit stop "
                    f"(P&L ${pnl:.0f} < -{credit_stop}x ${credit_dollars:.0f})"
                )

        # ── 5. Trailing stop (peak P&L lock) ──
        trail_activation = profile.get("trail_activation", 0.20)
        trail_floor_pct = profile.get("trail_floor", 0.40)
        if peak_pnl > 0 and peak_pct >= trail_activation:
            floor_pnl = peak_pnl * trail_floor_pct
            if pnl < floor_pnl:
                return True, (
                    f"{strategy} trail "
                    f"(peak ${peak_pnl:.0f}, floor ${floor_pnl:.0f})"
                )

        # ── 6. Early profit take ──
        early_take = profile.get("early_take")
        early_take_time = profile.get("early_take_time")
        if early_take is not None:
            if early_take_time is not None:
                # Time-conditional: straddles take 30% in first 50%
                if profit_pct >= early_take and time_pct < early_take_time:
                    return True, (
                        f"{strategy} early take "
                        f"({profit_pct:.1%}, t={time_pct:.0%})"
                    )
            else:
                # Any time: credit spread target at 50%
                if profit_pct >= early_take:
                    return True, (
                        f"{strategy} target ({profit_pct:.1%})"
                    )

        return False, ""

    def _check_time_adaptive(
        self,
        strategy: str,
        profile: Dict,
        time_stops: Dict[float, float],
        stop_scale: float,
        pnl: float,
        profit_pct: float,
        loss_pct: float,
        peak_pnl: float,
        peak_pct: float,
        time_pct: float,
    ) -> Tuple[bool, str]:
        """Time-adaptive exit logic for strategies like bull_call_spreads.

        Stop level tightens as the trade ages. Trailing and late profit
        taking kick in at mid/late stages.
        """
        # Find applicable time bracket and check stop
        for time_threshold in sorted(time_stops.keys()):
            if time_pct <= time_threshold:
                time_stop = time_stops[time_threshold]
                effective_stop = time_stop * stop_scale
                if loss_pct <= effective_stop:
                    return True, (
                        f"{strategy} time stop ({loss_pct:.1%}, "
                        f"t={time_pct:.0%}, thresh={effective_stop:.0%})"
                    )
                break

        # Mid-trade trailing (after 40% time elapsed)
        trail_floor_pct = profile.get("trail_floor", 0.40)
        if time_pct >= 0.40 and peak_pnl > 0:
            if pnl < peak_pnl * trail_floor_pct:
                return True, (
                    f"{strategy} mid trail "
                    f"(peak ${peak_pnl:.0f}, now ${pnl:.0f})"
                )

        # Late profit take
        early_take = profile.get("early_take")
        early_take_time = profile.get("early_take_time", 0.70)
        if early_take and time_pct >= early_take_time and profit_pct >= early_take:
            return True, (
                f"{strategy} late take "
                f"({profit_pct:.1%}, t={time_pct:.0%})"
            )

        return False, ""
