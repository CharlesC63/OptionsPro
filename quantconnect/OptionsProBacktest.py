# ═══════════════════════════════════════════════════════════════════════
# OptionsPro — QuantConnect Backtest
# Layered Hierarchical Options Trading System
#
# Architecture:
#   L1   — Regime Detection (Rule-based: Bull/Volatile/Bear/Recovery)
#   L1.5 — Microstructure (IV Rank, Put/Call flow proxy, Gamma estimate)
#   L1.75— Timing Filters (TTM Squeeze Pro + ADX/Volume 10x)
#   L2   — Sector Rotation (Momentum/Value/Quality/LowVol factors)
#   L3   — Strategy Execution (Bucket A: 7-14 DTE, Bucket B: 30-60 DTE)
#   Risk — Kelly-VIX sizing, drawdown circuit breakers, Greeks limits
#
# Paste this file into QuantConnect's Algorithm Lab to backtest.
# ═══════════════════════════════════════════════════════════════════════

from AlgorithmImports import *
import numpy as np
from collections import deque
from datetime import timedelta


# ═══════════════════════════════════════════════════════════════════════
# LAYER 1: REGIME DETECTION
# ═══════════════════════════════════════════════════════════════════════

class RegimeDetector:
    """
    Rule-based market regime classifier.
    Uses VIX, SPY returns, and realized vol to classify:
        Bull / Volatile / Bear / Recovery
    """

    def __init__(self):
        self.regime = "Bull"
        self.confidence = 0.5
        self.spy_returns = deque(maxlen=252)
        self.vix_history = deque(maxlen=252)

    def update(self, spy_return: float, vix: float) -> None:
        self.spy_returns.append(spy_return)
        self.vix_history.append(vix)

    def classify(self) -> dict:
        if len(self.spy_returns) < 21:
            return {"regime": "Bull", "confidence": 0.5}

        vix = self.vix_history[-1] if self.vix_history else 20
        ret_21d = np.mean(list(self.spy_returns)[-21:])
        realized_vol = np.std(list(self.spy_returns)[-21:]) * np.sqrt(252)

        if vix < 15 and ret_21d > 0:
            self.regime, self.confidence = "Bull", 0.85
        elif vix > 25 and ret_21d < -0.001:
            self.regime, self.confidence = "Bear", 0.85
        elif vix > 22 or realized_vol > 0.25:
            self.regime, self.confidence = "Volatile", 0.75
        else:
            self.regime, self.confidence = "Recovery", 0.65

        return {"regime": self.regime, "confidence": self.confidence}


# ═══════════════════════════════════════════════════════════════════════
# LAYER 1.5: MICROSTRUCTURE (Approximated from QC data)
# ═══════════════════════════════════════════════════════════════════════

class MicrostructureAnalyzer:
    """
    Approximates ORATS IV rank, SpotGamma gamma regime,
    and Unusual Whales flow sentiment using QC option chain data.
    """

    def __init__(self):
        self.iv_history = deque(maxlen=252)

    def analyze(self, chain) -> dict:
        iv_rank = self._compute_iv_rank(chain)
        flow = self._compute_flow_proxy(chain)
        gamma_regime = self._estimate_gamma_regime(chain)

        return {
            "iv_rank": iv_rank,
            "iv_environment": "expensive" if iv_rank >= 60 else ("cheap" if iv_rank <= 30 else "fair"),
            "sell_premium_signal": iv_rank >= 50,
            "buy_premium_signal": iv_rank <= 30,
            "flow_score": flow["score"],
            "flow_direction": flow["direction"],
            "gamma_regime": gamma_regime,
        }

    def _compute_iv_rank(self, chain) -> float:
        """IV Rank = (current IV - 252d low) / (252d high - 252d low) * 100"""
        atm_iv = self._get_atm_iv(chain)
        if atm_iv is None:
            return 50.0

        self.iv_history.append(atm_iv)
        if len(self.iv_history) < 30:
            return 50.0

        iv_min = min(self.iv_history)
        iv_max = max(self.iv_history)
        iv_range = iv_max - iv_min

        if iv_range < 0.001:
            return 50.0

        return np.clip((atm_iv - iv_min) / iv_range * 100, 0, 100)

    def _get_atm_iv(self, chain) -> float:
        """Get ATM implied volatility from the option chain."""
        if chain is None:
            return None

        try:
            calls = [c for c in chain if c.right == OptionRight.CALL]
            if not calls:
                return None

            underlying_price = calls[0].underlying_last_price
            if underlying_price <= 0:
                return None
            atm = min(calls, key=lambda x: abs(x.strike - underlying_price))
            return atm.implied_volatility
        except Exception:
            return None

    def _compute_flow_proxy(self, chain) -> dict:
        """
        Approximate institutional flow using put/call volume ratio.
        High call volume relative to puts -> bullish flow.
        """
        if chain is None:
            return {"score": 0.0, "direction": "neutral"}

        try:
            call_vol = sum(c.volume for c in chain if c.right == OptionRight.CALL)
            put_vol = sum(c.volume for c in chain if c.right == OptionRight.PUT)
            total = call_vol + put_vol

            if total == 0:
                return {"score": 0.0, "direction": "neutral"}

            score = (call_vol - put_vol) / total  # -1 to +1

            if score > 0.3:
                direction = "bullish"
            elif score < -0.3:
                direction = "bearish"
            else:
                direction = "neutral"

            return {"score": score, "direction": direction}
        except Exception:
            return {"score": 0.0, "direction": "neutral"}

    def _estimate_gamma_regime(self, chain) -> str:
        """
        Estimate dealer gamma exposure.
        Positive gamma: when OI concentrated near ATM (pinning).
        Negative gamma: when OI concentrated OTM (amplifying).
        """
        if chain is None:
            return "NEUTRAL_GAMMA"

        try:
            calls = [c for c in chain if c.right == OptionRight.CALL]
            if not calls:
                return "NEUTRAL_GAMMA"

            underlying_price = calls[0].underlying_last_price
            if underlying_price <= 0:
                return "NEUTRAL_GAMMA"
            atm_oi = 0
            otm_oi = 0

            for c in chain:
                moneyness = abs(c.strike - underlying_price) / underlying_price
                if moneyness < 0.02:
                    atm_oi += c.open_interest
                elif moneyness > 0.05:
                    otm_oi += c.open_interest

            total_oi = atm_oi + otm_oi
            if total_oi == 0:
                return "NEUTRAL_GAMMA"

            atm_ratio = atm_oi / total_oi

            if atm_ratio > 0.4:
                return "POSITIVE_GAMMA"
            elif atm_ratio < 0.2:
                return "NEGATIVE_GAMMA"
            else:
                return "NEUTRAL_GAMMA"
        except Exception:
            return "NEUTRAL_GAMMA"


# ═══════════════════════════════════════════════════════════════════════
# LAYER 1.75: TIMING FILTERS
# ═══════════════════════════════════════════════════════════════════════

class TTMSqueeze:
    """
    TTM Squeeze Pro — three-level volatility compression detector.
    Squeeze = Bollinger Bands inside Keltner Channels.
    """

    def __init__(self, length=20, nBB=2.0, nK_high=1.0, nK_mid=1.5, nK_low=2.0):
        self.length = length
        self.nBB = nBB
        self.nK_high = nK_high
        self.nK_mid = nK_mid
        self.nK_low = nK_low
        self.closes = deque(maxlen=length + 5)
        self.highs = deque(maxlen=length + 5)
        self.lows = deque(maxlen=length + 5)
        self.prev_squeeze = False
        self.squeeze_bars = 0

    def update(self, high: float, low: float, close: float) -> None:
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

    def get_signal(self) -> dict:
        if len(self.closes) < self.length:
            return {"squeeze_on": False, "squeeze_level": "none", "squeeze_fire": False,
                    "momentum": 0.0, "momentum_direction": "neutral", "squeeze_bars": 0,
                    "ready_for_entry": False}

        closes = np.array(list(self.closes)[-self.length:])
        highs = np.array(list(self.highs)[-self.length:])
        lows = np.array(list(self.lows)[-self.length:])

        sma = np.mean(closes)
        std = np.std(closes, ddof=1)

        bb_upper = sma + self.nBB * std
        bb_lower = sma - self.nBB * std

        tr = np.maximum(highs - lows,
                        np.maximum(np.abs(highs - np.roll(closes, 1)),
                                   np.abs(lows - np.roll(closes, 1))))[1:]
        atr = np.mean(tr)

        # Squeeze levels
        squeeze_high = bb_lower > (sma - self.nK_high * atr) and bb_upper < (sma + self.nK_high * atr)
        squeeze_mid = bb_lower > (sma - self.nK_mid * atr) and bb_upper < (sma + self.nK_mid * atr)
        squeeze_low = bb_lower > (sma - self.nK_low * atr) and bb_upper < (sma + self.nK_low * atr)

        squeeze_on = squeeze_low
        if squeeze_high:
            level = "high"
        elif squeeze_mid:
            level = "mid"
        elif squeeze_low:
            level = "low"
        else:
            level = "none"

        # Momentum
        highest_high = np.max(highs)
        lowest_low = np.min(lows)
        midline = (highest_high + lowest_low) / 2
        momentum = closes[-1] - (midline + sma) / 2

        if squeeze_on:
            self.squeeze_bars += 1
        else:
            self.squeeze_bars = 0

        squeeze_fire = self.prev_squeeze and not squeeze_on
        self.prev_squeeze = squeeze_on

        # Normalize momentum
        mom_norm = np.clip(momentum / max(abs(sma * 0.02), 0.01), -1, 1)

        if mom_norm > 0.5:
            mom_dir = "bullish"
        elif mom_norm < -0.5:
            mom_dir = "bearish"
        else:
            mom_dir = "neutral"

        fire_dir = ("bullish" if mom_norm > 0 else "bearish") if squeeze_fire else "none"
        ready = (squeeze_on and self.squeeze_bars >= 10) or squeeze_fire

        return {
            "squeeze_on": squeeze_on,
            "squeeze_level": level,
            "squeeze_fire": squeeze_fire,
            "fire_direction": fire_dir,
            "momentum": float(mom_norm),
            "momentum_direction": mom_dir,
            "squeeze_bars": self.squeeze_bars,
            "ready_for_entry": ready,
        }


class ADXVolumeFilter:
    """ADX trend strength + institutional volume confirmation."""

    def __init__(self, period=14, vol_period=20):
        self.period = period
        self.vol_period = vol_period
        self.highs = deque(maxlen=period * 3)
        self.lows = deque(maxlen=period * 3)
        self.closes = deque(maxlen=period * 3)
        self.volumes = deque(maxlen=vol_period + 5)

    def update(self, high: float, low: float, close: float, volume: float) -> None:
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.volumes.append(volume)

    def get_signal(self) -> dict:
        if len(self.closes) < self.period * 2:
            return {"adx": 0, "trending": False, "strong_trend": False,
                    "trend_direction": "neutral", "vol_surge": False,
                    "ten_x_confirmation": False}

        highs = np.array(list(self.highs))
        lows = np.array(list(self.lows))
        closes = np.array(list(self.closes))

        # Directional movement
        high_diff = np.diff(highs)
        low_diff = -np.diff(lows)
        plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
        minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)

        # True range
        tr = np.maximum(highs[1:] - lows[1:],
                        np.maximum(np.abs(highs[1:] - closes[:-1]),
                                   np.abs(lows[1:] - closes[:-1])))

        n = self.period
        if len(tr) < n:
            return {"adx": 0, "trending": False, "strong_trend": False,
                    "trend_direction": "neutral", "vol_surge": False,
                    "ten_x_confirmation": False}

        # Wilder's smoothing (EMA approximation)
        def wilder_smooth(arr, period):
            result = np.zeros_like(arr, dtype=float)
            result[period - 1] = np.mean(arr[:period])
            alpha = 1.0 / period
            for i in range(period, len(arr)):
                result[i] = result[i - 1] * (1 - alpha) + arr[i] * alpha
            return result

        atr = wilder_smooth(tr, n)
        plus_dm_s = wilder_smooth(plus_dm, n)
        minus_dm_s = wilder_smooth(minus_dm, n)

        plus_di = 100 * plus_dm_s / np.clip(atr, 0.001, None)
        minus_di = 100 * minus_dm_s / np.clip(atr, 0.001, None)

        di_sum = plus_di + minus_di
        di_diff = np.abs(plus_di - minus_di)
        dx = 100 * di_diff / np.clip(di_sum, 0.001, None)
        adx_arr = wilder_smooth(dx, n)

        adx = float(adx_arr[-1]) if adx_arr[-1] > 0 else 0
        trend_dir = "bullish" if plus_di[-1] > minus_di[-1] else "bearish"

        # Volume analysis
        vols = list(self.volumes)
        vol_sma = np.mean(vols[-self.vol_period:]) if len(vols) >= self.vol_period else np.mean(vols)
        vol_ratio = vols[-1] / max(vol_sma, 1)
        vol_surge = vol_ratio > 1.5

        trending = adx > 20
        strong = adx > 25
        ten_x = strong and vol_surge

        return {
            "adx": round(adx, 1),
            "trending": trending,
            "strong_trend": strong,
            "trend_direction": trend_dir,
            "vol_ratio": round(vol_ratio, 2),
            "vol_surge": vol_surge,
            "ten_x_confirmation": ten_x,
        }


# ═══════════════════════════════════════════════════════════════════════
# LAYER 2: SECTOR ROTATION
# ═══════════════════════════════════════════════════════════════════════

SECTOR_ETFS = {
    "Technology": "XLK", "Healthcare": "XLV", "Financials": "XLF",
    "ConsumerDisc": "XLY", "CommServices": "XLC", "Industrials": "XLI",
    "ConsumerStap": "XLP", "Energy": "XLE", "Utilities": "XLU",
    "RealEstate": "XLRE", "Materials": "XLB",
}

REGIME_WEIGHTS = {
    "Bull":     {"momentum": 0.40, "low_vol": 0.20},
    "Volatile": {"momentum": 0.10, "low_vol": 0.40},
    "Bear":     {"momentum": 0.10, "low_vol": 0.25},
    "Recovery": {"momentum": 0.30, "low_vol": 0.15},
}


# ═══════════════════════════════════════════════════════════════════════
# RISK MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════

class RiskManager:
    """Kelly-VIX sizing + drawdown circuit breakers."""

    KELLY_FRACTION = 0.50
    MIN_EDGE = 0.05
    MAX_POSITION_PCT = 0.10
    MAX_POSITIONS = 12
    PORTFOLIO_HEAT = 0.80

    VIX_SCALE = {15: 1.0, 25: 0.75, 35: 0.50, 999: 0.25}
    BUCKET_LIMITS = {"A": 0.05, "B": 0.08}

    DD_WARNING = 0.15
    DD_CRITICAL = 0.25
    DD_RUIN = 0.35

    def __init__(self):
        self.peak_equity = 0
        self.breaker_level = "none"

    def update_drawdown(self, equity: float) -> dict:
        if equity > self.peak_equity:
            self.peak_equity = equity

        dd = (self.peak_equity - equity) / self.peak_equity if self.peak_equity > 0 else 0

        if dd >= self.DD_RUIN:
            self.breaker_level = "ruin"
            return {"level": "ruin", "dd": dd, "allow_new": False, "close_all": True, "modifier": 0.0}
        elif dd >= self.DD_CRITICAL:
            self.breaker_level = "critical"
            return {"level": "critical", "dd": dd, "allow_new": False, "close_all": False, "modifier": 0.0}
        elif dd >= self.DD_WARNING:
            self.breaker_level = "warning"
            return {"level": "warning", "dd": dd, "allow_new": True, "close_all": False, "modifier": 0.50}
        else:
            self.breaker_level = "none"
            return {"level": "none", "dd": dd, "allow_new": True, "close_all": False, "modifier": 1.0}

    def get_vix_scale(self, vix: float) -> float:
        for threshold, scale in sorted(self.VIX_SCALE.items()):
            if vix < threshold:
                return scale
        return 0.25

    def size_position(self, portfolio_value: float, vix: float, bucket: str,
                      win_rate: float = 0.75, avg_win: float = 0.30, avg_loss: float = 0.15) -> float:
        """Kelly-VIX position sizing."""
        if avg_loss == 0:
            return 0

        b = avg_win / avg_loss
        p = win_rate
        kelly = (b * p - (1 - p)) / b

        if kelly < self.MIN_EDGE:
            return 0

        half_kelly = kelly * self.KELLY_FRACTION
        vix_scale = self.get_vix_scale(vix)
        bucket_max = self.BUCKET_LIMITS.get(bucket, 0.05)

        adjusted = min(half_kelly * vix_scale, bucket_max, self.MAX_POSITION_PCT)
        return portfolio_value * adjusted


# ═══════════════════════════════════════════════════════════════════════
# REGIME -> STRATEGY MAPPING
# ═══════════════════════════════════════════════════════════════════════

REGIME_STRATEGIES = {
    "Bull":     {"A": ["bull_call_spread", "bull_put_spread"],
                 "B": ["value_call_spread"]},
    "Volatile": {"A": ["iron_condor"],
                 "B": ["atm_straddle"]},
    "Bear":     {"A": ["bear_put_spread"],
                 "B": []},
    "Recovery": {"A": ["bull_put_spread"],
                 "B": ["atm_straddle", "value_call_spread"]},
}

# Strategy-specific microstructure gates
STRATEGY_GATES = {
    "iron_condor":      {"min_iv_rank": 50, "max_flow_dir": 0.7, "block_neg_gamma": True,
                         "max_adx": 25, "require_squeeze": True},
    "bull_call_spread":  {"max_iv_rank": 60, "block_bearish_flow": True, "block_neg_gamma": True,
                          "min_adx": 15, "min_momentum": 0.3},
    "bull_put_spread":   {"min_iv_rank": 30, "block_bearish_flow": True, "block_neg_gamma": True},
    "bear_put_spread":   {"max_iv_rank": 70, "block_bullish_flow": True,
                          "min_adx": 15, "max_momentum": -0.3},
    "atm_straddle":      {"max_iv_rank": 40, "max_adx": 20, "require_squeeze": True},
    "value_call_spread": {"max_iv_rank": 65, "block_bearish_flow": True},
}


# ═══════════════════════════════════════════════════════════════════════
# MAIN ALGORITHM
# ═══════════════════════════════════════════════════════════════════════

class OptionsProBacktest(QCAlgorithm):
    """
    OptionsPro — Layered Hierarchical Options Trading System

    L1 Regime -> L1.5 Microstructure -> L1.75 Timing -> L2 Sectors -> L3 Strategies -> Risk
    """

    def initialize(self):
        # -- Backtest Settings --
        self.set_start_date(2022, 1, 1)
        self.set_end_date(2025, 12, 31)
        self.set_cash(100_000)
        self.set_brokerage_model(BrokerageName.INTERACTIVE_BROKERS_BROKERAGE)

        # -- SPY Equity + Options --
        spy = self.add_equity("SPY", Resolution.DAILY)
        spy.set_data_normalization_mode(DataNormalizationMode.RAW)
        self.spy_symbol = spy.symbol

        option = self.add_option("SPY", Resolution.DAILY)
        option.set_filter(lambda u: u.strikes(-20, 20).expiration(7, 60))
        self.option_symbol = option.symbol

        # -- VIX --
        self.vix_symbol = self.add_data(CBOE, "VIX", Resolution.DAILY).symbol

        # -- Sector ETFs --
        self.sector_symbols = {}
        for name, ticker in SECTOR_ETFS.items():
            eq = self.add_equity(ticker, Resolution.DAILY)
            eq.set_data_normalization_mode(DataNormalizationMode.RAW)
            self.sector_symbols[name] = eq.symbol

        # -- Analysis Layers --
        self.regime_detector = RegimeDetector()
        self.microstructure = MicrostructureAnalyzer()
        self.ttm_squeeze = TTMSqueeze(length=20)
        self.adx_volume = ADXVolumeFilter(period=14, vol_period=20)
        self.risk_manager = RiskManager()

        # -- State --
        self.current_regime = "Bull"
        self.regime_confidence = 0.5
        self.micro_signals = {}
        self.squeeze_signal = {}
        self.adx_signal = {}
        self.top_sectors = []
        self.current_vix = 20
        self.open_trades = {}  # tag -> {strategy, entry_price, entry_date, bucket, dte, target, stop}
        self.trade_count = 0
        self.daily_trades = 0
        self.sector_momentum = {}  # symbol -> 63d return

        # -- Scheduling --
        self.schedule.on(
            self.date_rules.every_day("SPY"),
            self.time_rules.after_market_open("SPY", 1),
            self.morning_analysis
        )
        self.schedule.on(
            self.date_rules.every_day("SPY"),
            self.time_rules.every(timedelta(minutes=30)),
            self.intraday_check
        )
        self.schedule.on(
            self.date_rules.every_day("SPY"),
            self.time_rules.before_market_close("SPY", 10),
            self.end_of_day
        )

        # -- Warmup --
        self.set_warm_up(60, Resolution.DAILY)

        self.log("OptionsPro initialized — layered hierarchical options system")

    # ═══════════════════════════════════════════════════════════════
    # MORNING ANALYSIS (runs at 9:31 AM)
    # ═══════════════════════════════════════════════════════════════

    def morning_analysis(self):
        if self.is_warming_up:
            return

        self.daily_trades = 0

        # -- L1: Regime Detection --
        spy_price = self.securities["SPY"].price
        if spy_price <= 0:
            return

        spy_hist = self.history(self.spy_symbol, 2, Resolution.DAILY)
        if spy_hist.empty:
            return
        spy_return = (spy_hist["close"].iloc[-1] / spy_hist["close"].iloc[0]) - 1

        vix_val = self.securities[self.vix_symbol].price if self.vix_symbol in self.securities else 20
        self.current_vix = max(vix_val, 1)

        self.regime_detector.update(spy_return, self.current_vix)
        regime_result = self.regime_detector.classify()
        self.current_regime = regime_result["regime"]
        self.regime_confidence = regime_result["confidence"]

        # -- L1.75: Timing (update indicators) --
        spy_bars = self.history(self.spy_symbol, 25, Resolution.DAILY)
        if not spy_bars.empty:
            for i in range(len(spy_bars)):
                row = spy_bars.iloc[i]
                self.ttm_squeeze.update(float(row["high"]), float(row["low"]), float(row["close"]))
                self.adx_volume.update(float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"]))

        self.squeeze_signal = self.ttm_squeeze.get_signal()
        self.adx_signal = self.adx_volume.get_signal()

        # -- L2: Sector Momentum Ranking --
        self._rank_sectors()

        # -- Drawdown Check --
        equity = self.portfolio.total_portfolio_value
        dd_status = self.risk_manager.update_drawdown(equity)

        if dd_status["close_all"]:
            self.log(f"CIRCUIT BREAKER [{dd_status['level']}]: Liquidating all positions")
            self.liquidate()
            self.open_trades.clear()
            return

        self.log(
            f"Morning | Regime={self.current_regime} (conf={self.regime_confidence:.2f}) | "
            f"VIX={self.current_vix:.1f} | "
            f"Squeeze={'ON ' + self.squeeze_signal['squeeze_level'] if self.squeeze_signal.get('squeeze_on') else 'OFF'} | "
            f"ADX={self.adx_signal.get('adx', 0)} | "
            f"DD={dd_status['dd']:.1%} [{dd_status['level']}] | "
            f"Top sectors={[s[0] for s in self.top_sectors[:3]]}"
        )

    # ═══════════════════════════════════════════════════════════════
    # INTRADAY CHECK (runs every 30 min)
    # ═══════════════════════════════════════════════════════════════

    def intraday_check(self):
        if self.is_warming_up:
            return

        self._check_exits()

        if self.daily_trades >= 8:
            return

        dd_status = self.risk_manager.update_drawdown(self.portfolio.total_portfolio_value)
        if not dd_status["allow_new"]:
            return

        self._check_entries(dd_status["modifier"])

    # ═══════════════════════════════════════════════════════════════
    # EXIT MANAGEMENT
    # ═══════════════════════════════════════════════════════════════

    def _check_exits(self):
        tags_to_close = []

        for tag, trade in list(self.open_trades.items()):
            days_held = (self.time - trade["entry_date"]).days
            dte_remaining = trade["dte"] - days_held

            # P&L check (approximate from portfolio)
            current_value = self._get_trade_value(tag)
            if current_value is None:
                continue

            entry_value = trade["entry_price"]
            if entry_value == 0:
                continue

            pnl_pct = (current_value - entry_value) / abs(entry_value)

            # Profit target
            if pnl_pct >= trade["target"]:
                self.log(f"EXIT [Profit] {tag}: P&L={pnl_pct:.1%} >= {trade['target']:.1%}")
                tags_to_close.append(tag)
                continue

            # Stop loss
            if pnl_pct <= -trade["stop"]:
                self.log(f"EXIT [StopLoss] {tag}: P&L={pnl_pct:.1%}")
                tags_to_close.append(tag)
                continue

            # DTE guard
            exit_dte = 3 if trade["bucket"] == "A" else 14
            if dte_remaining <= exit_dte:
                self.log(f"EXIT [DTE] {tag}: {dte_remaining}d remaining")
                tags_to_close.append(tag)

        for tag in tags_to_close:
            self._close_trade(tag)

    def _get_trade_value(self, tag: str) -> float:
        """Get current market value of a trade's option positions."""
        total = 0.0
        found = False
        for kvp in self.portfolio:
            holding = kvp.value
            if holding.invested and hasattr(holding.symbol, 'underlying'):
                if tag in str(holding.symbol):
                    total += holding.unrealized_profit
                    found = True
        return total if found else None

    def _close_trade(self, tag: str):
        """Close all positions associated with a trade."""
        if tag in self.open_trades:
            for kvp in self.portfolio:
                holding = kvp.value
                if holding.invested and holding.symbol.security_type == SecurityType.OPTION:
                    self.liquidate(holding.symbol, tag=tag)
            del self.open_trades[tag]

    # ═══════════════════════════════════════════════════════════════
    # ENTRY LOGIC
    # ═══════════════════════════════════════════════════════════════

    def _check_entries(self, dd_modifier: float):
        if len(self.open_trades) >= self.risk_manager.MAX_POSITIONS:
            return

        # Get option chain
        chain = None
        for kvp in self.current_slice.option_chains:
            if kvp.key == self.option_symbol:
                chain = kvp.value
                break

        if chain is None:
            return

        # -- L1.5: Microstructure --
        self.micro_signals = self.microstructure.analyze(chain)

        # -- Get strategies for current regime --
        strat_map = REGIME_STRATEGIES.get(self.current_regime, {"A": [], "B": []})
        strategies = [(s, "A") for s in strat_map["A"]] + [(s, "B") for s in strat_map["B"]]

        spy_price = self.securities["SPY"].price
        portfolio_value = self.portfolio.total_portfolio_value

        for strategy_name, bucket in strategies:
            if len(self.open_trades) >= self.risk_manager.MAX_POSITIONS:
                break
            if self.daily_trades >= 8:
                break

            # -- Unified Gating Pipeline --
            approved, reason = self._gate_check(strategy_name, bucket)
            if not approved:
                continue

            # -- Position Sizing --
            position_size = self.risk_manager.size_position(
                portfolio_value, self.current_vix, bucket
            )
            position_size *= dd_modifier
            if position_size < 500:
                continue

            # Check portfolio heat
            invested = sum(abs(kvp.value.holdings_value) for kvp in self.portfolio)
            if invested / portfolio_value > self.risk_manager.PORTFOLIO_HEAT:
                continue

            # -- Execute Strategy --
            contracts = max(1, int(position_size / 500))
            success = self._execute_strategy(strategy_name, bucket, chain, spy_price, contracts)

            if success:
                self.daily_trades += 1

    def _gate_check(self, strategy_name: str, bucket: str) -> tuple:
        """Unified gating pipeline — all layers checked."""

        # Regime confidence
        if self.regime_confidence < 0.60:
            return False, "Low regime confidence"

        gates = STRATEGY_GATES.get(strategy_name, {})
        micro = self.micro_signals

        # IV rank gates
        iv_rank = micro.get("iv_rank", 50)
        if "min_iv_rank" in gates and iv_rank < gates["min_iv_rank"]:
            return False, f"IV rank {iv_rank:.0f} < {gates['min_iv_rank']}"
        if "max_iv_rank" in gates and iv_rank > gates["max_iv_rank"]:
            return False, f"IV rank {iv_rank:.0f} > {gates['max_iv_rank']}"

        # Flow gates
        flow_dir = micro.get("flow_direction", "neutral")
        flow_score = abs(micro.get("flow_score", 0))
        if gates.get("block_bearish_flow") and flow_dir == "bearish":
            return False, "Bearish flow blocked"
        if gates.get("block_bullish_flow") and flow_dir == "bullish":
            return False, "Bullish flow blocked"
        if "max_flow_dir" in gates and flow_score > gates["max_flow_dir"]:
            return False, f"Flow too directional ({flow_score:.2f})"

        # Gamma gates
        gamma = micro.get("gamma_regime", "NEUTRAL_GAMMA")
        if gates.get("block_neg_gamma") and gamma == "NEGATIVE_GAMMA":
            return False, "Negative gamma blocked"

        # Timing gates
        sq = self.squeeze_signal
        adx_sig = self.adx_signal

        if gates.get("require_squeeze") and not sq.get("squeeze_on"):
            if not sq.get("squeeze_fire"):
                return False, "Squeeze required"

        if "min_adx" in gates and adx_sig.get("adx", 0) < gates["min_adx"]:
            return False, f"ADX {adx_sig.get('adx', 0)} < {gates['min_adx']}"
        if "max_adx" in gates and adx_sig.get("adx", 0) > gates["max_adx"]:
            return False, f"ADX {adx_sig.get('adx', 0)} > {gates['max_adx']}"

        if "min_momentum" in gates and sq.get("momentum", 0) < gates["min_momentum"]:
            return False, f"Momentum {sq.get('momentum', 0):.2f} < {gates['min_momentum']}"
        if "max_momentum" in gates and sq.get("momentum", 0) > gates["max_momentum"]:
            return False, f"Momentum {sq.get('momentum', 0):.2f} > {gates['max_momentum']}"

        return True, "All gates passed"

    # ═══════════════════════════════════════════════════════════════
    # STRATEGY EXECUTION
    # ═══════════════════════════════════════════════════════════════

    def _execute_strategy(self, name: str, bucket: str, chain, price: float, qty: int) -> bool:
        dispatch = {
            "bull_call_spread": self._exec_bull_call_spread,
            "bull_put_spread": self._exec_bull_put_spread,
            "iron_condor": self._exec_iron_condor,
            "bear_put_spread": self._exec_bear_put_spread,
            "atm_straddle": self._exec_atm_straddle,
            "value_call_spread": self._exec_value_call_spread,
        }
        fn = dispatch.get(name)
        if fn is None:
            return False
        return fn(chain, price, qty, bucket)

    def _select_expiration(self, chain, dte_min: int, dte_max: int):
        """Select the best expiration within DTE range."""
        target = (dte_min + dte_max) // 2
        expirations = sorted(set(c.expiry for c in chain))
        valid = [e for e in expirations
                 if dte_min <= (e - self.time).days <= dte_max]
        if not valid:
            return None
        return min(valid, key=lambda e: abs((e - self.time).days - target))

    def _get_calls_puts(self, chain, expiry):
        """Get sorted calls and puts for an expiration."""
        calls = sorted([c for c in chain
                        if c.expiry == expiry and c.right == OptionRight.CALL],
                       key=lambda c: c.strike)
        puts = sorted([c for c in chain
                       if c.expiry == expiry and c.right == OptionRight.PUT],
                      key=lambda c: c.strike, reverse=True)
        return calls, puts

    def _find_closest_strike(self, contracts, target_strike):
        """Find contract with strike closest to target."""
        if not contracts:
            return None
        return min(contracts, key=lambda c: abs(c.strike - target_strike))

    def _register_trade(self, tag, strategy, bucket, entry_price, dte, target, stop):
        self.open_trades[tag] = {
            "strategy": strategy,
            "bucket": bucket,
            "entry_price": entry_price,
            "entry_date": self.time,
            "dte": dte,
            "target": target,
            "stop": stop,
        }
        self.trade_count += 1

    # -- Bull Call Spread --
    def _exec_bull_call_spread(self, chain, price, qty, bucket) -> bool:
        dte_min, dte_max = (7, 14) if bucket == "A" else (30, 60)
        expiry = self._select_expiration(chain, dte_min, dte_max)
        if not expiry:
            return False

        calls, _ = self._get_calls_puts(chain, expiry)
        if len(calls) < 2:
            return False

        long_call = self._find_closest_strike(calls, price)
        short_call = self._find_closest_strike(calls, price * 1.03)
        if not long_call or not short_call or long_call.strike >= short_call.strike:
            return False

        tag = f"BCS_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(long_call.symbol, qty, tag=tag)
        self.market_order(short_call.symbol, -qty, tag=tag)

        debit = (long_call.ask_price - short_call.bid_price) * qty * 100
        self._register_trade(tag, "bull_call_spread", bucket, debit, dte, 0.40, 0.50)
        self.log(f"ENTRY {tag}: BCS {long_call.strike}/{short_call.strike} {dte}DTE ${debit:.0f}")
        return True

    # -- Bull Put Spread (credit) --
    def _exec_bull_put_spread(self, chain, price, qty, bucket) -> bool:
        dte_min, dte_max = (7, 14) if bucket == "A" else (30, 60)
        expiry = self._select_expiration(chain, dte_min, dte_max)
        if not expiry:
            return False

        _, puts = self._get_calls_puts(chain, expiry)
        if len(puts) < 2:
            return False

        short_put = self._find_closest_strike(puts, price * 0.97)
        long_put = self._find_closest_strike(puts, price * 0.97 - 5)
        if not short_put or not long_put or short_put.strike <= long_put.strike:
            return False

        tag = f"BPS_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(short_put.symbol, -qty, tag=tag)
        self.market_order(long_put.symbol, qty, tag=tag)

        credit = (short_put.bid_price - long_put.ask_price) * qty * 100
        self._register_trade(tag, "bull_put_spread", bucket, -credit, dte, 0.50, 0.50)
        self.log(f"ENTRY {tag}: BPS {short_put.strike}/{long_put.strike} {dte}DTE ${credit:.0f} credit")
        return True

    # -- Iron Condor --
    def _exec_iron_condor(self, chain, price, qty, bucket) -> bool:
        expiry = self._select_expiration(chain, 7, 14)
        if not expiry:
            return False

        calls, puts = self._get_calls_puts(chain, expiry)
        if len(calls) < 2 or len(puts) < 2:
            return False

        short_call = self._find_closest_strike(calls, price * 1.02)
        long_call = self._find_closest_strike(calls, price * 1.02 + 5)
        short_put = self._find_closest_strike(puts, price * 0.98)
        long_put = self._find_closest_strike(puts, price * 0.98 - 5)

        if not all([short_call, long_call, short_put, long_put]):
            return False
        if short_call.strike >= long_call.strike or short_put.strike <= long_put.strike:
            return False

        tag = f"IC_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(short_call.symbol, -qty, tag=tag)
        self.market_order(long_call.symbol, qty, tag=tag)
        self.market_order(short_put.symbol, -qty, tag=tag)
        self.market_order(long_put.symbol, qty, tag=tag)

        credit = ((short_call.bid_price - long_call.ask_price) +
                  (short_put.bid_price - long_put.ask_price)) * qty * 100
        self._register_trade(tag, "iron_condor", "A", -credit, dte, 0.50, 0.50)
        self.log(f"ENTRY {tag}: IC {long_put.strike}/{short_put.strike}-{short_call.strike}/{long_call.strike} "
                 f"{dte}DTE ${credit:.0f} credit")
        return True

    # -- Bear Put Spread --
    def _exec_bear_put_spread(self, chain, price, qty, bucket) -> bool:
        expiry = self._select_expiration(chain, 7, 14)
        if not expiry:
            return False

        _, puts = self._get_calls_puts(chain, expiry)
        if len(puts) < 2:
            return False

        long_put = self._find_closest_strike(puts, price)
        short_put = self._find_closest_strike(puts, price * 0.97)
        if not long_put or not short_put or long_put.strike <= short_put.strike:
            return False

        tag = f"BrPS_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(long_put.symbol, qty, tag=tag)
        self.market_order(short_put.symbol, -qty, tag=tag)

        debit = (long_put.ask_price - short_put.bid_price) * qty * 100
        self._register_trade(tag, "bear_put_spread", "A", debit, dte, 0.40, 0.50)
        self.log(f"ENTRY {tag}: BrPS {long_put.strike}/{short_put.strike} {dte}DTE ${debit:.0f}")
        return True

    # -- ATM Straddle --
    def _exec_atm_straddle(self, chain, price, qty, bucket) -> bool:
        expiry = self._select_expiration(chain, 30, 60)
        if not expiry:
            return False

        calls, puts = self._get_calls_puts(chain, expiry)
        if not calls or not puts:
            return False

        atm_call = self._find_closest_strike(calls, price)
        atm_put = self._find_closest_strike(puts, atm_call.strike)
        if not atm_call or not atm_put:
            return False

        tag = f"STR_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(atm_call.symbol, qty, tag=tag)
        self.market_order(atm_put.symbol, qty, tag=tag)

        debit = (atm_call.ask_price + atm_put.ask_price) * qty * 100
        self._register_trade(tag, "atm_straddle", "B", debit, dte, 0.50, 0.30)
        self.log(f"ENTRY {tag}: Straddle {atm_call.strike} {dte}DTE ${debit:.0f}")
        return True

    # -- Value Call Spread --
    def _exec_value_call_spread(self, chain, price, qty, bucket) -> bool:
        expiry = self._select_expiration(chain, 30, 60)
        if not expiry:
            return False

        calls, _ = self._get_calls_puts(chain, expiry)
        if len(calls) < 2:
            return False

        long_call = self._find_closest_strike(calls, price)
        short_call = self._find_closest_strike(calls, price + 5)
        if not long_call or not short_call or long_call.strike >= short_call.strike:
            return False

        tag = f"VCS_{self.trade_count}"
        dte = (expiry - self.time).days

        self.market_order(long_call.symbol, qty, tag=tag)
        self.market_order(short_call.symbol, -qty, tag=tag)

        debit = (long_call.ask_price - short_call.bid_price) * qty * 100
        self._register_trade(tag, "value_call_spread", "B", debit, dte, 0.50, 0.40)
        self.log(f"ENTRY {tag}: VCS {long_call.strike}/{short_call.strike} {dte}DTE ${debit:.0f}")
        return True

    # ═══════════════════════════════════════════════════════════════
    # SECTOR RANKING
    # ═══════════════════════════════════════════════════════════════

    def _rank_sectors(self):
        """Score sectors on momentum + low-vol, weighted by regime."""
        weights = REGIME_WEIGHTS.get(self.current_regime, REGIME_WEIGHTS["Bull"])
        scores = []

        for name, symbol in self.sector_symbols.items():
            hist = self.history(symbol, 63, Resolution.DAILY)
            if hist.empty or len(hist) < 21:
                continue

            closes = hist["close"].values
            ret_63d = (closes[-1] / closes[0]) - 1
            vol_21d = np.std(np.diff(closes[-21:]) / closes[-21:-1]) * np.sqrt(252)

            # Momentum score (sigmoid)
            mom_score = 1 / (1 + np.exp(-ret_63d * 10))
            # Low-vol score (inverse)
            vol_score = max(0, 1 - vol_21d / 0.35)

            composite = weights["momentum"] * mom_score + weights["low_vol"] * vol_score
            scores.append((name, composite, SECTOR_ETFS[name]))

        scores.sort(key=lambda x: x[1], reverse=True)
        self.top_sectors = scores[:5]

    # ═══════════════════════════════════════════════════════════════
    # END OF DAY
    # ═══════════════════════════════════════════════════════════════

    def end_of_day(self):
        if self.is_warming_up:
            return

        equity = self.portfolio.total_portfolio_value
        unrealized = self.portfolio.total_unrealized_profit
        positions = sum(1 for kvp in self.portfolio if kvp.value.invested)

        self.log(
            f"EOD | Equity=${equity:,.0f} | Unrealized=${unrealized:+,.0f} | "
            f"Open={len(self.open_trades)} | Regime={self.current_regime} | "
            f"VIX={self.current_vix:.1f}"
        )

        # Track performance metrics
        self.plot("Custom", "Portfolio Value", equity)
        self.plot("Custom", "VIX", self.current_vix)
        self.plot("Regime", self.current_regime, 1)

    def on_order_event(self, order_event):
        if order_event.status == OrderStatus.FILLED:
            self.debug(f"Filled: {order_event.symbol} Qty={order_event.fill_quantity} @ ${order_event.fill_price:.2f}")
