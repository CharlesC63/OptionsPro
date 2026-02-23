"""
Ablation Runner — Controlled Multi-Variant Backtest Comparison

Orchestrates multiple LocalBacktester runs with systematic parameter
changes to measure the marginal value of each component (ML classifier,
full ML ranker, transaction costs, timing gates, microstructure, GEX, ATR exits).

Usage:
    python run_backtest.py --ablation              # 4 variant comparison (legacy)
    python run_backtest.py --ablation-extended      # 9 per-component ablation
    python run_backtest.py --ablation-production    # 6 production pre-flight ablation
    python run_backtest.py --stress-test            # Regime stress periods
    python run_backtest.py --cost-sweep             # TC/slippage sensitivity
    python run_backtest.py --ablation-extended --stress-test --cost-sweep  # All
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# Named stress-test periods (production pre-flight)
STRESS_PERIODS = {
    "covid_crash": ("2020-02-24", "2020-03-23"),
    "bear_2022": ("2022-01-03", "2022-10-13"),
    "svb_banking_crisis": ("2023-03-08", "2023-03-17"),
    "dec_2018_selloff": ("2018-10-03", "2018-12-24"),
    "japan_carry_trade": ("2024-08-02", "2024-08-05"),
}


class AblationRunner:
    """
    Runs multiple backtester variants and produces comparison reports.

    Each variant is a dict specifying overrides to LocalBacktester params:
        {"name": "...", "mode": "hardcoded", "ml_mode": "off", ...}
    """

    def __init__(self, initial_capital: float = 100_000):
        self.initial_capital = initial_capital

    def run_suite(
        self,
        start: str = "2022-01-01",
        end: str = "2025-12-31",
        variants: Optional[List[Dict]] = None,
        extended: bool = False,
        start_from: int = 1,
        end_at: int = 0,
    ) -> Dict[str, dict]:
        """
        Run each variant and return {name: results}.

        Args:
            start: Backtest start date
            end: Backtest end date
            variants: List of variant configs. If None, uses default or extended suite.
            extended: If True, use per-component ablation suite (9 variants).
            start_from: Start from variant N (1-indexed). Skips earlier variants.
            end_at: Stop after variant N (1-indexed). 0 = run all.

        Returns:
            Dict mapping variant name → backtest results dict
        """
        if variants is None:
            variants = self._extended_variants() if extended else self._default_variants()

        results = {}
        for i, variant in enumerate(variants, 1):
            name = variant.pop("name", f"variant_{i}")
            if i < start_from:
                logger.info(f"Ablation [{i}/{len(variants)}]: {name} — SKIPPED (start_from={start_from})")
                continue
            if end_at > 0 and i > end_at:
                logger.info(f"Ablation [{i}/{len(variants)}]: {name} — SKIPPED (end_at={end_at})")
                continue
            logger.info(f"Ablation [{i}/{len(variants)}]: {name}")
            print(f"\n{'='*60}")
            print(f"  ABLATION VARIANT {i}/{len(variants)}: {name}")
            print(f"{'='*60}")

            t0 = time.time()
            try:
                result = self._run_variant(start, end, variant)
                elapsed = time.time() - t0
                result["_elapsed_seconds"] = round(elapsed, 1)
                results[name] = result
                logger.info(f"  {name} complete in {elapsed:.0f}s")
            except Exception as e:
                logger.error(f"  {name} FAILED: {e}")
                results[name] = {"error": str(e)}

        return results

    def run_stress_tests(
        self,
        periods: Optional[Dict[str, tuple]] = None,
        mode: str = "dynamic",
        ml_mode: str = "predict",
    ) -> Dict[str, dict]:
        """
        Run the system across named stress periods.

        Args:
            periods: Dict of {name: (start, end)}. If None, uses defaults.
            mode: Backtester mode for all stress runs
            ml_mode: ML mode for all stress runs

        Returns:
            Dict mapping period name → backtest results dict
        """
        if periods is None:
            periods = STRESS_PERIODS

        results = {}
        total = len(periods)
        for i, (name, (start, end)) in enumerate(periods.items(), 1):
            logger.info(f"Stress test [{i}/{total}]: {name} ({start} → {end})")
            print(f"\n{'='*60}")
            print(f"  STRESS TEST {i}/{total}: {name} ({start} → {end})")
            print(f"{'='*60}")

            t0 = time.time()
            try:
                result = self._run_variant(start, end, {
                    "mode": mode,
                    "ml_mode": ml_mode,
                })
                elapsed = time.time() - t0
                result["_elapsed_seconds"] = round(elapsed, 1)
                results[name] = result
                logger.info(f"  {name} complete in {elapsed:.0f}s")
            except Exception as e:
                logger.error(f"  {name} FAILED: {e}")
                results[name] = {"error": str(e)}

        return results

    def compare(self, results: Dict[str, dict]) -> str:
        """
        Build a formatted comparison table from multiple backtest results.

        Args:
            results: Dict of {variant_name: backtest_results}

        Returns:
            Formatted string table
        """
        lines = []
        lines.append("")
        lines.append("=" * 90)
        lines.append("  ABLATION COMPARISON")
        lines.append("=" * 90)

        # Header
        lines.append(
            f"  {'Variant':<25s} {'Return':>8s} {'Sharpe':>7s} "
            f"{'Sortino':>8s} {'MaxDD':>7s} {'Trades':>7s} {'WinRate':>8s}"
        )
        lines.append("  " + "-" * 82)

        for name, res in results.items():
            if "error" in res:
                lines.append(f"  {name:<25s}  ERROR: {res['error'][:50]}")
                continue

            metrics = res.get("metrics", {})
            summary = res.get("summary", {})

            total_return = metrics.get("total_return", 0)
            sharpe = metrics.get("sharpe_ratio", 0)
            sortino = metrics.get("sortino_ratio", 0)
            max_dd = metrics.get("max_drawdown", 0)
            trades = summary.get("total_trades", 0)
            win_rate = summary.get("trade_win_rate", 0)

            lines.append(
                f"  {name:<25s} {total_return:>7.1f}% {sharpe:>7.2f} "
                f"{sortino:>8.2f} {max_dd:>6.1f}% {trades:>7d} {win_rate:>7.1f}%"
            )

        lines.append("=" * 90)

        # Delta analysis (compare variants to first result as baseline)
        names = [n for n in results if "error" not in results[n]]
        if len(names) >= 2:
            baseline_name = names[0]
            baseline = results[baseline_name]
            b_metrics = baseline.get("metrics", {})
            b_sharpe = b_metrics.get("sharpe_ratio", 0)
            b_return = b_metrics.get("total_return", 0)
            b_dd = b_metrics.get("max_drawdown", 0)

            lines.append("")
            lines.append(f"  DELTA vs {baseline_name}:")
            lines.append("  " + "-" * 82)

            for name in names[1:]:
                m = results[name].get("metrics", {})
                d_ret = m.get("total_return", 0) - b_return
                d_sharpe = m.get("sharpe_ratio", 0) - b_sharpe
                d_dd = m.get("max_drawdown", 0) - b_dd
                sign_ret = "+" if d_ret >= 0 else ""
                sign_sharpe = "+" if d_sharpe >= 0 else ""
                sign_dd = "+" if d_dd >= 0 else ""  # positive DD delta = worse
                lines.append(
                    f"  {name:<25s} "
                    f"Return: {sign_ret}{d_ret:.1f}%  "
                    f"Sharpe: {sign_sharpe}{d_sharpe:.2f}  "
                    f"MaxDD: {sign_dd}{d_dd:.1f}%"
                )

        lines.append("")
        return "\n".join(lines)

    def save_results(
        self,
        results: Dict[str, dict],
        prefix: str = "ablation",
    ) -> str:
        """Save results to results/ directory. Returns the file path."""
        output_dir = Path("results")
        output_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{ts}.json"
        filepath = output_dir / filename

        # Strip non-serializable data (equity_curve tuples, etc.)
        serializable = {}
        for name, res in results.items():
            if "error" in res:
                serializable[name] = res
                continue
            serializable[name] = {
                "metrics": res.get("metrics", {}),
                "summary": res.get("summary", {}),
                "strategy_breakdown": res.get("strategy_breakdown", {}),
                "underlying_breakdown": res.get("underlying_breakdown", {}),
                "regime_distribution": res.get("regime_distribution", {}),
                "gate_statistics": res.get("gate_statistics", {}),
                "_elapsed_seconds": res.get("_elapsed_seconds", 0),
            }

        with open(filepath, "w") as f:
            json.dump(serializable, f, indent=2, default=str)

        logger.info(f"Results saved to {filepath}")
        return str(filepath)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def run_cost_sweep(
        self,
        start: str = "2022-01-01",
        end: str = "2025-12-31",
        mode: str = "dynamic",
        ml_mode: str = "predict",
    ) -> Dict[str, dict]:
        """
        Run transaction cost sensitivity sweep.

        Tests commission × slippage matrix to find break-even cost level.
        """
        commissions = [0, 1.0, 5.0, 10.0, 15.0]  # per leg
        slippages = [0, 2.0, 5.0, 10.0]  # per leg

        results = {}
        total = len(commissions) * len(slippages)
        i = 0
        for comm in commissions:
            for slip in slippages:
                i += 1
                name = f"comm${comm:.0f}_slip${slip:.0f}"
                logger.info(f"Cost sweep [{i}/{total}]: {name}")
                print(f"\n{'='*60}")
                print(f"  COST SWEEP {i}/{total}: {name}")
                print(f"{'='*60}")

                t0 = time.time()
                try:
                    result = self._run_variant(start, end, {
                        "mode": mode,
                        "ml_mode": ml_mode,
                        "commission": comm,
                        "slippage": slip,
                    })
                    elapsed = time.time() - t0
                    result["_elapsed_seconds"] = round(elapsed, 1)
                    result["_cost_params"] = {"commission": comm, "slippage": slip}
                    results[name] = result
                    logger.info(f"  {name} complete in {elapsed:.0f}s")
                except Exception as e:
                    logger.error(f"  {name} FAILED: {e}")
                    results[name] = {"error": str(e)}

        return results

    def _run_variant(self, start: str, end: str, overrides: Dict) -> dict:
        """Run a single backtester variant with the given overrides."""
        from src.backtesting.local_backtester import LocalBacktester
        import src.backtesting.local_backtester as bt_module

        mode = overrides.get("mode", "dynamic")
        ml_mode = overrides.get("ml_mode", "predict")
        disable_components = overrides.get("disable_components", None)

        # Build ml_config if needed
        ml_config = None
        if mode == "ml":
            ml_config = {
                "universe_size": overrides.get("ml_universe_size", 50),
                "top_k": overrides.get("ml_top_k", 10),
            }

        # Transaction cost overrides (monkey-patch module constants)
        orig_commission = bt_module.COMMISSION_PER_LEG
        orig_slippage = bt_module.SLIPPAGE_PER_LEG
        try:
            if "commission" in overrides:
                bt_module.COMMISSION_PER_LEG = overrides["commission"]
            if "slippage" in overrides:
                bt_module.SLIPPAGE_PER_LEG = overrides["slippage"]
            # Cost multiplier (e.g., 2x or 5x existing costs)
            if "cost_mult" in overrides:
                bt_module.COMMISSION_PER_LEG = orig_commission * overrides["cost_mult"]
                bt_module.SLIPPAGE_PER_LEG = orig_slippage * overrides["cost_mult"]

            bt = LocalBacktester(
                start_date=start,
                end_date=end,
                initial_capital=self.initial_capital,
                mode=mode,
                ml_mode=ml_mode,
                ml_config=ml_config,
                disable_components=disable_components,
            )
            return bt.run()
        finally:
            # Restore original costs
            bt_module.COMMISSION_PER_LEG = orig_commission
            bt_module.SLIPPAGE_PER_LEG = orig_slippage

    def _default_variants(self) -> List[Dict]:
        """Default ablation suite: baseline, ML classifier, full ML, 2x costs."""
        return [
            {
                "name": "baseline_rule_based",
                "mode": "hardcoded",
                "ml_mode": "off",
            },
            {
                "name": "ml_entry_classifier",
                "mode": "hardcoded",
                "ml_mode": "predict",
            },
            {
                "name": "full_ml_ranker",
                "mode": "ml",
                "ml_mode": "predict",
            },
            {
                "name": "2x_transaction_costs",
                "mode": "hardcoded",
                "ml_mode": "off",
                "commission": 1.30,
                "slippage": 4.00,
            },
        ]

    def _extended_variants(self) -> List[Dict]:
        """
        Extended per-component ablation suite (9 variants).

        Each variant disables exactly one component to measure its marginal
        contribution via ΔSharpe, ΔReturn, ΔMaxDD, ΔTrades.
        """
        return [
            {
                "name": "baseline_full_v8",
                "mode": "dynamic",
                "ml_mode": "predict",
            },
            {
                "name": "no_ml_entry",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["ml_entry_classifier"],
            },
            {
                "name": "no_timing_gates",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["timing_orchestrator"],
            },
            {
                "name": "no_micro_gates",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["microstructure_gates"],
            },
            {
                "name": "no_gex_filters",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["gex_filters"],
            },
            {
                "name": "no_atr_exits",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["atr_trailing_stop"],
            },
            {
                "name": "no_dynamic_universe",
                "mode": "hardcoded",
                "ml_mode": "predict",
            },
            {
                "name": "2x_costs",
                "mode": "dynamic",
                "ml_mode": "predict",
                "cost_mult": 2.0,
            },
            {
                "name": "5x_costs",
                "mode": "dynamic",
                "ml_mode": "predict",
                "cost_mult": 5.0,
            },
        ]

    def _production_variants(self) -> List[Dict]:
        """
        Production pre-flight ablation (6 variants).

        Tests each component's marginal contribution to the system Sharpe.
        Components that don't add >0.2 Sharpe should be removed.
        """
        return [
            {
                "name": "baseline_v9",
                "mode": "dynamic",
                "ml_mode": "predict",
            },
            {
                "name": "no_ml_ranker",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["ml_entry_classifier"],
            },
            {
                "name": "fixed_stops",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["atr_trailing_stop"],
            },
            {
                "name": "no_sector_rotation",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["sector_rotation"],
            },
            {
                "name": "no_timing_gates",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["timing_orchestrator"],
            },
            {
                "name": "no_gex_filters",
                "mode": "dynamic",
                "ml_mode": "predict",
                "disable_components": ["gex_filters"],
            },
        ]

    # ------------------------------------------------------------------
    # Production criteria evaluation
    # ------------------------------------------------------------------

    def evaluate_ablation_criteria(
        self, results: Dict[str, dict], sharpe_threshold: float = 0.2
    ) -> Dict[str, dict]:
        """
        Evaluate which components add >sharpe_threshold Sharpe.

        Returns dict mapping component → {sharpe_delta, verdict: KEEP|REMOVE|DEFINITELY_REMOVE}
        """
        names = [n for n in results if "error" not in results[n]]
        if not names:
            return {}

        baseline_name = names[0]
        b_sharpe = results[baseline_name].get("metrics", {}).get("sharpe_ratio", 0)

        verdicts = {}
        component_map = {
            "no_ml_ranker": "ML Entry Classifier",
            "fixed_stops": "Adaptive ATR Stops",
            "no_sector_rotation": "Sector Rotation",
            "no_timing_gates": "Timing Gates (ADX/Squeeze/Flow)",
            "no_gex_filters": "GEX Integration",
        }

        for name in names[1:]:
            m = results[name].get("metrics", {})
            variant_sharpe = m.get("sharpe_ratio", 0)
            delta = b_sharpe - variant_sharpe  # positive = component helps

            if delta < 0:
                verdict = "DEFINITELY_REMOVE"
            elif delta < sharpe_threshold:
                verdict = "REMOVE"
            else:
                verdict = "KEEP"

            verdicts[name] = {
                "component": component_map.get(name, name),
                "baseline_sharpe": round(b_sharpe, 3),
                "variant_sharpe": round(variant_sharpe, 3),
                "sharpe_delta": round(delta, 3),
                "verdict": verdict,
            }

        return verdicts

    def evaluate_stress_criteria(self, results: Dict[str, dict]) -> Dict[str, any]:
        """
        Evaluate stress test results against production criteria.

        Returns:
            {
                "period_results": {...},
                "max_dd_any": float,
                "combined_sharpe": float,
                "max_trade_concentration": float,
                "go_live": bool,
                "hard_block": bool,
                "failures": [str]
            }
        """
        period_results = {}
        all_sharpes = []
        max_dd = 0.0
        max_concentration = 0.0
        failures = []

        for name, res in results.items():
            if "error" in res:
                failures.append(f"{name}: ERROR - {res['error']}")
                continue

            metrics = res.get("metrics", {})
            summary = res.get("summary", {})
            dd = abs(metrics.get("max_drawdown", 0))
            sharpe = metrics.get("sharpe_ratio", 0)
            trades = summary.get("total_trades", 0)

            period_results[name] = {
                "max_dd": round(dd, 2),
                "sharpe": round(sharpe, 3),
                "trades": trades,
                "total_return": round(metrics.get("total_return", 0), 2),
            }

            max_dd = max(max_dd, dd)
            # Only include periods with ≥5 trades in Sharpe calc (fewer is statistically meaningless)
            if trades >= 5:
                all_sharpes.append(sharpe)

        combined_sharpe = sum(all_sharpes) / len(all_sharpes) if all_sharpes else 0
        hard_block = max_dd > 40.0

        # Check criteria
        if max_dd > 30.0:
            failures.append(f"Max DD {max_dd:.1f}% > 30% threshold")
        if combined_sharpe < 0.5:
            failures.append(f"Combined Sharpe {combined_sharpe:.2f} < 0.5 threshold")
        if hard_block:
            failures.append(f"HARD BLOCK: Max DD {max_dd:.1f}% > 40% — DO NOT GO LIVE")

        return {
            "period_results": period_results,
            "max_dd_any": round(max_dd, 2),
            "combined_sharpe": round(combined_sharpe, 3),
            "go_live": len(failures) == 0,
            "hard_block": hard_block,
            "failures": failures,
        }

    def generate_ablation_report(
        self, results: Dict[str, dict], verdicts: Dict[str, dict]
    ) -> str:
        """Generate markdown report for ablation studies."""
        lines = ["# Ablation Study Report — Production Pre-Flight", ""]
        lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Results table
        lines.append("## Component Comparison")
        lines.append("")
        lines.append("| Variant | Return | Sharpe | Sortino | MaxDD | Trades | WinRate |")
        lines.append("|---------|-------:|-------:|--------:|------:|-------:|--------:|")

        for name, res in results.items():
            if "error" in res:
                lines.append(f"| {name} | ERROR | - | - | - | - | - |")
                continue
            m = res.get("metrics", {})
            s = res.get("summary", {})
            lines.append(
                f"| {name} | {m.get('total_return', 0):.1f}% "
                f"| {m.get('sharpe_ratio', 0):.2f} "
                f"| {m.get('sortino_ratio', 0):.2f} "
                f"| {m.get('max_drawdown', 0):.1f}% "
                f"| {s.get('total_trades', 0)} "
                f"| {s.get('trade_win_rate', 0):.1f}% |"
            )

        # Verdicts table
        lines.append("")
        lines.append("## Marginal Contribution (ΔSharpe)")
        lines.append("")
        lines.append("| Component | Baseline Sharpe | Without | ΔSharpe | Verdict |")
        lines.append("|-----------|----------------:|--------:|--------:|---------|")

        keep_list = []
        remove_list = []
        for name, v in verdicts.items():
            emoji = "KEEP" if v["verdict"] == "KEEP" else "**REMOVE**"
            lines.append(
                f"| {v['component']} "
                f"| {v['baseline_sharpe']:.2f} "
                f"| {v['variant_sharpe']:.2f} "
                f"| {v['sharpe_delta']:+.3f} "
                f"| {emoji} |"
            )
            if v["verdict"] == "KEEP":
                keep_list.append(v["component"])
            else:
                remove_list.append(v["component"])

        lines.append("")
        lines.append("## Recommendation")
        lines.append("")
        if keep_list:
            lines.append(f"**KEEP** (adds >0.2 Sharpe): {', '.join(keep_list)}")
        if remove_list:
            lines.append(f"**REMOVE** (adds <0.2 Sharpe): {', '.join(remove_list)}")
        if not remove_list:
            lines.append("All components contribute meaningfully. No removals recommended.")
        lines.append("")

        return "\n".join(lines)

    def generate_stress_report(
        self, results: Dict[str, dict], evaluation: Dict
    ) -> str:
        """Generate markdown report for stress tests."""
        lines = ["# Regime Stress Test Report — Production Pre-Flight", ""]
        lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        # Period results table
        lines.append("## Period-by-Period Results")
        lines.append("")
        lines.append("| Period | Return | Sharpe | MaxDD | Trades | DD Check |")
        lines.append("|--------|-------:|-------:|------:|-------:|----------|")

        for name, pr in evaluation["period_results"].items():
            dd_check = "PASS" if pr["max_dd"] <= 30 else "**FAIL**"
            if pr["max_dd"] > 40:
                dd_check = "**HARD BLOCK**"
            sharpe_note = f"{pr['sharpe']:.2f}"
            if pr["trades"] < 5:
                sharpe_note += " *"
            lines.append(
                f"| {name} "
                f"| {pr['total_return']:.1f}% "
                f"| {sharpe_note} "
                f"| {pr['max_dd']:.1f}% "
                f"| {pr['trades']} "
                f"| {dd_check} |"
            )

        lines.append("")
        lines.append("\\* Periods with <5 trades excluded from combined Sharpe (statistically meaningless)")

        # Summary
        lines.append("")
        lines.append("## Aggregate Criteria")
        lines.append("")
        lines.append(f"- **Max DD (any period):** {evaluation['max_dd_any']:.1f}% "
                      f"({'PASS' if evaluation['max_dd_any'] <= 30 else 'FAIL'} — threshold 30%)")
        lines.append(f"- **Combined Sharpe:** {evaluation['combined_sharpe']:.2f} "
                      f"({'PASS' if evaluation['combined_sharpe'] >= 0.5 else 'FAIL'} — threshold 0.5)")

        # Verdict
        lines.append("")
        if evaluation["hard_block"]:
            lines.append("## VERDICT: DO NOT GO LIVE")
            lines.append("")
            lines.append("Max drawdown exceeds 40% in at least one period.")
            lines.append("Add VIX>35 halt logic before proceeding to production.")
        elif evaluation["go_live"]:
            lines.append("## VERDICT: GO LIVE")
            lines.append("")
            lines.append("All stress test criteria passed.")
        else:
            lines.append("## VERDICT: CONDITIONAL — Fix Issues First")
            lines.append("")
            for f in evaluation["failures"]:
                lines.append(f"- {f}")

        lines.append("")
        return "\n".join(lines)
