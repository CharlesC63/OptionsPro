"""
Ablation Runner — Controlled Multi-Variant Backtest Comparison

Orchestrates multiple LocalBacktester runs with systematic parameter
changes to measure the marginal value of each component (ML classifier,
full ML ranker, transaction costs).

Usage:
    python run_backtest.py --ablation              # 4 variant comparison
    python run_backtest.py --stress-test            # Regime stress periods
    python run_backtest.py --ablation --stress-test # Both
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# Named stress-test periods
STRESS_PERIODS = {
    "covid_crash": ("2020-01-01", "2020-06-30"),
    "bear_2022": ("2022-01-01", "2022-12-31"),
    "ai_rally_2023_24": ("2023-01-01", "2024-12-31"),
    "vix_spike_aug2024": ("2024-07-01", "2024-09-30"),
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
        start: str = "2024-01-01",
        end: str = "2025-12-31",
        variants: Optional[List[Dict]] = None,
    ) -> Dict[str, dict]:
        """
        Run each variant and return {name: results}.

        Args:
            start: Backtest start date
            end: Backtest end date
            variants: List of variant configs. If None, uses default ablation suite.

        Returns:
            Dict mapping variant name → backtest results dict
        """
        if variants is None:
            variants = self._default_variants()

        results = {}
        for i, variant in enumerate(variants, 1):
            name = variant.pop("name", f"variant_{i}")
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
        mode: str = "hardcoded",
        ml_mode: str = "off",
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

    def _run_variant(self, start: str, end: str, overrides: Dict) -> dict:
        """Run a single backtester variant with the given overrides."""
        from src.backtesting.local_backtester import LocalBacktester
        import src.backtesting.local_backtester as bt_module

        mode = overrides.get("mode", "hardcoded")
        ml_mode = overrides.get("ml_mode", "off")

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

            bt = LocalBacktester(
                start_date=start,
                end_date=end,
                initial_capital=self.initial_capital,
                mode=mode,
                ml_mode=ml_mode,
                ml_config=ml_config,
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
