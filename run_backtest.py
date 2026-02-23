"""
OptionsPro Local Backtester — CLI Entry Point

Usage:
    python run_backtest.py                                    # Default 2022-2025, $100k
    python run_backtest.py --start 2023-01-01 --end 2025-12-31
    python run_backtest.py --capital 200000
    python run_backtest.py --download-only                    # Just cache data, don't run
    python run_backtest.py --mode ml                          # ML ranker overlay on hardcoded
    python run_backtest.py --ml-mode collect                  # Log ML features for training
    python run_backtest.py --ml-mode predict                  # Use trained ML classifier
    python run_backtest.py --ablation                         # Run 4-variant ablation suite (legacy)
    python run_backtest.py --ablation-extended                # Run 9-variant per-component ablation
    python run_backtest.py --stress-test                      # Run regime stress periods
    python run_backtest.py --cost-sweep                       # Run TC/slippage sensitivity sweep
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="OptionsPro Local Backtester")
    parser.add_argument("--start", default="2022-01-01", help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2025-12-31", help="Backtest end date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=100_000, help="Initial capital ($)")
    parser.add_argument("--mode", default="hardcoded", choices=["hardcoded", "dynamic", "ml", "walk_forward"],
                        help="Universe mode: hardcoded, dynamic, ml, walk_forward")
    parser.add_argument("--wf-test-months", type=int, default=6, help="Walk-forward: test window months")
    parser.add_argument("--wf-step-months", type=int, default=6, help="Walk-forward: step between windows")
    parser.add_argument("--wf-inner-mode", default="hardcoded", choices=["hardcoded", "ml"],
                        help="Walk-forward: strategy mode per fold")
    parser.add_argument("--ml-universe-size", type=int, default=50, help="ML mode: universe size")
    parser.add_argument("--ml-top-k", type=int, default=10, help="ML mode: top-K stocks per day")
    parser.add_argument("--ml-mode", default="off", choices=["off", "collect", "predict"],
                        help="ML mode: off (rule-based), collect (log features), predict (ML gates)")
    parser.add_argument("--download-only", action="store_true", help="Only download/cache data")
    parser.add_argument("--ablation", action="store_true", help="Run ablation suite (4 variants, legacy)")
    parser.add_argument("--ablation-extended", action="store_true", help="Run per-component ablation (9 variants)")
    parser.add_argument("--ablation-production", action="store_true", help="Run production pre-flight ablation (6 variants)")
    parser.add_argument("--stress-test", action="store_true", help="Run regime stress test periods")
    parser.add_argument("--cost-sweep", action="store_true", help="Run TC/slippage sensitivity sweep")
    parser.add_argument("--start-from", type=int, default=1, help="Start from variant N (1-indexed, for resuming ablation)")
    parser.add_argument("--end-at", type=int, default=0, help="Stop after variant N (1-indexed, 0=run all)")
    parser.add_argument("--output", default="results/backtest_results.json", help="Output file path")
    parser.add_argument("--label", default="", help="Label for this run (appended to timestamped filename)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger(__name__)

    if args.download_only:
        logger.info("Download-only mode: caching all historical data...")
        from src.backtesting.data_loader import BacktestDataLoader

        loader = BacktestDataLoader()
        loader.load_all(args.start, args.end)
        logger.info("Data download complete. Cached to data/cache/backtest/")
        return

    # Ablation suite, stress test, and/or cost sweep mode
    if args.ablation or args.ablation_extended or args.ablation_production or args.stress_test or args.cost_sweep:
        from src.backtesting.ablation_runner import AblationRunner

        runner = AblationRunner(initial_capital=args.capital)

        if args.ablation:
            logger.info(f"Running legacy ablation suite: {args.start} → {args.end}")
            ablation_results = runner.run_suite(start=args.start, end=args.end)
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation")
            logger.info(f"Ablation results saved to {path}")

        if args.ablation_extended:
            logger.info(f"Running extended per-component ablation: {args.start} → {args.end}")
            ablation_results = runner.run_suite(
                start=args.start, end=args.end, extended=True,
                start_from=args.start_from, end_at=args.end_at,
            )
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation_extended")
            logger.info(f"Extended ablation results saved to {path}")

        if args.ablation_production:
            logger.info(f"Running production pre-flight ablation: {args.start} → {args.end}")
            prod_variants = runner._production_variants()
            ablation_results = runner.run_suite(
                start=args.start, end=args.end, variants=prod_variants,
                start_from=args.start_from, end_at=args.end_at,
            )
            print(runner.compare(ablation_results))
            path = runner.save_results(ablation_results, prefix="ablation_production")

            # Evaluate criteria and generate report
            verdicts = runner.evaluate_ablation_criteria(ablation_results)
            report = runner.generate_ablation_report(ablation_results, verdicts)
            report_path = Path("results") / "ablation_production_report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w") as f:
                f.write(report)
            print(f"\n  Ablation report saved to {report_path}")

            # Print verdicts
            for name, v in verdicts.items():
                status = v["verdict"]
                print(f"  {v['component']}: ΔSharpe={v['sharpe_delta']:+.3f} → {status}")

        if args.stress_test:
            logger.info("Running stress test suite across regime periods")
            stress_results = runner.run_stress_tests()
            print(runner.compare(stress_results))
            path = runner.save_results(stress_results, prefix="stress")

            # Evaluate criteria and generate report
            evaluation = runner.evaluate_stress_criteria(stress_results)
            report = runner.generate_stress_report(stress_results, evaluation)
            report_path = Path("results") / "stress_test_report.md"
            report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w") as f:
                f.write(report)
            print(f"\n  Stress test report saved to {report_path}")

            if evaluation["hard_block"]:
                print("\n  *** HARD BLOCK: DO NOT GO LIVE ***")
                print("  Max drawdown exceeds 40%. Add VIX>35 halt logic first.")
            elif evaluation["go_live"]:
                print("\n  *** ALL STRESS TESTS PASSED — GO LIVE ***")
            else:
                print("\n  *** CONDITIONAL — Fix issues first ***")
                for f_msg in evaluation["failures"]:
                    print(f"    - {f_msg}")

        if args.cost_sweep:
            logger.info(f"Running TC/slippage sensitivity sweep: {args.start} → {args.end}")
            cost_results = runner.run_cost_sweep(start=args.start, end=args.end)
            print(runner.compare(cost_results))
            path = runner.save_results(cost_results, prefix="cost_sweep")
            logger.info(f"Cost sweep results saved to {path}")

        return

    # Walk-forward robustness mode
    if args.mode == "walk_forward":
        logger.info(
            f"Walk-forward robustness: {args.start} → {args.end}, "
            f"{args.wf_test_months}mo windows, inner={args.wf_inner_mode}"
        )
        from src.backtesting.walk_forward_robustness import WalkForwardRobustnessTester

        wf_ml_config = None
        if args.wf_inner_mode == "ml":
            wf_ml_config = {
                "universe_size": args.ml_universe_size,
                "top_k": args.ml_top_k,
            }

        tester = WalkForwardRobustnessTester({
            "test_months": args.wf_test_months,
            "step_months": args.wf_step_months,
            "inner_mode": args.wf_inner_mode,
            "initial_capital": args.capital,
            "ml_config": wf_ml_config,
        })
        report = tester.run(args.start, args.end)

        # Print report
        print(WalkForwardRobustnessTester.print_report(report))

        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = f"_{args.label}" if args.label else ""
        wf_name = f"walk_forward_{ts}_{args.wf_inner_mode}{label}.json"
        wf_path = output_path.parent / "history" / wf_name
        wf_path.parent.mkdir(parents=True, exist_ok=True)
        with open(wf_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Walk-forward results saved to {wf_path}")
        return

    logger.info(f"Starting backtest: {args.start} → {args.end}, ${args.capital:,.0f}")

    from src.backtesting.local_backtester import LocalBacktester

    # Build ML ranker config if mode == "ml"
    ml_config = None
    if args.mode == "ml":
        ml_config = {
            "universe_size": args.ml_universe_size,
            "top_k": args.ml_top_k,
        }

    bt = LocalBacktester(
        start_date=args.start,
        end_date=args.end,
        initial_capital=args.capital,
        mode=args.mode,
        ml_mode=args.ml_mode,
        ml_config=ml_config,
    )
    results = bt.run()

    # Print performance report
    print("\n" + results.get("report", "No report generated"))

    # Print summary
    summary = results.get("summary", {})
    if summary:
        print(f"\n  Initial Capital:      ${summary.get('initial_capital', 0):>12,.2f}")
        print(f"  Final Equity:         ${summary.get('final_equity', 0):>12,.2f}")
        print(f"  Total Trades:         {summary.get('total_trades', 0):>12d}")
        print(f"  Trade Win Rate:       {summary.get('trade_win_rate', 0):>11.1f}%")
        total_costs = summary.get('total_transaction_costs', 0)
        if total_costs > 0:
            print(f"  Transaction Costs:    ${total_costs:>12,.2f}")
            print(f"  Avg Cost/Trade:       ${summary.get('avg_cost_per_trade', 0):>12,.2f}")

    # Print strategy breakdown
    breakdown = results.get("strategy_breakdown", {})
    if breakdown:
        print("\n  STRATEGY BREAKDOWN")
        print("  " + "-" * 60)
        for name, stats in sorted(breakdown.items()):
            print(
                f"  {name:<25s} "
                f"Trades: {stats['trades']:>3d}  "
                f"Win: {stats['win_rate']:>5.1f}%  "
                f"P&L: ${stats['total_pnl']:>8,.0f}"
            )

    # Print per-underlying breakdown
    und_breakdown = results.get("underlying_breakdown", {})
    if und_breakdown:
        print("\n  PER-UNDERLYING BREAKDOWN")
        print("  " + "-" * 60)
        for und, stats in sorted(und_breakdown.items()):
            print(
                f"  {und:<10s} "
                f"Trades: {stats['trades']:>3d}  "
                f"Win: {stats['win_rate']:>5.1f}%  "
                f"P&L: ${stats['total_pnl']:>8,.0f}"
            )

    # Print regime distribution
    regime_dist = results.get("regime_distribution", {})
    if regime_dist:
        total_days = sum(regime_dist.values())
        print("\n  REGIME DISTRIBUTION")
        print("  " + "-" * 60)
        for regime, count in sorted(regime_dist.items()):
            pct = count / total_days * 100 if total_days > 0 else 0
            print(f"  {regime:<12s} {count:>4d} days  ({pct:>5.1f}%)")

    # Print ML breakdown (if ml mode)
    ml_breakdown = results.get("ml_breakdown")
    if ml_breakdown:
        print("\n  ML RANKER BREAKDOWN")
        print("  " + "-" * 60)
        print(f"  ML Trades:            {ml_breakdown.get('ml_trades', 0):>6d}")
        print(f"  ML Win Rate:          {ml_breakdown.get('ml_win_rate', 0):>5.1f}%")
        print(f"  ML P&L:               ${ml_breakdown.get('ml_pnl', 0):>10,.0f}")
        print(f"  Hardcoded Trades:     {ml_breakdown.get('hardcoded_trades', 0):>6d}")
        print(f"  Hardcoded P&L:        ${ml_breakdown.get('hardcoded_pnl', 0):>10,.0f}")
        print(f"  Training Folds:       {ml_breakdown.get('training_folds', 0):>6d}")
        first_ml = ml_breakdown.get('first_ml_trade_date', 'N/A')
        print(f"  First ML Trade:       {first_ml}")

    # Print gate statistics
    gates = results.get("gate_statistics", {})
    if gates:
        print("\n  GATE FILTER FUNNEL")
        print("  " + "-" * 60)
        for name, stats in sorted(gates.items()):
            total = stats["passed"] + stats["failed"]
            pass_rate = stats["passed"] / total * 100 if total > 0 else 0
            print(
                f"  {name:<25s} "
                f"Signals: {total:>5d}  "
                f"Passed: {stats['passed']:>4d}  "
                f"({pass_rate:>5.1f}%)"
            )

    # Save full results to JSON (latest)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Full results saved to {args.output}")

    # Save timestamped copy for run history
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    label = f"_{args.label}" if args.label else ""
    history_name = f"backtest_{ts}_{args.mode}{label}.json"
    history_path = output_path.parent / "history" / history_name
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Run history saved to {history_path}")


if __name__ == "__main__":
    main()
