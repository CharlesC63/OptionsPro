"""
Phase 5 Results Analyzer — Consolidated Report Generator

Reads ablation, stress test, and cost sweep JSON outputs from results/
and generates a markdown report with:
  - Component contribution ranking (by ΔSharpe)
  - Stress test survival matrix
  - Cost sensitivity table
  - Break-even cost level estimate

Usage:
    python scripts/analyze_phase5_results.py
    python scripts/analyze_phase5_results.py --ablation results/ablation_extended_20260218_*.json
    python scripts/analyze_phase5_results.py --stress results/stress_*.json
    python scripts/analyze_phase5_results.py --cost results/cost_sweep_*.json
"""

import argparse
import glob
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def load_latest(prefix: str) -> dict:
    """Load the most recent results file matching prefix."""
    pattern = f"results/{prefix}_*.json"
    files = sorted(glob.glob(pattern))
    if not files:
        return {}
    latest = files[-1]
    logger.info(f"Loading {latest}")
    with open(latest) as f:
        return json.load(f)


def analyze_ablation(data: dict) -> str:
    """Generate component contribution ranking from ablation results."""
    if not data:
        return "No ablation data found.\n"

    lines = ["## Component Contribution Ranking (Ablation)\n"]

    # Find baseline
    baseline_key = None
    for k in data:
        if "baseline" in k.lower():
            baseline_key = k
            break

    if not baseline_key or "error" in data[baseline_key]:
        lines.append("**ERROR**: Baseline variant missing or failed.\n")
        return "\n".join(lines)

    b = data[baseline_key]
    b_m = b.get("metrics", {})
    b_sharpe = b_m.get("sharpe_ratio", 0)
    b_return = b_m.get("total_return", 0)
    b_dd = b_m.get("max_drawdown", 0)
    b_trades = b.get("summary", {}).get("total_trades", 0)

    lines.append(f"**Baseline ({baseline_key})**: Return {b_return:.1f}%, "
                 f"Sharpe {b_sharpe:.2f}, MaxDD {b_dd:.1f}%, "
                 f"Trades {b_trades}\n")

    # Compute deltas for each variant
    deltas = []
    for name, res in data.items():
        if name == baseline_key or "error" in res:
            continue
        m = res.get("metrics", {})
        s = res.get("summary", {})
        d_sharpe = m.get("sharpe_ratio", 0) - b_sharpe
        d_return = m.get("total_return", 0) - b_return
        d_dd = m.get("max_drawdown", 0) - b_dd
        d_trades = s.get("total_trades", 0) - b_trades
        deltas.append({
            "name": name,
            "sharpe": m.get("sharpe_ratio", 0),
            "return": m.get("total_return", 0),
            "maxdd": m.get("max_drawdown", 0),
            "trades": s.get("total_trades", 0),
            "d_sharpe": d_sharpe,
            "d_return": d_return,
            "d_dd": d_dd,
            "d_trades": d_trades,
        })

    # Sort by ΔSharpe (most negative = component contributes most)
    deltas.sort(key=lambda x: x["d_sharpe"])

    lines.append("| Variant | Sharpe | ΔSharpe | Return | ΔReturn | MaxDD | ΔMaxDD | Trades | ΔTrades |")
    lines.append("|---------|--------|---------|--------|---------|-------|--------|--------|---------|")

    for d in deltas:
        sign_s = "+" if d["d_sharpe"] >= 0 else ""
        sign_r = "+" if d["d_return"] >= 0 else ""
        sign_d = "+" if d["d_dd"] >= 0 else ""
        sign_t = "+" if d["d_trades"] >= 0 else ""
        lines.append(
            f"| {d['name']:<22s} | {d['sharpe']:.2f} | {sign_s}{d['d_sharpe']:.2f} | "
            f"{d['return']:.1f}% | {sign_r}{d['d_return']:.1f}% | "
            f"{d['maxdd']:.1f}% | {sign_d}{d['d_dd']:.1f}% | "
            f"{d['trades']} | {sign_t}{d['d_trades']} |"
        )

    lines.append("")

    # Rank by contribution (most negative ΔSharpe = most valuable component)
    lines.append("### Component Value Ranking (by Sharpe impact when removed)\n")
    for i, d in enumerate(deltas, 1):
        impact = "CRITICAL" if d["d_sharpe"] < -0.5 else "HIGH" if d["d_sharpe"] < -0.2 else "MODERATE" if d["d_sharpe"] < 0 else "NEGATIVE"
        lines.append(f"{i}. **{d['name']}**: ΔSharpe = {d['d_sharpe']:+.2f} ({impact})")

    lines.append("")
    return "\n".join(lines)


def analyze_stress(data: dict) -> str:
    """Generate stress test survival matrix."""
    if not data:
        return "No stress test data found.\n"

    lines = ["## Stress Test Survival Matrix\n"]

    lines.append("| Period | Return | Sharpe | MaxDD | Trades | WinRate | Status |")
    lines.append("|--------|--------|--------|-------|--------|---------|--------|")

    for name, res in data.items():
        if "error" in res:
            lines.append(f"| {name} | — | — | — | — | — | FAILED |")
            continue

        m = res.get("metrics", {})
        s = res.get("summary", {})
        ret = m.get("total_return", 0)
        sharpe = m.get("sharpe_ratio", 0)
        dd = m.get("max_drawdown", 0)
        trades = s.get("total_trades", 0)
        wr = s.get("trade_win_rate", 0)

        # Survival criteria: Sharpe > 0 AND MaxDD < 30%
        if sharpe > 1.0 and dd < 15:
            status = "STRONG"
        elif sharpe > 0 and dd < 25:
            status = "SURVIVED"
        elif sharpe > 0:
            status = "STRESSED"
        else:
            status = "FAILED"

        lines.append(
            f"| {name:<22s} | {ret:>6.1f}% | {sharpe:>5.2f} | "
            f"{dd:>5.1f}% | {trades:>4d} | {wr:>5.1f}% | {status} |"
        )

    lines.append("")

    # Strategy breakdown per period
    lines.append("### Per-Period Strategy Breakdown\n")
    for name, res in data.items():
        if "error" in res:
            continue
        breakdown = res.get("strategy_breakdown", {})
        if not breakdown:
            continue
        lines.append(f"**{name}**:")
        for strat, stats in sorted(breakdown.items()):
            lines.append(
                f"  - {strat}: {stats['trades']} trades, "
                f"{stats['win_rate']:.1f}% WR, ${stats['total_pnl']:,.0f}"
            )
        lines.append("")

    return "\n".join(lines)


def analyze_costs(data: dict) -> str:
    """Generate cost sensitivity table and break-even estimate."""
    if not data:
        return "No cost sweep data found.\n"

    lines = ["## Transaction Cost Sensitivity\n"]

    lines.append("| Commission | Slippage | Return | Sharpe | MaxDD | Trades | Profit Factor |")
    lines.append("|------------|----------|--------|--------|-------|--------|---------------|")

    # Sort by commission then slippage
    sorted_items = sorted(data.items(), key=lambda x: (
        x[1].get("_cost_params", {}).get("commission", 0),
        x[1].get("_cost_params", {}).get("slippage", 0),
    ))

    breakeven_found = False
    for name, res in sorted_items:
        if "error" in res:
            lines.append(f"| — | — | ERROR | — | — | — | — |")
            continue

        m = res.get("metrics", {})
        s = res.get("summary", {})
        cp = res.get("_cost_params", {})
        ret = m.get("total_return", 0)
        sharpe = m.get("sharpe_ratio", 0)
        dd = m.get("max_drawdown", 0)
        trades = s.get("total_trades", 0)
        pf = m.get("profit_factor", 0)
        comm = cp.get("commission", 0)
        slip = cp.get("slippage", 0)

        marker = ""
        if ret <= 0 and not breakeven_found:
            marker = " **BREAK-EVEN**"
            breakeven_found = True

        lines.append(
            f"| ${comm:.0f} | ${slip:.0f} | {ret:.1f}%{marker} | "
            f"{sharpe:.2f} | {dd:.1f}% | {trades} | {pf:.2f} |"
        )

    lines.append("")

    # Find approximate break-even
    prev_ret = None
    prev_cost = None
    for name, res in sorted_items:
        if "error" in res:
            continue
        m = res.get("metrics", {})
        cp = res.get("_cost_params", {})
        ret = m.get("total_return", 0)
        total_cost = cp.get("commission", 0) + cp.get("slippage", 0)

        if prev_ret is not None and prev_ret > 0 and ret <= 0:
            lines.append(
                f"**Break-even estimate**: Between ${prev_cost:.0f}/leg and "
                f"${total_cost:.0f}/leg total cost (commission + slippage).\n"
            )
            break
        prev_ret = ret
        prev_cost = total_cost

    if not breakeven_found:
        lines.append("**System remains profitable across all tested cost levels.**\n")

    return "\n".join(lines)


def generate_report(ablation: dict, stress: dict, costs: dict) -> str:
    """Generate consolidated Phase 5 report."""
    lines = [
        "# Phase 5: Validation Results",
        "",
        f"*Generated: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}*",
        "",
    ]

    lines.append(analyze_ablation(ablation))
    lines.append(analyze_stress(stress))
    lines.append(analyze_costs(costs))

    # Summary section
    lines.append("## Summary & Recommendations\n")

    # Auto-generate recommendations from data
    if ablation:
        baseline_key = next((k for k in ablation if "baseline" in k.lower()), None)
        if baseline_key and "error" not in ablation[baseline_key]:
            b_sharpe = ablation[baseline_key].get("metrics", {}).get("sharpe_ratio", 0)
            negative_components = []
            for name, res in ablation.items():
                if name == baseline_key or "error" in res:
                    continue
                d_sharpe = res.get("metrics", {}).get("sharpe_ratio", 0) - b_sharpe
                if d_sharpe > 0.1:
                    negative_components.append((name, d_sharpe))

            if negative_components:
                lines.append("**Components that HURT performance (consider removing):**")
                for name, ds in negative_components:
                    lines.append(f"  - {name}: removing it improves Sharpe by +{ds:.2f}")
                lines.append("")

    if stress:
        failed = [n for n, r in stress.items() if "error" not in r
                  and r.get("metrics", {}).get("sharpe_ratio", 0) <= 0]
        if failed:
            lines.append(f"**Stress test failures**: {', '.join(failed)}")
            lines.append("  → Consider regime-specific risk adjustments for these periods.\n")
        else:
            lines.append("**All stress periods survived** with positive Sharpe.\n")

    lines.append("---\n*Report generated by `scripts/analyze_phase5_results.py`*\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Phase 5 Results Analyzer")
    parser.add_argument("--ablation", help="Ablation results JSON file (or auto-detect latest)")
    parser.add_argument("--stress", help="Stress test results JSON file (or auto-detect latest)")
    parser.add_argument("--cost", help="Cost sweep results JSON file (or auto-detect latest)")
    parser.add_argument("--output", default="results/phase5_analysis.md", help="Output report path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load data (explicit path or auto-detect latest)
    if args.ablation:
        with open(args.ablation) as f:
            ablation = json.load(f)
    else:
        ablation = load_latest("ablation_extended")
        if not ablation:
            ablation = load_latest("ablation")

    if args.stress:
        with open(args.stress) as f:
            stress = json.load(f)
    else:
        stress = load_latest("stress")

    if args.cost:
        with open(args.cost) as f:
            costs = json.load(f)
    else:
        costs = load_latest("cost_sweep")

    if not any([ablation, stress, costs]):
        print("No Phase 5 results found in results/ directory.")
        print("Run backtests first:")
        print("  python run_backtest.py --ablation-extended")
        print("  python run_backtest.py --stress-test")
        print("  python run_backtest.py --cost-sweep")
        sys.exit(1)

    report = generate_report(ablation, stress, costs)

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(report)

    print(report)
    print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()
