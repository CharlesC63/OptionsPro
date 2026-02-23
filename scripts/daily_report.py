"""
Daily Performance Report — Automated EOD Summary

Generates and sends a daily performance report via configured
notification channels (Slack, SMS, etc.).

Called from main.py EOD routine or standalone:
    python scripts/daily_report.py
"""

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


def generate_report() -> str:
    """Generate the daily performance report text."""
    now = datetime.now()
    lines = [
        f"OptionsPro Daily Report — {now.strftime('%Y-%m-%d %H:%M')}",
        "=" * 50,
    ]

    # Load state
    state = {}
    state_path = Path("data/state/live_state.json")
    if state_path.exists():
        try:
            with open(state_path) as f:
                state = json.load(f)
        except Exception:
            pass

    # Equity summary
    equity = state.get("equity", 0)
    peak = state.get("peak_equity", equity)
    initial = state.get("initial_capital", 100000)
    dd_pct = (peak - equity) / peak * 100 if peak > 0 else 0
    total_return = (equity - initial) / initial * 100 if initial > 0 else 0

    lines.append("")
    lines.append("PORTFOLIO")
    lines.append(f"  Equity:       ${equity:>12,.2f}")
    lines.append(f"  Peak:         ${peak:>12,.2f}")
    lines.append(f"  Return:       {total_return:>11.1f}%")
    lines.append(f"  Drawdown:     {dd_pct:>11.1f}%")

    # Open positions
    positions = state.get("positions", [])
    lines.append(f"  Open Posns:   {len(positions):>12d}")

    # Daily P&L (from database if available)
    try:
        from src.utils.database import TradingDatabase
        db = TradingDatabase()
        summary = db.get_performance_summary(days=1)
        daily_pnl = summary.get("total_pnl", 0)
        daily_trades = summary.get("total_trades", 0)
        daily_wr = summary.get("win_rate", 0)

        lines.append("")
        lines.append("TODAY")
        lines.append(f"  P&L:          ${daily_pnl:>12,.2f}")
        lines.append(f"  Trades:       {daily_trades:>12d}")
        lines.append(f"  Win Rate:     {daily_wr:>11.1f}%")
    except Exception:
        lines.append("")
        lines.append("TODAY: Database unavailable")

    # Regime
    regime = state.get("current_regime", "unknown")
    regime_conf = state.get("regime_confidence", 0)
    vix = state.get("vix", 0)
    lines.append("")
    lines.append("MARKET")
    lines.append(f"  Regime:       {regime} ({regime_conf:.0%} conf)")
    lines.append(f"  VIX:          {vix:.1f}")

    # Circuit breakers
    breakers = state.get("breakers", {})
    portfolio_halted = breakers.get("portfolio", {}).get("is_halted", False)
    disabled_strats = breakers.get("strategy", {}).get("disabled_strategies", {})
    crash_triggered = breakers.get("crash", {}).get("is_triggered", False)

    lines.append("")
    lines.append("BREAKERS")
    if portfolio_halted:
        lines.append("  Portfolio:    HALTED")
    elif crash_triggered:
        lines.append("  Crash:        TRIGGERED")
    elif disabled_strats:
        lines.append(f"  Strategies:   {len(disabled_strats)} disabled")
        for s, r in disabled_strats.items():
            lines.append(f"    - {s}: {r}")
    else:
        lines.append("  All OK")

    # Drift status
    drift = state.get("last_drift_check", {})
    if drift.get("should_retrain"):
        lines.append("")
        lines.append(f"DRIFT ALERT: {drift.get('retrain_reason', 'unknown')}")

    lines.append("")
    lines.append("=" * 50)
    return "\n".join(lines)


def send_report(report_text: str) -> None:
    """Send the report via configured notification channels."""
    try:
        from src.utils.notifications import NotificationManager
        nm = NotificationManager()
        nm.send_alert(
            title="OptionsPro Daily Report",
            message=report_text,
            severity="info",
        )
        logger.info("Daily report sent via NotificationManager")
    except Exception as e:
        logger.warning(f"Could not send via NotificationManager: {e}")

    # Always print to stdout as fallback
    print(report_text)

    # Save to file
    report_dir = Path("results/daily_reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"report_{datetime.now().strftime('%Y%m%d')}.txt"
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"Report saved to {report_path}")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = generate_report()
    send_report(report)


if __name__ == "__main__":
    main()
