"""
Phase 0 Diagnostic Baseline — Trade Labels, Gate Audit, Dead Zone Analysis

Reads backtest_results.json and produces:
  1. Trade labels (WIN/LOSS/QUALITY classification) with per-trade features
  2. Gate rejection audit (which gates block the most, are rejections correct?)
  3. Dead zone identification (periods with no trading activity)
  4. Summary statistics for ML classifier training data assessment

Usage:
    python scripts/phase0_diagnostic.py
    python scripts/phase0_diagnostic.py --input results/history/some_run.json
"""

import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# =====================================================================
# 1. TRADE LABEL EXTRACTION
# =====================================================================

def extract_trade_labels(results: dict) -> pd.DataFrame:
    """
    Build a DataFrame of every closed trade with labels.

    Labels:
      - WIN: P&L > 0
      - LOSS: P&L <= 0
      - QUALITY_WIN: P&L > avg_win (strong winner)
      - QUALITY_LOSS: P&L < -avg_loss (large loser)
    """
    positions = results.get("closed_positions", [])
    if not positions:
        print("  No closed positions found!")
        return pd.DataFrame()

    df = pd.DataFrame(positions)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    df["pnl"] = df["pnl"].astype(float)
    df["entry_price"] = df["entry_price"].astype(float)
    df["holding_days"] = (df["exit_date"] - df["entry_date"]).dt.days

    # Basic labels
    df["label"] = np.where(df["pnl"] > 0, "WIN", "LOSS")

    # Quality thresholds (per-strategy)
    for strat in df["strategy"].unique():
        mask = df["strategy"] == strat
        wins = df.loc[mask & (df["pnl"] > 0), "pnl"]
        losses = df.loc[mask & (df["pnl"] <= 0), "pnl"]
        avg_win = wins.mean() if len(wins) > 0 else 0
        avg_loss = abs(losses.mean()) if len(losses) > 0 else 0

        df.loc[mask & (df["pnl"] > avg_win), "quality"] = "QUALITY_WIN"
        df.loc[mask & (df["pnl"] < -avg_loss), "quality"] = "QUALITY_LOSS"
        df.loc[mask & (df["pnl"] > 0) & (df["pnl"] <= avg_win), "quality"] = "WIN"
        df.loc[mask & (df["pnl"] <= 0) & (df["pnl"] >= -avg_loss), "quality"] = "LOSS"

    # P&L relative to entry cost
    df["pnl_pct"] = df["pnl"] / df["entry_price"].abs().clip(lower=1) * 100

    # Exit reason categories
    df["exit_category"] = df["exit_reason"].apply(categorize_exit)

    return df


def categorize_exit(reason: str) -> str:
    if "Profit target" in reason:
        return "PROFIT_TARGET"
    elif "Stop loss" in reason:
        return "STOP_LOSS"
    elif "DTE guard" in reason:
        return "DTE_GUARD"
    elif "End of backtest" in reason:
        return "END_OF_BACKTEST"
    elif "Trailing" in reason:
        return "TRAILING_STOP"
    else:
        return "OTHER"


def print_trade_labels(df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("  1. TRADE LABEL ANALYSIS")
    print("=" * 70)

    print(f"\n  Total closed positions: {len(df)}")

    # Per-strategy breakdown
    print(f"\n  {'Strategy':<25s} {'Trades':>6s} {'WR':>6s} {'AvgWin':>8s} {'AvgLoss':>8s} {'PF':>6s} {'TotalPnL':>10s}")
    print("  " + "-" * 71)
    for strat in sorted(df["strategy"].unique()):
        s = df[df["strategy"] == strat]
        wins = s[s["pnl"] > 0]
        losses = s[s["pnl"] <= 0]
        wr = len(wins) / len(s) * 100 if len(s) > 0 else 0
        avg_w = wins["pnl"].mean() if len(wins) > 0 else 0
        avg_l = losses["pnl"].mean() if len(losses) > 0 else 0
        pf = abs(wins["pnl"].sum() / losses["pnl"].sum()) if losses["pnl"].sum() != 0 else float("inf")
        print(f"  {strat:<25s} {len(s):>6d} {wr:>5.1f}% ${avg_w:>7.0f} ${avg_l:>7.0f} {pf:>5.2f} ${s['pnl'].sum():>9,.0f}")

    # Quality distribution
    print(f"\n  Quality Distribution:")
    for q in ["QUALITY_WIN", "WIN", "LOSS", "QUALITY_LOSS"]:
        count = len(df[df["quality"] == q])
        pct = count / len(df) * 100
        avg_pnl = df[df["quality"] == q]["pnl"].mean() if count > 0 else 0
        print(f"    {q:<15s}: {count:>5d} ({pct:>5.1f}%)  avg P&L: ${avg_pnl:>8,.0f}")

    # Exit category breakdown
    print(f"\n  Exit Reasons:")
    for cat in sorted(df["exit_category"].unique()):
        count = len(df[df["exit_category"] == cat])
        avg_pnl = df[df["exit_category"] == cat]["pnl"].mean()
        wr = len(df[(df["exit_category"] == cat) & (df["pnl"] > 0)]) / max(count, 1) * 100
        print(f"    {cat:<20s}: {count:>5d}  WR: {wr:>5.1f}%  avg P&L: ${avg_pnl:>8,.0f}")

    # Per-underlying with win rate
    print(f"\n  Per-Underlying:")
    print(f"  {'Underlying':<10s} {'Trades':>6s} {'WR':>6s} {'AvgPnL':>8s} {'TotalPnL':>10s} {'BigWin':>8s} {'BigLoss':>8s}")
    print("  " + "-" * 58)
    for und in sorted(df["underlying"].unique()):
        u = df[df["underlying"] == und]
        wr = len(u[u["pnl"] > 0]) / len(u) * 100
        print(f"  {und:<10s} {len(u):>6d} {wr:>5.1f}% ${u['pnl'].mean():>7.0f} ${u['pnl'].sum():>9,.0f} ${u['pnl'].max():>7,.0f} ${u['pnl'].min():>7,.0f}")


# =====================================================================
# 2. GATE REJECTION AUDIT
# =====================================================================

def audit_gates(results: dict):
    print("\n" + "=" * 70)
    print("  2. GATE REJECTION AUDIT")
    print("=" * 70)

    gates = results.get("gate_statistics", {})
    if not gates:
        print("  No gate statistics found!")
        return

    total_signals = 0
    total_passed = 0
    total_failed = 0
    rejection_by_type = defaultdict(int)

    print(f"\n  {'Strategy':<25s} {'Signals':>7s} {'Passed':>7s} {'Rate':>6s} {'TopBlocker':<30s} {'BlockCount':>10s}")
    print("  " + "-" * 85)

    for strat, stats in sorted(gates.items()):
        passed = stats["passed"]
        failed = stats["failed"]
        total = passed + failed
        total_signals += total
        total_passed += passed
        total_failed += failed
        rate = passed / total * 100 if total > 0 else 0

        # Find top blocker
        reasons = stats.get("reasons", {})
        if reasons:
            # Aggregate by category
            cats = defaultdict(int)
            for reason, count in reasons.items():
                if "Microstructure" in reason:
                    cats["Microstructure"] += count
                elif "Timing" in reason:
                    cats["Timing"] += count
                elif "Sector rank" in reason:
                    cats["Sector rank"] += count
                elif "Regime" in reason:
                    cats["Regime"] += count
                else:
                    cats[reason[:25]] += count

            top_cat = max(cats, key=cats.get)
            top_count = cats[top_cat]
        else:
            top_cat = "N/A"
            top_count = 0

        print(f"  {strat:<25s} {total:>7d} {passed:>7d} {rate:>5.1f}% {top_cat:<30s} {top_count:>10d}")

        for reason, count in reasons.items():
            if "Microstructure" in reason:
                rejection_by_type["Microstructure"] += count
            elif "Timing" in reason:
                rejection_by_type["Timing"] += count
            elif "Sector rank" in reason:
                rejection_by_type["Sector rank"] += count
            elif "Regime" in reason:
                rejection_by_type["Regime"] += count
            else:
                rejection_by_type[reason[:30]] += count

    print(f"\n  TOTALS: {total_signals:,} signals → {total_passed:,} passed ({total_passed/total_signals*100:.1f}%) / {total_failed:,} rejected")

    print(f"\n  Rejection Breakdown (across all strategies):")
    for reason, count in sorted(rejection_by_type.items(), key=lambda x: -x[1]):
        pct = count / total_failed * 100 if total_failed > 0 else 0
        print(f"    {reason:<30s}: {count:>5,d} ({pct:>5.1f}% of all rejections)")

    # Sector rank analysis
    sector_rejections = sum(v for k, v in rejection_by_type.items() if "Sector" in k)
    print(f"\n  Sector Rank Detail:")
    sector_reasons = defaultdict(int)
    for strat, stats in gates.items():
        for reason, count in stats.get("reasons", {}).items():
            if "Sector rank" in reason:
                sector_reasons[reason] += count

    for reason, count in sorted(sector_reasons.items(), key=lambda x: -x[1]):
        print(f"    {reason}: {count}")


# =====================================================================
# 3. DEAD ZONE ANALYSIS
# =====================================================================

def analyze_dead_zones(results: dict):
    print("\n" + "=" * 70)
    print("  3. DEAD ZONE ANALYSIS")
    print("=" * 70)

    daily = results.get("daily_metrics", [])
    if not daily:
        print("  No daily metrics found!")
        return

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Find consecutive days with 0 trades
    df["no_trade"] = df["trades_today"] == 0
    df["streak_id"] = (~df["no_trade"]).cumsum()

    # Only look at no-trade streaks
    no_trade_streaks = []
    for streak_id, group in df[df["no_trade"]].groupby("streak_id"):
        if len(group) >= 5:  # 5+ day idle = dead zone
            no_trade_streaks.append({
                "start": group["date"].iloc[0],
                "end": group["date"].iloc[-1],
                "days": len(group),
                "equity_start": group["equity"].iloc[0],
                "equity_end": group["equity"].iloc[-1],
                "equity_change": group["equity"].iloc[-1] - group["equity"].iloc[0],
                "regime_mode": group["regime"].mode().iloc[0] if len(group["regime"].mode()) > 0 else "Unknown",
                "avg_vix": group["vix"].mean(),
                "avg_confidence": group["confidence"].mean(),
            })

    if not no_trade_streaks:
        print("  No dead zones (5+ consecutive idle days) found!")
        return

    print(f"\n  Found {len(no_trade_streaks)} dead zones (5+ idle trading days):")
    print(f"\n  {'#':>3s} {'Start':>12s} {'End':>12s} {'Days':>5s} {'Equity':>10s} {'Change':>10s} {'Regime':>12s} {'VIX':>6s} {'Conf':>6s}")
    print("  " + "-" * 79)

    total_idle_days = 0
    total_equity_drag = 0
    for i, dz in enumerate(no_trade_streaks):
        total_idle_days += dz["days"]
        total_equity_drag += dz["equity_change"]
        print(
            f"  {i+1:>3d} "
            f"{dz['start'].strftime('%Y-%m-%d'):>12s} "
            f"{dz['end'].strftime('%Y-%m-%d'):>12s} "
            f"{dz['days']:>5d} "
            f"${dz['equity_start']:>9,.0f} "
            f"${dz['equity_change']:>+9,.0f} "
            f"{dz['regime_mode']:>12s} "
            f"{dz['avg_vix']:>5.1f} "
            f"{dz['avg_confidence']:>5.2f}"
        )

    print(f"\n  TOTAL: {total_idle_days} idle trading days across {len(no_trade_streaks)} dead zones")
    print(f"  Equity change during dead zones: ${total_equity_drag:+,.0f}")

    # What could theta collection have earned?
    # Conservative: $100-200/day on SPY iron condors
    est_theta_low = total_idle_days * 100
    est_theta_high = total_idle_days * 200
    print(f"  Estimated recoverable theta: ${est_theta_low:,.0f} – ${est_theta_high:,.0f}")

    # Monthly trading frequency
    print(f"\n  Monthly Trading Frequency:")
    df["month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("month").agg(
        trading_days=("date", "count"),
        trades=("trades_today", "sum"),
        idle_days=("no_trade", "sum"),
        avg_equity=("equity", "mean"),
    )

    low_months = monthly[monthly["trades"] < 20]
    if not low_months.empty:
        print(f"  Low-activity months (<20 trades):")
        for month, row in low_months.iterrows():
            print(f"    {month}: {int(row['trades'])} trades, {int(row['idle_days'])} idle days, equity ~${row['avg_equity']:,.0f}")


# =====================================================================
# 4. ML TRAINING DATA ASSESSMENT
# =====================================================================

def assess_ml_readiness(df: pd.DataFrame, results: dict):
    print("\n" + "=" * 70)
    print("  4. ML TRAINING DATA ASSESSMENT")
    print("=" * 70)

    print(f"\n  Total labeled trades: {len(df)}")
    print(f"  Win/Loss balance: {len(df[df['label'] == 'WIN'])} W / {len(df[df['label'] == 'LOSS'])} L ({len(df[df['label'] == 'WIN'])/len(df)*100:.1f}% / {len(df[df['label'] == 'LOSS'])/len(df)*100:.1f}%)")

    # Per-strategy sample count
    print(f"\n  Per-Strategy Sample Count (min ~100 for useful signal):")
    for strat in sorted(df["strategy"].unique()):
        n = len(df[df["strategy"] == strat])
        status = "OK" if n >= 100 else "LOW" if n >= 30 else "INSUFFICIENT"
        print(f"    {strat:<25s}: {n:>5d} trades  [{status}]")

    # Per-underlying sample count
    print(f"\n  Per-Underlying Sample Count:")
    for und in sorted(df["underlying"].unique()):
        n = len(df[df["underlying"] == und])
        print(f"    {und:<10s}: {n:>5d} trades")

    # Feature availability assessment
    print(f"\n  Feature Availability (from current backtest data):")
    available = [
        ("squeeze_active/level/bars/fire", "YES", "TTMSqueeze in timing signal"),
        ("squeeze_momentum/direction", "YES", "TTMSqueeze momentum"),
        ("regime + confidence", "YES", "From regime_history"),
        ("vix_level", "YES", "From daily_metrics"),
        ("adx + trend_direction", "YES", "From ADXVolumeFilter"),
        ("price_vs_20sma/50sma", "YES", "Computable from OHLCV"),
        ("realized_vol_10d/21d", "YES", "Computable from OHLCV"),
        ("iv_rank (proxy)", "PARTIAL", "RV percentile proxy, not ORATS"),
        ("volume_ratio", "YES", "From ADXVolumeFilter"),
        ("strategy_type + underlying", "YES", "From trade log"),
        ("dte + spread_width", "YES", "From trade log"),
        ("sector_rank", "YES", "From gate statistics"),
        ("portfolio_heat + positions", "YES", "From position tracker"),
        ("flow_directional_score", "NO", "Requires Unusual Whales"),
        ("dark_pool_ratio", "NO", "Requires Unusual Whales"),
        ("gamma_exposure (GEX)", "NO", "Requires SpotGamma"),
        ("vix_term_structure", "NO", "VIX3M not loaded"),
        ("put_call_ratio", "PARTIAL", "Approximate from chain data"),
    ]

    yes_count = sum(1 for _, s, _ in available if s == "YES")
    partial_count = sum(1 for _, s, _ in available if s == "PARTIAL")
    no_count = sum(1 for _, s, _ in available if s == "NO")
    print(f"    Available: {yes_count} YES, {partial_count} PARTIAL, {no_count} NO ({yes_count + partial_count}/{len(available)} usable)")
    for feat, status, note in available:
        marker = "+" if status == "YES" else "~" if status == "PARTIAL" else "-"
        print(f"    [{marker}] {feat:<35s} {note}")

    # Walk-forward fold sizes
    print(f"\n  Walk-Forward Validation (3-month folds):")
    df_sorted = df.sort_values("entry_date")
    min_date = df_sorted["entry_date"].min()
    max_date = df_sorted["entry_date"].max()
    total_months = (max_date.year - min_date.year) * 12 + (max_date.month - min_date.month)

    fold_start = min_date
    fold_num = 0
    while fold_start + pd.DateOffset(months=15) <= max_date:
        train_end = fold_start + pd.DateOffset(months=12)
        val_end = train_end + pd.DateOffset(months=3)
        train = df_sorted[(df_sorted["entry_date"] >= fold_start) & (df_sorted["entry_date"] < train_end)]
        val = df_sorted[(df_sorted["entry_date"] >= train_end) & (df_sorted["entry_date"] < val_end)]
        fold_num += 1
        print(f"    Fold {fold_num}: Train {fold_start.strftime('%Y-%m')}–{train_end.strftime('%Y-%m')} ({len(train)} trades) → Val {train_end.strftime('%Y-%m')}–{val_end.strftime('%Y-%m')} ({len(val)} trades)")
        fold_start += pd.DateOffset(months=3)

    # Regime coverage
    print(f"\n  Regime Coverage in Training Data:")
    for regime in sorted(df["regime"].unique()):
        n = len(df[df["regime"] == regime])
        wr = len(df[(df["regime"] == regime) & (df["pnl"] > 0)]) / max(n, 1) * 100
        print(f"    {regime:<15s}: {n:>5d} trades  WR: {wr:.1f}%")


# =====================================================================
# MAIN
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Phase 0 Diagnostic Baseline")
    parser.add_argument("--input", default="results/backtest_results.json", help="Backtest results JSON")
    args = parser.parse_args()

    print("=" * 70)
    print("  PHASE 0 DIAGNOSTIC BASELINE")
    print(f"  Input: {args.input}")
    print("=" * 70)

    results = load_results(args.input)

    # 1. Trade labels
    df = extract_trade_labels(results)
    if not df.empty:
        print_trade_labels(df)

    # 2. Gate audit
    audit_gates(results)

    # 3. Dead zones
    analyze_dead_zones(results)

    # 4. ML readiness
    if not df.empty:
        assess_ml_readiness(df, results)

    # Save labeled trades CSV for ML pipeline
    if not df.empty:
        output_csv = Path(args.input).parent / "trade_labels.csv"
        df.to_csv(output_csv, index=False)
        print(f"\n  Labeled trades saved to: {output_csv}")

    print(f"\n{'=' * 70}")
    print(f"  DIAGNOSTIC COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
