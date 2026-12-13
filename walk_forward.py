"""Walk-forward backtest of the PPO agent on NIFTY 50 (3 years train, 1 year test, rolling).

Example:
    python walk_forward.py --timesteps 30000
    python walk_forward.py --timesteps 2000 --max-folds 2 --output-dir results/wf-smoke --models-dir models/wf-smoke
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data.data_preprocessing import DataPreprocessor, compute_technical_indicators, load_market_csv
from walkforward.agent import EnvConfig, PPOConfig
from walkforward.folds import Fold, generate_folds
from walkforward.runner import WalkForwardResult, run_walk_forward


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Walk-forward PPO backtest on NIFTY 50.")
    p.add_argument("--source", choices=["csv", "yahoo"], default="csv", help="Bundled CSVs (default, offline) or a fresh Yahoo Finance download.")
    p.add_argument("--start-date", type=str, default=None, help="Optional first date to use (YYYY-MM-DD).")
    p.add_argument("--end-date", type=str, default=None, help="Optional exclusive end date (YYYY-MM-DD).")
    p.add_argument("--train-years", type=int, default=3)
    p.add_argument("--test-years", type=int, default=1)
    p.add_argument("--step-years", type=int, default=1)
    p.add_argument("--max-folds", type=int, default=None, help="Only run the most recent N folds.")
    p.add_argument("--timesteps", type=int, default=30000, help="PPO timesteps per fold.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--indian-friction", action="store_true", help="Use STT/stamp duty/GST friction model instead of flat 0.1%.")
    p.add_argument("--models-dir", type=str, default="models/walk_forward")
    p.add_argument("--output-dir", type=str, default="results/walk_forward")
    p.add_argument("--list-folds", action="store_true", help="Print the folds and exit without training.")
    return p.parse_args()


def load_features(args: argparse.Namespace) -> pd.DataFrame:
    if args.source == "csv":
        raw = load_market_csv(start_date=args.start_date, end_date=args.end_date)
    else:
        pre = DataPreprocessor(start_date=args.start_date or "2007-09-17", end_date=args.end_date or pd.Timestamp.today().strftime("%Y-%m-%d"))
        raw = pre.fetch_data()
    return compute_technical_indicators(raw)


def print_progress(i: int, n: int, fold: Fold, stage: str) -> None:
    if stage == "training":
        print(f"[{i:>2}/{n}] {fold.label}: training on {fold.n_train} days...", flush=True)


def plot_result(result: WalkForwardResult, path: Path) -> None:
    eq = result.equity
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.5]})

    axes[0].plot(eq.index, eq["agent_value"], label="DRL agent (walk-forward, out-of-sample)", color="#1f77b4", linewidth=1.8)
    axes[0].plot(eq.index, eq["buy_hold_value"], label="Buy and hold NIFTY 50", color="#ff7f0e", linestyle="--", linewidth=1.5)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Portfolio value (₹, log scale)")
    axes[0].set_title("NIFTY 50 walk-forward evaluation (3y train / 1y test, rolling)", fontsize=13, fontweight="bold")

    for col, color, label in (("agent_value", "#1f77b4", "Agent"), ("buy_hold_value", "#ff7f0e", "Buy and hold")):
        dd = (eq[col] / eq[col].cummax() - 1) * 100
        axes[1].plot(eq.index, dd, color=color, linewidth=1.2, label=f"{label} drawdown")
    axes[1].set_ylabel("Drawdown (%)")

    axes[2].fill_between(eq.index, eq["risky_weight"], color="#2ca02c", alpha=0.6, step="post", label="NIFTY weight")
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("NIFTY weight")

    for fold in result.folds[1:]:
        for ax in axes:
            ax.axvline(fold.test_start, color="grey", linestyle=":", linewidth=0.7)
    for ax in axes:
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def print_report(result: WalkForwardResult) -> None:
    fm = result.fold_metrics
    print("\n" + "=" * 92)
    print("Per-fold out-of-sample results")
    print("=" * 92)
    print(f"{'Fold':<5}{'Train':<24}{'Test':<24}{'Agent ret %':>12}{'B&H ret %':>11}{'Agent MDD %':>12}{'Avg wt':>8}")
    for _, r in fm.iterrows():
        print(
            f"{r['fold']:<5}{r['train_start'] + ' → ' + r['train_end']:<24}{r['test_start'] + ' → ' + r['test_end']:<24}"
            f"{r['agent_cumulative_return_pct']:>12.2f}{r['buy_hold_cumulative_return_pct']:>11.2f}"
            f"{r['agent_max_drawdown_pct']:>12.2f}{r['avg_risky_weight']:>8.2f}"
        )

    s = result.summary
    print("\n" + "=" * 70)
    print(f"Stitched out-of-sample period: {s['period']['start']} → {s['period']['end']} ({s['period']['n_folds']} folds)")
    print("=" * 70)
    print(f"{'Metric':<28}{'DRL agent':>18}{'Buy and hold':>18}")
    labels = [
        ("Cumulative return (%)", "cumulative_return_pct"),
        ("CAGR (%)", "cagr_pct"),
        ("Max drawdown (%)", "max_drawdown_pct"),
        ("Sharpe (annualized)", "annualized_sharpe"),
        ("Sortino (annualized)", "annualized_sortino"),
        ("CVaR 95% (%)", "cvar_pct"),
    ]
    for label, key in labels:
        print(f"{label:<28}{s['agent'][key]:>18.2f}{s['buy_hold'][key]:>18.2f}")
    print(f"Agent beat buy-and-hold in {s['period']['agent_beat_buy_hold_folds']} of {s['period']['n_folds']} test years.")
    print(f"Latest suggested allocation: {result.next_weights[0]:.0%} NIFTY / {result.next_weights[-1]:.0%} cash")


def main() -> None:
    args = parse_args()
    features = load_features(args)
    print(f"Loaded {len(features)} usable trading days: {features.index[0].date()} → {features.index[-1].date()}")

    folds = generate_folds(features.index, args.train_years, args.test_years, args.step_years)
    if args.max_folds:
        folds = folds[-args.max_folds :]
    print(f"{len(folds)} folds:")
    for f in folds:
        print(f"  {f.index:>2}. {f.label}  ({f.n_train} train days, {f.n_test} test days)")
    if args.list_folds:
        return

    env_config = EnvConfig(use_indian_friction=args.indian_friction)
    ppo_config = PPOConfig(total_timesteps=args.timesteps, seed=args.seed)

    t0 = time.time()
    result = run_walk_forward(
        features,
        train_years=args.train_years,
        test_years=args.test_years,
        step_years=args.step_years,
        env_config=env_config,
        ppo_config=ppo_config,
        max_folds=args.max_folds,
        models_dir=args.models_dir,
        progress=print_progress,
    )
    print(f"Finished in {time.time() - t0:.0f}s")

    out = Path(args.output_dir)
    result.save(out)
    plot_result(result, out / "walk_forward_performance.png")
    print_report(result)
    print(f"\nSaved results to {out}/ and models to {args.models_dir}/")


if __name__ == "__main__":
    main()
