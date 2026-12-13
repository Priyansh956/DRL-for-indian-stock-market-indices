"""Runs the walk-forward DRL agent on a user's portfolio.

The holdings are combined into one synthetic "portfolio index" (quantity-weighted sum of
dividend/split-adjusted prices). The agent then decides, exactly as for NIFTY 50, how much
to keep in that portfolio versus cash.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from data.data_preprocessing import FEATURE_COLUMNS, compute_technical_indicators
from portfolio.analytics import Holding
from walkforward.agent import EnvConfig, PPOConfig, run_policy
from walkforward.runner import ProgressCallback, WalkForwardResult, run_walk_forward

DEFAULT_NIFTY_MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "walk_forward"


def portfolio_ohlc(histories: dict[str, pd.DataFrame], holdings: list[Holding]) -> pd.DataFrame:
    """Builds High/Low/Adj Close for the portfolio as quantity-weighted sums.

    High and Low are put on the adjusted scale (times Adj Close / Close) before summing. The
    sum of the stocks' highs is an upper bound of the portfolio's true intraday high, so ATR
    is approximate; it is only used as a standardized feature.
    """
    qty = {h.symbol: h.quantity for h in holdings if h.symbol in histories}
    parts = {}
    for sym, q in qty.items():
        df = histories[sym]
        factor = (df["Adj Close"] / df["Close"]) if "Close" in df else 1.0
        parts[sym] = pd.DataFrame(
            {
                "High": df.get("High", df["Adj Close"]) * factor * q,
                "Low": df.get("Low", df["Adj Close"]) * factor * q,
                "Adj Close": df["Adj Close"] * q,
            }
        )
    wide = pd.concat(parts, axis=1).sort_index().ffill().dropna()
    return wide.T.groupby(level=1).sum().T[["High", "Low", "Adj Close"]]


def portfolio_feature_frame(histories: dict[str, pd.DataFrame], holdings: list[Holding], vix: pd.DataFrame) -> pd.DataFrame:
    ohlc = portfolio_ohlc(histories, holdings)
    ohlc["VIX"] = vix["Adj Close"].reindex(ohlc.index).ffill()
    return compute_technical_indicators(ohlc.dropna())


def run_portfolio_agent(
    feature_df: pd.DataFrame,
    timesteps: int = 10000,
    max_folds: int | None = 5,
    seed: int = 42,
    progress: ProgressCallback | None = None,
) -> WalkForwardResult:
    return run_walk_forward(
        feature_df,
        env_config=EnvConfig(),
        ppo_config=PPOConfig(total_timesteps=timesteps, seed=seed),
        max_folds=max_folds,
        progress=progress,
    )


def latest_nifty_model(models_dir: str | Path = DEFAULT_NIFTY_MODELS_DIR) -> tuple[Path, dict] | None:
    """Returns the most recent saved NIFTY walk-forward model and its normalization stats."""
    models_dir = Path(models_dir)
    zips = sorted(models_dir.glob("fold_*.zip"))
    if not zips:
        return None
    stats_path = zips[-1].with_suffix(".json")
    if not stats_path.exists():
        return None
    return zips[-1], json.loads(stats_path.read_text())


def nifty_signal(nifty_features: pd.DataFrame, models_dir: str | Path = DEFAULT_NIFTY_MODELS_DIR) -> dict | None:
    """Suggested NIFTY/cash split from the latest saved NIFTY walk-forward model.

    ``nifty_features`` is the raw indicator frame for NIFTY (``compute_technical_indicators``).
    The model is run from the start of its own test window to the latest date, so its current
    allocation state is realistic, and its next-day choice is returned.
    """
    found = latest_nifty_model(models_dir)
    if found is None:
        return None
    model_path, stats = found
    mean = pd.Series(stats["mean"])[FEATURE_COLUMNS]
    std = pd.Series(stats["std"])[FEATURE_COLUMNS]
    start = pd.Timestamp(stats["fold"]["test_start"])

    window = nifty_features[nifty_features.index >= start]
    if len(window) < 2:
        window = nifty_features.iloc[-60:]
    model = PPO.load(str(model_path), device="cpu")
    run = run_policy(model, (window[FEATURE_COLUMNS] - mean) / std, window[["Adj Close"]], initial_capital=100000.0)
    return {
        "risky": float(run.next_weights[0]),
        "cash": float(run.next_weights[-1]),
        "as_of": window.index[-1].date().isoformat(),
        "model": model_path.name,
        "trained_on": f"{stats['fold']['train_start'][:4]}-{int(stats['fold']['train_end'][:4]) - 1}",
    }
