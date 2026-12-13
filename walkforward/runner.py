"""Walk-forward training and evaluation.

For every fold a fresh PPO agent is trained on the training window, with feature
normalization fitted on that window only, and then run on the following test window.
Test windows are chained: each one starts with the capital the previous one ended with,
which gives a single out-of-sample equity curve.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_preprocessing import FEATURE_COLUMNS
from envs.metrics import calculate_performance_metrics
from walkforward.agent import EnvConfig, PPOConfig, buy_and_hold, run_policy, train_ppo
from walkforward.folds import Fold, generate_folds

PRICE_COLUMN = "Adj Close"
ProgressCallback = Callable[[int, int, Fold, str], None]


@dataclass
class FoldData:
    train_features: pd.DataFrame
    train_prices: pd.DataFrame
    test_features: pd.DataFrame
    test_prices: pd.DataFrame
    norm_mean: pd.Series
    norm_std: pd.Series


@dataclass
class WalkForwardResult:
    folds: list[Fold]
    fold_metrics: pd.DataFrame
    equity: pd.DataFrame
    summary: dict[str, dict[str, float]]
    next_weights: np.ndarray
    models: list = field(default_factory=list)

    def save(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.fold_metrics.to_csv(out / "fold_metrics.csv", index=False)
        self.equity.to_csv(out / "equity_curve.csv", index_label="Date")
        payload = {
            "summary": self.summary,
            "next_weights": {"risky": float(self.next_weights[0]), "cash": float(self.next_weights[-1])},
            "folds": [f.to_dict() for f in self.folds],
        }
        (out / "summary.json").write_text(json.dumps(payload, indent=2))


def prepare_fold_data(feature_df: pd.DataFrame, fold: Fold, feature_columns: list[str] | None = None) -> FoldData:
    """Slices one fold and standardizes features with statistics from its training rows only.

    The test slice is prefixed with the last training row. That row is only the starting
    point: the policy sees that day's (already known) features and its first allocation is
    applied to the first test-day return, so the return across the year boundary is not lost.
    """
    cols = feature_columns or FEATURE_COLUMNS
    idx = feature_df.index
    train_mask = (idx >= fold.train_start) & (idx < fold.train_end)
    test_mask = (idx >= fold.test_start) & (idx < fold.test_end)

    train_rows = feature_df.loc[train_mask]
    if train_rows.empty or not test_mask.any():
        raise ValueError(f"Fold {fold.index} has an empty train or test window")

    anchor_pos = int(np.flatnonzero(test_mask)[0]) - 1
    test_rows = feature_df.iloc[anchor_pos:][feature_df.index[anchor_pos:] < fold.test_end]

    mean = train_rows[cols].mean()
    std = train_rows[cols].std() + 1e-8

    return FoldData(
        train_features=(train_rows[cols] - mean) / std,
        train_prices=train_rows[[PRICE_COLUMN]],
        test_features=(test_rows[cols] - mean) / std,
        test_prices=test_rows[[PRICE_COLUMN]],
        norm_mean=mean,
        norm_std=std,
    )


def _metrics_row(prefix: str, values: np.ndarray) -> dict[str, float]:
    returns = values[1:] / values[:-1] - 1.0
    m = calculate_performance_metrics(portfolio_values=values, returns=returns)
    return {f"{prefix}_{k}": v for k, v in m.items()}


def run_walk_forward(
    feature_df: pd.DataFrame,
    train_years: int = 3,
    test_years: int = 1,
    step_years: int = 1,
    env_config: EnvConfig | None = None,
    ppo_config: PPOConfig | None = None,
    max_folds: int | None = None,
    models_dir: str | Path | None = None,
    progress: ProgressCallback | None = None,
    keep_models: bool = False,
) -> WalkForwardResult:
    """Runs the full walk-forward loop over a frame of indicators and prices.

    Args:
        feature_df: Output of ``compute_technical_indicators`` (raw, not normalized), with
            the feature columns and ``Adj Close``.
        max_folds: If set, only the most recent ``max_folds`` folds are run (faster for the app).
        models_dir: If set, each fold's model and normalization statistics are saved there.
        progress: Optional callback ``(fold_number, n_folds, fold, stage)``.
    """
    env_config = env_config or EnvConfig()
    ppo_config = ppo_config or PPOConfig()

    folds = generate_folds(feature_df.index, train_years=train_years, test_years=test_years, step_years=step_years)
    if max_folds is not None and max_folds > 0:
        folds = folds[-max_folds:]
    if not folds:
        raise ValueError(
            f"Not enough history for one {train_years}+{test_years} year fold "
            f"({len(feature_df)} usable rows from {feature_df.index[0].date()} to {feature_df.index[-1].date()})."
        )

    if models_dir is not None:
        Path(models_dir).mkdir(parents=True, exist_ok=True)

    capital = env_config.initial_capital
    equity_parts: list[pd.DataFrame] = []
    rows: list[dict] = []
    models = []
    next_weights = np.array([1.0, 0.0])

    for i, fold in enumerate(folds, start=1):
        data = prepare_fold_data(feature_df, fold)

        if progress:
            progress(i, len(folds), fold, "training")
        model = train_ppo(data.train_features, data.train_prices, env_config, ppo_config)

        if progress:
            progress(i, len(folds), fold, "testing")
        run = run_policy(model, data.test_features, data.test_prices, initial_capital=capital, env_config=env_config)
        next_weights = run.next_weights

        part = pd.DataFrame(
            {
                "agent_value": run.portfolio_values,
                "risky_weight": run.risky_weights,
                "turnover": run.turnover,
                "fold": fold.index,
            },
            index=pd.DatetimeIndex(run.dates, name="Date"),
        )
        if equity_parts:
            part = part.iloc[1:]  # first row is the previous fold's last day
        equity_parts.append(part)

        agent_vals = np.asarray(run.portfolio_values, dtype=float)
        bh_vals = buy_and_hold(data.test_prices, initial_capital=1.0).to_numpy()
        row = {
            "fold": fold.index,
            "train_start": fold.train_start.date().isoformat(),
            "train_end": (fold.train_end - pd.Timedelta(days=1)).date().isoformat(),
            "test_start": fold.test_start.date().isoformat(),
            "test_end": data.test_prices.index[-1].date().isoformat(),
            "n_train": fold.n_train,
            "n_test": fold.n_test,
            "avg_risky_weight": float(np.mean(run.risky_weights[1:])) if len(run.risky_weights) > 1 else float("nan"),
            "total_turnover": float(np.sum(run.turnover)),
        }
        row.update(_metrics_row("agent", agent_vals))
        row.update(_metrics_row("buy_hold", bh_vals))
        rows.append(row)

        capital = float(agent_vals[-1])

        if models_dir is not None:
            stem = Path(models_dir) / f"fold_{fold.index:02d}"
            model.save(str(stem))
            stats = {"mean": data.norm_mean.to_dict(), "std": data.norm_std.to_dict(), "fold": fold.to_dict()}
            stem.with_suffix(".json").write_text(json.dumps(stats, indent=2))
        if keep_models:
            models.append(model)

    equity = pd.concat(equity_parts)
    prices = feature_df.loc[equity.index, PRICE_COLUMN]
    equity["buy_hold_value"] = buy_and_hold(prices, env_config.initial_capital, entry_cost_pct=env_config.transaction_cost_pct)

    summary = {
        "agent": _metrics_row("x", equity["agent_value"].to_numpy()),
        "buy_hold": _metrics_row("x", equity["buy_hold_value"].to_numpy()),
    }
    summary = {k: {m[2:]: v for m, v in d.items()} for k, d in summary.items()}
    for key, col in (("agent", "agent_value"), ("buy_hold", "buy_hold_value")):
        years = (equity.index[-1] - equity.index[0]).days / 365.25
        summary[key]["cagr_pct"] = float(((equity[col].iloc[-1] / equity[col].iloc[0]) ** (1 / years) - 1) * 100) if years > 0 else 0.0
    summary["period"] = {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "n_folds": len(folds),
        "agent_beat_buy_hold_folds": int(sum(r["agent_cumulative_return_pct"] > r["buy_hold_cumulative_return_pct"] for r in rows)),
    }

    return WalkForwardResult(
        folds=folds,
        fold_metrics=pd.DataFrame(rows),
        equity=equity,
        summary=summary,
        next_weights=next_weights,
        models=models,
    )
