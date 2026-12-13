"""PPO training and evaluation helpers shared by the walk-forward runner and the app.

These mirror ``train.py`` (same PPO hyperparameters and environment settings) but take the
starting capital as an argument, so consecutive test years can be chained into one curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.india_trading_env import IndiaMarketTradingEnv


@dataclass
class EnvConfig:
    """Environment settings used for both training and evaluation."""

    transaction_cost_pct: float = 0.001
    initial_capital: float = 100000.0
    reward_window: int = 20
    include_cash: bool = True
    risk_free_rate: float = 0.065
    use_indian_friction: bool = False
    cvar_alpha: float = 0.05
    cvar_lambda: float = 1.0

    def env_kwargs(self) -> dict[str, Any]:
        return {
            "transaction_cost_pct": self.transaction_cost_pct,
            "reward_window": self.reward_window,
            "include_cash": self.include_cash,
            "risk_free_rate": self.risk_free_rate,
            "use_indian_friction": self.use_indian_friction,
            "cvar_alpha": self.cvar_alpha,
            "cvar_lambda": self.cvar_lambda,
        }


@dataclass
class PPOConfig:
    """PPO hyperparameters (defaults match train.py)."""

    total_timesteps: int = 30000
    seed: int = 42
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01


@dataclass
class PolicyRun:
    """Result of running a trained policy over one period."""

    dates: list[pd.Timestamp]
    portfolio_values: list[float]
    portfolio_returns: list[float]
    risky_weights: list[float]
    turnover: list[float]
    next_weights: np.ndarray = field(default_factory=lambda: np.zeros(2))


def train_ppo(
    features: pd.DataFrame,
    prices: pd.DataFrame,
    env_config: EnvConfig | None = None,
    ppo_config: PPOConfig | None = None,
) -> PPO:
    """Trains a fresh PPO agent on one training window."""
    env_config = env_config or EnvConfig()
    ppo_config = ppo_config or PPOConfig()

    def make_env():
        return IndiaMarketTradingEnv(
            df_features=features,
            price_matrix=prices,
            initial_capital=env_config.initial_capital,
            **env_config.env_kwargs(),
        )

    env = DummyVecEnv([make_env])
    env.seed(ppo_config.seed)
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=ppo_config.learning_rate,
        n_steps=ppo_config.n_steps,
        batch_size=ppo_config.batch_size,
        n_epochs=ppo_config.n_epochs,
        gamma=ppo_config.gamma,
        gae_lambda=ppo_config.gae_lambda,
        clip_range=ppo_config.clip_range,
        ent_coef=ppo_config.ent_coef,
        verbose=0,
        seed=ppo_config.seed,
    )
    model.learn(total_timesteps=ppo_config.total_timesteps)
    return model


def run_policy(
    model: PPO,
    features: pd.DataFrame,
    prices: pd.DataFrame,
    initial_capital: float,
    env_config: EnvConfig | None = None,
) -> PolicyRun:
    """Runs a trained policy deterministically, without learning, starting from ``initial_capital``.

    ``next_weights`` is the allocation the policy would choose after the last row, i.e. the
    suggestion for the next trading day.
    """
    env_config = env_config or EnvConfig()
    env = IndiaMarketTradingEnv(
        df_features=features,
        price_matrix=prices,
        initial_capital=initial_capital,
        **env_config.env_kwargs(),
    )
    obs, _ = env.reset()
    dates = list(features.index)

    run = PolicyRun(
        dates=[dates[0]],
        portfolio_values=[env.portfolio_value],
        portfolio_returns=[0.0],
        risky_weights=[float(env.weights[0])],
        turnover=[0.0],
    )

    step_idx = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step_idx += 1
        run.dates.append(dates[min(step_idx, len(dates) - 1)])
        run.portfolio_values.append(float(info["portfolio_value"]))
        run.portfolio_returns.append(float(info["portfolio_return"]))
        run.risky_weights.append(float(env.weights[0]))
        run.turnover.append(float(info["turnover"]))

    action, _ = model.predict(obs, deterministic=True)
    run.next_weights = env._normalize_action(action)
    return run


def buy_and_hold(
    prices: pd.Series | pd.DataFrame,
    initial_capital: float,
    entry_cost_pct: float = 0.0,
) -> pd.Series:
    """Value of holding the asset from the first row, after an optional one-off entry cost."""
    series = prices.iloc[:, 0] if isinstance(prices, pd.DataFrame) else prices
    series = series.astype(float)
    return initial_capital * (1.0 - entry_cost_pct) * series / series.iloc[0]
