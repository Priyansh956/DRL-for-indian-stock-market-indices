# Architecture

## Purpose and scope

The application is a single-process, historical reinforcement-learning backtest for a portfolio allocating between the NIFTY 50 index and a zero-return cash proxy. It is organized around a data-preparation module, a Gymnasium simulation environment, command-line scripts for a single-split run (`train.py`) and a walk-forward run (`walk_forward.py`), and a Streamlit app (`app.py`) that applies the same pipeline to a user's own stock portfolio.

It does not contain broker integration, order management, or a deployment service. The app downloads recent prices from Yahoo Finance on demand, but the app does not trade.

## Component map

```text
Yahoo Finance
    │
    ▼
DataPreprocessor (data/data_preprocessing.py)
    ├── downloads ^NSEI OHLC data and ^INDIAVIX
    ├── aligns VIX with index dates and drops missing rows
    ├── calculates technical indicators
    └── chronological split + train-only feature normalization
           │
           ├── train features + adjusted-close prices
           │         │
           │         ▼
           │   IndiaMarketTradingEnv (envs/india_trading_env.py)
           │         │  Gymnasium observations, actions, rewards
           │         ▼
           │   Stable-Baselines3 PPO (train.py)
           │
           └── test features + adjusted-close prices
                     │
                     ▼
               deterministic policy evaluation
                     │
                     ├── buy-and-hold comparison
                     ├── metrics (envs/metrics.py)
                     └── results/portfolio_performance.png

Trained policy ──► models/ppo_nifty.zip
```

## Modules

### `data/data_preprocessing.py`

`DataPreprocessor` is responsible for retrieving the two Yahoo Finance series, feature engineering, and preparing aligned inputs for the environment.

`fetch_data()` downloads NIFTY 50 (`^NSEI`) and India VIX (`^INDIAVIX`) for the configured date range. It flattens yfinance multi-index columns when present, adds VIX's adjusted close as the `VIX` column, and drops rows missing either series.

`compute_technical_indicators()` calculates:

- Log returns from adjusted close.
- Simple moving averages over 20 and 50 rows.
- RSI using a 14-row rolling average of gains and losses.
- MACD (12-period EMA minus 26-period EMA) and its 9-period EMA signal.
- ATR over 14 rows from high, low, and the previous adjusted close.
- Annualized rolling volatility from 20-row log-return standard deviation and a `sqrt(250)` factor.

Rows with missing indicator values are then dropped. The model's feature list is RSI, MACD, MACD signal, ATR, rolling volatility, and VIX; log returns and the simple moving averages are computed but are not policy inputs.

`get_train_test_data()` splits chronologically at the requested date: training indices are before the split and test indices are on/after it. Feature means and standard deviations are learned from training rows only and reused to normalize test rows. The return value is `((train_features, train_prices), (test_features, test_prices))`. Price frames contain adjusted close and retain their dates as the index.

`get_processed_data()` is a convenience API for one processed period. Unlike the split-aware method, it normalizes across the entire period, so it should not be used to produce train/test backtest inputs where leakage matters.

### `envs/india_trading_env.py`

`IndiaMarketTradingEnv` implements the Gymnasium environment consumed by PPO.

- **Observation:** Current feature row concatenated with current portfolio weights.
- **Action:** A continuous target allocation vector. Negative entries are clipped and non-zero actions are normalized to sum to one. Invalid or all-zero vectors use a safe fallback.
- **Assets:** With `include_cash=True` and one input price column, an interest-bearing cash column is added compounding at daily risk-free rate: $1.0 \times (1 + r_f/252)^t$ (default annual $r_f = 6.5\%$). The training script enables this, creating NIFTY and interest-bearing cash allocations.
- **Transition:** A step moves from the current price row to the next row, and the target allocation is applied to that next-period return.
- **Trading friction:** Supports standard percentage turnover cost and realistic asymmetric Indian market frictions (`calculate_indian_market_friction`): Securities Transaction Tax (STT, 0.1% on sell only), Stamp Duty (0.015% on buy only), Brokerage, Exchange & SEBI fees, and 18% GST on service charges.
- **Reward:** Direct optimization of terminal wealth penalized by full-period Conditional Value at Risk (CVaR / Expected Shortfall). In differential mode, step rewards telescope such that their cumulative sum over the episode identically equals terminal wealth return minus risk penalty $\lambda \times \text{CVaR}_\alpha(R_{1:T})$.
- **Episode:** Ends at the final available price row or if portfolio value reaches zero.

The environment starts with a 100% allocation to the first asset. This means the first transition from the default allocation to a new target can itself incur turnover/cost. The cash proxy models an interest-bearing risk-free asset compounding at 6.5% annually.

### `train.py`

The command-line entry point orchestrates the run:

1. Parse dates, PPO timesteps, seed, and output directories.
2. Build the split-aware training/test datasets.
3. Train PPO with a multilayer perceptron policy in a `DummyVecEnv`.
4. Save the model as `ppo_nifty.zip`.
5. Evaluate the learned policy deterministically over the held-out test rows.
6. Simulate a buy-and-hold NIFTY baseline on the same test period.
7. Print metrics and save a portfolio/drawdown/allocation figure.

The PPO configuration currently uses a learning rate of `3e-4`, 1,024 rollout steps, batch size 64, 10 epochs, `gamma=0.99`, `gae_lambda=0.95`, clipping range `0.2`, and entropy coefficient `0.01`.

Evaluation uses the trained policy's actions but does not update the policy. Train and test environments each start with the default 100,000 units of capital.

### `walkforward/`

- `folds.py`: `generate_folds()` turns trading dates into calendar-year folds (default 3 training years, 1 test year, step 1 year). All bounds are end-exclusive. A fold is kept if its training window has at least 75% of the expected trading days, so the first fold can start part-way through 2008. The last, partial test year must have at least 20 trading days.
- `agent.py`: `EnvConfig` and `PPOConfig` hold the same environment settings and PPO hyperparameters as `train.py`. `train_ppo()` trains one model. `run_policy()` runs a model deterministically from a given starting capital and returns the next-day allocation.
- `runner.py`: `prepare_fold_data()` slices a fold and fits normalization on its training rows only. The test slice is prefixed with the last training row, so the return from the last day of one year to the first day of the next is included. `run_walk_forward()` loops over the folds, passes each test year's ending capital into the next, and returns per-fold metrics, the joined equity curve, summary metrics and the latest allocation. It can save each fold's model with its normalization statistics.

```text
bundled CSVs / Yahoo ─► compute_technical_indicators (once, past values only)
                              │
                generate_folds ──► for each fold:
                              │      fit mean/std on train years
                              │      train fresh PPO on train years
                              │      run policy on test year (start = previous ending capital)
                              ▼
                 joined out-of-sample curve + per-fold metrics + buy-and-hold
```

### `portfolio/` and `app.py`

- `lookup.py`: `search_tickers()` wraps `yf.Search`. It keeps equities, ETFs, funds and indices, removes duplicates, and lists `.NS` before `.BO` before other listings.
- `market.py`: downloads OHLC and adjusted close for each ticker and reports tickers with no data.
- `analytics.py`: aligns adjusted closes from the most recent listing date onward, values the portfolio at today's quantities, and computes holdings P&L, weights, CAGR, volatility, the `metrics.py` measures, beta and correlation to NIFTY 50.
- `drl.py`: `portfolio_ohlc()` builds a quantity-weighted portfolio series. Highs and lows are put on the adjusted-price scale first. `portfolio_feature_frame()` adds India VIX and computes the agent's six features. `run_portfolio_agent()` runs the walk-forward loop on that series. `nifty_signal()` loads the latest saved NIFTY fold model and its normalization statistics to give a market-level allocation.
- `charts.py`: Plotly figures.
- `app.py`: the Streamlit interface. It has a sidebar portfolio builder and tabs for analytics, the DRL agent and research. Downloads and ticker searches are cached, and a finished agent run is kept in session state for the current holdings and settings.

### `envs/metrics.py`

This module computes cumulative return, maximum drawdown, annualized Sharpe ratio, annualized Sortino ratio, and Conditional Value at Risk (CVaR / Expected Shortfall). The risk-free rate defaults to zero and annualization uses 252 periods per year. The environment reward directly optimizes terminal wealth penalized by full-period CVaR, aligning training with evaluation.

## Runtime data and outputs

The default dates and output paths are set by `train.py` command-line arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `--start-date` | `2018-01-01` | Inclusive yfinance download start. |
| `--end-date` | `2026-01-01` | Exclusive yfinance download end. |
| `--split-date` | `2024-01-01` | First date assigned to the test period. |
| `--timesteps` | `30000` | PPO learning timesteps. |
| `--seed` | `42` | PPO/environment seed. |
| `--models-dir` | `models` | Directory for the saved PPO model. |
| `--results-dir` | `results` | Directory for the evaluation plot. |

The expected outputs are `<models-dir>/ppo_nifty.zip` and `<results-dir>/portfolio_performance.png`. Output directories are created if missing.

`walk_forward.py` writes `results/walk_forward/` (fold metrics, equity curve, summary and plot) and `models/walk_forward/fold_NN.zip` with `fold_NN.json`; see the README for its options.

`train.py` and the app require network access to Yahoo Finance; `walk_forward.py` reads the bundled CSVs by default. The environment itself consumes in-memory feature and price arrays and is tested separately with synthetic data.

## Testing and local execution

The repository CI uses Python 3.12, installs `requirements.txt` and `requirements-dev.txt`, installs the package in editable mode, runs Ruff, then runs pytest. The walk-forward, portfolio and app tests use synthetic data and stubbed Yahoo Finance calls, so they run offline; `tests/test_data_pipeline.py` still needs network access.

For setup and copy-paste run commands, including a short smoke run, see [README.md](./README.md).
