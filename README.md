# NIFTY 50 DRL Trading Prototype

This repository is a research prototype for training a reinforcement-learning agent to allocate a simulated portfolio between the NIFTY 50 index and a cash proxy. It downloads historical index and India VIX data, builds technical features, trains a Proximal Policy Optimization (PPO) model, and evaluates it against a buy-and-hold NIFTY 50 baseline.

It also includes a walk-forward backtest (3 years of training, then 1 unseen test year, rolling forward a year at a time) and a Streamlit app where users can enter their own stock portfolio, see its analytics, and run the same agent on it.

This is a historical backtest, not a live trading system. It does not connect to a broker, place orders, or model all real-world trading effects. Its results are experimental and are not financial advice.

## What the model does

The current workflow is:

1. Download NIFTY 50 (`^NSEI`) and India VIX (`^INDIAVIX`) history from Yahoo Finance.
2. Calculate technical indicators and align the VIX series with index dates. Rows with missing values are removed.
3. Split the resulting rows chronologically into training and test periods. Fit feature normalization on the training period only, then apply those same statistics to the test period.
4. Train a PPO agent in a custom Gymnasium environment using the training period.
5. Run the trained policy deterministically on the later, held-out test period.
6. Compare portfolio results with a buy-and-hold NIFTY 50 baseline, print performance metrics, and save a plot.

By default, the data starts on `2018-01-01`, the split is at `2024-01-01`, and training runs for 30,000 timesteps. Yahoo Finance's `end` date is exclusive, so the default `2026-01-01` end date does not include observations dated on or after that day. Change `--end-date` when you want a later data window.

## Features and concepts

The policy receives six standardized features at each step:

| Feature | Brief explanation |
| --- | --- |
| RSI | Relative Strength Index; summarizes recent upward versus downward price movement. |
| MACD | Difference between 12-period and 26-period exponential moving averages; a momentum/trend indicator. |
| MACD signal | 9-period exponential moving average of MACD, commonly used to contextualize MACD changes. |
| ATR | Average True Range over 14 periods; estimates recent price movement/range. |
| Rolling volatility | Annualized standard deviation of 20-period log returns, using 250 trading days per year. |
| VIX | India VIX level, used as a market-volatility/sentiment input. |

The preprocessor also calculates log returns and 20-/50-period simple moving averages, but those are not currently included in the six policy inputs. Price data is kept separately to value the simulated portfolio.

### Reinforcement-learning terms in this project

- **Observation (state):** The six features for the current row, concatenated with the current portfolio allocation weights.
- **Action:** A vector of target portfolio weights. The environment clips negative values and normalizes positive values so allocations are non-negative and sum to one.
- **Cash proxy:** With `include_cash=True`, the environment adds a second asset whose price is always 1.0. It represents cash with zero modeled return—not an interest-bearing account.
- **Transition:** The environment applies the chosen allocation to the return from the current price row to the next price row.
- **Transaction cost and turnover:** A 0.1% cost is charged in the training/evaluation configuration according to the change in allocation weights. Turnover is the sum of absolute changes in weights.
- **Reward:** Before the 20-return window is filled, reward is the current net portfolio return. Thereafter, it is the mean divided by standard deviation of the recent returns (a rolling Sharpe-like reward), clipped to a bounded range. This is an approximation, not the annualized evaluation Sharpe ratio.
- **PPO:** Proximal Policy Optimization, an on-policy policy-gradient algorithm provided by Stable-Baselines3. The project uses an `MlpPolicy` (a multilayer perceptron) to map observations to allocation actions.
- **Train/test split:** Training uses dates strictly before the split date; evaluation uses dates on or after it. Feature mean and standard deviation are calculated only from the training portion to avoid using test-period statistics during training.
- **Baseline:** Buy-and-hold invests in the index over the same test window, with an initial transaction-cost adjustment.

The reported metrics are cumulative return, maximum drawdown, annualized Sharpe ratio, and annualized Sortino ratio. The plot compares portfolio values, drawdowns, and the agent's NIFTY-versus-cash allocation over the test dates.

## Repository layout

```text
data/
  data_preprocessing.py       Yahoo Finance / bundled CSV ingestion and feature engineering
  NSEI.csv, INDIAVIX.csv      Bundled NIFTY 50 and India VIX history (2007/2008 to Nov 2026)
envs/
  india_trading_env.py        Gymnasium portfolio simulation environment
  metrics.py                  Return and risk metric calculations
walkforward/
  folds.py                    Calendar-year walk-forward fold generator
  agent.py                    PPO training/evaluation helpers with configurable starting capital
  runner.py                   Walk-forward loop: per-fold training, chained out-of-sample curve
portfolio/
  lookup.py                   Company name to Yahoo ticker search (NSE first, then BSE)
  market.py                   Price downloads for user holdings
  analytics.py                Holdings P&L, risk metrics, correlations
  drl.py                      Runs the walk-forward agent on a user's portfolio
  charts.py                   Plotly figures for the app
train.py                      Single-split PPO training, evaluation, reporting, and plotting
walk_forward.py               Walk-forward backtest CLI
app.py                        Streamlit portfolio app
tests/                        Environment, data, walk-forward, portfolio and app tests
models/                       Saved model outputs (models/walk_forward/ holds one model per fold)
results/                      Evaluation outputs (results/walk_forward/ holds walk-forward results)
```

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the component relationships and runtime data flow.

## Requirements and installation

Python 3.12 is used in the repository's CI workflow. From the repository root, create a virtual environment, install the project dependencies, then install the development/test tools:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

If Python 3.12 is already the Python selected by your terminal, you can use `python` in place of `py -3.12` when creating the environment. The commands above use the virtual environment's interpreter directly, so activation is not required.

Yahoo Finance downloads need internet access. The data pipeline tests also download external market data; the environment tests do not.

## Run tests and lint

Run the synthetic-data environment tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_env.py -q
```

Run the data-pipeline tests (requires internet/Yahoo Finance availability):

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_data_pipeline.py -q
```

Run all tests and lint checks:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff check .
```

## Train and inspect outputs

For a short end-to-end smoke run, use a smaller timestep count and separate output directories to avoid overwriting the default model and plot:

```powershell
.\.venv\Scripts\python.exe train.py `
  --start-date 2018-01-01 `
  --end-date 2026-10-25 `
  --split-date 2024-01-01 `
  --timesteps 1024 `
  --models-dir models\local-smoke `
  --results-dir results\local-smoke
```

`--end-date` is exclusive. This example requests data up to but not including `2026-10-25`; choose an end date appropriate to your run. A short run verifies the workflow but is not evidence that the learned strategy is effective. The default is 30,000 timesteps.

The script prints the train/test date ranges, training progress, and a comparison of the agent and buy-and-hold metrics. On completion, inspect:

- `models\local-smoke\ppo_nifty.zip` — trained PPO model.
- `results\local-smoke\portfolio_performance.png` — out-of-sample comparison plot.

Use `--help` to see all available options:

```powershell
.\.venv\Scripts\python.exe train.py --help
```

## Walk-forward backtest

`train.py` uses one train/test split. `walk_forward.py` instead trains on 3 calendar years, tests on the next year, then moves both windows forward by one year:

| Fold | Train | Test |
| --- | --- | --- |
| 1 | 2008 (from 20 May) to 2010 | 2011 |
| 2 | 2009 to 2011 | 2012 |
| … | … | … |
| 15 | 2022 to 2024 | 2025 |
| 16 | 2023 to 2025 | 2026 (to 9 Nov) |

How it avoids look-ahead:

- Indicators are computed once over the whole history. They only use past values, so this does not leak, and it avoids repeating the 50-day warm-up in every fold.
- Feature mean and standard deviation are fitted on each fold's training years only, then applied to its test year.
- Each fold trains a new PPO model (same seed and hyperparameters as `train.py`).
- Each test year starts with the capital the previous one ended with. The test years are joined into one out-of-sample curve and compared with buy-and-hold NIFTY 50 over the same dates.
- Each test slice starts on the last training day, so the return from the last day of one year to the first day of the next is included.

Run it with the bundled CSVs (no internet needed):

```powershell
.\.venv\Scripts\python.exe walk_forward.py --list-folds          # show the folds only
.\.venv\Scripts\python.exe walk_forward.py                       # 16 folds x 30,000 timesteps
.\.venv\Scripts\python.exe walk_forward.py --timesteps 2000 --max-folds 2 `
  --output-dir results\wf-smoke --models-dir models\wf-smoke      # quick smoke run
```

Other options: `--train-years`, `--test-years`, `--step-years`, `--source yahoo` (download fresh data), `--indian-friction` (STT, stamp duty and GST cost model), `--seed`. Outputs:

- `results/walk_forward/fold_metrics.csv`: agent and buy-and-hold metrics for each test year.
- `results/walk_forward/equity_curve.csv`: the joined out-of-sample curve, the agent's NIFTY weight, and buy-and-hold.
- `results/walk_forward/summary.json`: metrics for the whole joined period, and the latest suggested allocation.
- `results/walk_forward/walk_forward_performance.png`: value, drawdown, and allocation plot.
- `models/walk_forward/fold_NN.zip` plus `fold_NN.json` (that fold's normalization statistics).

### Walk-forward results (bundled data, 30,000 timesteps per fold, seed 42)

The out-of-sample period runs from 31 Dec 2010 to 9 Nov 2026 and covers 16 test years.

| Metric | DRL agent | Buy and hold NIFTY 50 |
| --- | ---: | ---: |
| Cumulative return | 109.9% | 307.2% |
| CAGR | 4.8% | 9.3% |
| Maximum drawdown | 38.0% | 38.4% |
| Sharpe (annualized) | 0.46 | 0.64 |
| Sortino (annualized) | 0.64 | 0.89 |
| CVaR 95% (daily) | 1.85% | 2.35% |

The agent beat buy-and-hold in 5 of 16 test years: 2011, 2015, 2024, 2025 and 2026 to date. It lost less in falling years, but it was mostly in cash during strong years such as 2014 and 2017. It was mostly invested through the 2020 crash, so its maximum drawdown is about the same as the index's. Per-year numbers are in `results/walk_forward/fold_metrics.csv`. These results are a single seed and a fixed training budget, not evidence of an edge.

## Portfolio app

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The app opens in the browser and needs internet access for Yahoo Finance.

1. **Build your portfolio** in the sidebar. Type a company name, such as "HDFC Bank". The app searches Yahoo Finance (`yf.Search`) and lists NSE (`.NS`) matches first, then BSE (`.BO`). Pick a match and enter the quantity and, optionally, your average buy price. You can also edit the holdings table directly, load a sample portfolio, or import a CSV with `Symbol`, `Quantity` and optional `Avg buy price` columns.
2. **Analytics** shows current value, invested amount, and profit and loss. It also shows CAGR, volatility, maximum drawdown, Sharpe, Sortino and beta to NIFTY 50, plus growth and drawdown against NIFTY, allocation, return correlations, and per-stock risk. Historical values apply today's quantities to past adjusted prices, starting from the date when the most recently listed stock began trading.
3. **DRL agent** combines the holdings into one quantity-weighted price series and computes the same six features from it, with India VIX. It then runs the walk-forward agent with the choice "this portfolio versus cash". You choose how many recent test years to run and the training steps per fold. It shows the joined out-of-sample curve against holding the portfolio, a per-year table, and the suggested exposure for the next day. If the common history is shorter than one 3-year plus 1-year fold, the app shows the market-level signal from the latest saved NIFTY walk-forward model instead.
4. **Research** shows the NIFTY walk-forward results saved by `walk_forward.py`.

The portfolio's high and low prices are sums of the stocks' adjusted highs and lows, so ATR is an approximation. Like the rest of the project, the app is a research prototype, not investment advice.

## Current limitations

- The data source is Yahoo Finance; downloads can fail or change format when the remote service is unavailable. NIFTY 50 and India VIX history are bundled as CSVs for `walk_forward.py`; `train.py` and the app download live data.
- `get_processed_data()` standardizes over its entire data window. The training script instead uses `get_train_test_data()`, which fits normalization on training rows only; prefer that split-aware method for backtests.
- The action space is `Box(0, 1)`. PPO's Gaussian actions are clipped to it, so outputs usually sit exactly at 0 or 1, and allocations are mostly 0%, 100% or 50% (when both outputs saturate). In the walk-forward run, that covers about 92% of days. A softmax over unbounded actions would allow smoother allocations.
- The model sees a small indicator set, and there is no hyperparameter study. Walk-forward results depend on the seed and the number of training timesteps per fold.
- The portfolio app treats the whole portfolio as one asset. It decides how much to invest versus hold in cash, not how to weight individual stocks.
- Cash is modeled as a constant-price asset with zero return. Taxes, slippage beyond the configured proportional transaction cost, liquidity, dividends, and order execution are not modeled.
- Reported backtest results depend on the selected period, downloaded data, random seed, and training duration. Historical performance does not guarantee future performance.
