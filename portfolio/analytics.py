"""Portfolio analytics for user holdings.

Historical portfolio values apply today's quantities to past prices ("if you had held the
current portfolio over the whole period"). Buy prices are only used for profit and loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from envs.metrics import calculate_performance_metrics

TRADING_DAYS = 252


@dataclass
class Holding:
    symbol: str
    quantity: float
    avg_price: float = 0.0
    name: str = ""


def price_panel(histories: dict[str, pd.DataFrame], column: str = "Adj Close") -> pd.DataFrame:
    """Aligns one price column across tickers on common dates.

    Gaps from exchange holiday mismatches are forward-filled; the panel starts on the first
    date where every ticker has a price (i.e. the most recent listing date).
    """
    if not histories:
        return pd.DataFrame()
    panel = pd.concat({t: df[column] for t, df in histories.items()}, axis=1).sort_index()
    return panel.ffill().dropna()


def portfolio_values(panel: pd.DataFrame, holdings: list[Holding]) -> pd.Series:
    qty = pd.Series({h.symbol: h.quantity for h in holdings})
    cols = [c for c in panel.columns if c in qty.index]
    return (panel[cols] * qty[cols]).sum(axis=1).rename("Portfolio")


def holdings_table(holdings: list[Holding], latest_prices: pd.Series) -> pd.DataFrame:
    rows = []
    for h in holdings:
        price = float(latest_prices.get(h.symbol, np.nan))
        value = price * h.quantity
        cost = h.avg_price * h.quantity if h.avg_price > 0 else np.nan
        rows.append(
            {
                "Symbol": h.symbol,
                "Name": h.name or h.symbol,
                "Quantity": h.quantity,
                "Avg buy price": h.avg_price if h.avg_price > 0 else np.nan,
                "Last price": price,
                "Value": value,
                "Invested": cost,
                "P&L": value - cost,
                "P&L %": (value / cost - 1) * 100 if cost and cost > 0 else np.nan,
            }
        )
    df = pd.DataFrame(rows)
    total = df["Value"].sum()
    df["Weight %"] = df["Value"] / total * 100 if total > 0 else np.nan
    return df


def cagr(values: pd.Series) -> float:
    years = (values.index[-1] - values.index[0]).days / 365.25
    if years <= 0 or values.iloc[0] <= 0:
        return 0.0
    return float(((values.iloc[-1] / values.iloc[0]) ** (1 / years) - 1) * 100)


def risk_metrics(values: pd.Series, benchmark: pd.Series | None = None, risk_free_rate: float = 0.0) -> dict[str, float]:
    """Return and risk statistics for a value series, optionally against a benchmark."""
    values = values.dropna()
    returns = values.pct_change().dropna()
    m = calculate_performance_metrics(values.to_numpy(), returns.to_numpy(), risk_free_rate=risk_free_rate)
    m["cagr_pct"] = cagr(values)
    m["annualized_vol_pct"] = float(returns.std() * np.sqrt(TRADING_DAYS) * 100)
    if benchmark is not None:
        b_ret = benchmark.pct_change()
        joined = pd.concat([returns, b_ret], axis=1, join="inner").dropna()
        if len(joined) > 20 and joined.iloc[:, 1].var() > 0:
            m["beta"] = float(joined.cov().iloc[0, 1] / joined.iloc[:, 1].var())
            m["correlation"] = float(joined.corr().iloc[0, 1])
    return m


def return_correlations(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.pct_change().dropna().corr()


def drawdown_pct(values: pd.Series) -> pd.Series:
    return (values / values.cummax() - 1) * 100
