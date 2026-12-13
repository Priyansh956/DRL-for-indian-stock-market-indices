import numpy as np
import pandas as pd
import pytest

from portfolio.analytics import Holding, holdings_table, portfolio_values, price_panel, risk_metrics
from portfolio.drl import portfolio_feature_frame, portfolio_ohlc
from portfolio.lookup import search_tickers
from portfolio.market import download_history, download_many

FAKE_QUOTES = [
    {"symbol": "RELIANCE.BO", "shortname": "RELIANCE INDS", "exchange": "BSE", "quoteType": "EQUITY"},
    {"symbol": "RELI", "shortname": "Reliance Global", "exchange": "NCM", "exchDisp": "NASDAQ", "quoteType": "EQUITY"},
    {"symbol": "RELIANCE.NS", "longname": "Reliance Industries Limited", "exchange": "NSI", "quoteType": "EQUITY"},
    {"symbol": "RELIANCE.NS", "longname": "duplicate", "exchange": "NSI", "quoteType": "EQUITY"},
    {"symbol": "RELFUT", "shortname": "Some future", "exchange": "NSI", "quoteType": "FUTURE"},
]


def fake_history(start="2015-01-01", end="2020-12-31", base=100.0, seed=0, adj_factor=1.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    close = base * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
    return pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Adj Close": close * adj_factor},
        index=dates,
    )


def test_search_prefers_nse_then_bse_and_drops_duplicates_and_derivatives():
    matches = search_tickers("reliance", search_fn=lambda q, n: FAKE_QUOTES)
    assert [m.symbol for m in matches] == ["RELIANCE.NS", "RELIANCE.BO", "RELI"]
    assert matches[0].exchange == "NSE" and matches[0].name == "Reliance Industries Limited"
    assert [m.symbol for m in search_tickers("reliance", indian_only=True, search_fn=lambda q, n: FAKE_QUOTES)] == ["RELIANCE.NS", "RELIANCE.BO"]


def test_search_handles_errors_empty_query_and_raw_symbols():
    def broken(q, n):
        raise ConnectionError("offline")

    assert search_tickers("   ", search_fn=broken) == []
    assert search_tickers("tcs", search_fn=broken) == []
    assert [m.symbol for m in search_tickers("tcs.ns", search_fn=broken)] == ["TCS.NS"]


def test_download_history_flattens_multiindex_and_handles_empty():
    def downloader(ticker, **kwargs):
        df = fake_history()
        df.columns = pd.MultiIndex.from_product([df.columns, [ticker]])
        return df

    df = download_history("TCS.NS", "2015-01-01", downloader=downloader)
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Adj Close"]

    histories, missing = download_many(["A.NS", "B.NS"], "2015-01-01", downloader=lambda t, **k: fake_history() if t == "A.NS" else pd.DataFrame())
    assert list(histories) == ["A.NS"] and missing == ["B.NS"]


def test_panel_starts_at_latest_listing_and_values_use_quantities():
    histories = {"A.NS": fake_history(seed=1), "B.NS": fake_history(start="2018-03-01", seed=2, base=50)}
    panel = price_panel(histories)
    assert panel.index[0] == pd.Timestamp("2018-03-01")
    holdings = [Holding("A.NS", 10, 90), Holding("B.NS", 4, 40)]
    values = portfolio_values(panel, holdings)
    assert values.iloc[-1] == pytest.approx(10 * panel["A.NS"].iloc[-1] + 4 * panel["B.NS"].iloc[-1])


def test_holdings_table_pnl_and_weights():
    latest = pd.Series({"A.NS": 120.0, "B.NS": 30.0})
    table = holdings_table([Holding("A.NS", 10, 100.0), Holding("B.NS", 20, 0.0)], latest)
    a, b = table.iloc[0], table.iloc[1]
    assert a["P&L"] == pytest.approx(200.0) and a["P&L %"] == pytest.approx(20.0)
    assert np.isnan(b["P&L"])  # no buy price given
    assert table["Weight %"].sum() == pytest.approx(100.0)
    assert a["Weight %"] == pytest.approx(1200 / 1800 * 100)


def test_risk_metrics_beta_of_benchmark_is_one():
    bench = fake_history(seed=3)["Adj Close"]
    m = risk_metrics(bench, benchmark=bench)
    assert m["beta"] == pytest.approx(1.0) and m["correlation"] == pytest.approx(1.0)
    doubled = bench.iloc[0] * (1 + 2 * bench.pct_change().fillna(0)).cumprod()
    assert risk_metrics(doubled, benchmark=bench)["beta"] == pytest.approx(2.0, rel=1e-6)
    assert {"cagr_pct", "annualized_vol_pct", "max_drawdown_pct", "annualized_sharpe", "cvar_pct"} <= set(m)


def test_portfolio_ohlc_uses_adjusted_scale_and_quantities():
    histories = {"A.NS": fake_history(seed=1, adj_factor=0.5), "B.NS": fake_history(seed=2, base=50)}
    holdings = [Holding("A.NS", 2, 0), Holding("B.NS", 3, 0)]
    ohlc = portfolio_ohlc(histories, holdings)
    d = ohlc.index[-1]
    a, b = histories["A.NS"].loc[d], histories["B.NS"].loc[d]
    assert ohlc.loc[d, "Adj Close"] == pytest.approx(2 * a["Adj Close"] + 3 * b["Adj Close"])
    assert ohlc.loc[d, "High"] == pytest.approx(2 * a["High"] * 0.5 + 3 * b["High"])
    assert (ohlc["High"] >= ohlc["Adj Close"]).all() and (ohlc["Low"] <= ohlc["Adj Close"]).all()


def test_portfolio_feature_frame_has_agent_features():
    histories = {"A.NS": fake_history(seed=1), "B.NS": fake_history(seed=2)}
    vix = fake_history(seed=9, base=15)
    feats = portfolio_feature_frame(histories, [Holding("A.NS", 1), Holding("B.NS", 1)], vix)
    assert {"RSI", "MACD", "MACD_Signal", "ATR", "Rolling_Vol", "VIX", "Adj Close"} <= set(feats.columns)
    assert not feats.isna().any().any()
