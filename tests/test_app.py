"""Headless test of the Streamlit app with Yahoo Finance stubbed out."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

import portfolio.lookup as lookup  # noqa: E402
import portfolio.market as market  # noqa: E402


def fake_download_history(ticker, start, end=None, downloader=None):
    seed = abs(hash(ticker)) % 1000
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", "2016-06-30")
    base = 15.0 if ticker == market.VIX_TICKER else 500.0
    close = base * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(dates))))
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Adj Close": close}, index=dates)


def fake_search(query, max_results=10, indian_only=False, search_fn=None):
    return [lookup.TickerMatch("ITC.NS", "ITC Limited", "NSE", "EQUITY"), lookup.TickerMatch("ITC.BO", "ITC Limited", "BSE", "EQUITY")]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(market, "download_history", fake_download_history)
    monkeypatch.setattr(lookup, "search_tickers", fake_search)
    st.cache_data.clear()
    return AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=180)


def test_empty_state_renders(app):
    app.run()
    assert not app.exception
    assert any("Start with your holdings" in s.value for s in app.subheader)


def test_search_add_and_analytics(app):
    app.run()
    app.text_input[0].input("itc").run()
    assert app.selectbox[0].options[0].startswith("ITC.NS")
    next(b for b in app.button if b.label == "Add to portfolio").click().run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Current value" in labels and "Beta to NIFTY" in labels


def test_sample_portfolio_and_drl_agent_run(app):
    app.run()
    next(b for b in app.button if b.label == "Load sample").click().run()
    assert not app.exception
    assert len(app.dataframe) >= 2

    app.select_slider[0].set_value(2000)
    app.slider[0].set_value(1)
    next(b for b in app.button if b.label == "Run DRL agent").click().run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Suggested exposure now" in labels and "Years agent beat holding" in labels
