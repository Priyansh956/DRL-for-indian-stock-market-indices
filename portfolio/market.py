"""Price history downloads for user portfolios (Yahoo Finance via yfinance)."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import yfinance as yf

OHLC_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
NIFTY_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"

Downloader = Callable[..., pd.DataFrame]


def download_history(
    ticker: str,
    start: str,
    end: str | None = None,
    downloader: Downloader = yf.download,
) -> pd.DataFrame:
    """Downloads daily OHLC (unadjusted plus ``Adj Close``) for one ticker.

    Returns an empty frame if Yahoo has no data for it.
    """
    df = downloader(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLC_COLUMNS)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Adj Close" not in df.columns and "Close" in df.columns:
        df["Adj Close"] = df["Close"]
    df = df[[c for c in OHLC_COLUMNS if c in df.columns]].dropna(subset=["Adj Close"])
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    return df.sort_index()


def download_many(
    tickers: list[str],
    start: str,
    end: str | None = None,
    downloader: Downloader = yf.download,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Downloads several tickers one by one. Returns (histories, tickers_with_no_data)."""
    histories: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for t in tickers:
        try:
            df = download_history(t, start, end, downloader)
        except Exception:
            df = pd.DataFrame()
        if df.empty:
            missing.append(t)
        else:
            histories[t] = df
    return histories, missing
