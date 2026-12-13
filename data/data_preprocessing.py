from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX_CSV = DATA_DIR / "NSEI.csv"
DEFAULT_VIX_CSV = DATA_DIR / "INDIAVIX.csv"

FEATURE_COLUMNS = ["RSI", "MACD", "MACD_Signal", "ATR", "Rolling_Vol", "VIX"]


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes momentum, trend, and volatility indicators (RSI, MACD, ATR, rolling volatility).

    Every indicator only looks backward in time, so computing it once over a long history and
    slicing afterwards does not leak future information into earlier rows.
    Expects ``Adj Close``, ``High`` and ``Low`` columns; rows with NaNs from warm-up are dropped.
    """
    data = df.copy()

    # 1. Log Returns
    data["Log_Return"] = np.log(data["Adj Close"] / data["Adj Close"].shift(1))

    # 2. Moving Averages (Trend)
    data["SMA_20"] = data["Adj Close"].rolling(window=20).mean()
    data["SMA_50"] = data["Adj Close"].rolling(window=50).mean()

    # 3. RSI (Relative Strength Index - 14 periods)
    delta = data["Adj Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-8)
    data["RSI"] = 100 - (100 / (1 + rs))

    # 4. MACD (Moving Average Convergence Divergence)
    exp12 = data["Adj Close"].ewm(span=12, adjust=False).mean()
    exp26 = data["Adj Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = exp12 - exp26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    # 5. ATR (Average True Range - 14 periods for volatility)
    high_low = data["High"] - data["Low"]
    high_close = np.abs(data["High"] - data["Adj Close"].shift())
    low_close = np.abs(data["Low"] - data["Adj Close"].shift())
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    data["ATR"] = true_range.rolling(window=14).mean()

    # 6. Rolling Volatility (20-day annualized)
    data["Rolling_Vol"] = data["Log_Return"].rolling(window=20).std() * np.sqrt(250)

    # Drop rows with NaN values created by rolling windows
    data = data.dropna()
    return data


def load_market_csv(
    index_csv: str | Path = DEFAULT_INDEX_CSV,
    vix_csv: str | Path = DEFAULT_VIX_CSV,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Loads bundled index OHLC and India VIX CSVs into one frame aligned on index dates.

    VIX is forward-filled across holiday mismatches (never back-filled, to avoid using later values).
    ``end_date`` is exclusive, matching yfinance.
    """
    index_df = pd.read_csv(index_csv, usecols=["Date", "Open", "High", "Low", "Close", "Adj Close"])
    index_df["Date"] = pd.to_datetime(index_df["Date"])
    index_df = index_df.set_index("Date").sort_index()

    vix_df = pd.read_csv(vix_csv, usecols=["Date", "Adj Close"])
    vix_df["Date"] = pd.to_datetime(vix_df["Date"])
    vix_df = vix_df.set_index("Date").sort_index().rename(columns={"Adj Close": "VIX"})

    df = index_df.join(vix_df, how="left")
    df["VIX"] = df["VIX"].ffill()
    df = df.dropna()
    if start_date is not None:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df.index < pd.to_datetime(end_date)]
    return df


class DataPreprocessor:
    """Handles data ingestion from Yahoo Finance and technical feature engineering

    for Indian market indices (NIFTY 50) and volatility (India VIX).
    """

    def __init__(
        self,
        ticker: str = "^NSEI",
        vix_ticker: str = "^INDIAVIX",
        start_date: str = "2018-01-01",
        end_date: str = "2026-01-01",
    ):
        self.ticker = ticker
        self.vix_ticker = vix_ticker
        self.start_date = start_date
        self.end_date = end_date

    def fetch_data(self) -> pd.DataFrame:
        """Downloads historical OHLCV data for index and volatility using yfinance."""
        print(f"📥 Downloading data for {self.ticker} and {self.vix_ticker}...")

        # Fetch Index data
        df = yf.download(
            self.ticker,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=False,
        )

        # Handle potential multi-index columns returned by newer yfinance versions
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Fetch India VIX data for market fear/volatility sentiment
        vix_df = yf.download(
            self.vix_ticker,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=False,
        )
        if isinstance(vix_df.columns, pd.MultiIndex):
            vix_df.columns = vix_df.columns.get_level_values(0)

        df["VIX"] = vix_df["Adj Close"]

        # Drop missing rows resulting from holiday mismatches
        df = df.dropna()
        return df

    def compute_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Computes momentum, trend, and volatility indicators (see module-level function)."""
        return compute_technical_indicators(df)

    def get_processed_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Runs the full ingestion and feature pipeline, returning features

        and raw price matrices ready for the DRL environment.
        """
        raw_df = self.fetch_data()
        feature_df = self.compute_technical_indicators(raw_df)

        # Separate feature matrix (scaled inputs) and price matrix (for portfolio valuation)
        feature_columns = [
            "RSI",
            "MACD",
            "MACD_Signal",
            "ATR",
            "Rolling_Vol",
            "VIX",
        ]

        # Standardize features using rolling z-scores or simple normalization to prevent scale explosions
        features = feature_df[feature_columns]
        features = (features - features.mean()) / (features.std() + 1e-8)

        # Price matrix containing actual Adj Close prices for execution
        prices = feature_df[["Adj Close"]]

        return features, prices

    def get_train_test_data(
        self,
        split_date: str = "2024-01-01",
    ) -> tuple[tuple[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]:
        """Splits data chronologically into train and test sets, fitting normalization

        statistics (mean and std) strictly on the training period to prevent look-ahead bias.
        """
        raw_df = self.fetch_data()
        feature_df = self.compute_technical_indicators(raw_df)

        feature_columns = [
            "RSI",
            "MACD",
            "MACD_Signal",
            "ATR",
            "Rolling_Vol",
            "VIX",
        ]

        # Chronological split by date
        split_dt = pd.to_datetime(split_date)
        train_mask = feature_df.index < split_dt
        test_mask = feature_df.index >= split_dt

        train_raw_features = feature_df.loc[train_mask, feature_columns]
        test_raw_features = feature_df.loc[test_mask, feature_columns]

        if train_raw_features.empty or test_raw_features.empty:
            raise ValueError(
                f"Split date '{split_date}' resulted in empty train ({len(train_raw_features)}) or test ({len(test_raw_features)}) dataset."
            )

        # Standardize features using training statistics ONLY
        train_mean = train_raw_features.mean()
        train_std = train_raw_features.std() + 1e-8

        train_features = (train_raw_features - train_mean) / train_std
        test_features = (test_raw_features - train_mean) / train_std

        train_prices = feature_df.loc[train_mask, ["Adj Close"]]
        test_prices = feature_df.loc[test_mask, ["Adj Close"]]

        return (train_features, train_prices), (test_features, test_prices)
