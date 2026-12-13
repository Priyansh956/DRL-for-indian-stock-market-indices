"""Calendar-anchored walk-forward fold generation.

A fold trains on ``train_years`` calendar years and tests on the following ``test_years``.
The window then moves forward by ``step_years``. With the defaults (3 / 1 / 1) this gives:

    train 2008-2010 -> test 2011
    train 2009-2011 -> test 2012
    ...

All boundaries are end-exclusive timestamps, so a date belongs to exactly one side of a fold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold. ``*_end`` bounds are exclusive."""

    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train: int
    n_test: int

    @property
    def label(self) -> str:
        train_last_year = (self.train_end - pd.Timedelta(days=1)).year
        test_last_year = (self.test_end - pd.Timedelta(days=1)).year
        train = f"{self.train_start.year}-{train_last_year}" if train_last_year != self.train_start.year else f"{self.train_start.year}"
        test = f"{self.test_start.year}-{test_last_year}" if test_last_year != self.test_start.year else f"{self.test_start.year}"
        return f"train {train} / test {test}"

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("train_start", "train_end", "test_start", "test_end"):
            d[key] = d[key].strftime("%Y-%m-%d")
        return d


def generate_folds(
    dates: pd.DatetimeIndex | pd.Series | list,
    train_years: int = 3,
    test_years: int = 1,
    step_years: int = 1,
    min_train_fraction: float = 0.75,
    min_test_days: int = 20,
    first_year: int | None = None,
) -> list[Fold]:
    """Builds rolling calendar-year folds over the available trading dates.

    Args:
        dates: Trading dates that have usable features (after indicator warm-up).
        train_years: Length of each training window in calendar years.
        test_years: Length of each test window in calendar years.
        step_years: How far the window moves between folds.
        min_train_fraction: A fold is kept only if its training window holds at least this
            fraction of ``train_years * 252`` trading days. This lets the first fold start
            part-way through a year (e.g. data starting in May 2008) without accepting folds
            with very little history.
        min_test_days: The final, possibly partial, test window must have at least this many rows.
        first_year: Calendar year of the first training window. Defaults to the year of the first date.

    Returns:
        Folds in chronological order. An empty list means the history is too short.
    """
    if train_years < 1 or test_years < 1 or step_years < 1:
        raise ValueError("train_years, test_years and step_years must all be >= 1")

    idx = pd.DatetimeIndex(pd.to_datetime(dates)).sort_values().unique()
    if len(idx) == 0:
        return []

    start_year = first_year if first_year is not None else idx[0].year
    min_train_rows = int(min_train_fraction * train_years * TRADING_DAYS_PER_YEAR)

    folds: list[Fold] = []
    year = start_year
    while True:
        train_start = pd.Timestamp(year=year, month=1, day=1)
        train_end = pd.Timestamp(year=year + train_years, month=1, day=1)
        test_end = pd.Timestamp(year=year + train_years + test_years, month=1, day=1)

        if train_end > idx[-1]:
            break

        n_train = int(((idx >= train_start) & (idx < train_end)).sum())
        n_test = int(((idx >= train_end) & (idx < test_end)).sum())

        if n_test < min_test_days:
            break
        if n_train >= min_train_rows:
            folds.append(
                Fold(
                    index=len(folds) + 1,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=train_end,
                    test_end=test_end,
                    n_train=n_train,
                    n_test=n_test,
                )
            )
        year += step_years

    return folds
