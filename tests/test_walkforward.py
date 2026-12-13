import numpy as np
import pandas as pd
import pytest

from data.data_preprocessing import FEATURE_COLUMNS, compute_technical_indicators, load_market_csv
from walkforward.agent import EnvConfig, PPOConfig
from walkforward.folds import generate_folds
from walkforward.runner import prepare_fold_data, run_walk_forward


def synthetic_feature_frame(start="2010-01-01", end="2016-12-31", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
    raw = pd.DataFrame(
        {
            "Open": close,
            "High": close * 1.005,
            "Low": close * 0.995,
            "Close": close,
            "Adj Close": close,
            "VIX": 15 + rng.normal(0, 2, len(dates)),
        },
        index=dates,
    )
    return compute_technical_indicators(raw)


def test_default_folds_are_three_plus_one_rolling_by_one_year():
    dates = pd.bdate_range("2008-01-01", "2014-12-31")
    folds = generate_folds(dates)
    assert [(f.train_start.year, f.test_start.year) for f in folds] == [(2008, 2011), (2009, 2012), (2010, 2013), (2011, 2014)]
    for f in folds:
        assert f.train_end == f.test_start
        assert (f.train_end - f.train_start).days in (365 * 3, 365 * 3 + 1)
        assert f.test_end.year - f.test_start.year == 1


def test_test_windows_never_overlap_and_train_precedes_test():
    dates = pd.bdate_range("2008-05-20", "2026-11-09")
    folds = generate_folds(dates)
    assert len(folds) == 16
    for prev, nxt in zip(folds, folds[1:], strict=False):
        assert prev.test_end <= nxt.test_start
    for f in folds:
        assert f.train_end <= f.test_start


def test_partial_first_year_is_kept_but_too_short_history_is_not():
    # Starts mid-May: 2.6 years of training data is above the 75% default threshold.
    assert generate_folds(pd.bdate_range("2008-05-20", "2011-12-31"))[0].train_start.year == 2008
    # Starts in December: too little for the first window, so the first fold moves a year on.
    assert generate_folds(pd.bdate_range("2008-12-01", "2012-12-31"))[0].train_start.year == 2009
    # Less than train + test years in total: no folds.
    assert generate_folds(pd.bdate_range("2020-01-01", "2022-06-30")) == []


def test_partial_last_test_year_needs_minimum_days():
    dates = pd.bdate_range("2010-01-01", "2013-01-10")  # only ~7 days of 2013
    assert generate_folds(dates) == []
    dates = pd.bdate_range("2010-01-01", "2013-03-31")
    folds = generate_folds(dates)
    assert len(folds) == 1 and folds[0].n_test < 252


def test_custom_window_lengths():
    folds = generate_folds(pd.bdate_range("2010-01-01", "2019-12-31"), train_years=2, test_years=2, step_years=2)
    assert [(f.train_start.year, f.test_start.year, f.test_end.year) for f in folds] == [
        (2010, 2012, 2014),
        (2012, 2014, 2016),
        (2014, 2016, 2018),
        (2016, 2018, 2020),
    ]


def test_fold_normalization_uses_training_rows_only():
    df = synthetic_feature_frame()
    fold = generate_folds(df.index)[0]
    data = prepare_fold_data(df, fold)

    assert data.train_features.index.max() < fold.test_start
    train_raw = df.loc[(df.index >= fold.train_start) & (df.index < fold.train_end), FEATURE_COLUMNS]
    pd.testing.assert_series_equal(data.norm_mean, train_raw.mean())
    np.testing.assert_allclose(data.train_features.mean().to_numpy(), 0.0, atol=1e-8)

    # Changing a future value must not move the training statistics.
    df_future_changed = df.copy()
    df_future_changed.loc[df.index >= fold.test_start, "RSI"] += 1000
    data2 = prepare_fold_data(df_future_changed, fold)
    pd.testing.assert_series_equal(data.norm_mean, data2.norm_mean)


def test_test_slice_is_anchored_on_last_training_day():
    df = synthetic_feature_frame()
    fold = generate_folds(df.index)[0]
    data = prepare_fold_data(df, fold)
    assert data.test_prices.index[0] == data.train_prices.index[-1]
    assert (data.test_prices.index[1:] >= fold.test_start).all()
    assert data.test_prices.index[-1] < fold.test_end


def test_run_walk_forward_chains_capital_and_reports_per_fold():
    df = synthetic_feature_frame()
    result = run_walk_forward(df, ppo_config=PPOConfig(total_timesteps=256, n_steps=128, batch_size=64, n_epochs=1))

    assert len(result.folds) == len(result.fold_metrics) == 4
    eq = result.equity
    assert eq.index.is_monotonic_increasing and eq.index.is_unique
    assert eq["agent_value"].iloc[0] == pytest.approx(EnvConfig().initial_capital)
    assert set(eq["fold"]) == {1, 2, 3, 4}
    assert ((eq["risky_weight"] >= 0) & (eq["risky_weight"] <= 1)).all()
    assert np.isclose(result.next_weights.sum(), 1.0)

    # Each fold's return must match the stitched curve over the same dates.
    for f, row in zip(result.folds, result.fold_metrics.itertuples(), strict=True):
        part = eq[eq["fold"] == f.index]["agent_value"]
        prev = eq[eq.index < part.index[0]]["agent_value"]
        start_value = prev.iloc[-1] if len(prev) else part.iloc[0]
        assert (part.iloc[-1] / start_value - 1) * 100 == pytest.approx(row.agent_cumulative_return_pct, rel=1e-6)


def test_run_walk_forward_rejects_short_history():
    df = synthetic_feature_frame(start="2020-01-01", end="2022-06-30")
    with pytest.raises(ValueError, match="Not enough history"):
        run_walk_forward(df, ppo_config=PPOConfig(total_timesteps=64))


def test_bundled_csv_loads_with_vix_aligned():
    raw = load_market_csv()
    assert {"Adj Close", "High", "Low", "VIX"} <= set(raw.columns)
    assert raw.index.is_monotonic_increasing
    assert not raw.isna().any().any()
    assert raw.index[0] >= pd.Timestamp("2008-03-03")  # first India VIX date in the CSV
