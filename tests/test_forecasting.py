from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.forecasting import backtest_series, error_metrics, ridge_forecast, seasonal_naive_forecast


def _series(values: list[float]) -> pd.Series:
    index = pd.date_range("2016-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_seasonal_naive_repeats_last_cycle() -> None:
    history = _series(list(range(1, 15)))
    forecast = seasonal_naive_forecast(history, horizon=7, season=7)
    assert forecast.tolist() == [8, 9, 10, 11, 12, 13, 14]
    assert forecast.index[0] == history.index[-1] + pd.Timedelta(days=1)


def test_backtest_does_not_read_the_future() -> None:
    series = _series([float((day % 7) + 1) for day in range(120)])
    rows = backtest_series(series, horizon=7, origins=2, season=7, min_history=30)
    assert rows
    assert {row["model"] for row in rows} == {"seasonal_naive", "ridge_lags"}
    for row in rows:
        origin = pd.Timestamp(row["forecast_origin"])
        history_end = pd.Timestamp(row["history_end"])
        assert history_end < origin
        assert row["mae"] is not None


def test_wape_is_null_when_actuals_sum_to_zero() -> None:
    metrics = error_metrics(np.array([0.0, 0.0]), np.array([1.0, 1.0]))
    assert metrics["wape"] is None
    assert metrics["mae"] == 1
    forecast = ridge_forecast(_series([1.0] * 80), horizon=3, season=7)
    assert len(forecast) == 3
