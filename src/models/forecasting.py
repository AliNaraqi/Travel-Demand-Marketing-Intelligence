from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.config import data_dir, duckdb_path, load_config
from src.tracking import log_experiment


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    absolute = np.abs(error)
    denominator = float(np.abs(actual).sum())
    return {
        "mae": float(absolute.mean()) if len(actual) else None,
        "rmse": float(np.sqrt(np.mean(error ** 2))) if len(actual) else None,
        "wape": None if denominator == 0 else float(absolute.sum() / denominator),
        "bias": float(error.mean()) if len(actual) else None,
    }


def daily_arrival_series(frame: pd.DataFrame, hotel_type: str) -> pd.Series:
    work = frame.loc[frame["eligible"] & frame["hotel_type"].eq(hotel_type)].copy()
    if work.empty:
        return pd.Series(dtype=float)
    work["arrival_date"] = pd.to_datetime(work["arrival_date"]).dt.normalize()
    counts = work.groupby("arrival_date").size().astype(float)
    index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
    return counts.reindex(index, fill_value=0.0)


def seasonal_naive_forecast(history: pd.Series, horizon: int, season: int = 7) -> pd.Series:
    if len(history) < season:
        raise ValueError("Seasonal naive forecast needs at least one full seasonal cycle.")
    values = [float(value) for value in history.tolist()]
    predicted = []
    for _ in range(horizon):
        value = values[-season]
        predicted.append(value)
        values.append(value)
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series(predicted, index=index, dtype=float)


def ridge_forecast(history: pd.Series, horizon: int, season: int = 7) -> pd.Series:
    values = [float(value) for value in history.tolist()]
    rows: list[list[float]] = []
    targets: list[float] = []
    start = max(season, 14)
    for position in range(start, len(values)):
        window = values[position - 7 : position]
        rows.append([values[position - 1], values[position - 7], values[position - 14], float(np.mean(window))])
        targets.append(values[position])
    if len(rows) < 30:
        return seasonal_naive_forecast(history, horizon, season)
    model = Ridge(alpha=1.0)
    model.fit(np.asarray(rows), np.asarray(targets))
    extended = list(values)
    predicted = []
    for _ in range(horizon):
        window = extended[-7:]
        features = [extended[-1], extended[-7], extended[-14], float(np.mean(window))]
        value = max(0.0, float(model.predict(np.asarray(features).reshape(1, -1))[0]))
        predicted.append(value)
        extended.append(value)
    index = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.Series(predicted, index=index, dtype=float)


FORECASTERS = {
    "seasonal_naive": seasonal_naive_forecast,
    "ridge_lags": ridge_forecast,
}


def backtest_series(series: pd.Series, horizon: int, origins: int, season: int, min_history: int) -> list[dict]:
    results = []
    cursor = len(series) - horizon
    produced = 0
    while produced < origins and cursor >= min_history:
        history = series.iloc[:cursor]
        actual = series.iloc[cursor : cursor + horizon]
        origin = str(series.index[cursor].date())
        for name, forecaster in FORECASTERS.items():
            predicted = forecaster(history, horizon, season)
            metrics = error_metrics(actual.to_numpy(), predicted.to_numpy())
            results.append(
                {
                    "model": name,
                    "horizon_days": horizon,
                    "forecast_origin": origin,
                    "history_end": str(history.index[-1].date()),
                    **metrics,
                }
            )
        produced += 1
        cursor -= horizon
    return results


def summarize_backtests(rows: list[dict]) -> list[dict]:
    if not rows:
        return []
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["model", "horizon_days"], as_index=False)[["mae", "rmse", "wape", "bias"]].mean()
    return grouped.to_dict(orient="records")


def _store_forecasts(connection: duckdb.DuckDBPyConnection, forecasts: pd.DataFrame) -> None:
    connection.register("forecast_df", forecasts)
    connection.execute("CREATE OR REPLACE TABLE fact_forecasts AS SELECT * FROM forecast_df")


def run_forecasts(database: Path, output_dir: Path) -> dict:
    config = load_config("models.yaml")["forecast"]
    connection = duckdb.connect(str(database))
    try:
        bookings = connection.execute(
            "SELECT hotel_type, arrival_date, eligible FROM fact_bookings"
        ).fetchdf()
    finally:
        connection.close()
    detail_rows = []
    metric_rows = []
    hotels = sorted(bookings.loc[bookings["eligible"], "hotel_type"].dropna().unique())
    for hotel in hotels:
        series = daily_arrival_series(bookings, hotel)
        for horizon in config["horizons"]:
            metric_rows.extend(
                {
                    "hotel_type": hotel,
                    "target": "gross_scheduled_arrivals",
                    **row,
                }
                for row in backtest_series(
                    series,
                    horizon=int(horizon),
                    origins=int(config["backtest_origins"]),
                    season=int(config["seasonal_period"]),
                    min_history=int(config["min_history_days"]),
                )
            )
        origin = str(series.index[-1].date())
        for horizon in config["horizons"]:
            for name, forecaster in FORECASTERS.items():
                predicted = forecaster(series, int(horizon), int(config["seasonal_period"]))
                for date, value in predicted.items():
                    detail_rows.append(
                        {
                            "hotel_type": hotel,
                            "date": pd.Timestamp(date),
                            "forecast_origin": origin,
                            "model": name,
                            "horizon_days": int(horizon),
                            "predicted_bookings": float(value),
                            "target": "gross_scheduled_arrivals",
                        }
                    )
    forecasts = pd.DataFrame(detail_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    forecasts.to_parquet(output_dir / "fact_forecasts.parquet", index=False)
    connection = duckdb.connect(str(database))
    try:
        _store_forecasts(connection, forecasts)
    finally:
        connection.close()
    summary = {
        "target": "Daily gross scheduled arrivals by hotel. This is a historical backtest, not a live operational forecast.",
        "features_use_only_history_before_origin": True,
        "prediction_intervals": None,
        "by_origin": metric_rows,
        "mean_by_model": summarize_backtests(metric_rows),
    }
    return summary


def main() -> None:
    processed = data_dir() / "processed"
    summary = run_forecasts(duckdb_path(), processed)
    metrics_path = processed / "model_metrics.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    existing["forecast"] = summary
    metrics_path.write_text(json.dumps(existing, indent=2, default=str))
    flat = {}
    for row in summary["mean_by_model"]:
        prefix = f"{row['model']}_h{int(row['horizon_days'])}"
        flat[f"{prefix}_mae"] = row["mae"]
        flat[f"{prefix}_rmse"] = row["rmse"]
        flat[f"{prefix}_wape"] = row["wape"]
        flat[f"{prefix}_bias"] = row["bias"]
    run_id = log_experiment(
        "travel-demand",
        "forecast-backtest",
        {"target": "gross_scheduled_arrivals", "models": "seasonal_naive,ridge_lags"},
        flat,
    )
    print(f"Wrote forecasts for {len(summary['mean_by_model'])} model/horizon rows. MLflow run {run_id}.")


if __name__ == "__main__":
    main()
