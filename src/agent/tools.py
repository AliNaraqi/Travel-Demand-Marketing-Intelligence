from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from src.agent.guardrails import wrap_limit
from src.analytics.booking_windows import booking_window_matrix
from src.analytics.metrics import summarize_kpis
from src.analytics.seasonality import hotel_season_comparison, monthly_arrivals


def _records(frame: pd.DataFrame, limit: int = 50) -> list[dict]:
    if frame.empty:
        return []
    return frame.head(limit).to_dict(orient="records")


def get_travel_kpis(bookings: pd.DataFrame, hotel_type: str | None = None) -> dict:
    frame = bookings
    if hotel_type:
        frame = bookings.loc[bookings["hotel_type"].eq(hotel_type)]
    kpis = summarize_kpis(frame)
    kpis["hotel_type"] = hotel_type or "all"
    kpis["value_definition"] = "Estimated value is recorded ADR times reserved nights for non-canceled bookings. It is not revenue."
    return kpis


def analyze_seasonality(bookings: pd.DataFrame, hotel_type: str | None = None) -> dict:
    frame = bookings if not hotel_type else bookings.loc[bookings["hotel_type"].eq(hotel_type)]
    comparison = hotel_season_comparison(frame)
    return {
        "hotel_type": hotel_type or "all",
        "seasons": _records(comparison),
        "months": _records(monthly_arrivals(frame)),
        "note": "Partial months are marked. About two years of history is not enough to treat the pattern as a stable annual season.",
    }


def analyze_booking_windows(bookings: pd.DataFrame) -> dict:
    matrix = booking_window_matrix(bookings)
    return {
        "windows": _records(matrix, limit=100),
        "note": "Lead time is arrival date minus the derived booking date. Campaign timing is a hypothesis, not an observed advertising result.",
    }


def get_booking_segments(profiles: pd.DataFrame | None) -> dict:
    if profiles is None or profiles.empty:
        return {"status": "missing", "message": "Run python -m src.models.segmentation first."}
    return {
        "segments": _records(profiles),
        "note": "Segments describe bookings, not identified customers.",
    }


def analyze_cancellations(bookings: pd.DataFrame, metrics: dict | None = None) -> dict:
    eligible = bookings.loc[bookings["eligible"]] if "eligible" in bookings.columns else bookings
    by_window = (
        eligible.groupby("lead_time_bucket")
        .agg(bookings=("booking_id", "size"), cancellation_rate=("is_canceled", "mean"))
        .reset_index()
        .sort_values("cancellation_rate", ascending=False)
    )
    return {
        "by_lead_time_bucket": _records(by_window),
        "model": metrics or {"status": "missing", "message": "Run python -m src.models.cancellation for holdout metrics."},
        "note": "Scores are predictive associations for decision support, not a reason to exclude a traveler.",
    }


def get_demand_forecast(metrics: dict | None, forecasts: pd.DataFrame | None) -> dict:
    if not metrics:
        return {"status": "missing", "message": "Run python -m src.models.forecasting first."}
    means = metrics.get("mean_by_model", [])
    comparison = None
    if means:
        frame = pd.DataFrame(means)
        comparison = _records(frame)
    return {
        "evaluation": comparison,
        "latest_forecast_rows": 0 if forecasts is None else int(len(forecasts)),
        "note": metrics.get("target"),
        "intervals": None,
    }


def recommend_marketing_strategy(insights: pd.DataFrame | None) -> dict:
    if insights is None or insights.empty:
        return {"status": "missing", "message": "Run python -m src.marketing.recommendations first."}
    return {"hypotheses": _records(insights, limit=30)}


def execute_readonly_sql(connection: duckdb.DuckDBPyConnection, sql: str, limit: int = 200) -> dict:
    statement = wrap_limit(sql, limit=limit)
    frame = connection.execute(statement).fetchdf()
    return {"row_count": int(len(frame)), "rows": _records(frame, limit=limit)}


def generate_marketing_report(bookings: pd.DataFrame, insights: pd.DataFrame | None, forecast_metrics: dict | None) -> dict:
    return {
        "kpis": get_travel_kpis(bookings),
        "seasonality": analyze_seasonality(bookings)["seasons"],
        "hypotheses": [] if insights is None or insights.empty else _records(insights, limit=10),
        "forecast": None if not forecast_metrics else forecast_metrics.get("mean_by_model"),
        "limits": "Two hotels, arrivals from 2015-07-01 through 2017-08-31. No advertising outcomes are in this dataset.",
    }


def refuse(reason: str) -> dict[str, Any]:
    return {"refused": True, "reason": reason}
