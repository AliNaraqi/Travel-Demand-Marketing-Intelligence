from __future__ import annotations

import pandas as pd

from src.analytics.metrics import _eligible


def monthly_arrivals(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = _eligible(frame)
    if eligible.empty:
        return pd.DataFrame(columns=["hotel_type", "arrival_month", "bookings", "cancellations", "month_is_complete"])
    work = eligible.copy()
    work["arrival_date"] = pd.to_datetime(work["arrival_date"])
    grouped = (
        work.groupby(["hotel_type", "arrival_month"], dropna=False)
        .agg(
            bookings=("booking_id", "size"),
            cancellations=("is_canceled", "sum"),
            first_arrival=("arrival_date", "min"),
            last_arrival=("arrival_date", "max"),
        )
        .reset_index()
    )
    month_start = pd.to_datetime(grouped["arrival_month"].astype(str) + "-01")
    month_end = month_start + pd.offsets.MonthEnd(0)
    grouped["month_is_complete"] = grouped["first_arrival"].dt.normalize().eq(month_start) & grouped[
        "last_arrival"
    ].dt.normalize().eq(month_end)
    return grouped.drop(columns=["first_arrival", "last_arrival"])


def hotel_season_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = _eligible(frame)
    if eligible.empty:
        return pd.DataFrame(columns=["hotel_type", "season", "bookings", "cancellation_rate", "median_lead_time"])
    grouped = (
        eligible.groupby(["hotel_type", "season"], dropna=False)
        .agg(
            bookings=("booking_id", "size"),
            cancellation_rate=("is_canceled", "mean"),
            median_lead_time=("lead_time", "median"),
        )
        .reset_index()
    )
    return grouped.sort_values(["season", "bookings"], ascending=[True, False]).reset_index(drop=True)
