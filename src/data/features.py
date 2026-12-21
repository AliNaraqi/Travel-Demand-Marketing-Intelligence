from __future__ import annotations

import math
from typing import Any

import pandas as pd

MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

OUTPUT_COLUMNS = [
    "booking_id",
    "source_file",
    "hotel_type",
    "is_canceled",
    "lead_time",
    "lead_time_bucket",
    "arrival_date",
    "arrival_month",
    "season",
    "booking_date",
    "booking_date_observed",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "stay_nights",
    "zero_night_stay",
    "market_segment",
    "distribution_channel",
    "country",
    "adr",
    "adr_issue",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "customer_type",
    "adults",
    "children",
    "babies",
    "party_size",
    "children_missing",
    "zero_party",
    "deposit_type",
    "meal",
    "reserved_room_type",
    "days_in_waiting_list",
    "total_of_special_requests",
    "required_car_parking_spaces",
    "assigned_room_type",
    "booking_changes",
    "reservation_status",
    "reservation_status_date",
    "eligible",
]


def month_number(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return math.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().lower()
    if text.isdigit():
        return float(text)
    return float(MONTHS.get(text, math.nan))


def season_for_month(month: Any) -> str | None:
    if month is None or (isinstance(month, float) and math.isnan(month)):
        return None
    month = int(month)
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    if month in (9, 10, 11):
        return "Autumn"
    return None


def lead_time_bucket(lead_time: Any, buckets: list[dict]) -> str | None:
    if lead_time is None or (isinstance(lead_time, float) and math.isnan(lead_time)):
        return None
    if isinstance(lead_time, str):
        return None
    value = float(lead_time)
    for bucket in buckets:
        low = bucket["min"]
        high = bucket["max"]
        if high is None and value >= low:
            return str(bucket["name"])
        if high is not None and low <= value <= high:
            return str(bucket["name"])
    return None


def adr_issue(adr: Any, negative_below: float, extreme_above: float) -> str:
    if adr is None or (isinstance(adr, float) and math.isnan(adr)):
        return "missing"
    value = float(adr)
    if value < negative_below:
        return "negative"
    if value > extreme_above:
        return "extreme"
    return "ok"


def _series(frame: pd.DataFrame, column: str, default: Any = pd.NA) -> pd.Series:
    if column in frame.columns:
        return frame[column]
    return pd.Series([default] * len(frame), index=frame.index)


def _clean_country(value: Any) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return pd.NA
    text = str(value).strip()
    if text == "" or text.upper() in {"NULL", "NAN", "NONE", "N/A"}:
        return pd.NA
    return text


def build_features(frame: pd.DataFrame, analytics: dict) -> pd.DataFrame:
    """Derive dates, stay length, lead-time buckets, and quality flags.

    Rows are kept. `eligible` marks records that can enter KPI aggregates.
    """
    data = frame.copy()
    if "hotel_type" not in data.columns and "hotel" in data.columns:
        data["hotel_type"] = data["hotel"]
    data["hotel_type"] = _series(data, "hotel_type").astype("string")
    months = _series(data, "arrival_date_month").map(month_number)
    dates = pd.to_datetime(
        {
            "year": pd.to_numeric(_series(data, "arrival_date_year"), errors="coerce"),
            "month": months,
            "day": pd.to_numeric(_series(data, "arrival_date_day_of_month"), errors="coerce"),
        },
        errors="coerce",
    )
    lead = pd.to_numeric(_series(data, "lead_time"), errors="coerce")
    canceled = pd.to_numeric(_series(data, "is_canceled"), errors="coerce")
    weekend = pd.to_numeric(_series(data, "stays_in_weekend_nights"), errors="coerce").fillna(0)
    week = pd.to_numeric(_series(data, "stays_in_week_nights"), errors="coerce").fillna(0)
    adults = pd.to_numeric(_series(data, "adults"), errors="coerce")
    children = pd.to_numeric(_series(data, "children"), errors="coerce")
    babies = pd.to_numeric(_series(data, "babies"), errors="coerce")
    adr = pd.to_numeric(_series(data, "adr"), errors="coerce")
    negative_below = analytics["adr"]["negative_below"]
    extreme_above = analytics["adr"]["extreme_above"]
    buckets = analytics["lead_time_buckets"]

    booking_date = dates - pd.to_timedelta(lead.fillna(0), unit="D")
    booking_date = booking_date.where(lead.notna() & dates.notna())
    party = adults.fillna(0) + children.fillna(0) + babies.fillna(0)
    issues = [adr_issue(value, negative_below, extreme_above) for value in adr.tolist()]

    built = pd.DataFrame(index=data.index)
    built["source_file"] = _series(data, "source_file").astype("string")
    built["hotel_type"] = data["hotel_type"]
    built["is_canceled"] = canceled
    built["lead_time"] = lead
    built["lead_time_bucket"] = [lead_time_bucket(value, buckets) for value in lead.tolist()]
    built["arrival_date"] = dates
    built["arrival_month"] = dates.dt.to_period("M").astype("string")
    built["season"] = [season_for_month(value.month) if pd.notna(value) else None for value in dates.tolist()]
    built["booking_date"] = booking_date
    built["stays_in_weekend_nights"] = weekend.astype(int)
    built["stays_in_week_nights"] = week.astype(int)
    built["stay_nights"] = (weekend + week).astype(int)
    built["zero_night_stay"] = built["stay_nights"].eq(0)
    built["market_segment"] = _series(data, "market_segment").astype("string")
    built["distribution_channel"] = _series(data, "distribution_channel").astype("string")
    built["country"] = _series(data, "country").map(_clean_country).astype("string")
    built["adr"] = adr
    built["adr_issue"] = issues
    built["is_repeated_guest"] = pd.to_numeric(_series(data, "is_repeated_guest"), errors="coerce").fillna(0).astype(int)
    built["previous_cancellations"] = pd.to_numeric(_series(data, "previous_cancellations"), errors="coerce").fillna(0)
    built["previous_bookings_not_canceled"] = pd.to_numeric(
        _series(data, "previous_bookings_not_canceled"), errors="coerce"
    ).fillna(0)
    built["customer_type"] = _series(data, "customer_type").astype("string")
    built["adults"] = adults
    built["children"] = children
    built["babies"] = babies
    built["party_size"] = party
    built["children_missing"] = children.isna()
    built["zero_party"] = party.eq(0)
    built["deposit_type"] = _series(data, "deposit_type").astype("string")
    built["meal"] = _series(data, "meal").astype("string")
    built["reserved_room_type"] = _series(data, "reserved_room_type").astype("string")
    built["days_in_waiting_list"] = pd.to_numeric(_series(data, "days_in_waiting_list", 0), errors="coerce").fillna(0)
    built["total_of_special_requests"] = pd.to_numeric(
        _series(data, "total_of_special_requests", 0), errors="coerce"
    ).fillna(0)
    built["required_car_parking_spaces"] = pd.to_numeric(
        _series(data, "required_car_parking_spaces", 0), errors="coerce"
    ).fillna(0)
    built["assigned_room_type"] = _series(data, "assigned_room_type").astype("string")
    built["booking_changes"] = pd.to_numeric(_series(data, "booking_changes"), errors="coerce")
    built["reservation_status"] = _series(data, "reservation_status").astype("string")
    built["reservation_status_date"] = pd.to_datetime(_series(data, "reservation_status_date"), errors="coerce")
    built["eligible"] = (
        built["arrival_date"].notna()
        & built["lead_time"].notna()
        & built["lead_time"].ge(0)
        & built["is_canceled"].notna()
        & built["hotel_type"].notna()
        & built["is_canceled"].isin([0, 1])
    )
    truncation = int(analytics.get("booking_creation_truncation_days", 91))
    eligible_arrivals = built.loc[built["eligible"], "arrival_date"]
    if eligible_arrivals.empty:
        built["booking_date_observed"] = False
    else:
        start = eligible_arrivals.min()
        end = eligible_arrivals.max() - pd.Timedelta(days=truncation)
        built["booking_date_observed"] = (
            built["eligible"]
            & built["booking_date"].notna()
            & built["booking_date"].ge(start)
            & built["booking_date"].le(end)
        )
    built.insert(0, "booking_id", range(1, len(built) + 1))
    return built[OUTPUT_COLUMNS]
