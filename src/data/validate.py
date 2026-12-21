from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "market_segment",
    "distribution_channel",
    "is_canceled",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "customer_type",
    "adults",
    "children",
    "babies",
    "deposit_type",
    "meal",
    "reserved_room_type",
    "adr",
]

HOTEL_COLUMNS = ("hotel_type", "hotel")


def validate_source(frame: pd.DataFrame) -> dict:
    """Check schema and ranges. Unusual rows are reported and retained."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if not any(column in frame.columns for column in HOTEL_COLUMNS):
        missing.append("hotel or hotel_type")
    if missing:
        raise ValueError("Source data is missing required columns: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("Source data has no booking rows.")

    canceled = pd.to_numeric(frame["is_canceled"], errors="coerce")
    lead = pd.to_numeric(frame["lead_time"], errors="coerce")
    adr = pd.to_numeric(frame["adr"], errors="coerce")
    report = {
        "rows": int(len(frame)),
        "missing_columns": [],
        "null_is_canceled": int(canceled.isna().sum()),
        "null_lead_time": int(lead.isna().sum()),
        "negative_lead_time": int(lead.lt(0).sum()),
        "null_adr": int(adr.isna().sum()),
        "negative_adr": int(adr.lt(0).sum()),
        "duplicate_policy": "Rows are bookings, not guests. No row is dropped as a duplicate.",
    }
    if report["null_is_canceled"] == report["rows"]:
        raise ValueError("The cancellation target is missing for every row. It is not imputed.")
    return report
