from __future__ import annotations

import pandas as pd


def _eligible(frame: pd.DataFrame) -> pd.DataFrame:
    if "eligible" in frame.columns:
        return frame.loc[frame["eligible"]].copy()
    return frame.copy()


def _rate(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def estimated_booking_value(frame: pd.DataFrame) -> float:
    eligible = _eligible(frame)
    if eligible.empty:
        return 0.0
    mask = eligible["is_canceled"].eq(0) & eligible["adr_issue"].eq("ok")
    values = eligible.loc[mask, "adr"] * eligible.loc[mask, "stay_nights"]
    return float(values.sum())


def summarize_kpis(frame: pd.DataFrame) -> dict:
    """Booking KPIs. Rates are null when the denominator is zero.

    Estimated booking value is ADR times reserved nights for non-canceled
    bookings with a usable ADR. It is not verified revenue.
    """
    eligible = _eligible(frame)
    bookings = int(len(eligible))
    canceled = int(eligible["is_canceled"].sum()) if bookings else 0
    adr_rows = eligible.loc[eligible["adr_issue"].eq("ok"), "adr"] if bookings else eligible
    channel_counts = (
        eligible["distribution_channel"].fillna("Unknown").value_counts(dropna=False).to_dict()
        if bookings
        else {}
    )
    return {
        "gross_bookings": bookings,
        "canceled_bookings": canceled,
        "non_canceled_bookings": bookings - canceled,
        "cancellation_rate": _rate(canceled, bookings),
        "average_recorded_adr": None if adr_rows.empty else float(adr_rows.mean()),
        "average_lead_time": None if bookings == 0 else float(eligible["lead_time"].mean()),
        "average_stay_length": None if bookings == 0 else float(eligible["stay_nights"].mean()),
        "reserved_room_nights": 0 if bookings == 0 else int(eligible["stay_nights"].sum()),
        "estimated_non_canceled_booking_value": estimated_booking_value(eligible),
        "repeat_guest_booking_rate": None
        if bookings == 0
        else float(eligible["is_repeated_guest"].mean()),
        "booking_channel_share": {
            str(name): _rate(count, bookings) for name, count in channel_counts.items()
        },
    }


def period_over_period(current: float | None, previous: float | None) -> float | None:
    if current is None or previous is None or previous == 0:
        return None
    return (current - previous) / previous
