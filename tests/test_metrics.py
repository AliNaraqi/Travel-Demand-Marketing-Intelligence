from __future__ import annotations

import pandas as pd

from src.analytics.metrics import estimated_booking_value, period_over_period, summarize_kpis


def test_hand_calculated_kpis(bookings: pd.DataFrame) -> None:
    eligible = bookings.loc[bookings["eligible"]]
    assert len(eligible) == 6
    summary = summarize_kpis(bookings)
    assert summary["gross_bookings"] == 6
    assert summary["canceled_bookings"] == 1
    assert summary["non_canceled_bookings"] == 5
    assert summary["cancellation_rate"] == 1 / 6
    usable = eligible.loc[eligible["adr_issue"].eq("ok"), "adr"]
    assert summary["average_recorded_adr"] == float(usable.mean())
    kept = eligible.loc[eligible["is_canceled"].eq(0) & eligible["adr_issue"].eq("ok")]
    expected_value = float((kept["adr"] * kept["stay_nights"]).sum())
    assert summary["estimated_non_canceled_booking_value"] == expected_value
    assert estimated_booking_value(bookings) == expected_value
    assert 5400 not in set(kept["adr"])


def test_zero_denominator_returns_null() -> None:
    empty = pd.DataFrame(
        columns=[
            "eligible",
            "is_canceled",
            "adr",
            "adr_issue",
            "lead_time",
            "stay_nights",
            "is_repeated_guest",
            "distribution_channel",
        ]
    )
    summary = summarize_kpis(empty)
    assert summary["gross_bookings"] == 0
    assert summary["cancellation_rate"] is None
    assert summary["average_recorded_adr"] is None
    assert summary["repeat_guest_booking_rate"] is None
    assert period_over_period(10, 0) is None
    assert period_over_period(15, 10) == 0.5
