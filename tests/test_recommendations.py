from __future__ import annotations

import pandas as pd

from src.data.features import build_features
from src.marketing.recommendations import build_recommendations
from src.data.sample_bookings import raw_row


def test_long_lead_peak_creates_a_traceable_hypothesis(analytics_config) -> None:
    rows = []
    for day in range(1, 29):
        rows.append(
            raw_row(
                hotel="Resort Hotel",
                arrival_date_month="July",
                arrival_date_day_of_month=day,
                lead_time=80,
                country="FRA",
                market_segment="Online TA",
            )
        )
    for day in range(1, 8):
        rows.append(
            raw_row(
                hotel="Resort Hotel",
                arrival_date_month="January",
                arrival_date_day_of_month=day,
                lead_time=5,
                country="FRA",
            )
        )
    features = build_features(pd.DataFrame(rows), analytics_config)
    config = dict(analytics_config)
    config["high_cancellation_min_bookings"] = 1000
    config["value_segment_min_bookings"] = 1000
    config["country_min_bookings"] = 10
    insights = build_recommendations(features, config)
    timing = insights.loc[insights["pattern"].str.contains("long booking lead time")]
    assert len(timing) == 1
    row = timing.iloc[0]
    assert row["sample_size"] == 28
    assert row["kpi_name"] == "median_lead_time_days"
    assert row["hypothesis"]
    assert "not a proven" in row["uncertainty"]
