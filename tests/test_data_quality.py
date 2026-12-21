from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.data.features import adr_issue, build_features, lead_time_bucket
from src.data.ingest import run_pipeline
from src.data.validate import validate_source
from src.data.sample_bookings import raw_row


def test_bucket_boundaries(analytics_config) -> None:
    buckets = analytics_config["lead_time_buckets"]
    assert [lead_time_bucket(value, buckets) for value in (0, 7, 8, 30, 31, 60, 61, 90, 91, 400)] == [
        "0-7",
        "0-7",
        "8-30",
        "8-30",
        "31-60",
        "31-60",
        "61-90",
        "61-90",
        "91+",
        "91+",
    ]


def test_booking_date_and_retained_unusual_rows(bookings: pd.DataFrame) -> None:
    first = bookings.iloc[0]
    assert str(pd.Timestamp(first["arrival_date"]).date()) == "2016-08-10"
    assert str(pd.Timestamp(first["booking_date"]).date()) == "2016-07-31"
    assert len(bookings) == 8
    assert int(bookings["eligible"].sum()) == 6
    assert bookings.loc[bookings["adr"].eq(5400), "adr_issue"].item() == "extreme"
    assert bookings.loc[bookings["adr"].lt(0), "adr_issue"].item() == "negative"
    zero_nights = bookings.loc[bookings["zero_night_stay"]]
    assert len(zero_nights) == 1
    assert bool(zero_nights["eligible"].iloc[0]) is True
    assert adr_issue(-1, 0, 1000) == "negative"


def test_validate_rejects_missing_target_and_columns() -> None:
    with pytest.raises(ValueError, match="required columns"):
        validate_source(pd.DataFrame({"lead_time": [1]}))
    frame = pd.DataFrame([raw_row(is_canceled=None)])
    with pytest.raises(ValueError, match="not imputed"):
        validate_source(frame)


def test_pipeline_views_match_hand_count(tmp_path: Path, analytics_config) -> None:
    raw = pd.DataFrame(
        [
            raw_row(),
            raw_row(is_canceled=1, lead_time=40, arrival_date_day_of_month=20),
        ]
    )
    source = tmp_path / "raw" / "hotels.csv"
    source.parent.mkdir()
    raw.drop(columns=["source_file"]).to_csv(source, index=False)
    processed = tmp_path / "processed"
    manifest = run_pipeline(tmp_path / "raw", processed, download=False)
    assert manifest["rows_written"] == 2
    connection = duckdb.connect(str(processed / "travel.duckdb"), read_only=True)
    try:
        total = connection.execute("SELECT SUM(bookings) FROM kpi_monthly_arrivals").fetchone()[0]
        windows = connection.execute("SELECT SUM(bookings) FROM mart_booking_windows").fetchone()[0]
    finally:
        connection.close()
    assert total == 2
    assert windows == 2
    features = build_features(raw.assign(source_file="hotels.csv"), analytics_config)
    assert int(features["eligible"].sum()) == 2
