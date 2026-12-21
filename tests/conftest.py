from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config
from src.data.features import build_features

from src.data.sample_bookings import raw_row


@pytest.fixture
def analytics_config() -> dict:
    return load_config("analytics.yaml")


@pytest.fixture
def bookings(analytics_config) -> pd.DataFrame:
    rows = [
        raw_row(),
        raw_row(is_canceled=1, lead_time=7, adr=80, arrival_date_day_of_month=11),
        raw_row(hotel="Resort Hotel", lead_time=91, adr=200, stays_in_week_nights=5, arrival_date_month="July", arrival_date_day_of_month=2),
        raw_row(adr=5400, arrival_date_day_of_month=12),
        raw_row(adr=-6.38, arrival_date_day_of_month=13),
        raw_row(stays_in_weekend_nights=0, stays_in_week_nights=0, arrival_date_day_of_month=14),
        raw_row(arrival_date_month="Smarch", arrival_date_day_of_month=1),
        raw_row(lead_time=-3, arrival_date_day_of_month=15),
    ]
    return build_features(pd.DataFrame(rows), analytics_config)
