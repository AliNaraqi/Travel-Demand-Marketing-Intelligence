from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.features import build_features
from src.models.cancellation import LEAKAGE_COLUMNS, chronological_split, model_feature_columns, train_cancellation
from src.models.segmentation import label_profile
from src.data.sample_bookings import raw_row


def test_model_features_exclude_leakage_columns() -> None:
    columns = model_feature_columns()
    used = set(columns["numeric"] + columns["categorical"])
    assert used.isdisjoint(LEAKAGE_COLUMNS)
    assert "country" not in used
    assert "reservation_status" in columns["excluded"]


def test_split_is_chronological_and_scores_are_on_later_bookings(analytics_config) -> None:
    rows = []
    for day in range(1, 41):
        rows.append(
            raw_row(
                arrival_date_day_of_month=min(day, 28),
                arrival_date_month="June" if day <= 28 else "July",
                lead_time=5 + (day % 4),
                is_canceled=day % 2,
                adr=80 + day,
                previous_cancellations=day % 3,
                market_segment="Online TA" if day % 2 == 0 else "Direct",
                deposit_type="Non Refund" if day % 5 == 0 else "No Deposit",
            )
        )
    features = build_features(pd.DataFrame(rows), analytics_config)
    config = {
        "random_state": 0,
        "cancellation": {
            "test_fraction": 0.25,
            "decision_threshold": 0.5,
            "maturity_gap_days": 0,
            "numeric_features": model_feature_columns()["numeric"],
            "categorical_features": model_feature_columns()["categorical"],
            "excluded_columns": list(LEAKAGE_COLUMNS) + ["country", "booking_id", "source_file"],
        },
    }
    train, test, _split = chronological_split(features, test_fraction=0.25, maturity_gap_days=0)
    assert train["booking_date"].max() < test["booking_date"].min()
    trained = train_cancellation(features, config)
    assert trained["scores"]["booking_id"].isin(test["booking_id"]).all()
    assert set(trained["features"]["numeric"] + trained["features"]["categorical"]).isdisjoint(LEAKAGE_COLUMNS)
    assert trained["models"]["logistic_regression"]["roc_auc"] is not None


def test_segment_labels_follow_measured_profile() -> None:
    early = pd.Series(
        {
            "repeat_guest_booking_rate": 0.0,
            "median_lead_time": 120,
            "median_adr": 100,
            "median_stay_nights": 2,
        }
    )
    assert label_profile(early, adr_cutoff=300) == "Early planners"
    last_minute = early.copy()
    last_minute["median_lead_time"] = 3
    assert label_profile(last_minute, adr_cutoff=300) == "Last-minute bookings"
    assert np.isfinite(120)
