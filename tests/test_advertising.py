from __future__ import annotations

import pandas as pd

from src.advertising.generate import campaign_kpis, generate_campaigns
from src.agent.assistant import select_tool
from src.tracking import log_experiment


def test_synthetic_campaigns_are_labeled_and_kpis_match_definitions() -> None:
    frame = generate_campaigns(seed=42)
    assert set(frame["data_source"]) == {"synthetic"}
    assert len(frame) == 48
    kpis = campaign_kpis(frame)
    assert kpis["ctr"] == frame["clicks"].sum() / frame["impressions"].sum()
    assert kpis["cpc"] == frame["spend"].sum() / frame["clicks"].sum()
    assert kpis["cpa"] == frame["spend"].sum() / frame["synthetic_bookings"].sum()
    assert kpis["roas"] == frame["synthetic_booking_value"].sum() / frame["spend"].sum()


def test_zero_ad_denominator_is_null() -> None:
    empty = pd.DataFrame(columns=["impressions", "clicks", "spend", "synthetic_bookings", "synthetic_booking_value"])
    kpis = campaign_kpis(empty)
    assert kpis["ctr"] is None
    assert kpis["cpc"] is None
    assert kpis["cpa"] is None
    assert kpis["roas"] is None


def test_hotel_roas_stays_refused_and_synthetic_roas_is_routed() -> None:
    assert select_tool("What is our ROAS for last summer?") == "refuse_unsupported_kpi"
    assert select_tool("What is the ROAS in the synthetic advertising scenario?") == "get_synthetic_campaign_kpis"


def test_mlflow_records_a_local_run(tmp_path) -> None:
    from src import tracking

    original = tracking.tracking_dir
    tracking.tracking_dir = lambda: tmp_path / "mlruns"
    try:
        run_id = log_experiment("unit-test", "demo", {"model": "ridge"}, {"mae": 1.5, "skipped": None})
    finally:
        tracking.tracking_dir = original
    assert run_id
    assert (tmp_path / "mlruns").exists()
