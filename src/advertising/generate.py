from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.config import data_dir, duckdb_path

HOTELS = ("City Hotel", "Resort Hotel")
SEASONS = ("Winter", "Spring", "Summer", "Autumn")
CHANNELS = ("Search", "Social", "Display")
YEARS = (2016, 2017)
SOURCE_LABEL = "synthetic"


def generate_campaigns(seed: int = 42) -> pd.DataFrame:
    """Build a separate synthetic campaign scenario.

    These rows are not observed ad exposure, not joined to hotel bookings,
    and not an estimate of incremental lift.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for year, hotel, season, channel in product(YEARS, HOTELS, SEASONS, CHANNELS):
        impressions = int(rng.integers(20_000, 120_000))
        click_rate = float(rng.uniform(0.008, 0.06))
        clicks = int(round(impressions * click_rate))
        cost_per_click = float(rng.uniform(0.40, 2.50))
        spend = round(clicks * cost_per_click, 2)
        conversion = float(rng.uniform(0.02, 0.12))
        bookings = int(round(clicks * conversion))
        value_per_booking = float(rng.uniform(80, 220))
        rows.append(
            {
                "campaign_id": f"{year}-{hotel[:4].lower()}-{season[:2].lower()}-{channel[:3].lower()}",
                "year": year,
                "hotel_type": hotel,
                "season": season,
                "channel": channel,
                "impressions": impressions,
                "clicks": clicks,
                "spend": spend,
                "synthetic_bookings": bookings,
                "synthetic_booking_value": round(bookings * value_per_booking, 2),
                "data_source": SOURCE_LABEL,
            }
        )
    frame = pd.DataFrame(rows)
    frame["note"] = (
        "Synthetic scenario for advertising-KPI demonstration. "
        "Not measured from the hotel booking file."
    )
    return frame


def campaign_kpis(frame: pd.DataFrame) -> dict:
    impressions = float(frame["impressions"].sum()) if len(frame) else 0.0
    clicks = float(frame["clicks"].sum()) if len(frame) else 0.0
    spend = float(frame["spend"].sum()) if len(frame) else 0.0
    bookings = float(frame["synthetic_bookings"].sum()) if len(frame) else 0.0
    value = float(frame["synthetic_booking_value"].sum()) if len(frame) else 0.0
    return {
        "data_source": SOURCE_LABEL,
        "campaigns": int(len(frame)),
        "impressions": int(impressions),
        "clicks": int(clicks),
        "spend": spend,
        "synthetic_bookings": int(bookings),
        "synthetic_booking_value": value,
        "ctr": None if impressions == 0 else clicks / impressions,
        "cpc": None if clicks == 0 else spend / clicks,
        "cpa": None if bookings == 0 else spend / bookings,
        "roas": None if spend == 0 else value / spend,
        "note": "Synthetic scenario only. These rates are not observed advertising performance and are not incremental lift.",
    }


def publish(frame: pd.DataFrame, csv_path: Path, database: Path) -> dict:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False)
    if database.exists():
        connection = duckdb.connect(str(database))
        try:
            connection.register("campaign_df", frame)
            connection.execute("CREATE OR REPLACE TABLE synthetic_campaigns AS SELECT * FROM campaign_df")
        finally:
            connection.close()
    summary = campaign_kpis(frame)
    summary["csv"] = str(csv_path)
    return summary


def main() -> None:
    frame = generate_campaigns()
    destination = data_dir() / "synthetic" / "campaigns.csv"
    summary = publish(frame, destination, duckdb_path())
    print(json.dumps({key: summary[key] for key in ("campaigns", "ctr", "cpc", "cpa", "roas", "csv")}, indent=2))


if __name__ == "__main__":
    main()
