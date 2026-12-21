from __future__ import annotations

import pandas as pd

from src.analytics.metrics import _eligible


def booking_window_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    eligible = _eligible(frame)
    if eligible.empty:
        return pd.DataFrame(
            columns=[
                "hotel_type",
                "season",
                "lead_time_bucket",
                "bookings",
                "median_lead_time",
                "lead_time_p25",
                "lead_time_p75",
                "cancellation_rate",
                "average_recorded_adr",
            ]
        )
    rows = []
    grouped = eligible.groupby(["hotel_type", "season", "lead_time_bucket"], dropna=False)
    for keys, group in grouped:
        adr = group.loc[group["adr_issue"].eq("ok"), "adr"]
        rows.append(
            {
                "hotel_type": keys[0],
                "season": keys[1],
                "lead_time_bucket": keys[2],
                "bookings": int(len(group)),
                "median_lead_time": float(group["lead_time"].median()),
                "lead_time_p25": float(group["lead_time"].quantile(0.25)),
                "lead_time_p75": float(group["lead_time"].quantile(0.75)),
                "cancellation_rate": float(group["is_canceled"].mean()),
                "average_recorded_adr": None if adr.empty else float(adr.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["hotel_type", "season", "lead_time_bucket"]).reset_index(drop=True)
