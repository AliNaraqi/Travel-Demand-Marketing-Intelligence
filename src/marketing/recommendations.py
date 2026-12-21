from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from src.analytics.metrics import _eligible, summarize_kpis
from src.config import data_dir, duckdb_path, load_config

UNCERTAINTY = (
    "Historical association in a two-hotel sample. This is a hypothesis to test, not a proven campaign effect. "
    "The dataset has no ad exposure, spend, or attribution."
)


def _insight(**fields) -> dict:
    fields.setdefault("uncertainty", UNCERTAINTY)
    fields.setdefault("date_basis", "scheduled arrival date")
    return fields


def build_recommendations(frame: pd.DataFrame, analytics: dict | None = None) -> pd.DataFrame:
    config = analytics or load_config("analytics.yaml")
    eligible = _eligible(frame)
    insights: list[dict] = []
    if eligible.empty:
        return pd.DataFrame(insights)
    overall_cancel = float(eligible["is_canceled"].mean())

    for hotel, hotel_rows in eligible.groupby("hotel_type"):
        seasons = (
            hotel_rows.groupby("season")
            .agg(bookings=("booking_id", "size"), median_lead_time=("lead_time", "median"))
            .reset_index()
        )
        if not seasons.empty:
            peak = seasons.sort_values("bookings", ascending=False).iloc[0]
            if float(peak["median_lead_time"]) >= 61:
                insights.append(
                    _insight(
                        hotel_type=hotel,
                        segment=str(peak["season"]),
                        period=str(peak["season"]),
                        pattern="Recurring seasonal demand with a long booking lead time",
                        hypothesis="Test launching the seasonal message before the typical booking window.",
                        proposed_action="Schedule a test that starts at least one lead-time bucket earlier than the median.",
                        experiment="Holdout or geo-split test of early versus usual launch timing.",
                        success_metric="Non-canceled bookings and estimated booking value versus the comparison period.",
                        sample_size=int(peak["bookings"]),
                        kpi_name="median_lead_time_days",
                        kpi_value=float(peak["median_lead_time"]),
                        comparison_value=float(seasons["median_lead_time"].median()),
                    )
                )
        months = hotel_rows.groupby("arrival_month").size()
        if len(months) >= 6:
            low_month = months.idxmin()
            typical = float(months.median())
            if int(months.min()) < 0.75 * typical:
                insights.append(
                    _insight(
                        hotel_type=hotel,
                        segment="all bookings",
                        period=str(low_month),
                        pattern="Arrival month with booking volume below the hotel's typical month",
                        hypothesis="Test a promotional message in the low-volume arrival month.",
                        proposed_action="Run a limited promotion aimed at that arrival month and measure incremental bookings.",
                        experiment="Time-boxed offer with a pre-declared success threshold.",
                        success_metric="Gross bookings and cancellation rate versus the same hotel's median month.",
                        sample_size=int(months.min()),
                        kpi_name="monthly_bookings",
                        kpi_value=float(months.min()),
                        comparison_value=typical,
                    )
                )
        short = hotel_rows["lead_time_bucket"].eq("0-7").mean()
        if short >= float(config.get("short_window_share", 0.25)):
            insights.append(
                _insight(
                    hotel_type=hotel,
                    segment="0-7 day lead time",
                    period="full sample",
                    pattern="A large share of bookings are made within a week of arrival",
                    hypothesis="Test near-term availability messaging.",
                    proposed_action="Trial a short-lead message and compare it with the current always-on message.",
                    experiment="Creative test on the short-lead audience definition.",
                    success_metric="Short-lead non-canceled bookings and recorded ADR.",
                    sample_size=int(hotel_rows["lead_time_bucket"].eq("0-7").sum()),
                    kpi_name="share_of_bookings_lead_time_0_7",
                    kpi_value=float(short),
                    comparison_value=float(config.get("short_window_share", 0.25)),
                )
            )
        segments = (
            hotel_rows.groupby("market_segment")
            .agg(bookings=("booking_id", "size"), cancellation_rate=("is_canceled", "mean"))
            .reset_index()
        )
        min_bookings = int(config.get("high_cancellation_min_bookings", 200))
        lift = float(config.get("high_cancellation_lift", 0.05))
        for _, segment in segments.iterrows():
            if int(segment["bookings"]) >= min_bookings and float(segment["cancellation_rate"]) >= overall_cancel + lift:
                insights.append(
                    _insight(
                        hotel_type=hotel,
                        segment=str(segment["market_segment"]),
                        period="full sample",
                        pattern="Market segment cancellation rate is above the portfolio rate",
                        hypothesis="Investigate booking policy and test a reminder for this segment.",
                        proposed_action="Review deposit and change rules, then test a reminder rather than suppressing the segment.",
                        experiment="Reminder versus no reminder on new bookings in the segment.",
                        success_metric="Cancellation rate and non-canceled booking value.",
                        sample_size=int(segment["bookings"]),
                        kpi_name="cancellation_rate",
                        kpi_value=float(segment["cancellation_rate"]),
                        comparison_value=overall_cancel,
                    )
                )
        countries = hotel_rows["country"].dropna().value_counts()
        floor = int(config.get("country_min_bookings", 50))
        if not countries.empty and int(countries.iloc[0]) >= floor:
            insights.append(
                _insight(
                    hotel_type=hotel,
                    segment=f"country {countries.index[0]}",
                    period="full sample",
                    pattern="One origin country contributes a large share of historical bookings",
                    hypothesis="Explore aggregate geographic targeting for that origin. Do not target individual guests.",
                    proposed_action="Test market-level creative for the high-volume origin.",
                    experiment="Aggregate market test with a minimum-volume cutoff.",
                    success_metric="Bookings from that origin versus a holdout period.",
                    sample_size=int(countries.iloc[0]),
                    kpi_name="origin_bookings",
                    kpi_value=float(countries.iloc[0]),
                    comparison_value=float(floor),
                )
            )
        value_floor = int(config.get("value_segment_min_bookings", 200))
        value_rows = []
        for bucket, group in hotel_rows.groupby("lead_time_bucket"):
            if len(group) < value_floor:
                continue
            mask = group["is_canceled"].eq(0) & group["adr_issue"].eq("ok")
            total = float((group.loc[mask, "adr"] * group.loc[mask, "stay_nights"]).sum())
            value_rows.append((bucket, len(group), total / len(group)))
        if value_rows:
            bucket, count, per_booking = max(value_rows, key=lambda item: item[2])
            insights.append(
                _insight(
                    hotel_type=hotel,
                    segment=f"lead time {bucket}",
                    period="full sample",
                    pattern="This lead-time bucket has the highest estimated value per booking",
                    hypothesis="Test a premium package aimed at bookings in this lead-time bucket.",
                    proposed_action="Offer the package only inside a measured test.",
                    experiment="Package versus standard offer, split within the lead-time bucket.",
                    success_metric="Estimated non-canceled booking value per booking.",
                    sample_size=int(count),
                    kpi_name="estimated_value_per_booking",
                    kpi_value=float(per_booking),
                    comparison_value=float(summarize_kpis(hotel_rows)["estimated_non_canceled_booking_value"] / len(hotel_rows)),
                )
            )
    result = pd.DataFrame(insights)
    if result.empty:
        return result
    result.insert(0, "insight_id", [f"insight-{index}" for index in range(1, len(result) + 1)])
    return result


def run_recommendations(database: Path, output_dir: Path) -> dict:
    connection = duckdb.connect(str(database), read_only=True)
    try:
        bookings = connection.execute("SELECT * FROM fact_bookings").fetchdf()
    finally:
        connection.close()
    insights = build_recommendations(bookings)
    output_dir.mkdir(parents=True, exist_ok=True)
    insights.to_parquet(output_dir / "mart_marketing_insights.parquet", index=False)
    connection = duckdb.connect(str(database))
    try:
        connection.register("insight_df", insights)
        connection.execute("CREATE OR REPLACE TABLE mart_marketing_insights AS SELECT * FROM insight_df")
    finally:
        connection.close()
    return {"insights": int(len(insights))}


def main() -> None:
    processed = data_dir() / "processed"
    summary = run_recommendations(duckdb_path(), processed)
    metrics_path = processed / "model_metrics.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    existing["recommendations"] = summary
    metrics_path.write_text(json.dumps(existing, indent=2, default=str))
    print(f"Wrote {summary['insights']} marketing hypotheses.")


if __name__ == "__main__":
    main()
