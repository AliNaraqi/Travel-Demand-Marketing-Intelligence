from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import data_dir, duckdb_path, load_config
from src.tracking import log_experiment

CLUSTER_FEATURES = ["lead_time", "recorded_adr", "stay_nights", "party_size", "is_repeated_guest"]


def label_profile(row: pd.Series, adr_cutoff: float) -> str:
    """Name a segment from its measured profile. Labels are descriptive, not people."""
    if float(row["repeat_guest_booking_rate"]) >= 0.2:
        return "Repeat-guest bookings"
    if float(row["median_lead_time"]) >= 90:
        return "Early planners"
    if float(row["median_lead_time"]) <= 7:
        return "Last-minute bookings"
    if float(row["median_adr"]) >= adr_cutoff:
        return "Premium bookings"
    if float(row["median_stay_nights"]) >= 5:
        return "Extended stays"
    return "Mixed booking pattern"


def profile_clusters(frame: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    work = frame.copy()
    work["segment_id"] = labels
    usable_adr = work["adr"].where(work["adr_issue"].eq("ok"))
    work["recorded_adr"] = usable_adr
    rows = []
    for segment_id, group in work.groupby("segment_id"):
        value_mask = group["is_canceled"].eq(0) & group["adr_issue"].eq("ok")
        value = float((group.loc[value_mask, "adr"] * group.loc[value_mask, "stay_nights"]).sum())
        rows.append(
            {
                "segment_id": int(segment_id),
                "bookings": int(len(group)),
                "median_lead_time": float(group["lead_time"].median()),
                "median_adr": float(group["recorded_adr"].median()) if group["recorded_adr"].notna().any() else None,
                "median_stay_nights": float(group["stay_nights"].median()),
                "average_party_size": float(group["party_size"].mean()),
                "repeat_guest_booking_rate": float(group["is_repeated_guest"].mean()),
                "cancellation_rate": float(group["is_canceled"].mean()),
                "estimated_booking_value": value,
                "estimated_value_per_booking": value / len(group),
            }
        )
    profiles = pd.DataFrame(rows)
    adr_values = profiles["median_adr"].dropna()
    cutoff = float(adr_values.quantile(0.75)) if len(adr_values) else 0.0
    profiles["segment_label"] = profiles.apply(lambda row: label_profile(row, cutoff), axis=1)
    profiles["interpretation"] = (
        "Booking behavioral segment. No stable guest identifier is available, so this is not a customer lifetime-value segment."
    )
    return profiles.sort_values("segment_id").reset_index(drop=True)


def fit_segments(frame: pd.DataFrame, n_clusters: int, random_state: int, silhouette_sample: int) -> dict:
    eligible = frame.loc[frame["eligible"]].copy()
    if eligible.empty:
        raise ValueError("No eligible bookings are available for segmentation.")
    eligible["recorded_adr"] = eligible["adr"].where(eligible["adr_issue"].eq("ok"))
    eligible["recorded_adr"] = eligible["recorded_adr"].fillna(eligible["recorded_adr"].median())
    matrix = eligible[CLUSTER_FEATURES].astype(float)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    clusters = max(2, min(n_clusters, len(eligible) - 1))
    model = KMeans(n_clusters=clusters, n_init=10, random_state=random_state)
    labels = model.fit_predict(scaled)
    other = KMeans(n_clusters=clusters, n_init=10, random_state=random_state + 1)
    other_labels = other.fit_predict(scaled)
    sample_size = min(silhouette_sample, len(scaled))
    silhouette = None
    if clusters > 1 and sample_size > clusters:
        silhouette = float(silhouette_score(scaled, labels, sample_size=sample_size, random_state=random_state))
    profiles = profile_clusters(eligible, labels)
    return {
        "n_clusters": clusters,
        "silhouette_sample": None if silhouette is None else silhouette,
        "adjusted_rand_second_seed": float(adjusted_rand_score(labels, other_labels)),
        "profiles": profiles,
    }


def run_segmentation(database: Path, output_dir: Path) -> dict:
    config = load_config("models.yaml")
    connection = duckdb.connect(str(database), read_only=True)
    try:
        bookings = connection.execute("SELECT * FROM fact_bookings").fetchdf()
    finally:
        connection.close()
    fitted = fit_segments(
        bookings,
        n_clusters=int(config["segmentation"]["n_clusters"]),
        random_state=int(config["random_state"]),
        silhouette_sample=int(config["segmentation"]["silhouette_sample"]),
    )
    profiles = fitted["profiles"]
    output_dir.mkdir(parents=True, exist_ok=True)
    profiles.to_parquet(output_dir / "segment_profiles.parquet", index=False)
    connection = duckdb.connect(str(database))
    try:
        connection.register("segment_df", profiles)
        connection.execute("CREATE OR REPLACE TABLE segment_profiles AS SELECT * FROM segment_df")
    finally:
        connection.close()
    return {
        "n_clusters": fitted["n_clusters"],
        "silhouette_sample": fitted["silhouette_sample"],
        "adjusted_rand_second_seed": fitted["adjusted_rand_second_seed"],
        "profiles": profiles.to_dict(orient="records"),
    }


def main() -> None:
    processed = data_dir() / "processed"
    summary = run_segmentation(duckdb_path(), processed)
    metrics_path = processed / "model_metrics.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    existing["segmentation"] = summary
    metrics_path.write_text(json.dumps(existing, indent=2, default=str))
    run_id = log_experiment(
        "travel-demand",
        "booking-segments",
        {"n_clusters": summary["n_clusters"]},
        {
            "silhouette_sample": summary["silhouette_sample"],
            "adjusted_rand_second_seed": summary["adjusted_rand_second_seed"],
        },
    )
    print(f"Wrote {summary['n_clusters']} booking segments. MLflow run {run_id}.")


if __name__ == "__main__":
    main()
