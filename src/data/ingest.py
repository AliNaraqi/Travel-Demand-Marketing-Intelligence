from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import duckdb
import pandas as pd

from src.config import data_dir, duckdb_path, load_config
from src.data.features import build_features
from src.data.validate import validate_source

SQL_FILES = ("kpi_views.sql", "booking_analysis.sql", "market_segments.sql")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_sources(raw_dir: Path) -> list[Path]:
    combined = raw_dir / "hotels.csv"
    if combined.exists():
        return [combined]
    named = [raw_dir / name for name in ("H1.csv", "H2.csv", "resort.csv", "city.csv")]
    found = [path for path in named if path.exists()]
    if found:
        return found
    return []


def read_sources(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path, low_memory=False)
        if "hotel_type" not in frame.columns and "hotel" in frame.columns:
            frame["hotel_type"] = frame["hotel"]
        if "hotel_type" not in frame.columns:
            name = path.stem.lower()
            if name in {"h1", "resort"}:
                frame["hotel_type"] = "Resort Hotel"
            elif name in {"h2", "city"}:
                frame["hotel_type"] = "City Hotel"
        frame["source_file"] = path.name
        frames.append(frame)
    if not frames:
        raise ValueError("No source CSV files were found.")
    return pd.concat(frames, ignore_index=True)


def ensure_source(raw_dir: Path, analytics: dict, download: bool) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    found = discover_sources(raw_dir)
    if found:
        return found
    if not download:
        raise ValueError(f"No source CSV files in {raw_dir}.")
    dataset = analytics["dataset"]
    destination = raw_dir / dataset["combined_filename"]
    urlretrieve(dataset["download_url"], destination)
    return [destination]


def _execute_script(connection: duckdb.DuckDBPyConnection, script: str) -> None:
    for part in script.split(";"):
        lines = [line for line in part.splitlines() if line.strip() and not line.strip().startswith("--")]
        statement = "\n".join(lines).strip()
        if statement:
            connection.execute(statement)


def load_database(frame: pd.DataFrame, database: Path, sql_dir: Path) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    if database.exists():
        database.unlink()
    connection = duckdb.connect(str(database))
    try:
        connection.register("bookings_df", frame)
        connection.execute("CREATE TABLE fact_bookings AS SELECT * FROM bookings_df")
        for name in SQL_FILES:
            _execute_script(connection, (sql_dir / name).read_text())
    finally:
        connection.close()


def run_pipeline(raw_dir: Path, processed_dir: Path, download: bool = False, sql_dir: Path | None = None) -> dict:
    analytics = load_config("analytics.yaml")
    paths = ensure_source(raw_dir, analytics, download=download)
    source = read_sources(paths)
    quality = validate_source(source)
    features = build_features(source, analytics)
    processed_dir.mkdir(parents=True, exist_ok=True)
    bookings_path = processed_dir / "fact_bookings.parquet"
    features.to_parquet(bookings_path, index=False)
    database = processed_dir / "travel.duckdb"
    load_database(features, database, sql_dir or Path(__file__).resolve().parents[2] / "sql")
    manifest = {
        "citation": analytics["dataset"]["citation"],
        "rows_read": int(len(source)),
        "rows_written": int(len(features)),
        "eligible_rows": int(features["eligible"].sum()),
        "observed_booking_dates": int(features["booking_date_observed"].sum()),
        "sources": [{"file": path.name, "sha256": sha256_file(path)} for path in paths],
        "quality": quality,
        "adr_policy": (
            "Negative ADR and ADR above the configured extreme threshold stay on the booking "
            "and are excluded from ADR averages and estimated booking value."
        ),
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    root_data = data_dir()
    manifest = run_pipeline(root_data / "raw", root_data / "processed", download=True)
    print(
        f"Ingested {manifest['rows_written']} bookings "
        f"({manifest['eligible_rows']} eligible) into {duckdb_path()}"
    )


if __name__ == "__main__":
    main()
