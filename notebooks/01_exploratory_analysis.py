"""Print booking KPIs from the local database."""

import duckdb

from src.analytics.metrics import summarize_kpis
from src.config import duckdb_path


def main() -> None:
    connection = duckdb.connect(str(duckdb_path()), read_only=True)
    try:
        bookings = connection.execute("SELECT * FROM fact_bookings").fetchdf()
    finally:
        connection.close()
    summary = summarize_kpis(bookings)
    for key, value in summary.items():
        if key != "booking_channel_share":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
