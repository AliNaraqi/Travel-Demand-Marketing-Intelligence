from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
_ENTRY = os.environ.get("TDMI_ROOT", str(ROOT))
if _ENTRY not in sys.path:
    sys.path.insert(0, _ENTRY)

from src.config import data_dir, duckdb_path


def require_bookings() -> pd.DataFrame:
    path = duckdb_path()
    if not path.exists():
        st.info("Build the local database with `python -m src.data.ingest`, then reload this page.")
        st.stop()
    frame = _load_bookings(str(path))
    if frame.empty:
        st.warning("The bookings table has no eligible rows.")
        st.stop()
    return frame


@st.cache_data(show_spinner=False)
def _load_bookings(path: str) -> pd.DataFrame:
    connection = duckdb.connect(path, read_only=True)
    try:
        frame = connection.execute("SELECT * FROM fact_bookings WHERE eligible").fetchdf()
    finally:
        connection.close()
    frame["arrival_date"] = pd.to_datetime(frame["arrival_date"])
    frame["booking_date"] = pd.to_datetime(frame["booking_date"])
    return frame


def load_table(name: str) -> pd.DataFrame | None:
    path = duckdb_path()
    if not path.exists():
        return None
    connection = duckdb.connect(str(path), read_only=True)
    try:
        tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
        if name not in tables:
            return None
        return connection.execute(f"SELECT * FROM {name}").fetchdf()
    finally:
        connection.close()


def load_metrics() -> dict:
    path = data_dir() / "processed" / "model_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def apply_filters(frame: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")
    hotels = ["All"] + sorted(frame["hotel_type"].dropna().unique())
    hotel = st.sidebar.selectbox("Hotel type", hotels)
    basis = st.sidebar.selectbox("Date basis", ["Arrival date", "Booking date"])
    column = "arrival_date" if basis == "Arrival date" else "booking_date"
    dated = frame.dropna(subset=[column])
    start = dated[column].min().date()
    end = dated[column].max().date()
    chosen = st.sidebar.date_input("Date range", value=(start, end), min_value=start, max_value=end)
    segments = ["All"] + sorted(frame["market_segment"].dropna().astype(str).unique())
    channels = ["All"] + sorted(frame["distribution_channel"].dropna().astype(str).unique())
    segment = st.sidebar.selectbox("Market segment", segments)
    channel = st.sidebar.selectbox("Distribution channel", channels)
    countries = ["All"] + sorted(frame["country"].dropna().astype(str).unique())
    country = st.sidebar.selectbox("Country (aggregate)", countries)
    st.sidebar.caption("Figures describe the 2015–2017 two-hotel historical sample.")
    filtered = frame
    if hotel != "All":
        filtered = filtered.loc[filtered["hotel_type"].eq(hotel)]
    if isinstance(chosen, tuple) and len(chosen) == 2:
        filtered = filtered.loc[
            filtered[column].dt.date.ge(chosen[0]) & filtered[column].dt.date.le(chosen[1])
        ]
    if segment != "All":
        filtered = filtered.loc[filtered["market_segment"].astype(str).eq(segment)]
    if channel != "All":
        filtered = filtered.loc[filtered["distribution_channel"].astype(str).eq(channel)]
    if country != "All":
        filtered = filtered.loc[filtered["country"].astype(str).eq(country)]
    return filtered
