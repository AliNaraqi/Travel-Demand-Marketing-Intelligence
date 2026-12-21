from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

import plotly.express as px

from src.analytics.booking_windows import booking_window_matrix
from src.analytics.seasonality import hotel_season_comparison, monthly_arrivals

st.set_page_config(page_title="Seasonality", layout="wide")
st.title("Seasonality and booking windows")
st.caption("Partial months stay visible and are flagged. Two years is a short seasonal history.")
bookings = common.apply_filters(common.require_bookings())
months = monthly_arrivals(bookings)
st.plotly_chart(px.bar(months, x="arrival_month", y="bookings", color="hotel_type", title="Monthly arrivals"), use_container_width=True)
st.dataframe(months, use_container_width=True)
st.subheader("Hotel and season")
st.dataframe(hotel_season_comparison(bookings), use_container_width=True)
st.subheader("Lead-time buckets")
st.dataframe(booking_window_matrix(bookings), use_container_width=True)
