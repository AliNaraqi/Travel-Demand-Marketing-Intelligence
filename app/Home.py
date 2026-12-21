from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common
from src.analytics.metrics import summarize_kpis

st.set_page_config(page_title="Travel demand", layout="wide")
st.title("Travel demand overview")
st.caption("Booking KPIs for the historical hotel sample. Estimated value is not verified revenue.")

bookings = common.apply_filters(common.require_bookings())
kpis = summarize_kpis(bookings)
columns = st.columns(4)
columns[0].metric("Eligible bookings", f"{kpis['gross_bookings']:,}")
rate = "n/a" if kpis["cancellation_rate"] is None else f"{kpis['cancellation_rate']:.1%}"
columns[1].metric("Cancellation rate", rate)
adr = "n/a" if kpis["average_recorded_adr"] is None else f"{kpis['average_recorded_adr']:.0f}"
columns[2].metric("Average recorded ADR", adr)
columns[3].metric("Estimated booking value", f"{kpis['estimated_non_canceled_booking_value']:,.0f}")

monthly = (
    bookings.assign(month=bookings["arrival_date"].dt.to_period("M").astype(str))
    .groupby(["month", "hotel_type"], as_index=False)
    .size()
    .rename(columns={"size": "bookings"})
)
st.plotly_chart(px.line(monthly, x="month", y="bookings", color="hotel_type", title="Scheduled arrivals by month"), use_container_width=True)
shares = (
    bookings.groupby("distribution_channel", as_index=False)
    .size()
    .rename(columns={"size": "bookings"})
)
left, right = st.columns(2)
left.plotly_chart(px.bar(shares, x="distribution_channel", y="bookings", title="Booking channel"), use_container_width=True)
right.write("Channel share")
right.dataframe(kpis["booking_channel_share"], use_container_width=True)
