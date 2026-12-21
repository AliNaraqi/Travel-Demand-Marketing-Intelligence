from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common
from src.advertising.generate import campaign_kpis

st.set_page_config(page_title="Synthetic advertising", layout="wide")
st.title("Synthetic advertising scenario")
st.caption("Separate generated campaign file. These CTR, CPC, CPA, and ROAS figures are not observed hotel-booking outcomes and are not incremental lift.")

frame = common.load_table("synthetic_campaigns")
if frame is None or frame.empty:
    st.info("Run `python -m src.advertising.generate` to create the synthetic campaign table.")
    st.stop()

hotels = ["All"] + sorted(frame["hotel_type"].unique())
channels = ["All"] + sorted(frame["channel"].unique())
hotel = st.sidebar.selectbox("Hotel type", hotels, key="ad_hotel")
channel = st.sidebar.selectbox("Ad channel", channels, key="ad_channel")
view = frame
if hotel != "All":
    view = view.loc[view["hotel_type"].eq(hotel)]
if channel != "All":
    view = view.loc[view["channel"].eq(channel)]

kpis = campaign_kpis(view)
columns = st.columns(4)
columns[0].metric("CTR", "n/a" if kpis["ctr"] is None else f"{kpis['ctr']:.2%}")
columns[1].metric("CPC", "n/a" if kpis["cpc"] is None else f"{kpis['cpc']:.2f}")
columns[2].metric("CPA", "n/a" if kpis["cpa"] is None else f"{kpis['cpa']:.2f}")
columns[3].metric("ROAS", "n/a" if kpis["roas"] is None else f"{kpis['roas']:.2f}")
st.write(kpis["note"])

by_channel = (
    view.groupby("channel", as_index=False)
    .agg(spend=("spend", "sum"), synthetic_booking_value=("synthetic_booking_value", "sum"))
)
by_channel["roas"] = by_channel["synthetic_booking_value"] / by_channel["spend"]
st.plotly_chart(px.bar(by_channel, x="channel", y="roas", title="Synthetic ROAS by channel"), use_container_width=True)
st.dataframe(view.drop(columns=["note"], errors="ignore"), use_container_width=True)
