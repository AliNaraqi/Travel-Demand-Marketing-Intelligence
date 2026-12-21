from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

from src.marketing.recommendations import build_recommendations

st.set_page_config(page_title="Marketing", layout="wide")
st.title("Marketing hypotheses")
st.caption("Rules use the filtered historical bookings. Each row is a test, not a measured advertising result.")
bookings = common.apply_filters(common.require_bookings())
insights = build_recommendations(bookings)
if insights.empty:
    st.write("No rule fired for this filter. Widen the date range or lower the volume thresholds in configs/analytics.yaml.")
else:
    st.dataframe(insights, use_container_width=True)
    st.download_button("Download hypotheses", insights.to_csv(index=False).encode(), file_name="marketing_hypotheses.csv")
