from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

st.set_page_config(page_title="Booking intelligence", layout="wide")
st.title("Booking segments")
st.caption("Clusters describe bookings. They are fit on the full eligible sample and are not customer lifetime-value segments.")
profiles = common.load_table("segment_profiles")
if profiles is None or profiles.empty:
    st.info("Run `python -m src.models.segmentation` to fit the booking segments.")
else:
    st.dataframe(profiles, use_container_width=True)
    metrics = common.load_metrics().get("segmentation", {})
    st.write(
        {
            "silhouette_on_sample": metrics.get("silhouette_sample"),
            "adjusted_rand_second_seed": metrics.get("adjusted_rand_second_seed"),
        }
    )
