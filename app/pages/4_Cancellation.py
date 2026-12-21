from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

import plotly.express as px

st.set_page_config(page_title="Cancellations", layout="wide")
st.title("Cancellation intelligence")
st.caption("Holdout scores support a review. They are not a reason to refuse a traveler.")
bookings = common.apply_filters(common.require_bookings())
rates = (
    bookings.groupby("lead_time_bucket", as_index=False)
    .agg(bookings=("booking_id", "size"), cancellation_rate=("is_canceled", "mean"))
    .sort_values("cancellation_rate", ascending=False)
)
st.plotly_chart(px.bar(rates, x="lead_time_bucket", y="cancellation_rate", title="Cancellation rate by lead time"), use_container_width=True)
st.dataframe(rates, use_container_width=True)
model = common.load_metrics().get("cancellation")
if not model:
    st.info("Run `python -m src.models.cancellation` for chronological holdout metrics.")
else:
    st.write(f"Split date {model['split_date']}. Maturity gap {model['maturity_gap_days']} days.")
    logistic = model["models"]["logistic_regression"]
    summary = {}
    for name, report in model["models"].items():
        summary[name] = {key: value for key, value in report.items() if key not in {"calibration", "feature_importance"}}
    st.json(summary)
    st.subheader("Logistic coefficients, grouped")
    st.dataframe(logistic.get("feature_importance"), use_container_width=True)
    calibration = logistic.get("calibration") or []
    if calibration:
        st.plotly_chart(px.scatter(calibration, x="mean_predicted", y="fraction_canceled", size="count", title="Calibration"), use_container_width=True)
