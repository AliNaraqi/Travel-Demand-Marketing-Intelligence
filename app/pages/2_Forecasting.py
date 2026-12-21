from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import common

import plotly.express as px

st.set_page_config(page_title="Forecasting", layout="wide")
st.title("Demand forecast backtest")
st.caption("Gross scheduled arrivals. The challenger is a ridge model on lags. Intervals are not estimated.")
metrics = common.load_metrics().get("forecast")
if not metrics:
    st.info("Run `python -m src.models.forecasting` to store the backtest.")
else:
    st.dataframe(metrics.get("mean_by_model"), use_container_width=True)
    st.write(metrics.get("target"))
forecasts = common.load_table("fact_forecasts")
if forecasts is not None and not forecasts.empty:
    latest = forecasts["forecast_origin"].max()
    view = forecasts.loc[forecasts["forecast_origin"].eq(latest) & forecasts["horizon_days"].eq(30)]
    st.plotly_chart(
        px.line(view, x="date", y="predicted_bookings", color="model", facet_row="hotel_type", title=f"30-day forecast from {latest}"),
        use_container_width=True,
    )
