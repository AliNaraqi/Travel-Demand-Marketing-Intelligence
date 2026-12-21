# Travel Demand & Marketing Intelligence

Historical hotel-booking analytics for demand patterns, booking windows, a forecast backtest, booking segments, cancellation scores, and evidence-linked marketing hypotheses.

The planning document is `Travel-Demand-Marketing-Intelligence.md`. The runnable code is in this repository:

| Path | Role |
|---|---|
| `src/data/` | CSV ingest, validation, date and lead-time features, DuckDB load |
| `src/analytics/` | KPI definitions, seasonality, booking-window matrix |
| `src/models/` | Seasonal-naive and ridge forecast backtests, K-means segments, cancellation models |
| `src/marketing/` | Rule-based campaign hypotheses tied to sample size and KPIs |
| `src/agent/` | Tool routing, read-only SQL guardrails, structured answers |
| `sql/` | DuckDB views for arrivals, booking creation, segments, and lead time |
| `app/` | Streamlit dashboard |
| `tests/` | Deterministic tests for KPIs, leakage, forecasts, and agent guardrails |
| `evaluation/` | 20 benchmark questions and a routing check |

Figures from this project describe two hotels with scheduled arrivals from July 2015 through August 2017. Estimated booking value is recorded ADR times reserved nights. It is not revenue. The data has no ad spend, impressions, or campaign assignment, so CTR, CPC, CPA, and ROAS are refused.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m src.data.ingest
python -m src.models.forecasting
python -m src.models.segmentation
python -m src.models.cancellation
python -m src.marketing.recommendations
streamlit run app/Home.py
python -m pytest -q
python -m evaluation.evaluate_agent
```

`python -m src.data.ingest` downloads the TidyTuesday release of the Antonio, de Almeida, and Nunes (2019) hotel booking demand dataset into `data/raw/` when that folder is empty. The paper is CC BY 4.0. Source files and the DuckDB database stay local and are gitignored.

The dashboard and the assistant answer from the local database. Set `TDMI_ENABLE_LLM=1` and `OLLAMA_MODEL` only if you want a local model to summarize tool output. The deterministic pages do not need a model.

## Checks

- KPI rates are null when the denominator is zero.
- Negative ADR and ADR above the configured extreme stay on the booking and are left out of ADR averages and estimated value.
- Zero-night stays are kept.
- Forecast backtests train only on dates before the origin.
- Cancellation features exclude reservation status, reservation status date, assigned room, and booking changes.
- The agent allows one read-only `SELECT` against approved views and rejects writes and external reads.

Measured results from the local run are in `docs/evaluation.md`. On this extract the ridge lag model had lower backtest MAE than the weekly seasonal naive model at 7 and 30 days, and the cancellation holdout ROC-AUC was about 0.81. Those numbers describe this historical file only.


## Synthetic advertising and MLflow

`python -m src.advertising.generate` writes a separate synthetic campaign file to `data/synthetic/campaigns.csv`. Those CTR, CPC, CPA, and ROAS figures are a demonstration scenario. They are not observed advertising results from the hotel bookings.

Forecast, segmentation, and cancellation runs are logged to `mlruns/mlflow.db`.

Screenshots and the written results are in `outputs/platform/`. The summary is `outputs/platform/output.md`.
