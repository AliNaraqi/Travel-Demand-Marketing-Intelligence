from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import duckdb
import pandas as pd

from src.advertising.generate import campaign_kpis
from src.agent.tools import (
    analyze_booking_windows,
    analyze_cancellations,
    analyze_seasonality,
    execute_readonly_sql,
    generate_marketing_report,
    get_booking_segments,
    get_demand_forecast,
    get_travel_kpis,
    recommend_marketing_strategy,
    refuse,
)
from src.config import data_dir, duckdb_path


def select_tool(question: str) -> str:
    text = question.lower()
    ad_tokens = ("roas", "cpc", "cpa", "ctr", "impression", "ad spend", "attribution")
    if "synthetic" in text and any(token in text for token in ad_tokens):
        return "get_synthetic_campaign_kpis"
    if any(token in text for token in ad_tokens):
        return "refuse_unsupported_kpi"
    if any(token in text for token in ("prove", "caused", "causal", "incrementality")):
        return "refuse_causal"
    if "report" in text:
        return "generate_marketing_report"
    if "cancel" in text:
        return "analyze_cancellations"
    if "segment" in text:
        return "get_booking_segments"
    if any(token in text for token in ("forecast", "baseline", "naive")):
        return "get_demand_forecast"
    if any(token in text for token in ("how far", "lead time", "lead-time", "booking window")):
        return "analyze_booking_windows"
    if any(token in text for token in ("season", "summer", "winter", "spring", "autumn", "month")):
        return "analyze_seasonality"
    if "select " in text or text.strip().startswith("with "):
        return "execute_readonly_sql"
    if any(token in text for token in ("recommend", "campaign", "marketing", "hypothesis")):
        return "recommend_marketing_strategy"
    return "get_travel_kpis"


class AnalyticsStore:
    def __init__(self, database: Path | None = None):
        self.database = database or duckdb_path()
        self.processed = self.database.parent

    def _table(self, name: str) -> pd.DataFrame | None:
        if not self.database.exists():
            return None
        connection = duckdb.connect(str(self.database), read_only=True)
        try:
            tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
            if name not in tables:
                return None
            return connection.execute(f"SELECT * FROM {name}").fetchdf()
        finally:
            connection.close()

    def bookings(self) -> pd.DataFrame:
        frame = self._table("fact_bookings")
        if frame is None:
            raise FileNotFoundError("Local bookings were not found. Run python -m src.data.ingest.")
        return frame

    def metrics(self) -> dict:
        path = self.processed / "model_metrics.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text())


def answer(question: str, store: AnalyticsStore | None = None, sql: str | None = None) -> dict[str, Any]:
    tool = select_tool(question)
    if tool == "refuse_unsupported_kpi":
        payload = refuse(
            "CTR, CPC, CPA, ROAS, impressions, and attribution are not in the hotel booking dataset. "
            "Ask about the synthetic advertising scenario to see those demonstration metrics."
        )
        return _package(tool, payload, observation=payload["reason"])
    if tool == "get_synthetic_campaign_kpis":
        store = store or AnalyticsStore()
        frame = store._table("synthetic_campaigns")
        if frame is None or frame.empty:
            payload = {"status": "missing", "message": "Run python -m src.advertising.generate first."}
        else:
            payload = campaign_kpis(frame)
        return _package(
            tool,
            payload,
            observation="These advertising rates come from the separate synthetic campaign scenario.",
        )
    if tool == "refuse_causal":
        payload = refuse("This dataset cannot support a causal or incremental claim about a campaign.")
        return _package(tool, payload, observation=payload["reason"])
    store = store or AnalyticsStore()
    bookings = store.bookings()
    metrics = store.metrics()
    if tool == "get_travel_kpis":
        payload = get_travel_kpis(bookings)
        observation = _kpi_sentence(payload)
    elif tool == "analyze_seasonality":
        payload = analyze_seasonality(bookings)
        observation = "Seasonal booking counts are historical arrival patterns for the two hotels."
    elif tool == "analyze_booking_windows":
        payload = analyze_booking_windows(bookings)
        observation = "Lead-time buckets summarize how far before arrival the bookings in this sample were made."
    elif tool == "get_booking_segments":
        payload = get_booking_segments(store._table("segment_profiles"))
        observation = "Segment profiles describe booking behavior in the fitted clusters."
    elif tool == "analyze_cancellations":
        payload = analyze_cancellations(bookings, metrics.get("cancellation"))
        observation = "Cancellation rates by lead-time bucket use the historical label. Model metrics are holdout scores when training has been run."
    elif tool == "get_demand_forecast":
        payload = get_demand_forecast(metrics.get("forecast"), store._table("fact_forecasts"))
        observation = "Forecast quality is a rolling-origin backtest against the seasonal naive baseline."
    elif tool == "recommend_marketing_strategy":
        payload = recommend_marketing_strategy(store._table("mart_marketing_insights"))
        observation = "Each row is an evidence-linked hypothesis with a sample size."
    elif tool == "generate_marketing_report":
        payload = generate_marketing_report(
            bookings,
            store._table("mart_marketing_insights"),
            metrics.get("forecast"),
        )
        observation = "The report separates observed KPIs, stored forecast metrics, and testable hypotheses."
    elif tool == "execute_readonly_sql":
        if not sql:
            raise ValueError("A SQL statement is required for execute_readonly_sql.")
        connection = duckdb.connect(str(store.database), read_only=True)
        try:
            payload = execute_readonly_sql(connection, sql)
        finally:
            connection.close()
        observation = f"The query returned {payload['row_count']} rows after the row limit."
    else:
        raise ValueError(f"Unknown tool {tool}")
    packaged = _package(tool, payload, observation=observation)
    summary = _optional_llm_summary(question, packaged)
    if summary:
        packaged["llm_summary"] = summary
    return packaged


def _kpi_sentence(payload: dict) -> str:
    rate = payload.get("cancellation_rate")
    rate_text = "n/a" if rate is None else f"{rate:.1%}"
    return (
        f"Eligible bookings: {payload['gross_bookings']}. "
        f"Cancellation rate: {rate_text}. "
        f"Estimated non-canceled booking value: {payload['estimated_non_canceled_booking_value']:.0f}."
    )


def _package(tool: str, payload: dict, observation: str) -> dict[str, Any]:
    hypothesis = None
    action = None
    if tool == "recommend_marketing_strategy" and payload.get("hypotheses"):
        first = payload["hypotheses"][0]
        hypothesis = first.get("hypothesis")
        action = first.get("proposed_action")
    return {
        "tool": tool,
        "refused": bool(payload.get("refused")),
        "observation": observation,
        "hypothesis": hypothesis,
        "proposed_action": action,
        "evidence": payload,
    }


def _optional_llm_summary(question: str, packaged: dict) -> str | None:
    import os

    if os.environ.get("LLM_PROVIDER", "ollama").lower() != "ollama":
        return None
    if os.environ.get("TDMI_ENABLE_LLM") != "1":
        return None
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "")
    if not model or model == "your-installed-model":
        return None
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "prompt": (
                "Summarize only the supplied evidence. Do not invent advertising KPIs or causal effects.\n"
                f"Question: {question}\nEvidence: {json.dumps(packaged['evidence'], default=str)[:4000]}"
            ),
        }
    ).encode()
    request = Request(base + "/api/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=3) as response:
            data = json.loads(response.read().decode())
    except Exception:
        return None
    text = data.get("response")
    return text.strip() if isinstance(text, str) and text.strip() else None


def main() -> None:
    import sys

    question = " ".join(sys.argv[1:]) or "What is the cancellation rate?"
    print(json.dumps(answer(question), indent=2, default=str))


if __name__ == "__main__":
    main()
