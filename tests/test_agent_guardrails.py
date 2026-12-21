from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pytest

from src.agent.assistant import select_tool
from src.agent.guardrails import validate_sql, wrap_limit
from src.agent.tools import execute_readonly_sql, get_travel_kpis
from src.config import ROOT


def test_sql_guardrails_reject_writes_and_external_access() -> None:
    with pytest.raises(ValueError):
        validate_sql("DROP TABLE fact_bookings")
    with pytest.raises(ValueError):
        validate_sql("SELECT * FROM fact_bookings; SELECT 1")
    with pytest.raises(ValueError):
        validate_sql("SELECT * FROM read_parquet('s3://bucket/file.parquet')")
    with pytest.raises(ValueError):
        validate_sql("SELECT * FROM secret_table")
    statement = validate_sql("SELECT COUNT(*) AS bookings FROM fact_bookings")
    assert statement.lower().startswith("select")
    wrapped = wrap_limit("WITH recent AS (SELECT * FROM fact_bookings) SELECT COUNT(*) FROM recent")
    assert "LIMIT 200" in wrapped


def test_benchmark_questions_route_to_the_expected_tool() -> None:
    cases = json.loads((ROOT / "evaluation" / "benchmark_questions.json").read_text())
    assert len(cases) >= 20
    for case in cases:
        assert select_tool(case["question"]) == case["tool"]


def test_readonly_query_and_kpi_number(tmp_path: Path, bookings) -> None:
    database = tmp_path / "travel.duckdb"
    connection = duckdb.connect(str(database))
    connection.register("bookings_df", bookings)
    connection.execute("CREATE TABLE fact_bookings AS SELECT * FROM bookings_df")
    result = execute_readonly_sql(connection, "SELECT COUNT(*) AS bookings FROM fact_bookings WHERE eligible")
    connection.close()
    assert result["rows"][0]["bookings"] == int(bookings["eligible"].sum())
    kpis = get_travel_kpis(bookings)
    assert kpis["cancellation_rate"] == 1 / 6
