from __future__ import annotations

import re

APPROVED_RELATIONS = {
    "fact_bookings",
    "mart_daily_arrivals",
    "mart_daily_booking_creation",
    "mart_market_segments",
    "mart_booking_windows",
    "kpi_monthly_arrivals",
    "fact_forecasts",
    "fact_cancellation_scores",
    "segment_profiles",
    "mart_marketing_insights",
    "synthetic_campaigns",
}

_BANNED = re.compile(
    r"\b(insert|update|delete|drop|alter|create|copy|attach|detach|pragma|install|load|export|call|grant|revoke|truncate)\b",
    re.IGNORECASE,
)
_EXTERNAL = re.compile(
    r"(read_parquet|read_csv|read_json|httpfs|\bhttp://|\bhttps://|\bs3://)",
    re.IGNORECASE,
)
_RELATION = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_]*)", re.IGNORECASE)
_CTE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s*\(", re.IGNORECASE)


def validate_sql(sql: str) -> str:
    """Return a single read-only statement, or raise ValueError."""
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].strip()
    if ";" in text:
        raise ValueError("Only one read-only SQL statement is allowed.")
    if not re.match(r"(?is)^(select|with)\b", text):
        raise ValueError("Only a read-only SELECT query is allowed.")
    if _BANNED.search(text):
        raise ValueError("The query contains a blocked statement.")
    if _EXTERNAL.search(text):
        raise ValueError("External data access is blocked.")
    cte_names = {name.lower() for name in _CTE.findall(text)}
    relations = {name.lower() for name in _RELATION.findall(text)}
    if not relations:
        raise ValueError("The query must read an approved view.")
    unknown = sorted(relation for relation in relations if relation not in APPROVED_RELATIONS and relation not in cte_names)
    if unknown:
        raise ValueError("Unapproved relation: " + ", ".join(unknown))
    return text


def wrap_limit(sql: str, limit: int = 200) -> str:
    statement = validate_sql(sql)
    return f"SELECT * FROM ({statement}) AS agent_query LIMIT {int(limit)}"
