"""Dispatch tool calls from the agent to local handlers."""
import json
import re

from db.vitals import execute_query
from rag.retrieve import search

FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|ATTACH|COPY|PRAGMA)\b",
    re.IGNORECASE,
)
MAX_ROWS = 100


def handle_query_vitals(sql: str) -> str:
    stripped = sql.strip().rstrip(";")
    head = stripped.lstrip("(").upper()
    if not (head.startswith("SELECT") or head.startswith("WITH")):
        return "ERROR: only SELECT/WITH queries permitted"
    if FORBIDDEN.search(stripped):
        return "ERROR: query contains forbidden keyword"
    try:
        rows = execute_query(stripped)
    except Exception as e:
        return f"ERROR: {e}"
    truncated = rows[:MAX_ROWS]
    payload = {
        "row_count": len(rows),
        "truncated": len(rows) > MAX_ROWS,
        "rows": truncated,
    }
    return json.dumps(payload, default=str)


def handle_search_guidelines(query: str) -> str:
    try:
        chunks = search(query, k=3)
    except Exception as e:
        return f"ERROR: {e}"
    return "\n\n---\n\n".join(chunks)


def dispatch(name: str, args: dict) -> str:
    if name == "query_vitals":
        return handle_query_vitals(args["sql"])
    if name == "search_guidelines":
        return handle_search_guidelines(args["query"])
    return f"ERROR: unknown tool '{name}'"
