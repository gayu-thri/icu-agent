import duckdb
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "icu.duckdb"
SCHEMA = Path(__file__).parent / "schema.sql"


def get_connection():
    return duckdb.connect(str(DB_PATH))


def init_db():
    conn = get_connection()
    conn.execute(SCHEMA.read_text())
    conn.close()


def execute_query(sql: str) -> list[dict]:
    conn = get_connection()
    try:
        cur = conn.execute(sql)
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in rows]
    finally:
        conn.close()
