"""Database utilities for SQLite storage with idempotent UPSERT and logging."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Mapping, Any

from src.config import DB_PATH, SCHEMA_PATH


def init_db(db_path: Path = DB_PATH) -> None:
    """Create database file and initialize all tables from sql/schema.sql."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(schema_sql)
        conn.commit()


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    """Context manager returning a SQLite connection with Row factory."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert_trade_records(
    records: Iterable[Mapping[str, Any]],
    db_path: Path = DB_PATH,
) -> int:
    """
    Insert trade records idempotently using SQLite ON CONFLICT DO UPDATE.
    Re-running the pipeline updates trade_value/retrieved_at without creating duplicates.
    """
    rows = [
        (
            r["reporter"],
            r["partner"],
            r["hs_code"],
            r["produk_label"],
            int(r["year"]),
            r["trade_flow"],
            float(r["trade_value"]),
            r["source"],
            r["retrieved_at"],
        )
        for r in records
    ]
    if not rows:
        return 0

    sql = """
        INSERT INTO raw_trade_data (
            reporter, partner, hs_code, produk_label,
            year, trade_flow, trade_value, source, retrieved_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(reporter, partner, hs_code, year, trade_flow, source)
        DO UPDATE SET
            produk_label = excluded.produk_label,
            trade_value  = excluded.trade_value,
            retrieved_at = excluded.retrieved_at
    """
    with get_connection(db_path) as conn:
        conn.executemany(sql, rows)
    return len(rows)


def log_acquisition_event(
    run_id: str,
    partner: str,
    year: int,
    trade_flow: str,
    hs_count: int,
    status: str,
    records_fetched: int,
    records_upserted: int,
    http_status: int | None,
    attempts: int,
    error_message: str | None,
    duration_ms: int,
    executed_at: str,
    db_path: Path = DB_PATH,
) -> None:
    """Persist structured acquisition batch outcome into acquisition_logs table."""
    sql = """
        INSERT INTO acquisition_logs (
            run_id, partner, year, trade_flow, hs_count, status,
            records_fetched, records_upserted, http_status,
            attempts, error_message, duration_ms, executed_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_connection(db_path) as conn:
        conn.execute(
            sql,
            (
                run_id,
                partner,
                year,
                trade_flow,
                hs_count,
                status,
                records_fetched,
                records_upserted,
                http_status,
                attempts,
                error_message,
                duration_ms,
                executed_at,
            ),
        )
