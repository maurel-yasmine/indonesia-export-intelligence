"""
Automated International Trade Data Acquisition Pipeline (Bagian 1).

Fetches Export & Import data for Indonesia (Reporter=360) against 5 partner
countries (China, Japan, India, USA, South Korea) for 2020-2025 across 35
identical HS 4-digit commodities via UN Comtrade Public Preview API.

Key Data Engineering guarantees:
1. Idempotency (Anti-duplication): Uses composite UNIQUE key + SQLite UPSERT.
2. Partial Failure Resilience: Processes per (year, partner) batch with
   exponential backoff retries; logs failures and continues without crashing.
   Supports `--retry-failed` to re-run only previously failed batches.
3. Structured Observability: Logs every batch to SQLite `acquisition_logs`
   AND to `logs/acquisition.log` + JSON run summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.config import (
    COMTRADE_HS_REF_URL,
    COMTRADE_PREVIEW_URL,
    DATA_RAW_DIR,
    DATA_SOURCE_NAME,
    DB_PATH,
    FLOW_MAP,
    HS4_CODES,
    LOGS_DIR,
    MAX_RETRIES,
    PARTNERS,
    REPORTER_CODE,
    REPORTER_NAME,
    REQUEST_DELAY_SEC,
    REQUEST_TIMEOUT_SEC,
    RETRY_BACKOFF_BASE,
    YEARS,
)
from src.db import init_db, log_acquisition_event, upsert_trade_records


def setup_logger() -> logging.Logger:
    """Configure dual console + file logger."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("trade_acquisition")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        fh = logging.FileHandler(LOGS_DIR / "acquisition.log", encoding="utf-8")
        fh.setFormatter(fmt)
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger


def fetch_hs_reference(logger: logging.Logger) -> dict[str, str]:
    """Fetch official HS 4-digit descriptions from UN Comtrade reference JSON."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_RAW_DIR / "hs_reference.json"

    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        logger.info("Loaded cached HS reference (%d entries) from %s", len(raw), cache_path.name)
        return raw

    logger.info("Fetching official HS 4-digit reference table from UN Comtrade...")
    resp = requests.get(COMTRADE_HS_REF_URL, timeout=REQUEST_TIMEOUT_SEC)
    resp.raise_for_status()
    items = resp.json().get("results", [])

    hs_map: dict[str, str] = {}
    for item in items:
        code = str(item.get("id", "")).strip()
        if len(code) == 4 and code.isdigit():
            text = str(item.get("text", "")).strip()
            # Format is usually "2701 - Coal; briquettes..." -> clean prefix
            if text.startswith(f"{code} - "):
                text = text[len(code) + 3 :]
            hs_map[code] = text

    cache_path.write_text(json.dumps(hs_map, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved %d HS 4-digit descriptions to %s", len(hs_map), cache_path.name)
    return hs_map


def fetch_batch_with_retry(
    partner_name: str,
    partner_code: str,
    year: int,
    hs_codes: list[str],
    logger: logging.Logger,
) -> tuple[list[dict[str, Any]], int | None, int, str | None]:
    """
    Fetch Export & Import records for one (partner, year) across all target HS4 codes.
    Returns: (rows, last_http_status, attempts, error_message)
    """
    params = {
        "reporterCode": REPORTER_CODE,
        "period": str(year),
        "partnerCode": partner_code,
        "partner2Code": "0",       # World / no secondary partner split (prevents double-counting)
        "customsCode": "C00",      # All customs procedures aggregate
        "motCode": "0",            # All modes of transport aggregate
        "flowCode": "X,M",         # Both Export (X) and Import (M)
        "cmdCode": ",".join(hs_codes),
        "maxRecords": "500",
    }

    last_status: int | None = None
    last_error: str | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(
                COMTRADE_PREVIEW_URL,
                params=params,
                headers={"User-Agent": "Kemlu-Analytic-Engineer-Pipeline/1.0"},
                timeout=REQUEST_TIMEOUT_SEC,
            )
            last_status = resp.status_code

            if resp.status_code == 200:
                payload = resp.json()
                return payload.get("data", []), 200, attempt, None

            if resp.status_code == 429:
                wait_sec = RETRY_BACKOFF_BASE * attempt
                logger.warning(
                    "[%s | %d] HTTP 429 rate-limited (attempt %d/%d). Backing off %.1fs...",
                    partner_name, year, attempt, MAX_RETRIES, wait_sec,
                )
                last_error = f"HTTP 429 Rate Limit: {resp.text[:160]}"
                time.sleep(wait_sec)
                continue

            if resp.status_code >= 500:
                wait_sec = RETRY_BACKOFF_BASE * attempt
                logger.warning(
                    "[%s | %d] HTTP %d server error (attempt %d/%d). Retrying in %.1fs...",
                    partner_name, year, resp.status_code, attempt, MAX_RETRIES, wait_sec,
                )
                last_error = f"HTTP {resp.status_code}: {resp.text[:160]}"
                time.sleep(wait_sec)
                continue

            # Non-retryable 4xx error
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return [], resp.status_code, attempt, last_error

        except requests.RequestException as exc:
            wait_sec = RETRY_BACKOFF_BASE * attempt
            last_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "[%s | %d] Network error (attempt %d/%d): %s. Retrying in %.1fs...",
                partner_name, year, attempt, MAX_RETRIES, last_error, wait_sec,
            )
            time.sleep(wait_sec)

    return [], last_status, MAX_RETRIES, last_error


def get_failed_batches_from_last_run() -> list[tuple[str, int]]:
    """Query acquisition_logs for batches that FAILED in the most recent run."""
    if not DB_PATH.exists():
        return []
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            SELECT partner, year
            FROM acquisition_logs
            WHERE run_id = (
                SELECT run_id FROM acquisition_logs ORDER BY id DESC LIMIT 1
            )
            AND status = 'FAILED'
            """
        )
        return [(row[0], int(row[1])) for row in cur.fetchall()]


def export_raw_csv(logger: logging.Logger) -> Path:
    """Export raw_trade_data table to CSV for transparency and auditability."""
    out_csv = DATA_RAW_DIR / "raw_trade_data.csv"
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            """
            SELECT reporter AS Reporter,
                   partner AS Partner,
                   hs_code AS HS_Code,
                   produk_label AS Produk_Label,
                   year AS Year,
                   trade_flow AS Trade_Flow,
                   trade_value AS Trade_Value,
                   source AS Source,
                   retrieved_at AS Retrieved_At
            FROM raw_trade_data
            ORDER BY year, partner, hs_code, trade_flow
            """,
            conn,
        )
    df.to_csv(out_csv, index=False)
    logger.info("Exported %d raw rows to %s", len(df), out_csv)
    return out_csv


def run_acquisition(
    years: list[int] | None = None,
    partners: list[str] | None = None,
    retry_failed_only: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end automated data acquisition pipeline."""
    logger = setup_logger()
    init_db(DB_PATH)
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_batches_dir = DATA_RAW_DIR / "batches"
    raw_batches_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    hs_ref = fetch_hs_reference(logger)

    if retry_failed_only:
        batch_plan = get_failed_batches_from_last_run()
        if not batch_plan:
            logger.info("No FAILED batches found in the previous run. Nothing to retry.")
            return {"run_id": run_id, "batches": 0, "status": "NO_FAILURES"}
        logger.info("Retrying %d failed batches from previous run...", len(batch_plan))
    else:
        target_years = years or YEARS
        target_partners = partners or list(PARTNERS.keys())
        batch_plan = [(p, y) for y in target_years for p in target_partners]

    logger.info(
        "Starting acquisition %s | %d batches | %d HS4 codes",
        run_id, len(batch_plan), len(HS4_CODES),
    )

    summary = {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "total_batches": len(batch_plan),
        "success_batches": 0,
        "empty_batches": 0,
        "failed_batches": 0,
        "total_records_upserted": 0,
    }

    for idx, (partner_name, year) in enumerate(batch_plan, start=1):
        partner_code = PARTNERS[partner_name]
        t0 = time.perf_counter()
        retrieved_at = datetime.now(timezone.utc).isoformat()

        raw_rows, http_status, attempts, err_msg = fetch_batch_with_retry(
            partner_name=partner_name,
            partner_code=partner_code,
            year=year,
            hs_codes=HS4_CODES,
            logger=logger,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)

        if err_msg is not None:
            summary["failed_batches"] += 1
            log_acquisition_event(
                run_id=run_id,
                partner=partner_name,
                year=year,
                trade_flow="Export,Import",
                hs_count=len(HS4_CODES),
                status="FAILED",
                records_fetched=0,
                records_upserted=0,
                http_status=http_status,
                attempts=attempts,
                error_message=err_msg,
                duration_ms=duration_ms,
                executed_at=retrieved_at,
            )
            logger.error(
                "[%d/%d] FAILED  | %s %d | attempts=%d | %s",
                idx, len(batch_plan), partner_name, year, attempts, err_msg,
            )
        else:
            # Save raw JSON snapshot for audit trail
            snapshot_file = raw_batches_dir / f"{year}_{partner_code}.json"
            snapshot_file.write_text(json.dumps(raw_rows, ensure_ascii=False), encoding="utf-8")

            # Normalize into canonical schema (aggregate by hs_code + flow just in case)
            normalized: dict[tuple[str, str], dict[str, Any]] = {}
            for row in raw_rows:
                hs = str(row.get("cmdCode", "")).strip()
                flow_code = str(row.get("flowCode", "")).strip()
                if hs not in HS4_CODES or flow_code not in FLOW_MAP:
                    continue
                flow_label = FLOW_MAP[flow_code]
                val = row.get("primaryValue")
                if val is None:
                    val = row.get("fobvalue") if flow_code == "X" else row.get("cifvalue")
                val = float(val or 0.0)
                label = hs_ref.get(hs) or row.get("cmdDesc") or f"HS {hs}"

                key = (hs, flow_label)
                if key not in normalized:
                    normalized[key] = {
                        "reporter": REPORTER_NAME,
                        "partner": partner_name,
                        "hs_code": hs,
                        "produk_label": label,
                        "year": year,
                        "trade_flow": flow_label,
                        "trade_value": val,
                        "source": DATA_SOURCE_NAME,
                        "retrieved_at": retrieved_at,
                    }
                else:
                    # Guard against duplicate rows from API by taking max/consistent aggregate
                    normalized[key]["trade_value"] = max(normalized[key]["trade_value"], val)

            records_list = list(normalized.values())
            upserted = upsert_trade_records(records_list)
            status = "SUCCESS" if upserted > 0 else "EMPTY"
            if status == "SUCCESS":
                summary["success_batches"] += 1
            else:
                summary["empty_batches"] += 1
            summary["total_records_upserted"] += upserted

            log_acquisition_event(
                run_id=run_id,
                partner=partner_name,
                year=year,
                trade_flow="Export,Import",
                hs_count=len(HS4_CODES),
                status=status,
                records_fetched=len(raw_rows),
                records_upserted=upserted,
                http_status=http_status,
                attempts=attempts,
                error_message=None,
                duration_ms=duration_ms,
                executed_at=retrieved_at,
            )
            logger.info(
                "[%d/%d] %-7s | %-15s %d | fetched=%2d | upserted=%2d | %dms",
                idx, len(batch_plan), status, partner_name, year, len(raw_rows), upserted, duration_ms,
            )

        if idx < len(batch_plan):
            time.sleep(REQUEST_DELAY_SEC)

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    export_raw_csv(logger)

    summary_path = LOGS_DIR / f"{run_id}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Acquisition complete: %s", json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="UN Comtrade Automated Data Acquisition")
    parser.add_argument("--years", nargs="+", type=int, help="Optional subset of years (e.g. 2024 2025)")
    parser.add_argument("--partners", nargs="+", type=str, help="Optional subset of partner names")
    parser.add_argument("--retry-failed", action="store_true", help="Retry only FAILED batches from last run")
    args = parser.parse_args()

    run_acquisition(
        years=args.years,
        partners=args.partners,
        retry_failed_only=args.retry_failed,
    )


if __name__ == "__main__":
    main()
