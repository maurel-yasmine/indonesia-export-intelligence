"""
ETL & Export Potential Scoring Module (Bagian 2A).

Transforms raw_trade_data from SQLite into an analytical mart table
(`export_potential_metrics`) that evaluates every (Partner, HS4 Commodity)
combination across four transparent, auditable indicators:
  1. Export Value / Scale       (30%): log1p(total_export_usd) normalized
  2. Export Growth (CAGR)       (30%): winsorized CAGR over available years
  3. Growth Consistency         (25%): positive YoY ratio + inverse YoY volatility
  4. Data Completeness          (15%): fraction of available years in target window
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DB_PATH, HS4_SECTORS, YEARS
from src.db import get_connection, init_db

DEFAULT_WEIGHTS: dict[str, float] = {
    "value": 0.30,
    "growth": 0.30,
    "consistency": 0.25,
    "completeness": 0.15,
}

# Winsorization bounds to prevent tiny-base percentage explosions from distorting normalization
CAGR_MIN, CAGR_MAX = -0.50, 1.50
YOY_MIN, YOY_MAX = -0.80, 2.00


def _min_max(series: pd.Series) -> pd.Series:
    """Safe Min-Max scaling to [0, 1]; returns 0.5 if all values are identical."""
    s = series.astype(float)
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or np.isclose(s_max, s_min):
        return pd.Series(0.5, index=s.index)
    return (s - s_min) / (s_max - s_min)


def load_raw_trade_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Load raw trade records from SQLite."""
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query("SELECT * FROM raw_trade_data", conn)
    return df


def compute_export_potential(
    raw_df: pd.DataFrame,
    target_years: list[int] | None = None,
    weights: Mapping[str, float] | None = None,
    exclude_indicator: str | None = None,
) -> pd.DataFrame:
    """
    Compute Export Potential Score for all (partner, hs_code) pairs.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw trade table containing Export and Import rows.
    target_years : list[int] | None
        Reference year window for completeness calculation (defaults to 2020-2025).
    weights : Mapping[str, float] | None
        Custom indicator weights (auto-normalized to sum to 1.0).
    exclude_indicator : str | None
        Optional indicator name ('value', 'growth', 'consistency', 'completeness')
        to drop for sensitivity testing (Bagian 2C Scenario 3).
    """
    years_window = target_years or sorted(raw_df["year"].unique().tolist()) or YEARS
    n_window_years = max(len(years_window), 1)
    latest_window_year = max(years_window)

    w = dict(weights or DEFAULT_WEIGHTS)
    if exclude_indicator is not None:
        if exclude_indicator not in w:
            raise ValueError(f"Unknown indicator '{exclude_indicator}'. Choose from {list(w.keys())}")
        w[exclude_indicator] = 0.0
    total_w = sum(w.values())
    if total_w <= 0:
        raise ValueError("Sum of indicator weights must be positive.")
    w = {k: v / total_w for k, v in w.items()}

    exports = raw_df[raw_df["trade_flow"] == "Export"].copy()
    imports = raw_df[raw_df["trade_flow"] == "Import"].copy()

    # Pre-aggregate imports per (partner, hs_code) for trade balance context
    imp_agg = (
        imports.groupby(["partner", "hs_code"], as_index=False)["trade_value"]
        .sum()
        .rename(columns={"trade_value": "total_import_usd"})
    )

    records = []
    for (partner, hs_code), grp in exports.groupby(["partner", "hs_code"]):
        grp = grp.sort_values("year")
        vals = grp["trade_value"].astype(float).values
        yrs = grp["year"].astype(int).values
        produk_label = str(grp["produk_label"].iloc[-1])

        years_available = int(len(np.unique(yrs)))
        completeness_ratio = float(min(years_available / n_window_years, 1.0))

        total_export_usd = float(vals.sum())
        avg_export_usd = float(vals.mean())
        latest_export_usd = float(
            grp.loc[grp["year"] == latest_window_year, "trade_value"].sum()
            if latest_window_year in yrs
            else vals[-1]
        )

        # Growth (CAGR) & YoY Consistency
        if len(vals) >= 2:
            # Find first positive value for valid CAGR base
            pos_mask = vals > 0
            if pos_mask.sum() >= 2:
                first_idx = int(np.argmax(pos_mask))
                last_idx = int(len(vals) - 1 - np.argmax(pos_mask[::-1]))
                span = max(int(yrs[last_idx] - yrs[first_idx]), 1)
                cagr = (vals[last_idx] / vals[first_idx]) ** (1.0 / span) - 1.0
            else:
                cagr = 0.0

            yoy_list = []
            for i in range(1, len(vals)):
                prev_v, curr_v = vals[i - 1], vals[i]
                if prev_v > 0:
                    yoy = (curr_v - prev_v) / prev_v
                    yoy_list.append(float(np.clip(yoy, YOY_MIN, YOY_MAX)))
            if yoy_list:
                yoy_arr = np.array(yoy_list, dtype=float)
                avg_yoy = float(yoy_arr.mean())
                pos_ratio = float((yoy_arr > 0).mean())
                yoy_std = float(yoy_arr.std(ddof=0))
                stability = 1.0 / (1.0 + yoy_std)
                consistency_index = 0.5 * pos_ratio + 0.5 * stability
            else:
                avg_yoy, pos_ratio, yoy_std, consistency_index = 0.0, 0.0, 0.0, 0.0
        else:
            cagr, avg_yoy, pos_ratio, yoy_std, consistency_index = 0.0, 0.0, 0.0, 0.0, 0.0

        cagr_clipped = float(np.clip(cagr, CAGR_MIN, CAGR_MAX))

        records.append(
            {
                "partner": partner,
                "hs_code": hs_code,
                "produk_label": produk_label,
                "sector": HS4_SECTORS.get(hs_code, "Other"),
                "years_available": years_available,
                "completeness_ratio": round(completeness_ratio, 4),
                "total_export_usd": round(total_export_usd, 2),
                "latest_export_usd": round(latest_export_usd, 2),
                "avg_export_usd": round(avg_export_usd, 2),
                "cagr_pct": round(cagr_clipped * 100.0, 2),
                "avg_yoy_growth_pct": round(avg_yoy * 100.0, 2),
                "positive_growth_ratio": round(pos_ratio, 4),
                "yoy_volatility_std": round(yoy_std, 4),
                "consistency_index": round(consistency_index, 4),
                "_log_export": float(np.log1p(max(total_export_usd, 0.0))),
                "_cagr_clipped": cagr_clipped,
            }
        )

    df = pd.DataFrame(records)
    df = df.merge(imp_agg, on=["partner", "hs_code"], how="left")
    df["total_import_usd"] = df["total_import_usd"].fillna(0.0).round(2)
    df["trade_balance_usd"] = (df["total_export_usd"] - df["total_import_usd"]).round(2)

    # Normalize each of the 4 pillars to [0, 1]
    df["norm_value_score"] = _min_max(df["_log_export"]).round(4)
    df["norm_growth_score"] = _min_max(df["_cagr_clipped"]).round(4)
    df["norm_consistency_score"] = _min_max(df["consistency_index"]).round(4)
    df["norm_completeness_score"] = df["completeness_ratio"].round(4)

    # Composite Export Potential Score (0 - 100)
    df["potential_score"] = (
        100.0
        * (
            w["value"] * df["norm_value_score"]
            + w["growth"] * df["norm_growth_score"]
            + w["consistency"] * df["norm_consistency_score"]
            + w["completeness"] * df["norm_completeness_score"]
        )
    ).round(2)

    df = df.sort_values(
        by=["potential_score", "total_export_usd"],
        ascending=[False, False],
    ).reset_index(drop=True)
    df["priority_rank"] = np.arange(1, len(df) + 1)

    return df.drop(columns=["_log_export", "_cagr_clipped"])


def save_export_potential_mart(df: pd.DataFrame, db_path: Path = DB_PATH) -> Path:
    """Persist export_potential_metrics into SQLite and export CSV."""
    init_db(db_path)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    computed_at = datetime.now(timezone.utc).isoformat()

    cols = [
        "partner", "hs_code", "produk_label", "sector",
        "years_available", "completeness_ratio",
        "total_export_usd", "latest_export_usd", "avg_export_usd",
        "total_import_usd", "trade_balance_usd",
        "cagr_pct", "avg_yoy_growth_pct", "positive_growth_ratio",
        "yoy_volatility_std", "consistency_index",
        "norm_value_score", "norm_growth_score",
        "norm_consistency_score", "norm_completeness_score",
        "potential_score", "priority_rank",
    ]
    rows = [tuple(row[c] for c in cols) + (computed_at,) for _, row in df.iterrows()]

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM export_potential_metrics")
        conn.executemany(
            f"""
            INSERT INTO export_potential_metrics ({", ".join(cols)}, computed_at)
            VALUES ({", ".join(["?"] * (len(cols) + 1))})
            """,
            rows,
        )

    out_csv = DATA_PROCESSED_DIR / "export_potential_metrics.csv"
    df.to_csv(out_csv, index=False)
    return out_csv


def main() -> None:
    raw_df = load_raw_trade_df()
    mart_df = compute_export_potential(raw_df, target_years=YEARS)
    out_csv = save_export_potential_mart(mart_df)
    print(f"Computed Export Potential Mart: {len(mart_df)} product-partner pairs -> {out_csv}")
    print("\nTop 10 Recommended Export Product-Country Combinations:")
    display_cols = [
        "priority_rank", "partner", "hs_code", "sector",
        "total_export_usd", "cagr_pct", "consistency_index",
        "completeness_ratio", "potential_score",
    ]
    print(mart_df[display_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
