"""
Sensitivity & Robustness Analysis Module (Bagian 2C).

Evaluates the stability and trustworthiness of Export Potential recommendations
under three independent perturbation scenarios required by the specification:
  1. Scenario 1 (Missing Latest Year): Remove all 2025 records (analyze 2020-2024).
  2. Scenario 2 (+100% Export Shock): Double the 2025 export value of a single
     candidate pair (baseline Rank #10: Jepang - HS 7113) to measure shock sensitivity.
  3. Scenario 3 (Indicator Removal): Exclude the `consistency` indicator and
     re-normalize remaining indicator weights proportionally.

Computes Spearman rank correlation, Top-5 & Top-10 overlap, mean rank shift,
and persists detailed comparisons to SQLite (`sensitivity_results`) and
`data/processed/sensitivity_summary.json`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DB_PATH, YEARS
from src.db import get_connection, init_db
from src.etl_scoring import compute_export_potential, load_raw_trade_df


def _compare_rankings(
    baseline: pd.DataFrame,
    scenario: pd.DataFrame,
    scenario_name: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join baseline and scenario rankings and compute stability metrics."""
    merged = baseline[
        ["partner", "hs_code", "produk_label", "priority_rank", "potential_score"]
    ].merge(
        scenario[["partner", "hs_code", "priority_rank", "potential_score"]],
        on=["partner", "hs_code"],
        how="inner",
        suffixes=("_base", "_scen"),
    )

    merged["rank_change"] = merged["priority_rank_base"] - merged["priority_rank_scen"]
    merged["score_diff"] = (
        merged["potential_score_scen"] - merged["potential_score_base"]
    ).round(2)
    merged["scenario_name"] = scenario_name

    # Spearman rank correlation across all common pairs
    spearman = float(
        merged["priority_rank_base"].corr(merged["priority_rank_scen"], method="spearman")
    )

    base_top5 = set(
        zip(
            baseline.head(5)["partner"],
            baseline.head(5)["hs_code"],
        )
    )
    scen_top5 = set(
        zip(
            scenario.head(5)["partner"],
            scenario.head(5)["hs_code"],
        )
    )
    base_top10 = set(
        zip(
            baseline.head(10)["partner"],
            baseline.head(10)["hs_code"],
        )
    )
    scen_top10 = set(
        zip(
            scenario.head(10)["partner"],
            scenario.head(10)["hs_code"],
        )
    )

    top5_overlap = len(base_top5 & scen_top5)
    top10_overlap = len(base_top10 & scen_top10)
    mean_abs_rank_shift = float(merged["rank_change"].abs().mean())
    max_abs_rank_shift = int(merged["rank_change"].abs().max())

    summary = {
        "scenario_name": scenario_name,
        "common_pairs": int(len(merged)),
        "spearman_rank_corr": round(spearman, 4),
        "top5_overlap": top5_overlap,
        "top5_overlap_pct": round(top5_overlap / 5 * 100, 1),
        "top10_overlap": top10_overlap,
        "top10_overlap_pct": round(top10_overlap / 10 * 100, 1),
        "mean_abs_rank_shift": round(mean_abs_rank_shift, 2),
        "max_abs_rank_shift": max_abs_rank_shift,
        "baseline_top5": [
            f"{r.partner} - {r.hs_code} (#{r.priority_rank}, {r.potential_score})"
            for r in baseline.head(5).itertuples()
        ],
        "scenario_top5": [
            f"{r.partner} - {r.hs_code} (#{r.priority_rank}, {r.potential_score})"
            for r in scenario.head(5).itertuples()
        ],
    }

    out_df = merged.rename(
        columns={
            "priority_rank_base": "baseline_rank",
            "priority_rank_scen": "scenario_rank",
            "potential_score_base": "baseline_score",
            "potential_score_scen": "scenario_score",
        }
    )[
        [
            "scenario_name",
            "partner",
            "hs_code",
            "produk_label",
            "baseline_rank",
            "scenario_rank",
            "rank_change",
            "baseline_score",
            "scenario_score",
            "score_diff",
        ]
    ]
    return out_df, summary


def run_all_scenarios(db_path: Path = DB_PATH) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Execute baseline + all 3 required sensitivity scenarios."""
    raw_df = load_raw_trade_df(db_path)
    baseline = compute_export_potential(raw_df, target_years=YEARS)

    all_frames = []
    summaries = []

    # Scenario 1: Missing latest year (2025 removed)
    raw_s1 = raw_df[raw_df["year"] < 2025].copy()
    scen1 = compute_export_potential(raw_s1, target_years=[2020, 2021, 2022, 2023, 2024])
    df1, sum1 = _compare_rankings(
        baseline, scen1, "S1_Missing_Latest_Year_2025"
    )
    sum1["description"] = "Data tahun terakhir (2025) dihapus; analisis dijalankan pada periode 2020-2024."
    all_frames.append(df1)
    summaries.append(sum1)

    # Scenario 2: +100% shock on one export value (Baseline Rank #10 in 2025)
    target_row = baseline.iloc[9]  # Rank #10
    shock_partner = str(target_row["partner"])
    shock_hs = str(target_row["hs_code"])
    raw_s2 = raw_df.copy()
    shock_mask = (
        (raw_s2["partner"] == shock_partner)
        & (raw_s2["hs_code"] == shock_hs)
        & (raw_s2["trade_flow"] == "Export")
        & (raw_s2["year"] == 2025)
    )
    raw_s2.loc[shock_mask, "trade_value"] = raw_s2.loc[shock_mask, "trade_value"] * 2.0
    scen2 = compute_export_potential(raw_s2, target_years=YEARS)
    df2, sum2 = _compare_rankings(
        baseline, scen2, "S2_Export_Value_Shock_Plus100Pct"
    )
    shocked_result = df2[(df2["partner"] == shock_partner) & (df2["hs_code"] == shock_hs)].iloc[0]
    sum2["description"] = (
        f"Nilai ekspor 2025 untuk {shock_partner} - HS {shock_hs} (baseline #10) "
        f"dinaikkan +100% (2x lipat). Rank berubah: #{int(shocked_result['baseline_rank'])} -> "
        f"#{int(shocked_result['scenario_rank'])} (skor {shocked_result['baseline_score']} -> {shocked_result['scenario_score']})."
    )
    sum2["shocked_target"] = {
        "partner": shock_partner,
        "hs_code": shock_hs,
        "baseline_rank": int(shocked_result["baseline_rank"]),
        "scenario_rank": int(shocked_result["scenario_rank"]),
        "baseline_score": float(shocked_result["baseline_score"]),
        "scenario_score": float(shocked_result["scenario_score"]),
    }
    all_frames.append(df2)
    summaries.append(sum2)

    # Scenario 3: Exclude one indicator (consistency removed)
    scen3 = compute_export_potential(raw_df, target_years=YEARS, exclude_indicator="consistency")
    df3, sum3 = _compare_rankings(
        baseline, scen3, "S3_Exclude_Consistency_Indicator"
    )
    sum3["description"] = (
        "Indikator konsistensi pertumbuhan (bobot 25%) dihapus; bobot tersisa dinormalisasi ulang "
        "(Value 40%, Growth 40%, Completeness 20%)."
    )
    all_frames.append(df3)
    summaries.append(sum3)

    combined_df = pd.concat(all_frames, ignore_index=True)
    return combined_df, summaries


def save_sensitivity_results(
    combined_df: pd.DataFrame,
    summaries: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    init_db(db_path)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    computed_at = datetime.now(timezone.utc).isoformat()

    cols = [
        "scenario_name", "partner", "hs_code", "produk_label",
        "baseline_rank", "scenario_rank", "rank_change",
        "baseline_score", "scenario_score", "score_diff",
    ]
    rows = [tuple(row[c] for c in cols) + (computed_at,) for _, row in combined_df.iterrows()]

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM sensitivity_results")
        conn.executemany(
            f"""
            INSERT INTO sensitivity_results ({", ".join(cols)}, computed_at)
            VALUES ({", ".join(["?"] * (len(cols) + 1))})
            """,
            rows,
        )

    combined_df.to_csv(DATA_PROCESSED_DIR / "sensitivity_results.csv", index=False)
    (DATA_PROCESSED_DIR / "sensitivity_summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    combined_df, summaries = run_all_scenarios()
    save_sensitivity_results(combined_df, summaries)

    for s in summaries:
        print(f"\n=== {s['scenario_name']} ===")
        print(s["description"])
        print(
            f"Spearman rho: {s['spearman_rank_corr']} | "
            f"Top-5 Overlap: {s['top5_overlap']}/5 ({s['top5_overlap_pct']}%) | "
            f"Top-10 Overlap: {s['top10_overlap']}/10 | "
            f"Mean |Rank Shift|: {s['mean_abs_rank_shift']}"
        )
        print("  Baseline Top 5:", s["baseline_top5"])
        print("  Scenario Top 5:", s["scenario_top5"])


if __name__ == "__main__":
    main()
