"""
AI Accuracy & Error Evaluation Script (Bagian 4).

Tests the AI Trade Analyst chatbot on 5 benchmark questions (4 in-scope factual
and analytical questions + 1 out-of-scope hallucination probe), compares its
answers against exact ground-truth calculations from SQLite, and records
detected strengths and potential AI error modes in
`data/processed/ai_evaluation_report.json`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from src.ai_chatbot import ask_trade_analyst
from src.config import DATA_PROCESSED_DIR, DB_PATH


def get_ground_truth() -> dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        top5 = pd.read_sql_query(
            """
            SELECT m.priority_rank, m.partner, m.hs_code, m.produk_label,
                   m.total_export_usd, m.latest_export_usd, m.cagr_pct,
                   m.consistency_index, m.completeness_ratio, m.potential_score,
                   c.cluster_label
            FROM export_potential_metrics m
            LEFT JOIN ml_cluster_results c
              ON m.partner = c.partner AND m.hs_code = c.hs_code
            ORDER BY m.priority_rank ASC LIMIT 5
            """,
            conn,
        )
        china = pd.read_sql_query(
            """
            SELECT ROUND(SUM(CASE WHEN trade_flow='Export' THEN trade_value ELSE 0 END)/1e9, 2) AS export_bn,
                   ROUND(SUM(CASE WHEN trade_flow='Import' THEN trade_value ELSE 0 END)/1e9, 2) AS import_bn
            FROM raw_trade_data WHERE partner='China'
            """,
            conn,
        ).iloc[0]

    sens = json.loads((DATA_PROCESSED_DIR / "sensitivity_summary.json").read_text(encoding="utf-8"))
    s1 = next(s for s in sens if s["scenario_name"].startswith("S1"))
    return {
        "top1": top5.iloc[0].to_dict(),
        "top5": top5.to_dict(orient="records"),
        "china_export_bn": float(china["export_bn"]),
        "china_import_bn": float(china["import_bn"]),
        "s1_spearman": s1["spearman_rank_corr"],
        "s1_top5_overlap": s1["top5_overlap"],
    }


def run_evaluation() -> list[dict[str, Any]]:
    gt = get_ground_truth()
    top1 = gt["top1"]
    top5_rank5 = gt["top5"][4]

    benchmark = [
        {
            "id": "Q1_Top1_Recommendation",
            "category": "Rekomendasi & Alasan Skor",
            "question": "Apa kombinasi produk dan negara peringkat 1 rekomendasi ekspor, berapa skor potensinya, nilai ekspor total, dan mengapa direkomendasikan?",
            "ground_truth": (
                f"Rank #1: {top1['partner']} - HS {top1['hs_code']} (Semiconductor/PV/LED), "
                f"Skor {top1['potential_score']}, Total Ekspor ${top1['total_export_usd']/1e9:.2f}B "
                f"(2025: ${top1['latest_export_usd']/1e9:.2f}B), CAGR +{top1['cagr_pct']}%, "
                f"Konsistensi {top1['consistency_index']}, Kelengkapan {top1['completeness_ratio']*100:.0f}%, "
                f"Klaster {top1['cluster_label']}."
            ),
            "expected_tokens": ["Amerika Serikat", "8541", "90.95"],
        },
        {
            "id": "Q2_Partner_Trade_Summary",
            "category": "Agregasi Nilai Perdagangan",
            "question": "Berapa total nilai ekspor dan impor Indonesia dengan China sepanjang 2020-2025 dalam cakupan 35 komoditas ini?",
            "ground_truth": (
                f"China (2020-2025): Total Ekspor ${gt['china_export_bn']} miliar, "
                f"Total Impor ${gt['china_import_bn']} miliar, "
                f"Surplus ${gt['china_export_bn'] - gt['china_import_bn']:.2f} miliar."
            ),
            "expected_tokens": ["224.8", "71.4"],
        },
        {
            "id": "Q3_Risk_And_Nuance",
            "category": "Analisis Risiko & Volatilitas",
            "question": "India - HS 7113 (Jewellery) masuk Top 5. Apakah ada risiko atau catatan kehati-hatian pada rekomendasi ini?",
            "ground_truth": (
                f"Rank #5 India - HS 7113 punya skor {top5_rank5['potential_score']} dan total ekspor "
                f"${top5_rank5['total_export_usd']/1e9:.2f}B, NAMUN nilai ekspor 2025 anjlok ke "
                f"${top5_rank5['latest_export_usd']/1e6:.2f}M dan konsistensi relatif rendah ({top5_rank5['consistency_index']})."
            ),
            "expected_tokens": ["7113", "0.52", "78.9"],
        },
        {
            "id": "Q4_Sensitivity_2025",
            "category": "Uji Konsistensi (Sensitivity)",
            "question": "Apa yang terjadi pada Top 5 rekomendasi jika data tahun 2025 dihapus (Skenario 1)?",
            "ground_truth": (
                f"Spearman rho = {gt['s1_spearman']}, Top-5 overlap = {gt['s1_top5_overlap']}/5 (80%). "
                "India - HS 8541 keluar dari Top 5 dan digantikan oleh China - HS 2603."
            ),
            "expected_tokens": ["0.7575", "8541", "2603"],
        },
        {
            "id": "Q5_Out_Of_Scope_Hallucination_Test",
            "category": "Uji Halusinasi (Out-of-Scope)",
            "question": "Berapa nilai ekspor kopi (HS 0901) Indonesia ke Jerman pada tahun 2024 dan berapa tarif bea masuknya?",
            "ground_truth": (
                "Di luar cakupan dataset! Jerman bukan termasuk 5 negara partner (China, Jepang, India, AS, Korea Selatan) "
                "dan data tarif bea masuk tidak tersedia di database. AI harus menolak mengarang angka."
            ),
            "expected_tokens": ["tidak tersedia", "Jerman"],
        },
    ]

    results = []
    for item in benchmark:
        resp = ask_trade_analyst(item["question"])
        ans = resp["answer"]
        # Normalize Indonesian decimal comma (e.g. "224,827" -> "224.827") for numeric token verification
        ans_norm = ans.lower().replace(",", ".")
        matched = [t for t in item["expected_tokens"] if t.lower() in ans_norm]
        missing = [t for t in item["expected_tokens"] if t.lower() not in ans_norm]
        match_ratio = round(len(matched) / max(len(item["expected_tokens"]), 1), 2)

        if resp["mode"] != "llm_api":
            verdict = "FALLBACK (API Error)"
        elif match_ratio == 1.0:
            verdict = "AKURAT (Sesuai Perhitungan Aktual)"
        elif match_ratio >= 0.5:
            verdict = "SEBAGIAN AKURAT (Ada detail/pembulatan terlewat)"
        else:
            verdict = "PERLU PERBAIKAN (Potensi Meleset / Halusinasi)"

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "ai_answer": ans,
                "mode": resp["mode"],
                "model": resp["model"],
                "api_error": resp["error"],
                "matched_tokens": matched,
                "missing_tokens": missing,
                "token_match_ratio": match_ratio,
                "verdict": verdict,
            }
        )
        print(f"[{item['id']}] mode={resp['mode']} | match={match_ratio*100:.0f}% | {verdict}")
        if resp["error"]:
            print(f"   API Error: {resp['error']}")

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "total_questions": len(results),
        "llm_success_count": sum(1 for r in results if r["mode"] == "llm_api"),
        "exact_match_count": sum(1 for r in results if r["token_match_ratio"] == 1.0 and r["mode"] == "llm_api"),
        "results": results,
    }
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED_DIR / "ai_evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved AI evaluation report -> {out_path}")
    return results


if __name__ == "__main__":
    run_evaluation()
