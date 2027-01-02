"""
Grounded AI Trade Analyst Chatbot Module (Bagian 4).

Uses an OpenAI-compatible LLM endpoint (configured via .env / Streamlit secrets,
defaulting to `deepseek-v4-pro`) grounded strictly in computed SQLite analytics
results (`export_potential_metrics`, `ml_cluster_results`, `sensitivity_results`,
and yearly aggregates from `raw_trade_data`).

Includes a deterministic local fallback if API credentials are unavailable.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.config import BASE_DIR, DATA_PROCESSED_DIR, DB_PATH, PARTNERS

load_dotenv(BASE_DIR / ".env")


def _read_secret(name: str, default: str = "") -> str:
    """Read credential from env var first, then Streamlit secrets (for Streamlit Cloud)."""
    val = os.getenv(name)
    if val:
        return val.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return default


def get_llm_config(
    api_key_override: str | None = None,
    base_url_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, str]:
    """Resolve OpenAI-compatible config from override -> env vars -> Streamlit secrets."""
    api_key = (api_key_override or _read_secret("OPENAI_API_KEY")).strip()
    base_url = (base_url_override or _read_secret("OPENAI_BASE_URL", "https://api.tokenflow.id/v1")).strip()
    model = (model_override or _read_secret("OPENAI_MODEL", "deepseek-v4-pro")).strip()
    return {"api_key": api_key, "base_url": base_url, "model": model}


def build_trade_context(user_question: str = "", db_path: Path = DB_PATH) -> str:
    """Query SQLite analytics mart and build a compact, exact grounding context."""
    with sqlite3.connect(db_path) as conn:
        mart = pd.read_sql_query(
            """
            SELECT m.*, c.cluster_label, c.silhouette_val
            FROM export_potential_metrics m
            LEFT JOIN ml_cluster_results c
              ON m.partner = c.partner AND m.hs_code = c.hs_code
            ORDER BY m.priority_rank ASC
            """,
            conn,
        )
        partner_summary = pd.read_sql_query(
            """
            SELECT partner,
                   ROUND(SUM(CASE WHEN trade_flow='Export' THEN trade_value ELSE 0 END)/1e9, 3) AS export_bn,
                   ROUND(SUM(CASE WHEN trade_flow='Import' THEN trade_value ELSE 0 END)/1e9, 3) AS import_bn,
                   ROUND((SUM(CASE WHEN trade_flow='Export' THEN trade_value ELSE 0 END) -
                          SUM(CASE WHEN trade_flow='Import' THEN trade_value ELSE 0 END))/1e9, 3) AS balance_bn
            FROM raw_trade_data
            GROUP BY partner
            ORDER BY export_bn DESC
            """,
            conn,
        )
        yearly_summary = pd.read_sql_query(
            """
            SELECT year,
                   ROUND(SUM(CASE WHEN trade_flow='Export' THEN trade_value ELSE 0 END)/1e9, 3) AS export_bn,
                   ROUND(SUM(CASE WHEN trade_flow='Import' THEN trade_value ELSE 0 END)/1e9, 3) AS import_bn
            FROM raw_trade_data
            GROUP BY year
            ORDER BY year ASC
            """,
            conn,
        )

    ml_eval_path = DATA_PROCESSED_DIR / "ml_evaluation.json"
    ml_eval = json.loads(ml_eval_path.read_text(encoding="utf-8")) if ml_eval_path.exists() else {}

    sens_path = DATA_PROCESSED_DIR / "sensitivity_summary.json"
    sens_sum = json.loads(sens_path.read_text(encoding="utf-8")) if sens_path.exists() else []

    # Check if user mentioned specific HS4 codes or partner names -> inject exact rows
    hs_mentions = re.findall(r"\b\d{4}\b", user_question)
    partner_mentions = [p for p in PARTNERS if p.lower() in user_question.lower()]
    extra_rows = pd.DataFrame()
    if hs_mentions:
        extra_rows = pd.concat([extra_rows, mart[mart["hs_code"].isin(hs_mentions)]])
    if partner_mentions:
        extra_rows = pd.concat([extra_rows, mart[mart["partner"].isin(partner_mentions)].head(5)])
    extra_rows = extra_rows.drop_duplicates(subset=["partner", "hs_code"])

    top15 = mart.head(15)[
        [
            "priority_rank", "partner", "hs_code", "produk_label", "sector",
            "total_export_usd", "latest_export_usd", "cagr_pct",
            "consistency_index", "completeness_ratio", "potential_score", "cluster_label",
        ]
    ]

    lines = [
        "=== DATASET OVERVIEW ===",
        "Reporter: Indonesia | Partners: China, Jepang, India, Amerika Serikat, Korea Selatan | Period: 2020-2025 | Source: UN Comtrade API | 35 HS4 Commodities (173 export pairs evaluated).",
        "Scoring Formula: Potential Score (0-100) = 30% Value (log1p min-max) + 30% Growth (CAGR capped [-50%, +150%]) + 25% Consistency (0.5*pos_yoy_ratio + 0.5/(1+yoy_std)) + 15% Completeness (years/6).",
        "",
        "=== RINGKASAN PERDAGANGAN PER NEGARA (USD MILIAR, 2020-2025) ===",
        partner_summary.to_string(index=False),
        "",
        "=== TREN TAHUNAN TOTAL (USD MILIAR) ===",
        yearly_summary.to_string(index=False),
        "",
        "=== TOP 15 REKOMENDASI POTENSI EKSPOR ===",
        top15.to_string(index=False),
    ]

    if not extra_rows.empty:
        lines.extend([
            "",
            "=== DATA SPESIFIK TERKAIT PERTANYAAN PENGGUNA ===",
            extra_rows[
                [
                    "priority_rank", "partner", "hs_code", "produk_label",
                    "total_export_usd", "latest_export_usd", "cagr_pct",
                    "consistency_index", "completeness_ratio", "potential_score", "cluster_label",
                ]
            ].to_string(index=False),
        ])

    if ml_eval:
        lines.extend([
            "",
            "=== HASIL K-MEANS CLUSTERING (k=4) ===",
            f"Silhouette Score: {ml_eval['chosen_k_metrics']['silhouette_score']}, Davies-Bouldin: {ml_eval['chosen_k_metrics']['davies_bouldin_index']}, PCA 2D Variance: {sum(ml_eval['pca_explained_variance_ratio'])*100:.1f}%",
            json.dumps(ml_eval.get("cluster_profiles", []), ensure_ascii=False),
        ])

    if sens_sum:
        lines.extend([
            "",
            "=== HASIL UJI KONSISTENSI / SENSITIVITY ANALYSIS (3 SKENARIO) ===",
            json.dumps(
                [
                    {
                        "scenario": s["scenario_name"],
                        "spearman_rho": s["spearman_rank_corr"],
                        "top5_overlap": f"{s['top5_overlap']}/5",
                        "description": s["description"],
                        "scenario_top5": s["scenario_top5"],
                    }
                    for s in sens_sum
                ],
                ensure_ascii=False,
            ),
        ])

    return "\n".join(lines)


SYSTEM_PROMPT = """Anda adalah AI Trade Analyst untuk Pusat SK IKAD, BSKLN, Kementerian Luar Negeri Republik Indonesia.
Tugas Anda membantu pimpinan dan analis memahami hasil analisis potensi ekspor Indonesia (2020-2025) terhadap 5 negara partner (China, Jepang, India, Amerika Serikat, Korea Selatan) berdasarkan data resmi UN Comtrade yang telah diolah.

ATURAN KETAT:
1. Jawab dalam Bahasa Indonesia yang alami, padat, dan langsung ke inti, seperti memo singkat analis perdagangan manusia (bukan gaya chatbot).
2. HANYA gunakan angka, peringkat, skor, dan nama klaster yang ada di CONTEXT DATA. Jangan pernah mengarang angka di luar data.
3. Saat menjelaskan alasan rekomendasi, sertakan angka nyata dari keempat pilar (nilai ekspor USD, CAGR, indeks konsistensi, kelengkapan data) dan klasternya secara mengalir dalam kalimat.
4. Jika ada risiko (seperti penurunan ekspor 2025 pada India HS 7113 atau lonjakan 2025 pada India HS 8541), sampaikan secara objektif.
5. Jika pertanyaan di luar cakupan dataset (misalnya negara di luar 5 partner atau data tarif bea masuk), nyatakan terus terang bahwa data tersebut tidak tersedia di dataset.
6. DILARANG menggunakan em-dash, en-dash, atau tanda hubung ganda (--). Gunakan koma, titik, titik dua, atau tanda kurung biasa.
7. DILARANG menggunakan heading markdown besar (#, ##, ###), kalimat penutup chatbot ("Semoga membantu", "Silakan tanyakan lagi"), atau pola daftar berulang "**Label:** ..." yang kaku. Tulis dengan paragraf pendek (2 sampai 4 kalimat) yang rapi dan mudah dibaca.
"""


def _deterministic_fallback(question: str, db_path: Path = DB_PATH) -> str:
    """Fallback answer directly from SQLite when LLM API is unavailable."""
    with sqlite3.connect(db_path) as conn:
        top5 = pd.read_sql_query(
            """
            SELECT m.priority_rank, m.partner, m.hs_code, m.produk_label,
                   ROUND(m.total_export_usd/1e6, 2) AS total_m,
                   m.cagr_pct, m.consistency_index, m.completeness_ratio,
                   m.potential_score, c.cluster_label
            FROM export_potential_metrics m
            LEFT JOIN ml_cluster_results c
              ON m.partner = c.partner AND m.hs_code = c.hs_code
            ORDER BY m.priority_rank ASC LIMIT 5
            """,
            conn,
        )
    bullet_lines = [
        f"- **#{r.priority_rank} {r.partner}: HS {r.hs_code}** ({r.produk_label[:48]}...): "
        f"Skor **{r.potential_score}**, Ekspor **${r.total_m:,.2f}M**, CAGR **+{r.cagr_pct}%**, "
        f"Konsistensi **{r.consistency_index}**, Klaster *{r.cluster_label}*."
        for r in top5.itertuples()
    ]
    return (
        "**[Mode Fallback Lokal: Tanpa Koneksi LLM]**\n\n"
        "Berikut 5 kombinasi produk dan negara prioritas berdasarkan perhitungan aktual SQLite:\n"
        + "\n".join(bullet_lines)
        + "\n\n*Isi API key OpenAI-compatible pada `.env` atau sidebar untuk respons analitis penuh.*"
    )


def _sanitize_no_dashes(text: str) -> str:
    """Clean em/en-dashes and downgrade oversized markdown headings (#/##/###) into clean bold lines."""
    text = text.replace(" — ", ", ").replace("—", ", ")
    text = text.replace(" – ", " s.d. ").replace("–", " s.d. ")
    text = text.replace(" -- ", ", ").replace("--", "-")
    text = re.sub(r"(?m)^#{1,4}\s+(.+?)\s*$", r"**\1**", text)
    return text


def ask_trade_analyst(
    question: str,
    chat_history: list[dict[str, str]] | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Send grounded prompt to OpenAI-compatible LLM and return answer + metadata."""
    cfg = get_llm_config(api_key, base_url, model)
    context = build_trade_context(question, db_path=db_path)

    if not cfg["api_key"]:
        return {
            "answer": _sanitize_no_dashes(_deterministic_fallback(question, db_path=db_path)),
            "mode": "local_fallback",
            "model": "deterministic-sql",
            "error": None,
        }

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\nCONTEXT DATA:\n" + context},
    ]
    if chat_history:
        for msg in chat_history[-6:]:
            if msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    try:
        client = OpenAI(api_key=cfg["api_key"], base_url=cfg["base_url"], timeout=60.0)
        resp = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            temperature=0.1,
            max_tokens=4096,
        )
        raw_content = (resp.choices[0].message.content or "").strip()
        if not raw_content:
            # Retry once with higher token budget if reasoning model exhausted tokens before final content
            resp2 = client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT + "\n\nCONTEXT DATA:\n" + context},
                    {"role": "user", "content": question + " (Jawab langsung dan ringkas.)"},
                ],
                temperature=0.1,
                max_tokens=6000,
            )
            raw_content = (resp2.choices[0].message.content or "").strip()
        if not raw_content:
            return {
                "answer": _sanitize_no_dashes(_deterministic_fallback(question, db_path=db_path)),
                "mode": "local_fallback_empty_llm",
                "model": cfg["model"],
                "error": "Model mengembalikan respons kosong; menampilkan data aktual SQLite.",
            }
        answer = _sanitize_no_dashes(raw_content)
        return {
            "answer": answer,
            "mode": "llm_api",
            "model": cfg["model"],
            "error": None,
        }
    except Exception as exc:
        return {
            "answer": _sanitize_no_dashes(_deterministic_fallback(question, db_path=db_path)),
            "mode": "local_fallback_on_error",
            "model": cfg["model"],
            "error": f"{type(exc).__name__}: {exc}",
        }
