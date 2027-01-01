"""
Kemlu Trade Intelligence & Export Potential Dashboard (Bagian 3 & 4).

Interactive analytical platform for Pusat SK IKAD, BSKLN, Kementerian Luar Negeri RI.
Displays Indonesia's international trade performance (2020-2025) across 5 partner
countries and 35 HS 4-digit commodities, composite export potential scoring,
K-Means market segmentation, 3-scenario sensitivity analysis, grounded AI Trade
Analyst chatbot, and Data Engineering pipeline audit logs.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_chatbot import ask_trade_analyst, get_llm_config
from src.config import DATA_PROCESSED_DIR, DB_PATH, YEARS
from src.etl_scoring import DEFAULT_WEIGHTS, compute_export_potential

# ---------------------------------------------------------------------------
# Page Config & Institutional Styling (Diplomatic Navy + Warm Slate)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indonesia Export Potential Intelligence | BSKLN Kemlu",
    page_icon="🇮🇩",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#0F2942"
BLUE = "#1D4E89"
TEAL = "#0E7490"
GOLD = "#B45309"
SLATE = "#475569"
GREEN = "#15803D"
RED = "#B91C1C"

TIER_COLORS = {
    "Tier 1: Priority Growth Stars": "#0F2942",
    "Tier 2: Stable Mature Markets": "#0E7490",
    "Tier 3: Stagnant / Contracting": "#B45309",
    "Tier 4: Low Priority / Incomplete": "#94A3B8",
}

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: #0F2942;
        color: #F8FAFC;
        padding: 1.35rem 1.75rem;
        border-radius: 8px;
        border-left: 5px solid #D97706;
        margin-bottom: 1.25rem;
    }
    .hero-banner h1 {
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        color: #FFFFFF;
    }
    .hero-banner p {
        font-size: 0.92rem;
        margin: 0;
        color: #CBD5E1;
    }
    .rec-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0F2942;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .rec-card.warn { border-left-color: #B45309; }
    .rec-title { font-weight: 700; color: #0F2942; font-size: 0.98rem; margin-bottom: 0.25rem; }
    .rec-meta { font-size: 0.85rem; color: #334155; line-height: 1.45; }
    .callout-box {
        background: #F1F5F9;
        border-left: 4px solid #1D4E89;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #1E293B;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders (Direct from SQLite + Processed Artifacts)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300)
def load_all_data(db_path: Path = DB_PATH):
    with sqlite3.connect(db_path) as conn:
        raw_df = pd.read_sql_query("SELECT * FROM raw_trade_data", conn)
        mart_df = pd.read_sql_query(
            """
            SELECT m.*, c.cluster_id, c.cluster_label, c.pca_1, c.pca_2, c.silhouette_val
            FROM export_potential_metrics m
            LEFT JOIN ml_cluster_results c
              ON m.partner = c.partner AND m.hs_code = c.hs_code
            ORDER BY m.priority_rank ASC
            """,
            conn,
        )
        logs_df = pd.read_sql_query(
            "SELECT * FROM acquisition_logs ORDER BY id DESC", conn
        )
        sens_df = pd.read_sql_query("SELECT * FROM sensitivity_results", conn)

    ml_eval_path = DATA_PROCESSED_DIR / "ml_evaluation.json"
    ml_eval = json.loads(ml_eval_path.read_text(encoding="utf-8")) if ml_eval_path.exists() else {}

    sens_sum_path = DATA_PROCESSED_DIR / "sensitivity_summary.json"
    sens_summary = (
        json.loads(sens_sum_path.read_text(encoding="utf-8")) if sens_sum_path.exists() else []
    )

    ai_eval_path = DATA_PROCESSED_DIR / "ai_evaluation_report.json"
    ai_eval = json.loads(ai_eval_path.read_text(encoding="utf-8")) if ai_eval_path.exists() else {}

    return raw_df, mart_df, logs_df, sens_df, ml_eval, sens_summary, ai_eval


def fmt_usd(val: float) -> str:
    abs_v = abs(val)
    sign = "-" if val < 0 else ""
    if abs_v >= 1e9:
        return f"{sign}${abs_v / 1e9:,.2f}B"
    if abs_v >= 1e6:
        return f"{sign}${abs_v / 1e6:,.1f}M"
    if abs_v >= 1e3:
        return f"{sign}${abs_v / 1e3:,.1f}K"
    return f"{sign}${abs_v:,.0f}"


raw_df, mart_df, logs_df, sens_df, ml_eval, sens_summary, ai_eval = load_all_data()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Filter Analisis")
    all_partners = sorted(raw_df["partner"].unique().tolist())
    selected_partners = st.multiselect(
        "Negara Partner",
        options=all_partners,
        default=all_partners,
    )
    all_sectors = sorted(mart_df["sector"].unique().tolist())
    selected_sectors = st.multiselect(
        "Sektor Komoditas",
        options=all_sectors,
        default=all_sectors,
    )
    year_range = st.slider(
        "Rentang Tahun",
        min_value=int(raw_df["year"].min()),
        max_value=int(raw_df["year"].max()),
        value=(2020, 2025),
    )

    st.divider()
    st.markdown("### Status Pipeline Data")
    st.caption(
        f"Sumber: UN Comtrade API\n\n"
        f"Total baris tersimpan: **{len(raw_df):,}**\n\n"
        f"Komoditas HS4: **{raw_df['hs_code'].nunique()}** | "
        f"Pasangan Ekspor: **{len(mart_df)}**"
    )

    st.divider()
    st.markdown("### Konfigurasi AI Chatbot")
    llm_cfg = get_llm_config()
    st.caption(f"Model aktif: `{llm_cfg['model']}`")
    api_status = "Terhubung (.env)" if llm_cfg["api_key"] else "Fallback Lokal"
    st.caption(f"Status API Key: **{api_status}**")
    custom_key = st.text_input(
        "Override API Key (opsional)",
        type="password",
        placeholder="Kosongkan untuk pakai .env",
    )

# Apply global filters
if not selected_partners:
    selected_partners = all_partners
if not selected_sectors:
    selected_sectors = all_sectors

hs_in_sectors = set(mart_df.loc[mart_df["sector"].isin(selected_sectors), "hs_code"])
raw_filt = raw_df[
    (raw_df["partner"].isin(selected_partners))
    & (raw_df["year"].between(year_range[0], year_range[1]))
    & (raw_df["hs_code"].isin(hs_in_sectors))
].copy()

mart_filt = mart_df[
    (mart_df["partner"].isin(selected_partners))
    & (mart_df["sector"].isin(selected_sectors))
].copy()

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>Indonesia Export Market Intelligence (2020–2025)</h1>
        <p>Pusat SK IKAD, BSKLN, Kementerian Luar Negeri RI · Analisis 35 Komoditas HS 4-Digit pada 5 Negara Partner Utama (UN Comtrade API)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Ringkasan & Tren Perdagangan",
        "2. Potensi & Rekomendasi Prioritas",
        "3. K-Means ML & Uji Konsistensi",
        "4. AI Trade Analyst & Evaluasi",
        "5. Audit Data Engineering",
    ]
)

# ===========================================================================
# TAB 1: Ringkasan Kinerja & Tren (Soal 3a & 3b)
# ===========================================================================
with tab1:
    total_exp = raw_filt.loc[raw_filt["trade_flow"] == "Export", "trade_value"].sum()
    total_imp = raw_filt.loc[raw_filt["trade_flow"] == "Import", "trade_value"].sum()
    trade_bal = total_exp - total_imp

    yr_exp = (
        raw_filt[raw_filt["trade_flow"] == "Export"]
        .groupby("year")["trade_value"]
        .sum()
        .sort_index()
    )
    if len(yr_exp) >= 2 and yr_exp.iloc[-2] > 0:
        yoy_latest = (yr_exp.iloc[-1] - yr_exp.iloc[-2]) / yr_exp.iloc[-2] * 100
        yoy_label = f"{yr_exp.index[-2]}→{yr_exp.index[-1]}"
    else:
        yoy_latest, yoy_label = 0.0, "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ekspor (Cakupan Filter)", fmt_usd(total_exp))
    c2.metric("Total Impor (Cakupan Filter)", fmt_usd(total_imp))
    c3.metric("Neraca Perdagangan", fmt_usd(trade_bal), delta="Surplus" if trade_bal >= 0 else "Defisit")
    c4.metric(f"Pertumbuhan Ekspor ({yoy_label})", f"{yoy_latest:+.1f}%")

    col_left, col_right = st.columns([1.25, 1])

    with col_left:
        st.subheader("Tren Nilai Ekspor Indonesia per Negara Partner")
        trend_partner = (
            raw_filt[raw_filt["trade_flow"] == "Export"]
            .groupby(["year", "partner"], as_index=False)["trade_value"]
            .sum()
        )
        trend_partner["usd_bn"] = trend_partner["trade_value"] / 1e9
        fig_trend = px.line(
            trend_partner,
            x="year",
            y="usd_bn",
            color="partner",
            markers=True,
            labels={"year": "Tahun", "usd_bn": "Nilai Ekspor (USD Miliar)", "partner": "Negara Partner"},
            color_discrete_sequence=[NAVY, TEAL, GOLD, BLUE, "#64748B"],
        )
        fig_trend.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            xaxis=dict(dtick=1),
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.subheader("Perbandingan Ekspor vs Impor per Negara")
        partner_bal = (
            raw_filt.groupby(["partner", "trade_flow"], as_index=False)["trade_value"]
            .sum()
        )
        partner_bal["usd_bn"] = partner_bal["trade_value"] / 1e9
        fig_bar = px.bar(
            partner_bal,
            x="partner",
            y="usd_bn",
            color="trade_flow",
            barmode="group",
            labels={"partner": "Negara Partner", "usd_bn": "Nilai (USD Miliar)", "trade_flow": "Aliran"},
            color_discrete_map={"Export": NAVY, "Import": "#94A3B8"},
        )
        fig_bar.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Eksplorasi Tren Ekspor per Komoditas HS 4-Digit")
    hs_options = (
        mart_filt[["hs_code", "produk_label"]]
        .drop_duplicates()
        .sort_values("hs_code")
    )
    hs_display_map = {
        f"{r.hs_code} — {r.produk_label[:70]}": r.hs_code for r in hs_options.itertuples()
    }
    if hs_display_map:
        default_idx = 0
        for i, k in enumerate(hs_display_map.keys()):
            if k.startswith("8541"):
                default_idx = i
                break
        chosen_hs_label = st.selectbox(
            "Pilih Komoditas HS4 untuk melihat lintasan ekspor antar negara:",
            options=list(hs_display_map.keys()),
            index=default_idx,
        )
        chosen_hs = hs_display_map[chosen_hs_label]
        hs_trend = (
            raw_filt[(raw_filt["hs_code"] == chosen_hs) & (raw_filt["trade_flow"] == "Export")]
            .sort_values("year")
        )
        hs_trend["usd_m"] = hs_trend["trade_value"] / 1e6
        fig_hs = px.bar(
            hs_trend,
            x="year",
            y="usd_m",
            color="partner",
            barmode="group",
            labels={"year": "Tahun", "usd_m": "Nilai Ekspor (USD Juta)", "partner": "Negara"},
            color_discrete_sequence=[NAVY, TEAL, GOLD, BLUE, "#64748B"],
        )
        fig_hs.update_layout(height=340, margin=dict(l=10, r=10, t=15, b=10), xaxis=dict(dtick=1))
        st.plotly_chart(fig_hs, use_container_width=True)

    # Analytical insight callout
    top_partner_exp = (
        raw_filt[raw_filt["trade_flow"] == "Export"]
        .groupby("partner")["trade_value"]
        .sum()
        .sort_values(ascending=False)
    )
    if not top_partner_exp.empty:
        leader = top_partner_exp.index[0]
        leader_share = top_partner_exp.iloc[0] / max(total_exp, 1) * 100
        st.markdown(
            f"""
            <div class="callout-box">
                <strong>Jawaban Analitis:</strong> Dalam cakupan 35 komoditas HS4 terpilih ({year_range[0]}–{year_range[1]}),
                Indonesia mencatatkan <strong>surplus perdagangan {fmt_usd(trade_bal)}</strong>.
                <strong>{leader}</strong> menyerap porsi ekspor terbesar (<strong>{leader_share:.1f}%</strong> dari total ekspor),
                namun nilai ekspor besar belum otomatis berarti pertumbuhan tertinggi—lihat <strong>Tab 2</strong> untuk pemeringkatan potensi pengembangan ekspor.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: Potensi & Rekomendasi Prioritas (Soal 3c & 3e)
# ===========================================================================
with tab2:
    st.subheader("Top 5 Rekomendasi Produk & Negara Prioritas Pengembangan Ekspor")
    st.caption(
        "Pemeringkatan menggabungkan 4 pilar terukur: Nilai Ekspor (30%), Pertumbuhan CAGR (30%), "
        "Konsistensi Pertumbuhan (25%), dan Kelengkapan Data (15%)."
    )

    top5 = mart_filt.head(5)
    for row in top5.itertuples():
        is_volatile = row.consistency_index < 0.60 or (row.latest_export_usd < row.avg_export_usd * 0.25)
        card_cls = "rec-card warn" if is_volatile else "rec-card"
        caveat = (
            f"<br><span style='color:{GOLD};'><strong>Catatan Risiko:</strong> Konsistensi moderat ({row.consistency_index:.2f}) "
            f"dan ekspor 2025 turun ke {fmt_usd(row.latest_export_usd)}; perlu verifikasi stabilitas permintaan sebelum ekspansi agresif.</span>"
            if is_volatile
            else f"<br><span style='color:{GREEN};'><strong>Alasan Utama:</strong> Skala ekspor kuat ({fmt_usd(row.total_export_usd)}), "
                 f"pertumbuhan tinggi (CAGR +{row.cagr_pct:.1f}%), dan tren konsisten (indeks {row.consistency_index:.2f}) — tervalidasi di <em>{row.cluster_label}</em>.</span>"
        )
        st.markdown(
            f"""
            <div class="{card_cls}">
                <div class="rec-title">#{row.priority_rank} &nbsp; {row.partner} — HS {row.hs_code} ({row.sector}) · Skor Potensi: {row.potential_score:.2f} / 100</div>
                <div class="rec-meta">
                    <strong>Komoditas:</strong> {row.produk_label}<br>
                    <strong>Total Ekspor 2020–2025:</strong> {fmt_usd(row.total_export_usd)} (2025: {fmt_usd(row.latest_export_usd)}) &nbsp;|&nbsp;
                    <strong>CAGR:</strong> {row.cagr_pct:+.1f}% &nbsp;|&nbsp;
                    <strong>Konsistensi:</strong> {row.consistency_index:.2f} &nbsp;|&nbsp;
                    <strong>Kelengkapan:</strong> {row.completeness_ratio*100:.0f}% ({row.years_available}/6 thn) &nbsp;|&nbsp;
                    <strong>Klaster ML:</strong> {row.cluster_label}
                    {caveat}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.subheader("Dekomposisi 4 Pilar Skor (Top 12)")
        top12 = mart_filt.head(12).copy()
        top12["label"] = top12["partner"] + " · " + top12["hs_code"]
        top12["Pilar Nilai (30%)"] = top12["norm_value_score"] * 30
        top12["Pilar CAGR (30%)"] = top12["norm_growth_score"] * 30
        top12["Pilar Konsistensi (25%)"] = top12["norm_consistency_score"] * 25
        top12["Pilar Kelengkapan (15%)"] = top12["norm_completeness_score"] * 15

        fig_decomp = px.bar(
            top12.iloc[::-1],
            x=["Pilar Nilai (30%)", "Pilar CAGR (30%)", "Pilar Konsistensi (25%)", "Pilar Kelengkapan (15%)"],
            y="label",
            orientation="h",
            labels={"value": "Kontribusi Skor (0–100)", "label": "Partner · HS4", "variable": "Pilar"},
            color_discrete_sequence=[NAVY, TEAL, GOLD, "#94A3B8"],
        )
        fig_decomp.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_decomp, use_container_width=True)

    with col_b:
        st.subheader("Matriks Skala Ekspor vs Pertumbuhan (CAGR)")
        plot_df = mart_filt.copy()
        plot_df["log_exp"] = np.log10(np.maximum(plot_df["total_export_usd"], 1.0))
        fig_mat = px.scatter(
            plot_df,
            x="total_export_usd",
            y="cagr_pct",
            size="potential_score",
            color="consistency_index",
            hover_name="produk_label",
            hover_data={
                "partner": True,
                "hs_code": True,
                "potential_score": ":.2f",
                "consistency_index": ":.2f",
                "total_export_usd": ":,.0f",
                "cagr_pct": ":.1f",
            },
            log_x=True,
            color_continuous_scale="Tealgrn",
            labels={
                "total_export_usd": "Total Ekspor 2020–2025 (USD, skala log)",
                "cagr_pct": "CAGR (%, cap 150%)",
                "consistency_index": "Konsistensi",
            },
        )
        fig_mat.update_layout(height=430, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_mat, use_container_width=True)

    with st.expander("Simulasi Interaktif: Ubah Bobot 4 Indikator Secara Real-Time (What-If)"):
        st.caption("Geser bobot di bawah untuk menguji bagaimana preferensi kebijakan pimpinan memengaruhi Top 5 rekomendasi.")
        w1, w2, w3, w4 = st.columns(4)
        wv = w1.slider("Bobot Nilai Ekspor", 0, 100, 30, 5)
        wg = w2.slider("Bobot Pertumbuhan (CAGR)", 0, 100, 30, 5)
        wc = w3.slider("Bobot Konsistensi", 0, 100, 25, 5)
        wl = w4.slider("Bobot Kelengkapan Data", 0, 100, 15, 5)
        if (wv + wg + wc + wl) > 0:
            sim_df = compute_export_potential(
                raw_df,
                target_years=YEARS,
                weights={"value": wv, "growth": wg, "consistency": wc, "completeness": wl},
            )
            st.dataframe(
                sim_df[
                    [
                        "priority_rank", "partner", "hs_code", "sector",
                        "total_export_usd", "cagr_pct", "consistency_index",
                        "completeness_ratio", "potential_score",
                    ]
                ].head(10),
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("Tabel Lengkap Skor Potensi Ekspor (Seluruh Kombinasi)"):
        st.dataframe(
            mart_filt[
                [
                    "priority_rank", "partner", "hs_code", "produk_label", "sector",
                    "total_export_usd", "latest_export_usd", "cagr_pct",
                    "consistency_index", "completeness_ratio", "potential_score", "cluster_label",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

# ===========================================================================
# TAB 3: Pemodelan ML (K-Means) & Uji Konsistensi 3 Skenario (Soal 3d & 2C)
# ===========================================================================
with tab3:
    st.subheader("Segmentasi Pasar Ekspor dengan K-Means Clustering (k = 4)")

    if ml_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Klaster (k)", ml_eval["hyperparameters"]["n_clusters"])
        m2.metric("Silhouette Score", f"{ml_eval['chosen_k_metrics']['silhouette_score']:.4f}")
        m3.metric("Davies-Bouldin Index", f"{ml_eval['chosen_k_metrics']['davies_bouldin_index']:.4f}")
        m4.metric(
            "PCA 2D Variance Explained",
            f"{sum(ml_eval['pca_explained_variance_ratio']) * 100:.1f}%",
        )

    col_ml1, col_ml2 = st.columns([1.35, 1])

    with col_ml1:
        fig_pca = px.scatter(
            mart_filt,
            x="pca_1",
            y="pca_2",
            color="cluster_label",
            size="potential_score",
            hover_name="produk_label",
            hover_data={
                "partner": True,
                "hs_code": True,
                "priority_rank": True,
                "potential_score": ":.2f",
                "cagr_pct": ":.1f",
                "consistency_index": ":.2f",
                "pca_1": False,
                "pca_2": False,
            },
            color_discrete_map=TIER_COLORS,
            labels={"pca_1": "Principal Component 1 (Skala & Kelengkapan)", "pca_2": "Principal Component 2 (Pertumbuhan & Konsistensi)", "cluster_label": "Klaster Strategis"},
        )
        fig_pca.update_layout(
            height=410,
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_ml2:
        if ml_eval and "k_selection_metrics" in ml_eval:
            k_df = pd.DataFrame(ml_eval["k_selection_metrics"])
            fig_k = go.Figure()
            fig_k.add_trace(
                go.Scatter(
                    x=k_df["k"], y=k_df["inertia"], name="Inertia (Elbow)",
                    mode="lines+markers", line=dict(color=NAVY, width=2.5), yaxis="y1",
                )
            )
            fig_k.add_trace(
                go.Scatter(
                    x=k_df["k"], y=k_df["silhouette_score"], name="Silhouette Score",
                    mode="lines+markers", line=dict(color=GOLD, width=2.5, dash="dot"), yaxis="y2",
                )
            )
            fig_k.update_layout(
                title="Evaluasi Pemilihan Jumlah Klaster (k = 2..6)",
                height=410,
                margin=dict(l=10, r=10, t=40, b=10),
                xaxis=dict(title="Jumlah Klaster (k)", dtick=1),
                yaxis=dict(title="Inertia (Elbow)"),
                yaxis2=dict(title="Silhouette Score", overlaying="y", side="right"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_k, use_container_width=True)

    if ml_eval and "cluster_profiles" in ml_eval:
        st.markdown("**Profil Rata-Rata Setiap Klaster:**")
        prof_df = pd.DataFrame(ml_eval["cluster_profiles"])[
            [
                "cluster_label", "count", "mean_potential_score",
                "mean_export_usd_m", "mean_cagr_pct", "mean_consistency", "mean_completeness",
            ]
        ].rename(
            columns={
                "cluster_label": "Klaster Strategis",
                "count": "Jumlah Pasangan",
                "mean_potential_score": "Rata-rata Skor",
                "mean_export_usd_m": "Rata-rata Ekspor ($M)",
                "mean_cagr_pct": "Rata-rata CAGR (%)",
                "mean_consistency": "Konsistensi",
                "mean_completeness": "Kelengkapan",
            }
        )
        st.dataframe(prof_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="callout-box">
            <strong>Keterbatasan Metode K-Means:</strong> (1) Mengasumsikan bentuk klaster sferis dengan varians sebanding,
            (2) sensitif terhadap outlier ekstrem (dimitigasi dengan <code>log1p</code> dan winsorizing CAGR), serta
            (3) bersifat <em>static snapshot</em> (belum memasukkan faktor eksternal seperti tarif bea masuk, perjanjian dagang FTA/CEPA, atau kapasitas produksi domestik).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Evaluasi Konsistensi Hasil Analisis — 3 Skenario Pengujian (Bagian 2C)")

    if sens_summary:
        s_cols = st.columns(3)
        for col, s in zip(s_cols, sens_summary):
            with col:
                st.markdown(f"**{s['scenario_name'].replace('_', ' ')}**")
                st.metric("Spearman Rank Corr (ρ)", f"{s['spearman_rank_corr']:.4f}")
                st.metric("Top-5 Overlap", f"{s['top5_overlap']} / 5 ({s['top5_overlap_pct']}%)")
                st.caption(s["description"])

        chosen_scen = st.selectbox(
            "Lihat detail pergeseran peringkat per skenario:",
            options=[s["scenario_name"] for s in sens_summary],
        )
        scen_detail = sens_df[sens_df["scenario_name"] == chosen_scen].sort_values("baseline_rank")
        st.dataframe(
            scen_detail[
                [
                    "partner", "hs_code", "produk_label",
                    "baseline_rank", "scenario_rank", "rank_change",
                    "baseline_score", "scenario_score", "score_diff",
                ]
            ].head(15),
            use_container_width=True,
            hide_index=True,
        )

# ===========================================================================
# TAB 4: AI Trade Analyst Chatbot & Evaluasi Akurasi (Bagian 4)
# ===========================================================================
with tab4:
    st.subheader("AI Trade Analyst Chatbot (Grounded pada Data Aktual SQLite)")
    st.caption(
        "Ajukan pertanyaan tentang rekomendasi ekspor, alasan pemeringkatan, hasil K-Means, "
        "atau uji konsistensi. Jawaban LLM dibatasi ketat pada hasil perhitungan aktual di database."
    )

    sample_qs = [
        "Mengapa Amerika Serikat - HS 8541 menjadi rekomendasi peringkat 1?",
        "Apa risiko pada rekomendasi India - HS 7113 dan alternatifnya yang lebih stabil?",
        "Bandingkan kinerja ekspor Indonesia ke China vs Jepang di dataset ini.",
        "Apa dampak jika data tahun 2025 dihapus pada hasil rekomendasi?",
    ]
    q_cols = st.columns(2)
    clicked_prompt = None
    for idx, sq in enumerate(sample_qs):
        if q_cols[idx % 2].button(sq, key=f"sample_q_{idx}", use_container_width=True):
            clicked_prompt = sq

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input("Tanyakan analisis perdagangan Indonesia (2020–2025)...")
    active_prompt = clicked_prompt or user_prompt

    if active_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Menganalisis data aktual SQLite..."):
                res = ask_trade_analyst(
                    question=active_prompt,
                    chat_history=st.session_state["chat_messages"][:-1],
                    api_key=custom_key or None,
                )
            st.markdown(res["answer"])
            if res["mode"] == "llm_api":
                st.caption(f"Sumber: `{res['model']}` (grounded pada SQLite analytics mart)")
            else:
                st.caption(f"Mode: `{res['mode']}`" + (f" · {res['error']}" if res["error"] else ""))

        st.session_state["chat_messages"].append({"role": "assistant", "content": res["answer"]})

    st.divider()
    st.subheader("Evaluasi Perbandingan Jawaban AI vs Perhitungan Aktual")
    if ai_eval and "results" in ai_eval:
        e1, e2, e3 = st.columns(3)
        e1.metric("Total Pertanyaan Uji", ai_eval["total_questions"])
        e2.metric("Respons LLM Berhasil", f"{ai_eval['llm_success_count']} / {ai_eval['total_questions']}")
        e3.metric("Akurat Penuh (Token Match 100%)", f"{ai_eval['exact_match_count']} / {ai_eval['total_questions']}")

        for item in ai_eval["results"]:
            with st.expander(f"[{item['verdict']}] {item['category']} — {item['question']}"):
                st.markdown(f"**Ground Truth (Perhitungan Aktual SQLite):**\n> {item['ground_truth']}")
                st.markdown(f"**Jawaban AI (`{item['model']}`):**\n{item['ai_answer']}")
                if item["missing_tokens"]:
                    st.warning(f"Token kunci yang tidak muncul persis: {item['missing_tokens']}")
    else:
        st.info("Jalankan `python -m src.evaluate_ai` untuk menghasilkan laporan evaluasi perbandingan AI vs perhitungan aktual.")

# ===========================================================================
# TAB 5: Audit Data Engineering & Logs (Bagian 1)
# ===========================================================================
with tab5:
    st.subheader("Audit Pipeline Akuisisi Data & Idempotensi (Bagian 1)")
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Total Batch Log", len(logs_df))
    l2.metric("Batch SUCCESS", int((logs_df["status"] == "SUCCESS").sum()))
    l3.metric("Batch FAILED", int((logs_df["status"] == "FAILED").sum()))
    l4.metric("Rata-rata Latensi / Batch", f"{logs_df['duration_ms'].mean():,.0f} ms" if len(logs_df) else "0 ms")

    st.markdown("**Riwayat Log Akuisisi (`acquisition_logs` di SQLite):**")
    st.dataframe(
        logs_df[
            [
                "run_id", "partner", "year", "status",
                "records_fetched", "records_upserted", "http_status",
                "attempts", "duration_ms", "executed_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("**Cuplikan Data Mentah (`raw_trade_data` — 9 Kolom Wajib):**")
    st.dataframe(
        raw_df[
            [
                "reporter", "partner", "hs_code", "produk_label",
                "year", "trade_flow", "trade_value", "source", "retrieved_at",
            ]
        ].head(50),
        use_container_width=True,
        hide_index=True,
    )
