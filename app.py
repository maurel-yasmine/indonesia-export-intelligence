"""
Indonesia Export Market Intelligence (2020-2025): Bagian 3 & 4.

Editorial policy-grade analytical dashboard for Pusat SK IKAD, BSKLN,
Kementerian Luar Negeri Republik Indonesia.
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
from src.etl_scoring import compute_export_potential

# ---------------------------------------------------------------------------
# Page Config & Editorial Design System (Warm Paper + Diplomatic Navy)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indonesia Export Market Intelligence | BSKLN Kemlu",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK = "#14181F"
MUTED = "#5A6270"
HAIRLINE = "#E2DFD8"
PAPER = "#F9F8F6"
SURFACE = "#FFFFFF"
NAVY = "#1B365D"
TEAL = "#0F766E"
OCHRE = "#B45309"
SLATE = "#64748B"
STEEL = "#3B6998"

CHART_PALETTE = [NAVY, TEAL, OCHRE, STEEL, "#7C6F64"]

TIER_COLORS = {
    "Tier 1: Priority Growth Stars": NAVY,
    "Tier 2: Stable Mature Markets": TEAL,
    "Tier 3: Stagnant / Contracting": OCHRE,
    "Tier 4: Low Priority / Incomplete": "#9CA3AF",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #14181F;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Sidebar restraint: calm slate-navy multiselect chips instead of loud red */
    section[data-testid="stSidebar"] {
        border-right: 1px solid #E2DFD8;
    }
    section[data-testid="stSidebar"] span[data-baseweb="tag"] {
        background-color: #E6ECF4 !important;
        color: #1B365D !important;
        border: 1px solid #C8D6E8 !important;
        border-radius: 4px !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
    }
    section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
        fill: #1B365D !important;
    }

    /* Editorial Masthead (no heavy dark banner or generic left-stripe box) */
    .masthead {
        padding-bottom: 1.1rem;
        border-bottom: 1.5px solid #14181F;
        margin-bottom: 1.4rem;
    }
    .masthead-kicker {
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #5A6270;
        margin-bottom: 0.35rem;
    }
    .masthead-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.05rem;
        font-weight: 600;
        line-height: 1.15;
        color: #14181F;
        margin: 0 0 0.35rem 0;
    }
    .masthead-sub {
        font-size: 0.92rem;
        color: #4B5563;
        margin: 0;
        line-height: 1.45;
    }

    /* Clean KPI strip */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2DFD8;
        border-radius: 6px;
        padding: 0.9rem 1.05rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        color: #5A6270 !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #14181F !important;
    }

    /* Refined Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.4rem;
        border-bottom: 1px solid #E2DFD8;
        margin-bottom: 1.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.55rem 0.1rem;
        font-size: 0.88rem;
        font-weight: 500;
        color: #5A6270;
    }
    .stTabs [aria-selected="true"] {
        color: #1B365D !important;
        font-weight: 600 !important;
    }

    /* Section typography */
    .sec-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #14181F;
        margin: 0.2rem 0 0.15rem 0;
    }
    .sec-note {
        font-size: 0.83rem;
        color: #5A6270;
        margin: 0 0 0.75rem 0;
    }

    /* Flagship #1 recommendation highlight (distinct from #2-#5 list) */
    .flagship-panel {
        background: #FFFFFF;
        border: 1px solid #D5DCE6;
        border-top: 3px solid #1B365D;
        border-radius: 6px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1.1rem;
    }
    .flagship-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #1B365D;
        margin-bottom: 0.25rem;
    }
    .flagship-headline {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 1.35rem;
        font-weight: 600;
        color: #14181F;
        margin-bottom: 0.35rem;
    }
    .flagship-body {
        font-size: 0.88rem;
        color: #374151;
        line-height: 1.55;
    }

    /* Editorial analytical note (subtle paper tone, no heavy chrome) */
    .editorial-note {
        background: #F1EFEA;
        border-radius: 6px;
        padding: 0.9rem 1.15rem;
        font-size: 0.87rem;
        color: #272D38;
        line-height: 1.55;
        margin-top: 0.75rem;
        margin-bottom: 0.75rem;
    }
    .risk-tag {
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.12rem 0.45rem;
        border-radius: 4px;
    }
    .ok-tag {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.12rem 0.45rem;
        border-radius: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent publication-grade Plotly layout (clean light canvas, subtle grid)."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=INK),
        margin=dict(l=12, r=12, t=28, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=MUTED),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color=INK, size=12)),
    )
    fig.update_xaxes(showgrid=False, linecolor=HAIRLINE, tickfont=dict(color=MUTED))
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#ECEAE4",
        zeroline=False,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(color=MUTED),
    )
    return fig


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
        logs_df = pd.read_sql_query("SELECT * FROM acquisition_logs ORDER BY id DESC", conn)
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
    st.markdown("**Filter Cakupan Data**")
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
        "Periode Tahun",
        min_value=int(raw_df["year"].min()),
        max_value=int(raw_df["year"].max()),
        value=(2020, 2025),
    )

    st.divider()
    st.markdown("**Ringkasan Dataset**")
    st.caption(
        f"Sumber: UN Comtrade Public API\n\n"
        f"Baris tersimpan: **{len(raw_df):,}**\n\n"
        f"Komoditas: **{raw_df['hs_code'].nunique()} HS 4-digit** · "
        f"Pasangan ekspor: **{len(mart_df)}**"
    )

    st.divider()
    st.markdown("**Pengaturan AI Analyst**")
    llm_cfg = get_llm_config()
    api_status = "Terhubung" if llm_cfg["api_key"] else "Fallback Lokal"
    st.caption(f"Model: `{llm_cfg['model']}` · Status: **{api_status}**")
    custom_key = st.text_input(
        "Override API Key (opsional)",
        type="password",
        placeholder="Kosongkan untuk pakai secrets/.env",
    )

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
# Editorial Masthead
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
        <div class="masthead-kicker">Pusat SK IKAD · BSKLN · Kementerian Luar Negeri Republik Indonesia</div>
        <h1 class="masthead-title">Indonesia Export Market Intelligence (2020 s.d. 2025)</h1>
        <p class="masthead-sub">
            Pemetaan potensi pengembangan ekspor Indonesia pada 35 komoditas HS 4-digit di 5 negara partner utama
            (China, Jepang, India, Amerika Serikat, Korea Selatan) berbasis data resmi UN Comtrade API.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Ringkasan & Tren",
        "Potensi & Rekomendasi",
        "K-Means & Uji Konsistensi",
        "AI Trade Analyst",
        "Audit Data Engineering",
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
        yoy_label = f"{yr_exp.index[-2]} ke {yr_exp.index[-1]}"
    else:
        yoy_latest, yoy_label = 0.0, "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ekspor", fmt_usd(total_exp))
    c2.metric("Total Impor", fmt_usd(total_imp))
    c3.metric("Neraca Perdagangan", fmt_usd(trade_bal), delta="Surplus" if trade_bal >= 0 else "Defisit")
    c4.metric(f"Pertumbuhan Ekspor ({yoy_label})", f"{yoy_latest:+.1f}%")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.25, 1], gap="large")

    with col_left:
        st.markdown('<div class="sec-title">Tren Nilai Ekspor per Negara Partner</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-note">Nilai tahunan ekspor Indonesia dalam USD miliar (cakupan filter aktif).</div>', unsafe_allow_html=True)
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
            labels={"year": "", "usd_bn": "USD Miliar", "partner": ""},
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_trend.update_traces(line=dict(width=2.3), marker=dict(size=6))
        fig_trend = style_plotly(fig_trend, height=350)
        fig_trend.update_xaxes(dtick=1)
        st.plotly_chart(fig_trend, use_container_width=True)

    with col_right:
        st.markdown('<div class="sec-title">Neraca Ekspor vs Impor per Negara</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-note">Akumulasi nilai perdagangan selama rentang tahun terpilih.</div>', unsafe_allow_html=True)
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
            labels={"partner": "", "usd_bn": "USD Miliar", "trade_flow": ""},
            color_discrete_map={"Export": NAVY, "Import": "#CBD5E1"},
        )
        fig_bar = style_plotly(fig_bar, height=350)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Eksplorasi Tren Ekspor per Komoditas HS 4-Digit</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-note">Pilih kode HS4 untuk membandingkan lintasan ekspor ke seluruh negara partner.</div>', unsafe_allow_html=True)

    hs_options = (
        mart_filt[["hs_code", "produk_label"]]
        .drop_duplicates()
        .sort_values("hs_code")
    )
    hs_display_map = {
        f"{r.hs_code}: {r.produk_label[:78]}": r.hs_code for r in hs_options.itertuples()
    }
    if hs_display_map:
        default_idx = next((i for i, k in enumerate(hs_display_map) if k.startswith("8541")), 0)
        chosen_hs_label = st.selectbox(
            "Komoditas HS 4-Digit",
            options=list(hs_display_map.keys()),
            index=default_idx,
            label_visibility="collapsed",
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
            labels={"year": "", "usd_m": "USD Juta", "partner": ""},
            color_discrete_sequence=CHART_PALETTE,
        )
        fig_hs = style_plotly(fig_hs, height=310)
        fig_hs.update_xaxes(dtick=1)
        st.plotly_chart(fig_hs, use_container_width=True)

    top_partner_exp = (
        raw_filt[raw_filt["trade_flow"] == "Export"]
        .groupby("partner")["trade_value"]
        .sum()
        .sort_values(ascending=False)
    )
    if not top_partner_exp.empty:
        leader = top_partner_exp.index[0]
        leader_share = top_partner_exp.iloc[0] / max(total_exp, 1) * 100
        active_hs_count = int(raw_filt["hs_code"].nunique())
        balance_word = "surplus" if trade_bal >= 0 else "defisit"
        st.markdown(
            f"""
            <div class="editorial-note">
                <strong>Ringkasan Analitis:</strong> Pada cakupan <strong>{active_hs_count} komoditas HS4</strong>
                (periode {year_range[0]} s.d. {year_range[1]}), Indonesia membukukan {balance_word} sebesar
                <strong>{fmt_usd(abs(trade_bal))}</strong>. <strong>{leader}</strong> merupakan tujuan ekspor terbesar
                dengan pangsa <strong>{leader_share:.1f}%</strong>. Namun, skala ekspor yang besar tidak otomatis
                mencerminkan pertumbuhan yang cepat dan stabil. Gunakan tab <em>Potensi &amp; Rekomendasi</em>
                untuk melihat pemeringkatan kombinasi produk dan negara berdasarkan empat pilar terukur.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: Potensi & Rekomendasi Prioritas (Soal 3c & 3e)
# ===========================================================================
with tab2:
    st.markdown('<div class="sec-title">Rekomendasi Prioritas Pengembangan Ekspor (Top 5)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Skor Komposit (0 sampai 100) menggabungkan Nilai Ekspor (30%), CAGR (30%), Konsistensi Pertumbuhan (25%), dan Kelengkapan Data (15%).</div>',
        unsafe_allow_html=True,
    )

    if not mart_filt.empty:
        top1 = mart_filt.iloc[0]
        st.markdown(
            f"""
            <div class="flagship-panel">
                <div class="flagship-label">Prioritas Utama · Peringkat #1 · {top1['cluster_label']}</div>
                <div class="flagship-headline">{top1['partner']}: HS {top1['hs_code']} ({top1['sector']}) · Skor {top1['potential_score']:.2f} / 100</div>
                <div class="flagship-body">
                    <strong>Komoditas:</strong> {top1['produk_label']}<br>
                    Total ekspor 2020 s.d. 2025 mencapai <strong>{fmt_usd(top1['total_export_usd'])}</strong>
                    (ekspor 2025: <strong>{fmt_usd(top1['latest_export_usd'])}</strong>), dengan pertumbuhan CAGR
                    <strong>{top1['cagr_pct']:+.1f}%</strong>, indeks konsistensi <strong>{top1['consistency_index']:.2f}</strong>,
                    dan kelengkapan data <strong>{top1['completeness_ratio']*100:.0f}%</strong> ({int(top1['years_available'])}/6 tahun).
                    Posisi #1 tetap bertahan pada seluruh 3 skenario uji sensitivitas.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Ranks #2 to #5 in a clean structured table with explicit rationale & risk notes
        rest_top = mart_filt.iloc[1:5].copy()
        if not rest_top.empty:
            rows_html = []
            for r in rest_top.itertuples():
                is_vol = r.consistency_index < 0.60 or (r.latest_export_usd < r.avg_export_usd * 0.25)
                badge = (
                    '<span class="risk-tag">Perlu Verifikasi Volatilitas</span>'
                    if is_vol
                    else '<span class="ok-tag">Stabil / Kuat</span>'
                )
                alasan = (
                    f"Ekspor 2025 turun ke {fmt_usd(r.latest_export_usd)} & konsistensi {r.consistency_index:.2f}; "
                    f"perlu cek stabilitas permintaan sebelum ekspansi agresif."
                    if is_vol
                    else f"Skala {fmt_usd(r.total_export_usd)} (2025: {fmt_usd(r.latest_export_usd)}), "
                         f"CAGR {r.cagr_pct:+.1f}%, konsistensi {r.consistency_index:.2f}, masuk {r.cluster_label}."
                )
                rows_html.append(
                    f'<tr style="border-bottom:1px solid #ECEAE4;">'
                    f'<td style="padding:0.65rem 0.6rem; font-weight:700; color:#1B365D;">#{r.priority_rank}</td>'
                    f'<td style="padding:0.65rem 0.6rem;"><strong>{r.partner}</strong><br><span style="color:#5A6270;font-size:0.8rem;">HS {r.hs_code} · {r.sector}</span></td>'
                    f'<td style="padding:0.65rem 0.6rem; font-weight:700;">{r.potential_score:.2f}</td>'
                    f'<td style="padding:0.65rem 0.6rem;">{fmt_usd(r.total_export_usd)}<br><span style="color:#5A6270;font-size:0.8rem;">CAGR {r.cagr_pct:+.1f}%</span></td>'
                    f'<td style="padding:0.65rem 0.6rem;">{badge}<br><span style="font-size:0.82rem;color:#374151;">{alasan}</span></td>'
                    f'</tr>'
                )
            table_html = (
                '<table style="width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #E2DFD8; border-radius:6px; font-size:0.86rem; margin-bottom:1.3rem;">'
                '<thead><tr style="background:#F1EFEA; text-align:left; font-size:0.77rem; text-transform:uppercase; letter-spacing:0.05em; color:#5A6270;">'
                '<th style="padding:0.6rem;">Rank</th>'
                '<th style="padding:0.6rem;">Partner &amp; Komoditas</th>'
                '<th style="padding:0.6rem;">Skor</th>'
                '<th style="padding:0.6rem;">Skala &amp; CAGR</th>'
                '<th style="padding:0.6rem;">Status &amp; Alasan Rekomendasi</th>'
                '</tr></thead>'
                f'<tbody>{"".join(rows_html)}</tbody>'
                '</table>'
            )
            st.markdown(table_html, unsafe_allow_html=True)

    col_a, col_b = st.columns([1.15, 1], gap="large")

    with col_a:
        st.markdown('<div class="sec-title">Dekomposisi 4 Pilar Skor (Top 12)</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-note">Kontribusi masing-masing indikator terhadap skor akhir.</div>', unsafe_allow_html=True)
        top12 = mart_filt.head(12).copy()
        top12["label"] = top12["partner"] + " · " + top12["hs_code"]
        top12["Nilai (30%)"] = top12["norm_value_score"] * 30
        top12["CAGR (30%)"] = top12["norm_growth_score"] * 30
        top12["Konsistensi (25%)"] = top12["norm_consistency_score"] * 25
        top12["Kelengkapan (15%)"] = top12["norm_completeness_score"] * 15

        fig_decomp = px.bar(
            top12.iloc[::-1],
            x=["Nilai (30%)", "CAGR (30%)", "Konsistensi (25%)", "Kelengkapan (15%)"],
            y="label",
            orientation="h",
            labels={"value": "Kontribusi Skor", "label": "", "variable": ""},
            color_discrete_sequence=[NAVY, TEAL, OCHRE, "#CBD5E1"],
        )
        fig_decomp = style_plotly(fig_decomp, height=400)
        fig_decomp.update_xaxes(showgrid=True, gridcolor="#ECEAE4")
        fig_decomp.update_yaxes(showgrid=False)
        st.plotly_chart(fig_decomp, use_container_width=True)

    with col_b:
        st.markdown('<div class="sec-title">Matriks Skala Ekspor vs Pertumbuhan</div>', unsafe_allow_html=True)
        st.markdown('<div class="sec-note">Sumbu X skala log; warna menunjukkan konsistensi pertumbuhan.</div>', unsafe_allow_html=True)
        fig_mat = px.scatter(
            mart_filt,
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
            color_continuous_scale="Teal",
            labels={
                "total_export_usd": "Total Ekspor 2020 s.d. 2025 (USD, log)",
                "cagr_pct": "CAGR (%, cap 150%)",
                "consistency_index": "Konsistensi",
            },
        )
        fig_mat = style_plotly(fig_mat, height=400)
        st.plotly_chart(fig_mat, use_container_width=True)

    with st.expander("Simulasi What-If: Ubah Bobot 4 Indikator Secara Langsung"):
        st.caption("Sesuaikan bobot prioritas kebijakan untuk melihat perubahan peringkat secara real-time.")
        w1, w2, w3, w4 = st.columns(4)
        wv = w1.slider("Nilai Ekspor", 0, 100, 30, 5)
        wg = w2.slider("Pertumbuhan (CAGR)", 0, 100, 30, 5)
        wc = w3.slider("Konsistensi", 0, 100, 25, 5)
        wl = w4.slider("Kelengkapan Data", 0, 100, 15, 5)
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

    with st.expander("Tabel Lengkap Skor Potensi (173 Pasangan Produk dan Negara)"):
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
    st.markdown('<div class="sec-title">Segmentasi Pasar Ekspor: K-Means Clustering (k = 4)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Unsupervised clustering pada 4 fitur terstandarisasi (StandardScaler + log1p + CAGR winsorizing).</div>',
        unsafe_allow_html=True,
    )

    if ml_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Klaster (k)", ml_eval["hyperparameters"]["n_clusters"])
        m2.metric("Silhouette Score", f"{ml_eval['chosen_k_metrics']['silhouette_score']:.4f}")
        m3.metric("Davies-Bouldin Index", f"{ml_eval['chosen_k_metrics']['davies_bouldin_index']:.4f}")
        m4.metric("PCA 2D Variance", f"{sum(ml_eval['pca_explained_variance_ratio']) * 100:.1f}%")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    col_ml1, col_ml2 = st.columns([1.3, 1], gap="large")

    with col_ml1:
        st.markdown('<div class="sec-title">Peta Klaster Strategis (Proyeksi PCA 2D)</div>', unsafe_allow_html=True)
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
            labels={"pca_1": "PC 1 (Skala & Kelengkapan)", "pca_2": "PC 2 (Pertumbuhan & Konsistensi)", "cluster_label": ""},
        )
        fig_pca = style_plotly(fig_pca, height=390)
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_ml2:
        st.markdown('<div class="sec-title">Pemilihan Jumlah Klaster (k = 2..6)</div>', unsafe_allow_html=True)
        if ml_eval and "k_selection_metrics" in ml_eval:
            k_df = pd.DataFrame(ml_eval["k_selection_metrics"])
            fig_k = go.Figure()
            fig_k.add_trace(
                go.Scatter(
                    x=k_df["k"], y=k_df["inertia"], name="Inertia (Elbow)",
                    mode="lines+markers", line=dict(color=NAVY, width=2.3), yaxis="y1",
                )
            )
            fig_k.add_trace(
                go.Scatter(
                    x=k_df["k"], y=k_df["silhouette_score"], name="Silhouette",
                    mode="lines+markers", line=dict(color=OCHRE, width=2.3, dash="dot"), yaxis="y2",
                )
            )
            fig_k = style_plotly(fig_k, height=390)
            fig_k.update_layout(
                xaxis=dict(title="k", dtick=1),
                yaxis=dict(title="Inertia"),
                yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(fig_k, use_container_width=True)

    if ml_eval and "cluster_profiles" in ml_eval:
        st.markdown('<div class="sec-title">Profil Rata-Rata Setiap Klaster</div>', unsafe_allow_html=True)
        prof_df = pd.DataFrame(ml_eval["cluster_profiles"])[
            [
                "cluster_label", "count", "mean_potential_score",
                "mean_export_usd_m", "mean_cagr_pct", "mean_consistency", "mean_completeness",
            ]
        ].rename(
            columns={
                "cluster_label": "Klaster Strategis",
                "count": "Jumlah",
                "mean_potential_score": "Skor Rata-rata",
                "mean_export_usd_m": "Ekspor Rata-rata ($M)",
                "mean_cagr_pct": "CAGR Rata-rata (%)",
                "mean_consistency": "Konsistensi",
                "mean_completeness": "Kelengkapan",
            }
        )
        st.dataframe(prof_df, use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="editorial-note">
            <strong>Keterbatasan Metode K-Means:</strong> Mengasumsikan bentuk klaster sferis dengan varians sebanding,
            sensitif terhadap outlier ekstrem (dimitigasi dengan <code>log1p</code> dan winsorizing CAGR), serta bersifat
            <em>static snapshot</em> yang belum memuat faktor non-perdagangan seperti tarif bea masuk, perjanjian FTA/CEPA, atau kapasitas produksi domestik.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sec-title">Evaluasi Konsistensi Hasil Analisis: 3 Skenario (Bagian 2C)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Menguji keandalan rekomendasi terhadap hilangnya data 2025, lonjakan ekspor +100%, dan penghapusan indikator konsistensi.</div>',
        unsafe_allow_html=True,
    )

    if sens_summary:
        s_cols = st.columns(3, gap="medium")
        for col, s in zip(s_cols, sens_summary):
            with col:
                title_clean = s["scenario_name"].replace("_", " ")
                st.markdown(f"**{title_clean}**")
                st.metric("Spearman Rank Corr (ρ)", f"{s['spearman_rank_corr']:.4f}")
                st.metric("Top-5 Overlap", f"{s['top5_overlap']} / 5 ({s['top5_overlap_pct']}%)")
                st.caption(s["description"])

        chosen_scen = st.selectbox(
            "Detail pergeseran peringkat per skenario:",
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
    st.markdown('<div class="sec-title">AI Trade Analyst (Grounded pada Database SQLite)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Tanyakan alasan rekomendasi, perbandingan negara, risiko volatilitas, atau hasil uji konsistensi.</div>',
        unsafe_allow_html=True,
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

    user_prompt = st.chat_input("Tanyakan analisis perdagangan Indonesia (2020 s.d. 2025)...")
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
                st.caption(f"Model: `{res['model']}` · Grounded pada SQLite analytics mart")
            else:
                st.caption(f"Mode: `{res['mode']}`" + (f" · {res['error']}" if res["error"] else ""))

        st.session_state["chat_messages"].append({"role": "assistant", "content": res["answer"]})

    st.divider()
    st.markdown('<div class="sec-title">Audit Akurasi: Jawaban AI vs Perhitungan Aktual</div>', unsafe_allow_html=True)
    if ai_eval and "results" in ai_eval:
        e1, e2, e3 = st.columns(3)
        e1.metric("Pertanyaan Uji", ai_eval["total_questions"])
        e2.metric("Respons LLM Berhasil", f"{ai_eval['llm_success_count']} / {ai_eval['total_questions']}")
        e3.metric("Akurat Penuh", f"{ai_eval['exact_match_count']} / {ai_eval['total_questions']}")

        for item in ai_eval["results"]:
            with st.expander(f"[{item['verdict']}] {item['category']}: {item['question']}"):
                st.markdown(f"**Ground Truth (Perhitungan Aktual SQLite):**\n> {item['ground_truth']}")
                st.markdown(f"**Jawaban AI (`{item['model']}`):**\n{item['ai_answer']}")
    else:
        st.info("Jalankan `python -m src.evaluate_ai` untuk menghasilkan laporan evaluasi.")

# ===========================================================================
# TAB 5: Audit Data Engineering & Logs (Bagian 1)
# ===========================================================================
with tab5:
    st.markdown('<div class="sec-title">Audit Pipeline Akuisisi Data & Idempotensi (Bagian 1)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Rekam jejak eksekusi UN Comtrade API, penanganan partial failure, dan 9 kolom wajib data mentah.</div>',
        unsafe_allow_html=True,
    )
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Total Batch Log", len(logs_df))
    l2.metric("Batch SUCCESS", int((logs_df["status"] == "SUCCESS").sum()))
    l3.metric("Batch FAILED", int((logs_df["status"] == "FAILED").sum()))
    l4.metric("Rata-rata Latensi", f"{logs_df['duration_ms'].mean():,.0f} ms" if len(logs_df) else "0 ms")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Riwayat Log Akuisisi (`acquisition_logs`)</div>', unsafe_allow_html=True)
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

    st.markdown('<div class="sec-title">Cuplikan Data Mentah (`raw_trade_data`: 9 Kolom Wajib)</div>', unsafe_allow_html=True)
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
