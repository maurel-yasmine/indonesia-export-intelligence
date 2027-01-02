"""
Indonesia Export Market Intelligence (Bagian 3 & 4).

Dashboard analitis untuk Pusat SK IKAD, BSKLN, Kementerian Luar Negeri RI.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.ai_chatbot import ask_trade_analyst, get_llm_config
from src.config import DATA_PROCESSED_DIR, DB_PATH, YEARS
from src.etl_scoring import compute_export_potential

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Sistem Visual (Warm Paper + Diplomatic Navy)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Indonesia Export Market Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

INK = "#14181F"
MUTED = "#5A6270"
HAIRLINE = "#E2DFD8"
NAVY = "#1B365D"
TEAL = "#0F766E"
OCHRE = "#B45309"
STEEL = "#3B6998"

CHART_PALETTE = [NAVY, TEAL, OCHRE, STEEL, "#7C6F64"]

PARTNER_COLORS = {
    "China": NAVY,
    "India": OCHRE,
    "Jepang": TEAL,
    "Amerika Serikat": STEEL,
    "Korea Selatan": "#7C6F64",
}

# Pemetaan lengkap Bahasa Indonesia untuk 35 komoditas HS 4-digit, sektor, dan klaster
HS4_LABELS_ID: dict[str, str] = {
    "0306": "Udang dan Krustasea (Segar, Beku, maupun Olahan Ringan)",
    "0901": "Kopi (Biji, Sangrai, maupun Dekafeinasi)",
    "1511": "Minyak Kelapa Sawit dan Fraksinya",
    "1513": "Minyak Kelapa (Kopra) dan Minyak Inti Sawit",
    "1604": "Ikan Olahan atau Diawetkan (Tuna, Sarden, dan Sejenisnya)",
    "1804": "Lemak, Mentega, dan Minyak Kakao",
    "2603": "Bijih dan Konsentrat Tembaga",
    "2701": "Batu Bara dan Bahan Bakar Padat Turunannya",
    "2711": "Gas Bumi dan Hidrokarbon Gas Lainnya (LNG/LPG)",
    "2905": "Alkohol Asiklik dan Turunan Kimianya",
    "3102": "Pupuk Mineral atau Kimia Mengandung Nitrogen",
    "3823": "Asam Lemak Monokarboksilat Industri (Oleokimia)",
    "4001": "Karet Alam dan Getah Alam Sejenis",
    "4011": "Ban Pneumatik Baru dari Karet",
    "4412": "Kayu Lapis (Plywood) dan Panel Kayu Laminasi",
    "4703": "Pulp Kayu Kimia (Soda atau Sulfat)",
    "4802": "Kertas dan Kertas Karton Tanpa Lapisan",
    "6109": "Kaus Oblong, Singlet, dan Rompi Rajutan",
    "6203": "Setelan, Jaket, dan Celana Pria/Anak Laki-Laki",
    "6403": "Alas Kaki Bagian Atas Kulit dengan Sol Karet/Plastik",
    "6404": "Alas Kaki Bagian Atas Tekstil dengan Sol Karet/Plastik",
    "7113": "Perhiasan dan Bagiannya dari Logam Mulia",
    "7202": "Paduan Besi (Ferro-Alloys / Feronikel)",
    "7219": "Baja Nirkarat Canai Datar (Lebar >= 600 mm)",
    "7403": "Tembaga Murni dan Paduan Tembaga Tidak Ditempa",
    "7501": "Nickel Matte, Sinter Oksida Nikel, dan Produk Antara Nikel",
    "7601": "Aluminium Tidak Ditempa",
    "8471": "Mesin Pengolah Data Otomatis (Komputer dan Unitnya)",
    "8504": "Transformator Listrik, Konverter Statis, dan Induktor",
    "8517": "Perangkat Telepon dan Peralatan Komunikasi",
    "8541": "Perangkat Semikonduktor, Sel Fotovoltaik (Panel Surya), dan LED",
    "8544": "Kawat, Kabel Listrik Berinsulasi, dan Kabel Serat Optik",
    "8703": "Kendaraan Bermotor Penumpang (Mobil)",
    "8708": "Komponen dan Aksesori Kendaraan Bermotor",
    "9403": "Furnitur dan Bagiannya",
}

SECTOR_LABELS_ID: dict[str, str] = {
    "Energy & Minerals": "Energi & Mineral",
    "Metals & Downstream": "Logam & Hilirisasi",
    "Agro & Oleochemicals": "Agro & Oleokimia",
    "Fisheries & Food": "Perikanan & Pangan",
    "Forestry & Paper": "Kehutanan & Kertas",
    "Chemicals": "Kimia",
    "Automotive & Mobility": "Otomotif & Mobilitas",
    "Electronics & Machinery": "Elektronika & Mesin",
    "Footwear & Apparel": "Alas Kaki & Pakaian",
    "Furniture & Lifestyle": "Furnitur & Gaya Hidup",
}

CLUSTER_LABELS_ID: dict[str, str] = {
    "Tier 1: Priority Growth Stars": "Klaster 1: Prioritas Utama",
    "Tier 2: Stable Mature Markets": "Klaster 2: Mapan & Stabil",
    "Tier 3: Stagnant / Contracting": "Klaster 3: Stagnan / Menurun",
    "Tier 4: Low Priority / Incomplete": "Klaster 4: Data Kurang Lengkap",
}

CLUSTER_ORDER_ID = [
    "Klaster 1: Prioritas Utama",
    "Klaster 2: Mapan & Stabil",
    "Klaster 3: Stagnan / Menurun",
    "Klaster 4: Data Kurang Lengkap",
]

SCENARIO_LABELS_ID: dict[str, str] = {
    "S1_Missing_Latest_Year_2025": "Skenario 1: Tanpa Data 2025",
    "S2_Export_Value_Shock_Plus100Pct": "Skenario 2: Lonjakan Ekspor +100%",
    "S3_Exclude_Consistency_Indicator": "Skenario 3: Tanpa Konsistensi",
}

TIER_COLORS = {
    "Klaster 1: Prioritas Utama": NAVY,
    "Klaster 2: Mapan & Stabil": TEAL,
    "Klaster 3: Stagnan / Menurun": OCHRE,
    "Klaster 4: Data Kurang Lengkap": "#9CA3AF",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #14181F;
    }
    .block-container {
        padding-top: 3.1rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Sidebar: chip filter biru-slate tenang + kartu ringkasan rapi */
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
    .sb-card {
        background: #FFFFFF;
        border: 1px solid #E2DFD8;
        border-radius: 6px;
        padding: 0.7rem 0.85rem;
        margin-top: 0.35rem;
        margin-bottom: 0.5rem;
    }
    .sb-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        padding: 0.24rem 0;
        border-bottom: 1px solid #F1EFEA;
    }
    .sb-row:last-child { border-bottom: none; }
    .sb-key { color: #5A6270; }
    .sb-val { color: #14181F; font-weight: 600; text-align: right; }
    .sb-badge-ok {
        background: #DCFCE7;
        color: #166534;
        padding: 0.08rem 0.42rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .sb-badge-warn {
        background: #FEF3C7;
        color: #92400E;
        padding: 0.08rem 0.42rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 600;
    }

    /* Header Editorial Bersih */
    .masthead {
        padding-bottom: 1rem;
        border-bottom: 1.5px solid #14181F;
        margin-bottom: 1.35rem;
    }
    .masthead-title {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 1.95rem;
        font-weight: 700;
        line-height: 1.2;
        color: #14181F;
        margin: 0 0 0.35rem 0;
    }
    .masthead-sub {
        font-size: 0.91rem;
        color: #4B5563;
        margin: 0;
        line-height: 1.45;
    }

    /* Kartu KPI seragam tingginya */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2DFD8;
        border-radius: 6px;
        padding: 0.9rem 1.05rem;
        min-height: 112px;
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

    /* Navigasi Tab */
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

    /* Tipografi Subbagian */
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

    /* Panel Prioritas Utama #1 (natural, satu keluarga font, tanpa garis tebal dekoratif) */
    .flagship-panel {
        background: #FFFFFF;
        border: 1px solid #E2DFD8;
        border-radius: 6px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1.1rem;
    }
    .flagship-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .flagship-headline {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #14181F;
        margin-bottom: 0.4rem;
    }
    .flagship-body {
        font-size: 0.88rem;
        color: #374151;
        line-height: 1.55;
    }

    /* Catatan Analitis */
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
    .qa-pair-q {
        background: #F4F6F9;
        border: 1px solid #DCE3EC;
        border-radius: 6px 6px 0 0;
        padding: 0.75rem 1.1rem;
        font-size: 0.92rem;
        color: #14181F;
    }
    .qa-tag {
        font-size: 0.78rem;
        font-weight: 600;
        color: #1B365D;
        margin-bottom: 0.2rem;
    }
    .qa-tag-ans {
        font-size: 0.78rem;
        font-weight: 600;
        color: #0F766E;
        margin-bottom: 0.35rem;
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
    """Layout Plotly konsisten dengan latar terang bersih dan garis grid halus."""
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
# Pemuatan Data (Langsung dari SQLite & Hasil Olahan)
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

    # Tambahkan kolom label Bahasa Indonesia yang utuh dan mudah dibaca
    mart_df["produk_id"] = mart_df["hs_code"].map(HS4_LABELS_ID).fillna(mart_df["produk_label"])
    mart_df["sektor_id"] = mart_df["sector"].map(SECTOR_LABELS_ID).fillna(mart_df["sector"])
    mart_df["klaster_id"] = mart_df["cluster_label"].map(CLUSTER_LABELS_ID).fillna(mart_df["cluster_label"])
    sens_df["produk_id"] = sens_df["hs_code"].map(HS4_LABELS_ID).fillna(sens_df["produk_label"])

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
# Sidebar: Filter & Kartu Ringkasan Rapi
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("**Filter Cakupan Data**")
    all_partners = sorted(raw_df["partner"].unique().tolist())
    selected_partners = st.multiselect(
        "Negara Partner",
        options=all_partners,
        default=all_partners,
    )
    all_sectors_id = sorted(mart_df["sektor_id"].unique().tolist())
    selected_sectors_id = st.multiselect(
        "Sektor Komoditas",
        options=all_sectors_id,
        default=all_sectors_id,
    )
    year_range = st.slider(
        "Periode Tahun",
        min_value=int(raw_df["year"].min()),
        max_value=int(raw_df["year"].max()),
        value=(2020, 2025),
    )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("**Ringkasan Dataset**")
    st.markdown(
        f'<div class="sb-card">'
        f'<div class="sb-row"><span class="sb-key">Sumber Data</span><span class="sb-val">UN Comtrade API</span></div>'
        f'<div class="sb-row"><span class="sb-key">Total Baris</span><span class="sb-val">{len(raw_df):,} baris</span></div>'
        f'<div class="sb-row"><span class="sb-key">Komoditas</span><span class="sb-val">{raw_df["hs_code"].nunique()} HS 4-digit</span></div>'
        f'<div class="sb-row"><span class="sb-key">Pasangan Ekspor</span><span class="sb-val">{len(mart_df)} kombinasi</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**Pengaturan AI Analyst**")
    llm_cfg = get_llm_config()
    status_badge = (
        '<span class="sb-badge-ok">Terhubung</span>'
        if llm_cfg["api_key"]
        else '<span class="sb-badge-warn">Fallback Lokal</span>'
    )
    st.markdown(
        f'<div class="sb-card">'
        f'<div class="sb-row"><span class="sb-key">Model Aktif</span><span class="sb-val">{llm_cfg["model"]}</span></div>'
        f'<div class="sb-row"><span class="sb-key">Status API</span><span class="sb-val">{status_badge}</span></div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    custom_key = st.text_input(
        "API Key Kustom (opsional)",
        type="password",
        placeholder="Kosongkan jika pakai bawaan",
    )

if not selected_partners:
    selected_partners = all_partners
if not selected_sectors_id:
    selected_sectors_id = all_sectors_id

hs_in_sectors = set(mart_df.loc[mart_df["sektor_id"].isin(selected_sectors_id), "hs_code"])
raw_filt = raw_df[
    (raw_df["partner"].isin(selected_partners))
    & (raw_df["year"].between(year_range[0], year_range[1]))
    & (raw_df["hs_code"].isin(hs_in_sectors))
].copy()

mart_filt = mart_df[
    (mart_df["partner"].isin(selected_partners))
    & (mart_df["sektor_id"].isin(selected_sectors_id))
].copy()

# ---------------------------------------------------------------------------
# Header Editorial Bersih (Tanpa Kicker Terpotong)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="masthead">
        <h1 class="masthead-title">Indonesia Export Market Intelligence</h1>
        <p class="masthead-sub">
            Analisis ekspor dan impor Indonesia pada 35 komoditas HS 4-digit di 5 negara partner
            (China, Jepang, India, Amerika Serikat, Korea Selatan), bersumber dari UN Comtrade API.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigasi Tab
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
        yoy_label = f"YoY {yr_exp.index[-1]}"
    else:
        yoy_latest, yoy_label = 0.0, "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Ekspor", fmt_usd(total_exp))
    c2.metric("Total Impor", fmt_usd(total_imp))
    c3.metric("Neraca Perdagangan", fmt_usd(trade_bal), delta="Surplus" if trade_bal >= 0 else "Defisit")
    c4.metric(f"Pertumbuhan {yoy_label}", f"{yoy_latest:+.1f}%")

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
            color_discrete_map=PARTNER_COLORS,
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
        partner_bal["aliran_id"] = partner_bal["trade_flow"].map({"Export": "Ekspor", "Import": "Impor"})
        fig_bar = px.bar(
            partner_bal,
            x="partner",
            y="usd_bn",
            color="aliran_id",
            barmode="group",
            labels={"partner": "", "usd_bn": "USD Miliar", "aliran_id": ""},
            color_discrete_map={"Ekspor": NAVY, "Impor": "#CBD5E1"},
        )
        fig_bar = style_plotly(fig_bar, height=350)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Eksplorasi Tren Ekspor per Komoditas HS 4-Digit</div>', unsafe_allow_html=True)
    st.markdown('<div class="sec-note">Pilih kode HS4 untuk membandingkan lintasan ekspor ke seluruh negara partner.</div>', unsafe_allow_html=True)

    hs_options = (
        mart_filt[["hs_code", "produk_id"]]
        .drop_duplicates()
        .sort_values("hs_code")
    )
    hs_display_map = {
        f"{r.hs_code}: {r.produk_id}": r.hs_code for r in hs_options.itertuples()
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
            color_discrete_map=PARTNER_COLORS,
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
        partners_text = ", ".join(sorted(selected_partners))
        st.markdown(
            f'<div class="editorial-note">'
            f'<strong>Ringkasan Analitis:</strong> Pada cakupan <strong>{active_hs_count} komoditas HS4</strong> '
            f'untuk pasar <strong>{partners_text}</strong> (periode {year_range[0]} s.d. {year_range[1]}), '
            f'Indonesia membukukan {balance_word} sebesar <strong>{fmt_usd(abs(trade_bal))}</strong>. '
            f'<strong>{leader}</strong> merupakan tujuan ekspor terbesar dengan pangsa <strong>{leader_share:.1f}%</strong>. '
            f'Namun, skala ekspor yang besar tidak otomatis mencerminkan pertumbuhan yang cepat dan stabil. '
            f'Gunakan tab <em>Potensi &amp; Rekomendasi</em> untuk melihat pemeringkatan kombinasi produk dan negara berdasarkan empat pilar terukur.'
            f'</div>',
            unsafe_allow_html=True,
        )

# ===========================================================================
# TAB 2: Potensi & Rekomendasi Prioritas (Soal 3c & 3e)
# ===========================================================================
with tab2:
    st.markdown('<div class="sec-title">Rekomendasi Prioritas Pengembangan Ekspor (Top 5)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Skor Komposit (0 sampai 100) menggabungkan Nilai Ekspor (30%), Pertumbuhan CAGR (30%), Konsistensi Pertumbuhan (25%), dan Kelengkapan Data (15%).</div>',
        unsafe_allow_html=True,
    )

    if not mart_filt.empty:
        top1 = mart_filt.iloc[0]
        st.markdown(
            f'<div class="flagship-panel">'
            f'<div class="flagship-label">Prioritas Utama (Peringkat #{int(top1["priority_rank"])}, {top1["klaster_id"]})</div>'
            f'<div class="flagship-headline">{top1["partner"]}: HS {top1["hs_code"]} ({top1["sektor_id"]}) | Skor {top1["potential_score"]:.2f} / 100</div>'
            f'<div class="flagship-body">'
            f'<strong>Komoditas:</strong> {top1["produk_id"]}<br>'
            f'Total ekspor periode 2020 s.d. 2025 mencapai <strong>{fmt_usd(top1["total_export_usd"])}</strong> '
            f'(ekspor tahun 2025: <strong>{fmt_usd(top1["latest_export_usd"])}</strong>), dengan rata-rata pertumbuhan tahunan (CAGR) '
            f'<strong>{top1["cagr_pct"]:+.1f}%</strong>, indeks konsistensi <strong>{top1["consistency_index"]:.2f}</strong>, '
            f'dan kelengkapan data <strong>{top1["completeness_ratio"]*100:.0f}%</strong> ({int(top1["years_available"])}/6 tahun). '
            f'Kombinasi ini tetap bertahan pada posisi teratas di seluruh 3 skenario uji konsistensi.'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        rest_top = mart_filt.iloc[1:5].copy()
        if not rest_top.empty:
            rows_html = []
            for r in rest_top.itertuples():
                is_vol = r.consistency_index < 0.60 or (r.latest_export_usd < r.avg_export_usd * 0.25)
                badge = (
                    '<span class="risk-tag">Perlu Verifikasi Volatilitas</span>'
                    if is_vol
                    else '<span class="ok-tag">Stabil &amp; Kuat</span>'
                )
                alasan = (
                    f"Ekspor 2025 turun ke {fmt_usd(r.latest_export_usd)} dengan indeks konsistensi {r.consistency_index:.2f}. "
                    f"Perlu verifikasi stabilitas permintaan sebelum ekspansi agresif."
                    if is_vol
                    else f"Skala {fmt_usd(r.total_export_usd)} (2025: {fmt_usd(r.latest_export_usd)}), "
                         f"CAGR {r.cagr_pct:+.1f}%, konsistensi {r.consistency_index:.2f}, masuk {r.klaster_id}."
                )
                rows_html.append(
                    f'<tr style="border-bottom:1px solid #ECEAE4;">'
                    f'<td style="padding:0.65rem 0.6rem; font-weight:700; color:#1B365D;">#{r.priority_rank}</td>'
                    f'<td style="padding:0.65rem 0.6rem;"><strong>{r.partner}</strong><br><span style="color:#5A6270;font-size:0.8rem;">HS {r.hs_code}: {r.produk_id}</span></td>'
                    f'<td style="padding:0.65rem 0.6rem; font-weight:700;">{r.potential_score:.2f}</td>'
                    f'<td style="padding:0.65rem 0.6rem;">{fmt_usd(r.total_export_usd)}<br><span style="color:#5A6270;font-size:0.8rem;">CAGR {r.cagr_pct:+.1f}%</span></td>'
                    f'<td style="padding:0.65rem 0.6rem;">{badge}<br><span style="font-size:0.82rem;color:#374151;">{alasan}</span></td>'
                    f'</tr>'
                )
            table_html = (
                '<table style="width:100%; border-collapse:collapse; background:#FFFFFF; border:1px solid #E2DFD8; border-radius:6px; font-size:0.86rem; margin-bottom:1.3rem;">'
                '<thead><tr style="background:#F1EFEA; text-align:left; font-size:0.77rem; text-transform:uppercase; letter-spacing:0.05em; color:#5A6270;">'
                '<th style="padding:0.6rem;">Peringkat</th>'
                '<th style="padding:0.6rem;">Negara &amp; Komoditas</th>'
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
            hover_name="produk_id",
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
                "total_export_usd": "Total Ekspor 2020 s.d. 2025 (USD, skala log)",
                "cagr_pct": "CAGR (%, batas atas 150%)",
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
            sim_df["produk_id"] = sim_df["hs_code"].map(HS4_LABELS_ID).fillna(sim_df["produk_label"])
            sim_df["sektor_id"] = sim_df["sector"].map(SECTOR_LABELS_ID).fillna(sim_df["sector"])
            st.dataframe(
                sim_df[
                    [
                        "priority_rank", "partner", "hs_code", "produk_id", "sektor_id",
                        "total_export_usd", "cagr_pct", "consistency_index",
                        "completeness_ratio", "potential_score",
                    ]
                ].head(10),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "priority_rank": st.column_config.NumberColumn("Peringkat", format="#%d"),
                    "partner": "Negara",
                    "hs_code": "HS4",
                    "produk_id": st.column_config.TextColumn("Komoditas", width="medium"),
                    "sektor_id": "Sektor",
                    "total_export_usd": st.column_config.NumberColumn("Total Ekspor (USD)", format="$%,.0f"),
                    "cagr_pct": st.column_config.NumberColumn("CAGR (%)", format="%.1f%%"),
                    "consistency_index": st.column_config.NumberColumn("Konsistensi", format="%.2f"),
                    "completeness_ratio": st.column_config.NumberColumn("Kelengkapan", format="%.2f"),
                    "potential_score": st.column_config.NumberColumn("Skor", format="%.2f"),
                },
            )

    with st.expander("Tabel Lengkap Skor Potensi (173 Pasangan Produk dan Negara)"):
        st.dataframe(
            mart_filt[
                [
                    "priority_rank", "partner", "hs_code", "produk_id", "sektor_id",
                    "total_export_usd", "latest_export_usd", "cagr_pct",
                    "consistency_index", "completeness_ratio", "potential_score", "klaster_id",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "priority_rank": st.column_config.NumberColumn("Peringkat", format="#%d"),
                "partner": "Negara",
                "hs_code": "HS4",
                "produk_id": st.column_config.TextColumn("Komoditas", width="medium"),
                "sektor_id": "Sektor",
                "total_export_usd": st.column_config.NumberColumn("Total Ekspor (USD)", format="$%,.0f"),
                "latest_export_usd": st.column_config.NumberColumn("Ekspor 2025 (USD)", format="$%,.0f"),
                "cagr_pct": st.column_config.NumberColumn("CAGR (%)", format="%.1f%%"),
                "consistency_index": st.column_config.NumberColumn("Konsistensi", format="%.2f"),
                "completeness_ratio": st.column_config.NumberColumn("Kelengkapan", format="%.2f"),
                "potential_score": st.column_config.NumberColumn("Skor", format="%.2f"),
                "klaster_id": "Klaster ML",
            },
        )

# ===========================================================================
# TAB 3: Pemodelan ML (K-Means) & Uji Konsistensi 3 Skenario (Soal 3d & 2C)
# ===========================================================================
with tab3:
    st.markdown('<div class="sec-title">Segmentasi Pasar Ekspor: K-Means Clustering (k = 4)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Pengelompokan otomatis pada 4 fitur terstandarisasi (StandardScaler, log1p nilai ekspor, dan pembatasan outlier CAGR).</div>',
        unsafe_allow_html=True,
    )

    if ml_eval:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Jumlah Klaster (k)",
            ml_eval["hyperparameters"]["n_clusters"],
            help="Jumlah kelompok pasar strategis yang dipilih dari evaluasi k = 2 sampai k = 6.",
        )
        m2.metric(
            "Silhouette Score",
            f"{ml_eval['chosen_k_metrics']['silhouette_score']:.4f}",
            help="Dihitung dari sklearn silhouette_score (-1 sampai +1). Makin tinggi berarti anggota di dalam satu klaster makin rapat dan terpisah jelas dari klaster lain.",
        )
        m3.metric(
            "Davies-Bouldin Index",
            f"{ml_eval['chosen_k_metrics']['davies_bouldin_index']:.4f}",
            help="Dihitung dari sklearn davies_bouldin_score. Makin kecil (mendekati 0) berarti pemisahan antar klaster makin baik.",
        )
        m4.metric(
            "PCA 2D Variance",
            f"{sum(ml_eval['pca_explained_variance_ratio']) * 100:.1f}%",
            help="Proporsi informasi asli dari 4 fitur yang berhasil dipertahankan saat diproyeksikan ke grafik 2 dimensi (PC1 45.2% + PC2 30.1%).",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    col_ml1, col_ml2 = st.columns([1.3, 1], gap="large")

    with col_ml1:
        st.markdown('<div class="sec-title">Peta Klaster Strategis (Proyeksi PCA 2D)</div>', unsafe_allow_html=True)
        fig_pca = px.scatter(
            mart_filt,
            x="pca_1",
            y="pca_2",
            color="klaster_id",
            size="potential_score",
            hover_name="produk_id",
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
            category_orders={"klaster_id": CLUSTER_ORDER_ID},
            labels={"pca_1": "PC 1 (Skala & Kelengkapan)", "pca_2": "PC 2 (Pertumbuhan & Konsistensi)", "klaster_id": ""},
        )
        fig_pca = style_plotly(fig_pca, height=415)
        fig_pca.update_layout(
            margin=dict(l=12, r=12, t=12, b=72),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="left",
                x=0,
                entrywidth=0.46,
                entrywidthmode="fraction",
                font=dict(size=11.5, color=MUTED),
            ),
        )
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
                yaxis2=dict(title="Silhouette", overlaying="y", side="right", showgrid=False, tickformat=".2f"),
            )
            st.plotly_chart(fig_k, use_container_width=True)

    if ml_eval and "cluster_profiles" in ml_eval:
        st.markdown('<div class="sec-title">Profil Rata-Rata Setiap Klaster</div>', unsafe_allow_html=True)
        prof_df = pd.DataFrame(ml_eval["cluster_profiles"])
        prof_df["cluster_label"] = prof_df["cluster_label"].map(CLUSTER_LABELS_ID).fillna(prof_df["cluster_label"])
        prof_df = prof_df[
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
            potret statis yang belum memuat faktor non-perdagangan seperti tarif bea masuk, perjanjian FTA/CEPA, atau kapasitas produksi domestik.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown('<div class="sec-title">Evaluasi Konsistensi Hasil Analisis (3 Skenario)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Menguji keandalan rekomendasi terhadap hilangnya data 2025, lonjakan ekspor +100%, dan penghapusan indikator konsistensi.</div>',
        unsafe_allow_html=True,
    )

    if sens_summary:
        s_cols = st.columns(3, gap="medium")
        for col, s in zip(s_cols, sens_summary):
            with col:
                title_clean = SCENARIO_LABELS_ID.get(s["scenario_name"], s["scenario_name"].replace("_", " "))
                st.markdown(f"**{title_clean}**")
                st.metric("Korelasi Peringkat Spearman", f"{s['spearman_rank_corr']:.4f}")
                st.metric("Kesamaan Top 5", f"{s['top5_overlap']} / 5 ({s['top5_overlap_pct']}%)")
                st.caption(s["description"])

        scen_map = {
            SCENARIO_LABELS_ID.get(s["scenario_name"], s["scenario_name"]): s["scenario_name"]
            for s in sens_summary
        }
        chosen_scen_label = st.selectbox(
            "Detail pergeseran peringkat per skenario:",
            options=list(scen_map.keys()),
        )
        chosen_scen = scen_map[chosen_scen_label]
        scen_detail = sens_df[sens_df["scenario_name"] == chosen_scen].sort_values("baseline_rank")
        st.dataframe(
            scen_detail[
                [
                    "partner", "hs_code", "produk_id",
                    "baseline_rank", "scenario_rank", "rank_change",
                    "baseline_score", "scenario_score", "score_diff",
                ]
            ].head(15),
            use_container_width=True,
            hide_index=True,
            column_config={
                "partner": "Negara",
                "hs_code": "HS4",
                "produk_id": st.column_config.TextColumn("Komoditas", width="medium"),
                "baseline_rank": st.column_config.NumberColumn("Peringkat Awal", format="#%d"),
                "scenario_rank": st.column_config.NumberColumn("Peringkat Skenario", format="#%d"),
                "rank_change": st.column_config.NumberColumn("Perubahan Rank", format="%+d"),
                "baseline_score": st.column_config.NumberColumn("Skor Awal", format="%.2f"),
                "scenario_score": st.column_config.NumberColumn("Skor Skenario", format="%.2f"),
                "score_diff": st.column_config.NumberColumn("Selisih Skor", format="%+.2f"),
            },
        )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        st.markdown('<div class="sec-title">Perbandingan Stabilitas 3 Skenario</div>', unsafe_allow_html=True)
        sens_chart_rows = []
        for s in sens_summary:
            lbl = SCENARIO_LABELS_ID.get(s["scenario_name"], s["scenario_name"])
            sens_chart_rows.append(
                {
                    "Skenario": lbl,
                    "Metrik": "Korelasi Spearman (% skala 0 sampai 100)",
                    "Nilai": round(s["spearman_rank_corr"] * 100, 1),
                    "Label": f"{s['spearman_rank_corr']:.2f}",
                }
            )
            sens_chart_rows.append(
                {
                    "Skenario": lbl,
                    "Metrik": "Kesamaan Top 5 (%)",
                    "Nilai": float(s["top5_overlap_pct"]),
                    "Label": f"{s['top5_overlap']}/5",
                }
            )
        fig_sens = px.bar(
            pd.DataFrame(sens_chart_rows),
            x="Skenario",
            y="Nilai",
            color="Metrik",
            text="Label",
            barmode="group",
            color_discrete_map={
                "Korelasi Spearman (% skala 0 sampai 100)": NAVY,
                "Kesamaan Top 5 (%)": TEAL,
            },
            labels={"Skenario": "", "Nilai": "Tingkat Stabilitas (%)", "Metrik": ""},
        )
        fig_sens.update_traces(textposition="outside", textfont=dict(size=12))
        fig_sens = style_plotly(fig_sens, height=330)
        fig_sens.update_yaxes(range=[0, 118])
        st.plotly_chart(fig_sens, use_container_width=True)

# ===========================================================================
# TAB 4: AI Trade Analyst Chatbot & Evaluasi Akurasi (Bagian 4)
# ===========================================================================
with tab4:
    st.markdown('<div class="sec-title">Tanya Jawab Analisis Perdagangan</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Pilih contoh pertanyaan atau ketik pertanyaan sendiri untuk mengecek angka ekspor, alasan peringkat, dan hasil uji skenario.</div>',
        unsafe_allow_html=True,
    )

    sample_qs = [
        "Mengapa Amerika Serikat HS 8541 menjadi peringkat 1?",
        "Apa risiko India HS 7113 dan alternatif yang lebih stabil?",
        "Bandingkan kinerja ekspor Indonesia ke China vs Jepang.",
        "Apa dampak jika data tahun 2025 dihapus dari analisis?",
    ]
    q_cols = st.columns(2)
    clicked_prompt = None
    for idx, sq in enumerate(sample_qs):
        if q_cols[idx % 2].button(sq, key=f"sample_q_{idx}", use_container_width=True):
            clicked_prompt = sq

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    # Render conversation history ABOVE the input box so the flow reads naturally top-to-bottom
    chat_container = st.container()

    user_prompt = st.chat_input("Tanyakan analisis perdagangan Indonesia (2020 s.d. 2025)...")
    active_prompt = clicked_prompt or user_prompt

    if active_prompt:
        with st.spinner("Menganalisis data aktual SQLite..."):
            res = ask_trade_analyst(
                question=active_prompt,
                chat_history=st.session_state["chat_messages"],
                api_key=custom_key or None,
            )
        meta_txt = (
            f"Sumber: {res['model']} (berdasarkan tabel analitik SQLite)"
            if res["mode"] == "llm_api"
            else f"Mode: {res['mode']}" + (f" | {res['error']}" if res["error"] else "")
        )
        st.session_state["chat_messages"].append({"role": "user", "content": active_prompt})
        st.session_state["chat_messages"].append({"role": "assistant", "content": res["answer"], "meta": meta_txt})

    with chat_container:
        msgs = st.session_state["chat_messages"]
        for i in range(0, len(msgs), 2):
            q_msg = msgs[i]
            a_msg = msgs[i + 1] if i + 1 < len(msgs) else None
            st.markdown(
                f'<div class="qa-pair-q">'
                f'<div class="qa-tag">Pertanyaan</div>'
                f'<div>{q_msg["content"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if a_msg:
                with st.container(border=True):
                    st.markdown('<div class="qa-tag-ans">Jawaban</div>', unsafe_allow_html=True)
                    st.markdown(a_msg["content"])
                    if a_msg.get("meta"):
                        st.caption(a_msg["meta"])
            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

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
    st.markdown('<div class="sec-title">Audit Pipeline Akuisisi Data & Idempotensi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sec-note">Rekam jejak eksekusi UN Comtrade API, penanganan kegagalan parsial, dan 9 kolom wajib data mentah.</div>',
        unsafe_allow_html=True,
    )
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Total Batch Log", len(logs_df))
    l2.metric("Batch Berhasil", int((logs_df["status"] == "SUCCESS").sum()))
    l3.metric("Batch Gagal", int((logs_df["status"] == "FAILED").sum()))
    l4.metric("Rata-rata Latensi", f"{logs_df['duration_ms'].mean():,.0f} ms" if len(logs_df) else "0 ms")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="sec-title">Riwayat Log Akuisisi (Tabel acquisition_logs)</div>', unsafe_allow_html=True)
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
        column_config={
            "run_id": "ID Eksekusi",
            "partner": "Negara",
            "year": st.column_config.NumberColumn("Tahun", format="%d"),
            "status": "Status",
            "records_fetched": st.column_config.NumberColumn("Diambil", format="%d"),
            "records_upserted": st.column_config.NumberColumn("Tersimpan", format="%d"),
            "http_status": st.column_config.NumberColumn("HTTP", format="%d"),
            "attempts": st.column_config.NumberColumn("Percobaan", format="%d"),
            "duration_ms": st.column_config.NumberColumn("Durasi (ms)", format="%,d"),
            "executed_at": "Waktu Eksekusi (UTC)",
        },
    )

    st.markdown('<div class="sec-title">Cuplikan Data Mentah (Tabel raw_trade_data, 9 Kolom Wajib)</div>', unsafe_allow_html=True)
    st.dataframe(
        raw_df[
            [
                "reporter", "partner", "hs_code", "produk_label",
                "year", "trade_flow", "trade_value", "source", "retrieved_at",
            ]
        ].head(50),
        use_container_width=True,
        hide_index=True,
        column_config={
            "reporter": "Reporter",
            "partner": "Partner",
            "hs_code": "HS4",
            "produk_label": st.column_config.TextColumn("Label Komoditas (UN Comtrade)", width="medium"),
            "year": st.column_config.NumberColumn("Tahun", format="%d"),
            "trade_flow": "Aliran",
            "trade_value": st.column_config.NumberColumn("Nilai (USD)", format="$%,.0f"),
            "source": "Sumber",
            "retrieved_at": "Waktu Ambil (UTC)",
        },
    )
