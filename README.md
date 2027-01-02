# Indonesia Export Market Intelligence: Analytic Engineer Technical Test

**Live Dashboard & AI Chatbot**: https://indonesia-export-intelligence.streamlit.app/
**Slide Presentasi (Google Slides)**: https://docs.google.com/presentation/d/1U9xWftZXy-IJA1k1B23PzmnVl84iaMH5RppMUTsz8dw/edit?usp=drivesdk

Solusi *end-to-end* untuk **Technical Test Calon Peserta Magang 2027: Posisi Analytic Engineer (Data Engineer & Data Scientist)** di **Pusat SK IKAD, BSKLN, Kementerian Luar Negeri Republik Indonesia**.

---

## 1. Arsitektur & Cakupan Sistem

Pipeline ini membangun mekanisme pengolahan dan analisis perdagangan internasional yang dapat dijalankan ulang (*reproducible*), teraudit, dan terintegrasi langsung ke dashboard interaktif serta AI Trade Analyst:

```
UN Comtrade Public API (v1/preview/C/A/HS)
        │  (throttling, exponential backoff, partial failure isolation)
        ▼
SQLite Raw Layer (`raw_trade_data` + `acquisition_logs`)  [UPSERT Idempotent]
        │
        ▼
ETL & Export Potential Scoring (`export_potential_metrics`)  [4 Pilar: 30/30/25/15]
        │
        ├──► K-Means Clustering (`ml_cluster_results`, k=4, PCA 2D)
        ├──► Sensitivity Analysis 3 Skenario (`sensitivity_results`)
        └──► Streamlit Dashboard (`app.py`) + Grounded AI Chatbot (`deepseek-v4-pro`)
```

### Cakupan Dataset
- **Reporter**: Indonesia (`M49: 360`)
- **Negara Partner (5)**: China (`156`), Jepang (`392`), India (`699`), Amerika Serikat (`842`), Korea Selatan (`410`)
- **Periode**: 2020 s.d. 2025 (6 tahun)
- **Aliran Perdagangan**: Ekspor (`X`) & Impor (`M`)
- **Komoditas**: **35 komoditas HS 4-digit yang sama** untuk seluruh negara partner (melampaui batas minimal 30 komoditas), mencakup sektor Energi, Hilirisasi Logam, Agro & Oleokimia, Perikanan, Pulp & Kertas, Kimia, Otomotif, Elektronika, Alas Kaki/Tekstil, dan Furnitur/Perhiasan.
- **Total Data Mentah**: `1.983` baris resmi dari UN Comtrade API (`data/raw/raw_trade_data.csv` & `data/trade_analytics.db`).

---

## 2. Struktur Proyek

```text
kemlu-analytic-engineer/
├── app.py                              # Aplikasi Dashboard Streamlit + AI Chatbot (Bagian 3 & 4)
├── requirements.txt                    # Dependensi Python
├── .env.example                        # Template konfigurasi API LLM (OpenAI-compatible)
├── sql/
│   └── schema.sql                      # DDL SQL lengkap (SQLite / PostgreSQL-compatible)
├── src/
│   ├── config.py                       # Konfigurasi negara, 35 kode HS4, parameter API
│   ├── db.py                           # Helper SQLite, init_db, UPSERT anti-duplikasi, logging
│   ├── acquire_data.py                 # Script akuisisi otomatis UN Comtrade API (Bagian 1)
│   ├── etl_scoring.py                  # ETL & perhitungan Composite Export Potential Score (Bagian 2A)
│   ├── ml_clustering.py                # Segmentasi pasar K-Means + Elbow/Silhouette/PCA (Bagian 2B)
│   ├── sensitivity_analysis.py         # Uji konsistensi 3 skenario (Bagian 2C)
│   ├── ai_chatbot.py                   # Grounded AI Trade Analyst + fallback lokal (Bagian 4)
│   └── evaluate_ai.py                  # Evaluasi jawaban AI vs perhitungan aktual (Bagian 4)
├── data/
│   ├── trade_analytics.db              # Database SQLite terisi penuh (Raw + Mart + ML + Logs)
│   ├── raw/                            # raw_trade_data.csv, hs_reference.json, batches/*.json
│   └── processed/                      # export_potential_metrics.csv, ml_clusters.csv, JSON evaluasi
├── logs/
│   └── acquisition.log                 # Log teks + JSON summary setiap eksekusi akuisisi
└── docs/
    ├── AI_USAGE_LOG.md                 # Dokumentasi transparan penggunaan AI
    └── INTERVIEW_PREP_GUIDE.md         # Panduan presentasi & Q&A wawancara teknis
```

---

## 3. Cara Menjalankan Sistem

### Prasyarat
- Python 3.10+ (diuji pada Python 3.14)

### Instalasi
```bash
git clone https://github.com/maurel-yasmine/indonesia-export-intelligence.git
cd indonesia-export-intelligence
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### Konfigurasi `.env` (Untuk Fitur AI Chatbot Bagian 4)
Salin `.env.example` menjadi `.env` lalu isi kredensial OpenAI-compatible API Anda:
```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.tokenflow.id/v1
OPENAI_MODEL=deepseek-v4-pro
```
*(Jika `.env` tidak diisi, aplikasi tetap berjalan normal dengan mode fallback deterministik berbasis SQLite.)*

### Menjalankan Pipeline End-to-End
```bash
# 1. Akuisisi otomatis dari UN Comtrade API (idempoten, aman dijalankan ulang)
python -m src.acquire_data

# (Opsional) Jika ada batch gagal karena gangguan jaringan, ulangi hanya batch yang gagal:
python -m src.acquire_data --retry-failed

# 2. ETL & Export Potential Scoring (Bagian 2A)
python -m src.etl_scoring

# 3. Pemodelan K-Means Clustering (Bagian 2B)
python -m src.ml_clustering

# 4. Uji Konsistensi 3 Skenario (Bagian 2C)
python -m src.sensitivity_analysis

# 5. Evaluasi Akurasi AI vs Perhitungan Aktual (Bagian 4)
python -m src.evaluate_ai

# 6. Jalankan Dashboard Interaktif + AI Chatbot (Bagian 3 & 4)
streamlit run app.py
```

---

## 4. Ringkasan Metodologi & Jawaban Teknis

### Bagian 1: Data Acquisition
- **Anti-duplikasi (Idempotensi)**: Tabel `raw_trade_data` memiliki `UNIQUE(reporter, partner, hs_code, year, trade_flow, source)` dan proses simpan memakai `INSERT ... ON CONFLICT DO UPDATE` (UPSERT). Filter API `partner2Code=0`, `customsCode=C00`, `motCode=0` mencegah *double-counting* berdasarkan moda transportasi/prosedur bea cukai.
- **Penanganan Kegagalan Parsial**: Akuisisi dipecah per batch `(negara, tahun)` dengan *throttling* 2,3 detik dan *retry + exponential backoff* hingga 4 kali pada `HTTP 429` / `5xx` / timeout. Kegagalan satu batch dicatat sebagai `FAILED` di `acquisition_logs` tanpa menghentikan batch lain, dan dapat diulang selektif memakai `--retry-failed`.
- **Logging**: Tersimpan terstruktur di tabel SQLite `acquisition_logs`, file `logs/acquisition.log`, dan ringkasan JSON `logs/<run_id>_summary.json`.

### Bagian 2: Data Science
- **2A. Composite Export Potential Score (0 sampai 100)**:
  - **Nilai Ekspor (30%)**: `log1p(total_export_usd)` + Min-Max scaling (mengatasi distribusi *right-skewed*).
  - **Pertumbuhan Ekspor (30%)**: CAGR 2020 s.d. 2025 dengan *winsorization* `[-50%, +150%]` (mencegah distorsi *small-base effect*).
  - **Konsistensi Pertumbuhan (25%)**: `0.5 * rasio_tahun_tumbuh_positif + 0.5 / (1 + std_YoY)`.
  - **Kelengkapan Data (15%)**: `jumlah_tahun_tersedia / 6`.
  - **Top 5 Prioritas**: (1) AS: HS 8541 (`90.95`), (2) Korea Selatan: HS 7601 (`87.44`), (3) China: HS 7501 (`85.84`), (4) India: HS 8541 (`84.10`), (5) India: HS 7113 (`78.90`, dengan catatan risiko volatilitas 2025).
- **2B. K-Means Clustering (`k = 4`)**:
  - Preprocessing: `log1p`, CAGR *winsorizing*, dan `StandardScaler`.
  - Evaluasi: `Silhouette Score = 0.3163`, `Davies-Bouldin = 1.0341`, PCA 2D menangkap `75.3%` varians.
  - Terbentuk 4 segmen strategis: *Tier 1: Priority Growth Stars* (10 pasang), *Tier 2: Stable Mature Markets* (88 pasang), *Tier 3: Stagnant / Contracting* (67 pasang), *Tier 4: Low Priority / Incomplete* (8 pasang).
- **2C. Evaluasi Konsistensi (3 Skenario)**:
  - **S1 (Hapus 2025)**: Spearman $\rho = 0.7575$, Top-5 overlap `4/5` (India 8541 keluar karena 92% ekspornya terjadi di 2025).
  - **S2 (Ekspor 2025 Jepang 7113 naik +100%)**: Spearman $\rho = 1.0000$, Top-5 overlap `5/5` (Jepang 7113 naik wajar `#10 → #7`, peringkat lain stabil).
  - **S3 (Hapus Indikator Konsistensi)**: Spearman $\rho = 0.8735$, Top-5 overlap `5/5`, Top-10 overlap turun ke `6/10` (komoditas volatil naik menggeser komoditas stabil).

### Bagian 3 & 4: Dashboard & AI Trade Analyst
- Dashboard Streamlit 5 tab menampilkan kinerja & tren, rekomendasi & *what-if weight simulator*, visualisasi PCA K-Means & sensitivity analysis, AI chatbot berbasis `deepseek-v4-pro` yang ter-grounding pada SQLite, serta audit log Data Engineering.
- Evaluasi AI dibandingkan terhadap perhitungan aktual SQLite pada 5 pertanyaan uji (termasuk uji halusinasi *out-of-scope*) di `data/processed/ai_evaluation_report.json`.
