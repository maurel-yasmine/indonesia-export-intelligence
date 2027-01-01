# Panduan Presentasi & Q&A Wawancara Teknis: Analytic Engineer (BSKLN Kemlu)

Dokumen ini dirancang agar kamu bisa **menjelaskan ulang seluruh solusi dengan percaya diri, runtut, dan tajam** di hadapan pewawancara Pusat SK IKAD, BSKLN, Kementerian Luar Negeri.

---

## 1. Struktur Slide Presentasi (Rekomendasi 9 sampai 10 Slide, Durasi 10 sampai 15 Menit)

1. **Slide 1: Judul & Executive Summary**:
   - Masalah bisnis: data perdagangan lintas negara tidak terstandar & pengolahan manual rawan salah.
   - Solusi *end-to-end*: Automated UN Comtrade API Pipeline → SQLite Data Mart → Export Potential Scoring + K-Means ML → 3-Scenario Sensitivity Test → Interactive Streamlit Dashboard + Grounded AI Trade Analyst.
2. **Slide 2: Arsitektur Data Engineering (Bagian 1)**:
   - Tampilkan diagram alur: `UN Comtrade API → raw_trade_data (UPSERT) → analytics mart → dashboard & AI`.
   - Highlight 35 komoditas HS 4-digit lintas sektor (melampaui syarat minimal 30), 5 negara partner, 2020 s.d. 2025, Ekspor & Impor (`1.983` baris, 30/30 batch `SUCCESS`).
3. **Slide 3: Idempotensi, Partial Failure, & Logging (Bagian 1b 1d)**:
   - Composite `UNIQUE` key + `ON CONFLICT DO UPDATE` (tunjukkan bukti uji: *re-run* China 2025 → baris tetap `1.983`, 0 duplikat).
   - Penanganan *rate limit* `HTTP 429` dengan *throttling* 2,3 detik + *exponential backoff* 4x, isolasi kegagalan per batch, dan `--retry-failed`.
   - Filter kritis UN Comtrade (`partner2Code=0`, `customsCode=C00`, `motCode=0`) untuk mencegah *double-counting*.
4. **Slide 4: Metodologi Skor Potensi Ekspor (Bagian 2A)**:
   - Tampilkan rumus 4 pilar (`Value 30%`, `CAGR 30%`, `Consistency 25%`, `Completeness 15%`).
   - Jelaskan **mengapa** pakai `log1p` (mengatasi *right-skewness* komoditas raksasa), **mengapa** *winsorize* CAGR `[-50%, +150%]` (cegah *small-base effect*), dan **mengapa** konsistensi menggabungkan rasio tahun positif + invers volatilitas YoY.
5. **Slide 5: Top 5 Rekomendasi Prioritas & Catatan Kebijakan (Bagian 2A & 3e)**:
   - `#1 AS: HS 8541` (Semiconductor/Solar PV, \$3.27B, skor `90.95`), `#2 Korsel: HS 7601` (Aluminium, skor `87.44`), `#3 China: HS 7501` (Nickel mattes, \$22.77B, skor `85.84`), `#4 India: HS 8541` (skor `84.10`), `#5 India: HS 7113` (Jewellery, skor `78.90`).
   - **Nilai plus kritis**: Tunjukkan kamu tidak memercayai skor secara buta: tekankan bahwa `#5 India 7113` punya volatilitas tinggi (`consistency = 0.52`, 2025 turun ke \$7.36M), sehingga `#6 China 2603` (`consistency = 0.89`) dan `#8 China 7202` (\$68.07B) menjadi pendamping stabil!
6. **Slide 6: Pemodelan Machine Learning: K-Means Clustering (Bagian 2B)**:
   - Tampilkan grafik Elbow + Silhouette (`k=2..6`) → jelaskan alasan memilih **`k = 4`** (`Silhouette 0.3163`, `Davies-Bouldin 1.0341`, PCA 2D `75.3%` varians).
   - Tampilkan 4 segmen: *Tier 1 Priority Growth Stars* (10), *Tier 2 Stable Mature* (88), *Tier 3 Stagnant/Contracting* (67), *Tier 4 Low Priority/Incomplete* (8).
   - Jelaskan keterbatasan K-Means (asumsi klaster sferis, sensitif outlier, belum memasukkan tarif/FTA).
7. **Slide 7: Uji Konsistensi 3 Skenario (Bagian 2C)**:
   - Tampilkan tabel perbandingan S1 (`ρ = 0.7575`, Top-5 `4/5`), S2 (`ρ = 1.0000`, Top-5 `5/5`), S3 (`ρ = 0.8735`, Top-5 `5/5`, Top-10 `6/10`).
   - Tarik kesimpulan ilmiah tentang sejauh mana rekomendasi dapat dipercaya.
8. **Slide 8: Demo Langsung Dashboard & AI Chatbot (Bagian 3 & 4)**:
   - Tunjukkan 5 tab Streamlit secara live: ubah filter negara, geser slider *What-If Weight Simulator*, lalu tanya langsung ke AI Trade Analyst.
9. **Slide 9: Evaluasi Akurasi AI vs Perhitungan Aktual & Catatan Penggunaan AI**:
   - Tampilkan hasil 5 pertanyaan uji (`ai_evaluation_report.json`), termasuk uji halusinasi *out-of-scope* (ekspor kopi ke Jerman & tarif bea masuk).
   - Jelaskan potensi kesalahan AI (pembulatan, risiko halusinasi tanpa *grounding*, kurang menyoroti volatilitas bila tidak di-prompt) serta transparansi pemakaian AI sesuai aturan tes.

---

## 2. Bank Pertanyaan Sulit Pewawancara & Cara Menjawabnya

### A. Data Engineering
1. **"Kenapa pakai SQLite, bukan PostgreSQL?"**
   - *Jawab*: "Skema SQL kami di `sql/schema.sql` ditulis dalam ANSI SQL yang kompatibel dengan PostgreSQL (pakai `UNIQUE` constraint dan `ON CONFLICT DO UPDATE`). Saya memilih SQLite untuk tahap ini agar seluruh database terisi (`1.983` baris + log + mart) bersifat *portable*, *zero-config* saat diuji lokal oleh tim Kemlu, dan bisa langsung di-deploy ke Streamlit Cloud tanpa risiko server database cloud tertidur. Untuk *production* di BSKLN, migrasi ke PostgreSQL cukup mengganti konektor di `src/db.py`."
2. **"Apa yang terjadi kalau di tengah jalan API UN Comtrade kena rate-limit atau jaringan putus pada India 2023?"**
   - *Jawab*: "Pipeline di `acquire_data.py` bekerja per batch `(partner, year)`. Saat kena `HTTP 429` atau error `5xx`/timeout, fungsi `fetch_batch_with_retry()` melakukan *retry* hingga 4 kali dengan *exponential backoff*. Jika tetap gagal, kegagalan dicatat ke tabel `acquisition_logs` dengan status `FAILED` dan pesan errornya, lalu loop **tetap melanjutkan** ke batch lain. Setelah jaringan pulih, saya cukup menjalankan `python -m src.acquire_data --retry-failed` untuk mengambil ulang batch yang gagal saja tanpa duplikasi."
3. **"Bagaimana Anda tahu data UN Comtrade tidak dobel (double counting)?"**
   - *Jawab*: "Pada API UN Comtrade v1, data dapat terpecah menurut moda transportasi (`motCode`), prosedur bea cukai (`customsCode`), dan partner kedua (`partner2Code`). Saya mengunci parameter `partner2Code=0`, `customsCode=C00`, dan `motCode=0` agar hanya mengambil total agregat resmi, ditambah `UNIQUE` constraint pada 6 kolom kunci alami di database."

### B. Data Science & Machine Learning
4. **"Kenapa nilai ekspor di-log (`log1p`) sebelum normalisasi?"**
   - *Jawab*: "Distribusi nilai ekspor sangat miring ke kanan (*right-skewed*): misalnya Ferro-alloys ke China mencapai \$68 miliar, sedangkan manufaktur bernilai tambah seperti semikonduktor atau kopi berada di ratusan juta hingga beberapa miliar dolar. Tanpa `log1p`, skala Min-Max akan terdominasi 2 sampai 3 komoditas mentah raksasa sehingga produk manufaktur yang tumbuh sangat cepat tertekan mendekati nol."
5. **"Kenapa memilih `k = 4` padahal `k = 2` punya Silhouette Score lebih tinggi (`0.671` vs `0.316`)?"**
   - *Jawab*: "Silhouette tertinggi di `k = 2` terjadi karena algoritma hanya memisahkan 8 produk yang datanya tidak lengkap (`completeness 43.8%`) dari 165 produk lainnya, ini tidak berguna bagi pengambilan keputusan strategis pimpinan. Di rentang klaster yang bermakna untuk kebijakan (`k = 3..6`), `k = 4` memberikan Silhouette tertinggi (`0.3163`), tekukan Elbow yang jelas, dan menghasilkan 4 profil bisnis yang sangat kontras (*Priority Stars*, *Stable Mature*, *Stagnant/Contracting*, dan *Incomplete*)."
6. **"Dari uji konsistensi 3 skenario, apakah model Anda bisa dipercaya?"**
   - *Jawab*: "Ya, dengan catatan terukur. Pada Skenario 2 (lonjakan +100% pada satu komoditas), peringkat global nyaris tidak bergeser (`Spearman ρ = 1.000`, Top-5 tetap 100%) karena perlindungan `log1p` dan *winsorizing*. Pada Skenario 1 (hapus 2025), 4 dari 5 rekomendasi inti tetap bertahan (`80%`), tetapi terungkap bahwa `India 8541` sangat bergantung pada lonjakan 2025, ini justru informasi bernilai bagi pimpinan untuk memverifikasi keberlanjutan pesanan India. Pada Skenario 3 (hapus konsistensi), terlihat komoditas volatil mulai menggeser komoditas stabil, membuktikan bahwa 4 pilar yang dipilih saling mengimbangi."

### C. Artificial Intelligence (Bagian 4)
7. **"Bagaimana Anda mencegah AI Chatbot mengarang angka (*hallucination*)?"**
   - *Jawab*: "Saya menerapkan arsitektur *data-grounded prompting*: sebelum memanggil LLM (`deepseek-v4-pro`), fungsi `build_trade_context()` mengambil angka aktual langsung dari tabel SQLite (`export_potential_metrics`, `ml_cluster_results`, `sensitivity_results`) termasuk baris spesifik jika pengguna menyebut kode HS4 atau negara tertentu, lalu menyuntikkannya ke konteks dengan `temperature = 0.1` dan instruksi tegas untuk menolak menjawab jika di luar cakupan dataset. Hasilnya juga saya audit secara objektif lewat `evaluate_ai.py` pada 5 pertanyaan uji, termasuk pertanyaan jebakan ekspor ke Jerman yang tidak ada di dataset."
