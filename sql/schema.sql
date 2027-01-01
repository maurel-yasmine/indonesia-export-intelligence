-- ============================================================================
-- Kemlu Analytic Engineer Technical Test - Database Schema (SQLite / ANSI SQL)
-- Compatible with PostgreSQL with minimal type adjustment (INTEGER -> SERIAL)
-- ============================================================================

-- 1. Raw Trade Data (Minimum required structure + idempotency constraint)
CREATE TABLE IF NOT EXISTS raw_trade_data (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    reporter        TEXT    NOT NULL,
    partner         TEXT    NOT NULL,
    hs_code         TEXT    NOT NULL,
    produk_label    TEXT    NOT NULL,
    year            INTEGER NOT NULL,
    trade_flow      TEXT    NOT NULL CHECK (trade_flow IN ('Export', 'Import')),
    trade_value     REAL    NOT NULL DEFAULT 0.0,
    source          TEXT    NOT NULL,
    retrieved_at    TEXT    NOT NULL,
    -- Composite natural key guarantees idempotent UPSERT (zero duplicate rows on re-run)
    UNIQUE (reporter, partner, hs_code, year, trade_flow, source)
);

CREATE INDEX IF NOT EXISTS idx_raw_trade_lookup
    ON raw_trade_data (partner, hs_code, year, trade_flow);

-- 2. Acquisition Logs (Tracks every batch success, retry, and partial failure)
CREATE TABLE IF NOT EXISTS acquisition_logs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           TEXT    NOT NULL,
    partner          TEXT    NOT NULL,
    year             INTEGER NOT NULL,
    trade_flow       TEXT    NOT NULL,
    hs_count         INTEGER NOT NULL,
    status           TEXT    NOT NULL CHECK (status IN ('SUCCESS', 'PARTIAL', 'FAILED', 'EMPTY')),
    records_fetched  INTEGER NOT NULL DEFAULT 0,
    records_upserted INTEGER NOT NULL DEFAULT 0,
    http_status      INTEGER,
    attempts         INTEGER NOT NULL DEFAULT 1,
    error_message    TEXT,
    duration_ms      INTEGER,
    executed_at      TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_acq_logs_run
    ON acquisition_logs (run_id, status);

-- 3. Analytics Mart: Export Potential Metrics (Bagian 2A)
CREATE TABLE IF NOT EXISTS export_potential_metrics (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    partner                 TEXT    NOT NULL,
    hs_code                 TEXT    NOT NULL,
    produk_label            TEXT    NOT NULL,
    sector                  TEXT    NOT NULL,
    years_available         INTEGER NOT NULL,
    completeness_ratio      REAL    NOT NULL,
    total_export_usd        REAL    NOT NULL,
    latest_export_usd       REAL    NOT NULL,
    avg_export_usd          REAL    NOT NULL,
    total_import_usd        REAL    NOT NULL,
    trade_balance_usd       REAL    NOT NULL,
    cagr_pct                REAL    NOT NULL,
    avg_yoy_growth_pct      REAL    NOT NULL,
    positive_growth_ratio   REAL    NOT NULL,
    yoy_volatility_std      REAL    NOT NULL,
    consistency_index       REAL    NOT NULL,
    norm_value_score        REAL    NOT NULL,
    norm_growth_score       REAL    NOT NULL,
    norm_consistency_score  REAL    NOT NULL,
    norm_completeness_score REAL    NOT NULL,
    potential_score         REAL    NOT NULL,
    priority_rank           INTEGER NOT NULL,
    computed_at             TEXT    NOT NULL,
    UNIQUE (partner, hs_code)
);

-- 4. ML Results: K-Means Clustering Segmentation (Bagian 2B)
CREATE TABLE IF NOT EXISTS ml_cluster_results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    partner         TEXT    NOT NULL,
    hs_code         TEXT    NOT NULL,
    cluster_id      INTEGER NOT NULL,
    cluster_label   TEXT    NOT NULL,
    pca_1           REAL    NOT NULL,
    pca_2           REAL    NOT NULL,
    silhouette_val  REAL    NOT NULL,
    computed_at     TEXT    NOT NULL,
    UNIQUE (partner, hs_code)
);

-- 5. Sensitivity Analysis Results (Bagian 2C)
CREATE TABLE IF NOT EXISTS sensitivity_results (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    scenario_name       TEXT    NOT NULL,
    partner             TEXT    NOT NULL,
    hs_code             TEXT    NOT NULL,
    produk_label        TEXT    NOT NULL,
    baseline_rank       INTEGER NOT NULL,
    scenario_rank       INTEGER NOT NULL,
    rank_change         INTEGER NOT NULL,
    baseline_score      REAL    NOT NULL,
    scenario_score      REAL    NOT NULL,
    score_diff          REAL    NOT NULL,
    computed_at         TEXT    NOT NULL
);
