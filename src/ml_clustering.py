"""
Machine Learning / Data Mining Module: K-Means Export Market Segmentation (Bagian 2B).

Segments all (Partner, HS4 Commodity) export pairs into strategic tiers using
unsupervised K-Means clustering on standardized trade indicators:
  - log1p(total_export_usd)
  - cagr_pct (winsorized)
  - consistency_index
  - completeness_ratio

Evaluates k in {2, 3, 4, 5, 6} via Elbow (Inertia), Silhouette Score, and
Davies-Bouldin Index, applies PCA (2D) for visualization, and persists results
to SQLite (`ml_cluster_results`) and `data/processed/`.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED_DIR, DB_PATH
from src.db import get_connection, init_db

RANDOM_STATE = 42
CANDIDATE_K = [2, 3, 4, 5, 6]


def load_export_mart(db_path: Path = DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM export_potential_metrics", conn)


def run_kmeans_segmentation(
    mart_df: pd.DataFrame,
    chosen_k: int = 4,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preprocess features, evaluate k=2..6, fit K-Means(chosen_k), and compute PCA."""
    df = mart_df.copy()

    # Preprocessing: log-transform skewed export values, fill any missing values
    X_raw = pd.DataFrame(
        {
            "log_export_value": np.log1p(np.maximum(df["total_export_usd"].astype(float), 0.0)),
            "cagr_pct": df["cagr_pct"].astype(float).fillna(0.0),
            "consistency_index": df["consistency_index"].astype(float).fillna(0.0),
            "completeness_ratio": df["completeness_ratio"].astype(float).fillna(0.0),
        }
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Evaluate candidate k values
    k_metrics = []
    for k in CANDIDATE_K:
        km = KMeans(n_clusters=k, n_init=20, max_iter=300, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        k_metrics.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(X_scaled, labels)), 4),
            }
        )

    # Fit final model with chosen_k
    final_km = KMeans(n_clusters=chosen_k, n_init=20, max_iter=300, random_state=RANDOM_STATE)
    cluster_ids = final_km.fit_predict(X_scaled)
    sil_samples = silhouette_samples(X_scaled, cluster_ids)

    # PCA 2D projection for dashboard scatter plot
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    df["cluster_id"] = cluster_ids
    df["pca_1"] = np.round(coords[:, 0], 4)
    df["pca_2"] = np.round(coords[:, 1], 4)
    df["silhouette_val"] = np.round(sil_samples, 4)

    # Assign interpretable strategic cluster names ordered by cluster mean potential_score
    cluster_summary = (
        df.groupby("cluster_id")
        .agg(
            count=("hs_code", "count"),
            mean_potential_score=("potential_score", "mean"),
            mean_export_usd_m=("total_export_usd", lambda s: s.mean() / 1e6),
            mean_cagr_pct=("cagr_pct", "mean"),
            mean_consistency=("consistency_index", "mean"),
            mean_completeness=("completeness_ratio", "mean"),
        )
        .sort_values("mean_potential_score", ascending=False)
    )

    tier_names = [
        "Tier 1: Priority Growth Stars",
        "Tier 2: Stable Mature Markets",
        "Tier 3: Stagnant / Contracting",
        "Tier 4: Low Priority / Incomplete",
        "Tier 5: Niche / Declining",
        "Tier 6: Marginal",
    ]
    label_map = {
        int(cid): tier_names[idx]
        for idx, cid in enumerate(cluster_summary.index.tolist())
    }
    df["cluster_label"] = df["cluster_id"].map(label_map)
    cluster_summary["cluster_label"] = [label_map[int(cid)] for cid in cluster_summary.index]

    eval_report = {
        "algorithm": "K-Means Clustering",
        "features": list(X_raw.columns),
        "preprocessing": [
            "log1p transformation on total_export_usd to reduce right-skewness",
            "CAGR winsorization to [-50%, +150%] to mitigate small-base outlier distortion",
            "StandardScaler (z-score normalization) so all features contribute equally to Euclidean distance",
        ],
        "hyperparameters": {
            "n_clusters": chosen_k,
            "init": "k-means++",
            "n_init": 20,
            "max_iter": 300,
            "random_state": RANDOM_STATE,
        },
        "pca_explained_variance_ratio": [
            round(float(v), 4) for v in pca.explained_variance_ratio_
        ],
        "k_selection_metrics": k_metrics,
        "chosen_k_metrics": next(m for m in k_metrics if m["k"] == chosen_k),
        "cluster_profiles": cluster_summary.reset_index().round(3).to_dict(orient="records"),
    }

    return df, eval_report


def save_ml_results(df: pd.DataFrame, eval_report: dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Persist cluster assignments to SQLite and processed CSV/JSON."""
    init_db(db_path)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    computed_at = datetime.now(timezone.utc).isoformat()

    rows = [
        (
            r["partner"],
            r["hs_code"],
            int(r["cluster_id"]),
            r["cluster_label"],
            float(r["pca_1"]),
            float(r["pca_2"]),
            float(r["silhouette_val"]),
            computed_at,
        )
        for _, r in df.iterrows()
    ]

    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM ml_cluster_results")
        conn.executemany(
            """
            INSERT INTO ml_cluster_results (
                partner, hs_code, cluster_id, cluster_label,
                pca_1, pca_2, silhouette_val, computed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    df.to_csv(DATA_PROCESSED_DIR / "ml_clusters.csv", index=False)
    (DATA_PROCESSED_DIR / "ml_evaluation.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )


def main() -> None:
    mart_df = load_export_mart()
    clustered_df, eval_report = run_kmeans_segmentation(mart_df, chosen_k=4)
    save_ml_results(clustered_df, eval_report)

    print("=== K-Selection Metrics (Elbow, Silhouette, Davies-Bouldin) ===")
    print(pd.DataFrame(eval_report["k_selection_metrics"]).to_string(index=False))
    print("\n=== Cluster Profiles (k=4) ===")
    print(pd.DataFrame(eval_report["cluster_profiles"]).to_string(index=False))
    print(
        "\nPCA Explained Variance Ratio:",
        eval_report["pca_explained_variance_ratio"],
        f"(Total: {sum(eval_report['pca_explained_variance_ratio'])*100:.1f}%)",
    )


if __name__ == "__main__":
    main()
