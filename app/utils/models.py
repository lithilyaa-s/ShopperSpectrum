from __future__ import annotations

import csv
import difflib
from typing import TYPE_CHECKING, Any

import streamlit as st

from utils.paths import ASSETS_DIR, DATA_PROCESSED_DIR, MODELS_DIR

if TYPE_CHECKING:
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = ["Recency", "Frequency", "Monetary"]


@st.cache_resource(show_spinner="Loading product similarity engine...")
def load_similarity_matrix() -> "pd.DataFrame":
    """Load the precomputed item-item cosine similarity matrix."""
    import joblib

    return joblib.load(MODELS_DIR / "product_similarity.pkl")


@st.cache_resource(show_spinner="Loading customer segmentation models...")
def load_segmentation_models() -> tuple["KMeans", "StandardScaler"]:
    """Load the fitted K-Means clustering model and StandardScaler."""
    import joblib

    kmeans = joblib.load(MODELS_DIR / "kmeans.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
    return kmeans, scaler


@st.cache_data
def load_product_names() -> list[str]:
    """Load the list of catalog product descriptions."""
    import joblib

    raw_names: list[str] = joblib.load(MODELS_DIR / "product_names.pkl")
    return sorted({str(name) for name in raw_names if str(name).strip()})


@st.cache_data
def load_customer_segments() -> "pd.DataFrame":
    """Load processed customer RFM records and cluster assignments."""
    import pandas as pd

    return pd.read_csv(DATA_PROCESSED_DIR / "customer_segments.csv")


@st.cache_data
def load_platform_summary() -> dict[str, Any]:
    """Compute high-level dataset metrics quickly using standard library CSV + pickle."""
    product_names = load_product_names()
    customers = 0
    revenue = 0.0
    orders = 0
    clusters: set[str] = set()

    with open(DATA_PROCESSED_DIR / "customer_segments.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            customers += 1
            orders += int(float(row["Frequency"]))
            revenue += float(row["Monetary"])
            clusters.add(row["Cluster"])

    return {
        "customers": customers,
        "products": len(product_names),
        "revenue": revenue,
        "orders": orders,
        "clusters": len(clusters),
    }


def _build_segment_metadata(segments_df: "pd.DataFrame") -> dict[int, dict[str, Any]]:
    """Derive human-readable segment labels and metadata from cluster RFM centroids."""
    grouped = segments_df.groupby("Cluster")[FEATURE_COLUMNS].agg(["mean", "count"])

    stats: list[dict[str, Any]] = []
    for cluster_id in grouped.index:
        stats.append(
            {
                "cluster_id": int(cluster_id),
                "avg_recency": float(grouped.loc[cluster_id, ("Recency", "mean")]),
                "avg_frequency": float(grouped.loc[cluster_id, ("Frequency", "mean")]),
                "avg_monetary": float(grouped.loc[cluster_id, ("Monetary", "mean")]),
                "customer_count": int(grouped.loc[cluster_id, ("Recency", "count")]),
            }
        )

    at_risk = max(stats, key=lambda item: item["avg_recency"])
    remaining = sorted(
        [item for item in stats if item["cluster_id"] != at_risk["cluster_id"]],
        key=lambda item: item["avg_monetary"],
        reverse=True,
    )

    ordered_specs = [
        (
            remaining[0],
            {
                "label": "High-Value",
                "badge_color": "green",
                "icon": ":material/workspace_premium:",
                "summary": "Frequent, recent buyers generating the highest lifetime spend.",
                "strategy": "Prioritize VIP perks, early access launches, and concierge retention.",
            },
        ),
        (
            remaining[1],
            {
                "label": "Regular",
                "badge_color": "blue",
                "icon": ":material/verified:",
                "summary": "Steady repeat customers with consistent order cadence and solid spend.",
                "strategy": "Grow basket size through curated bundles and loyalty milestones.",
            },
        ),
        (
            remaining[2],
            {
                "label": "Occasional",
                "badge_color": "gray",
                "icon": ":material/shopping_bag:",
                "summary": "Infrequent shoppers with moderate recency and smaller average spend.",
                "strategy": "Encourage repeat visits via seasonal reminders and targeted cross-sells.",
            },
        ),
        (
            at_risk,
            {
                "label": "At-Risk",
                "badge_color": "orange",
                "icon": ":material/schedule:",
                "summary": "Customers who have not purchased recently and show low engagement.",
                "strategy": "Trigger win-back campaigns with personalized reactivation offers.",
            },
        ),
    ]

    metadata: dict[int, dict[str, Any]] = {}
    for cluster_stats, spec in ordered_specs:
        cid = cluster_stats["cluster_id"]
        metadata[cid] = {
            **cluster_stats,
            **spec,
        }
    return metadata


@st.cache_data
def load_cluster_profiles() -> tuple[dict[int, dict[str, Any]], "pd.DataFrame"]:
    """Return segment metadata map and a formatted summary table for display."""
    import pandas as pd

    segments_df = load_customer_segments()
    meta = _build_segment_metadata(segments_df)
    rows = []
    for cid in sorted(meta.keys(), key=lambda k: meta[k]["avg_monetary"], reverse=True):
        item = meta[cid]
        rows.append(
            {
                "Cluster": cid,
                "Segment": item["label"],
                "Customers": item["customer_count"],
                "Avg recency (days)": round(item["avg_recency"], 1),
                "Avg frequency": round(item["avg_frequency"], 2),
                "Avg monetary (£)": round(item["avg_monetary"], 2),
                "Characteristics": item["summary"],
            }
        )
    return meta, pd.DataFrame(rows)


def resolve_product_name(
    query: str, product_names: list[str]
) -> tuple[str | None, list[str]]:
    """Resolve a user-entered product name using exact, normalized, and fuzzy matching."""
    cleaned = query.strip()
    if not cleaned:
        return None, []

    if query in product_names:
        return query, []

    normalized_map: dict[str, str] = {}
    for name in product_names:
        key = " ".join(name.strip().upper().split())
        normalized_map.setdefault(key, name)

    normalized_query = " ".join(cleaned.upper().split())
    if normalized_query in normalized_map:
        return normalized_map[normalized_query], []

    substring_matches = [
        name for name in product_names if normalized_query in " ".join(name.upper().split())
    ]
    close_keys = difflib.get_close_matches(
        normalized_query, list(normalized_map.keys()), n=6, cutoff=0.45
    )
    fuzzy_matches = [normalized_map[k] for k in close_keys]

    suggestions: list[str] = []
    for candidate in substring_matches + fuzzy_matches:
        if candidate not in suggestions:
            suggestions.append(candidate)
        if len(suggestions) >= 6:
            break

    return None, suggestions


def get_top_recommendations(
    product_name: str, similarity_df: "pd.DataFrame", n: int = 5
) -> "pd.DataFrame":
    """Return the top-N most similar products based on cosine similarity."""
    import pandas as pd

    if product_name not in similarity_df.index:
        return pd.DataFrame(columns=["Rank", "Product", "RawProduct", "Similarity", "Match (%)"])

    scores = (
        similarity_df[product_name]
        .drop(labels=[product_name], errors="ignore")
        .sort_values(ascending=False)
        .head(n)
    )

    records = []
    for rank, (item, score) in enumerate(scores.items(), start=1):
        sim_val = max(0.0, min(1.0, float(score)))
        records.append(
            {
                "Rank": rank,
                "Product": str(item).strip(),
                "RawProduct": str(item),
                "Similarity": round(sim_val, 4),
                "Match (%)": round(sim_val * 100, 1),
            }
        )
    return pd.DataFrame(records)


def predict_customer_segment(
    recency: float,
    frequency: float,
    monetary: float,
    scaler: "StandardScaler",
    kmeans: "KMeans",
    segment_meta: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Scale RFM inputs, predict the cluster ID, and return enriched segment details."""
    import pandas as pd

    features = pd.DataFrame(
        {
            "Recency": [float(recency)],
            "Frequency": [float(frequency)],
            "Monetary": [float(monetary)],
        }
    )
    scaled = scaler.transform(features)
    cluster_id = int(kmeans.predict(scaled)[0])
    info = segment_meta[cluster_id]

    return {
        "cluster_id": cluster_id,
        "label": info["label"],
        "badge_color": info["badge_color"],
        "icon": info["icon"],
        "summary": info["summary"],
        "strategy": info["strategy"],
        "avg_recency": info["avg_recency"],
        "avg_frequency": info["avg_frequency"],
        "avg_monetary": info["avg_monetary"],
        "customer_count": info["customer_count"],
        "delta_recency": round(float(recency) - info["avg_recency"], 1),
        "delta_frequency": round(float(frequency) - info["avg_frequency"], 2),
        "delta_monetary": round(float(monetary) - info["avg_monetary"], 2),
    }
