"""Layer 2: notebook-aligned contextual similarity using weighted clustering and peer weakness analysis."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.utils import ensure_dir, safe_read_csv, safe_write_csv, save_json, setup_logging

LOGGER = logging.getLogger("spark.layer2")

PRICE_GAP_TH = 0.15
BRAND_GAP_TH = 0.20
RATING_GAP_TH = 0.35
DESC_GAP_RATIO = 0.70
IMG_GAP_RATIO = 0.70
REVIEW_GAP_RATIO = 0.50
NEWNESS_RATIO = 0.50

WEIGHT_NUM_CORE = 1.20
WEIGHT_NUM_SUPPORT = 0.70
WEIGHT_TEXT_STRUCT = 0.45
WEIGHT_CAT = 2.50

MIN_K = 2
MAX_K = 8
MIN_CLUSTER_SIZE = 8
TECH_TERMS = [
    "بطارية", "شاشة", "رام", "ذاكرة", "معالج", "كاميرا", "دقة", "ميجابكسل",
    "بلوتوث", "لاسلكي", "واي فاي", "wifi", "usb", "type c", "hd", "fhd",
    "amoled", "oled", "led", "سريع", "شحن", "نانو", "جيجابايت", "تيرابايت",
    "هرتز", "بصمة", "مقاوم", "ماء", "صوت", "ستيريو", "اتصال", "حساس", "سماعة",
]


def load_layer_inputs(layer0_dir: Path, layer1_dir: Path) -> pd.DataFrame:
    master = safe_read_csv(layer0_dir / config.LAYER0_PRODUCT_MASTER_FILE, required=True)
    diag = safe_read_csv(layer1_dir / config.LAYER1_DIAGNOSTICS_FILE, required=True)
    for df in [master, diag]:
        if "product_id" in df.columns:
            df["product_id"] = df["product_id"].astype(str).str.strip()
    diag_keep = [c for c in [
        "product_id",
        "product_class",
        "z_composite_score",
        "rank_within_class_best",
        "action_priority",
        "views",
        "cart_adds",
        "total_orders",
        "conversion_rate",
        "cart_abandon_rate",
        "view_to_purchase_rate",
        "cart_to_purchase_rate",
        "revenue",
        "purchase_orders",
        "avg_review_rating",
        "total_sales_value",
        "unique_order_count",
        "total_views",
        "total_cart_adds",
        "total_event_purchases",
        "diagnostic_status_label",
        "diagnostic_status_sub_label",
        "confidence_level",
    ] if c in diag.columns]
    df = master.merge(diag[diag_keep], on="product_id", how="left")
    return df


def normalize_text(text: object) -> str:
    if pd.isna(text):
        return ""
    return str(text).strip().lower()


def count_tech_terms(text: str) -> int:
    txt = normalize_text(text)
    return sum(1 for term in TECH_TERMS if term.lower() in txt)


def safe_numeric(series: pd.Series, fill_value: float = 0.0) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(fill_value)


def safe_mode(series: pd.Series, default: str = "Unknown") -> str:
    s = series.dropna().astype(str)
    if len(s) == 0:
        return default
    mode = s.mode()
    return mode.iloc[0] if not mode.empty else default


def make_arabic_reason_text(reason_codes: list[str]) -> str:
    mapping = {
        "price_high": "السعر أعلى من المستوى المعتاد داخل المجموعة المشابهة",
        "weak_brand": "العلامة التجارية أضعف من المنافسين القريبين",
        "category_mismatch": "المنتج لا ينسجم جيدًا مع الفئة الغالبة داخل المجموعة",
        "low_rating": "تقييم المنتج أقل من متوسط المنتجات المشابهة",
        "low_visual_support": "عدد الصور أقل من المنافسين",
        "short_description": "الوصف أقصر من المعتاد ولا يدعم القرار الشرائي",
        "low_review_trust": "عدد المراجعات أقل من المنتجات المشابهة",
        "too_new_product": "المنتج أحدث من أغلب منافسيه وقد يكون في مرحلة مبكرة",
        "no_clear_issue": "لا توجد فجوة واضحة مقارنة بالمجموعة",
    }
    return " | ".join(mapping.get(code, code) for code in reason_codes)


def prepare_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "name" not in out.columns:
        out["name"] = out["product_id"]
    if "display_name" not in out.columns:
        out["display_name"] = out["name"]
    if "category" not in out.columns:
        out["category"] = "Unknown"
    if "brand" not in out.columns:
        out["brand"] = "Unknown"
    if "subcategory" not in out.columns:
        out["subcategory"] = "unknown_subcategory"
    if "image_url" not in out.columns:
        out["image_url"] = ""

    numeric_defaults = {
        "price": 0,
        "rating": 0,
        "image_count": 0,
        "number_of_images": 0,
        "product_age_days": 0,
        "description_length": 0,
        "description_length_words": 0,
        "description_length_chars": 0,
        "review_count": 0,
        "has_description": 0,
        "total_sales_value": 0,
        "unique_order_count": 0,
        "avg_review_rating": 0,
        "total_views": 0,
        "total_cart_adds": 0,
        "total_event_purchases": 0,
        "views": 0,
        "cart_adds": 0,
        "total_orders": 0,
        "conversion_rate": 0,
        "view_to_purchase_rate": 0,
        "cart_to_purchase_rate": 0,
        "z_composite_score": 0,
        "rank_within_class_best": 0,
        "action_priority": 0,
    }
    for col, default in numeric_defaults.items():
        if col not in out.columns:
            out[col] = default
        out[col] = safe_numeric(out[col], default)

    if "number_of_images" not in out.columns or out["number_of_images"].eq(0).all():
        out["number_of_images"] = out["image_count"]

    if ("description_length_words" not in out.columns) or out["description_length_words"].eq(0).all():
        out["description_length_words"] = (out["description_length"] / 5).round().astype(int)
    if ("description_length_chars" not in out.columns) or out["description_length_chars"].eq(0).all():
        out["description_length_chars"] = out["description_length"]

    if "description" not in out.columns:
        out["description"] = ""
    out["description"] = out["description"].fillna("").astype(str)
    out["tech_terms_count"] = out["description"].apply(count_tech_terms)
    out["has_technical_terms"] = (out["tech_terms_count"] > 0).astype(int)
    out["is_short_description"] = (out["description_length_words"] < 8).astype(int)

    if "price_band" not in out.columns:
        non_zero = out["price"].replace(0, np.nan)
        fill_series = non_zero.fillna(non_zero.median() if non_zero.notna().any() else 0)
        try:
            out["price_band"] = pd.qcut(fill_series, q=4, labels=["Very_Low", "Low", "Medium", "High"], duplicates="drop").astype(str)
        except Exception:
            out["price_band"] = "Unknown"
    else:
        out["price_band"] = out["price_band"].fillna("Unknown").astype(str)

    if "product_class" not in out.columns:
        out["product_class"] = "Unknown"
    return out


def compute_brand_strength(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    brand_strength = (
        df.groupby("brand", as_index=False)
        .agg(
            brand_total_sales=("total_sales_value", "sum"),
            brand_total_orders=("unique_order_count", "sum"),
            brand_avg_rating=("avg_review_rating", "mean"),
        )
    )
    for col in ["brand_total_sales", "brand_total_orders", "brand_avg_rating"]:
        max_val = brand_strength[col].max()
        brand_strength[col + "_norm"] = 0.0 if pd.isna(max_val) or max_val == 0 else brand_strength[col] / max_val
    brand_strength["brand_strength"] = (
        0.55 * brand_strength["brand_total_sales_norm"] +
        0.25 * brand_strength["brand_total_orders_norm"] +
        0.20 * brand_strength["brand_avg_rating_norm"]
    ).round(4)
    merged = df.merge(brand_strength[["brand", "brand_strength"]], on="brand", how="left")
    merged["brand_strength"] = merged["brand_strength"].fillna(0.0)
    return merged, brand_strength


def build_feature_matrix(df: pd.DataFrame):
    num_core = df[["price", "rating", "z_composite_score", "conversion_rate"]].copy()
    num_support = df[["number_of_images", "review_count", "product_age_days", "brand_strength"]].copy()
    text_struct = df[["description_length_words", "tech_terms_count", "is_short_description"]].copy()
    cat = df[["category", "price_band"]].astype(str).fillna("Unknown")

    scaler_core = StandardScaler()
    scaler_support = StandardScaler()
    scaler_text = StandardScaler()

    X_core = scaler_core.fit_transform(num_core) * WEIGHT_NUM_CORE
    X_support = scaler_support.fit_transform(num_support) * WEIGHT_NUM_SUPPORT
    X_text = scaler_text.fit_transform(text_struct) * WEIGHT_TEXT_STRUCT

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_cat = ohe.fit_transform(cat)
    X_cat = X_cat.multiply(WEIGHT_CAT)

    dense_numeric = np.hstack([X_core, X_support, X_text])
    matrix = hstack([csr_matrix(dense_numeric), X_cat], format="csr")
    return matrix


def choose_cluster_k(X_dense: np.ndarray) -> int:
    n = len(X_dense)
    if n <= 2:
        return 1
    # Heuristic notebook-style choice without expensive silhouette sweep.
    suggested = max(MIN_K, min(MAX_K, int(np.sqrt(n / 2)) + 1))
    if n < MIN_CLUSTER_SIZE * 2:
        suggested = min(suggested, 2)
    return max(2, min(suggested, n - 1))


def cluster_products(df: pd.DataFrame, X) -> pd.DataFrame:
    if len(df) < 3:
        out = df.copy()
        out["similarity_cluster"] = 0
        return out
    X_dense = X.toarray()
    k = choose_cluster_k(X_dense)
    if k <= 1:
        out = df.copy()
        out["similarity_cluster"] = 0
        return out
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(X_dense)
    out = df.copy()
    out["similarity_cluster"] = labels
    return out


def build_cluster_profiles(df: pd.DataFrame) -> pd.DataFrame:
    profiles = (
        df.groupby("similarity_cluster", as_index=False)
        .agg(
            cluster_size=("product_id", "count"),
            cluster_dominant_category=("category", lambda s: safe_mode(s, "Unknown")),
            cluster_dominant_brand=("brand", lambda s: safe_mode(s, "Unknown")),
            cluster_dominant_product_class=("product_class", lambda s: safe_mode(s, "Unknown")),
            cluster_avg_price=("price", "mean"),
            cluster_median_price=("price", "median"),
            cluster_avg_rating=("rating", "mean"),
            cluster_avg_images=("number_of_images", "mean"),
            cluster_median_images=("number_of_images", "median"),
            cluster_avg_desc_words=("description_length_words", "mean"),
            cluster_median_desc_words=("description_length_words", "median"),
            cluster_avg_review_count=("review_count", "mean"),
            cluster_median_review_count=("review_count", "median"),
            cluster_avg_product_age=("product_age_days", "mean"),
            cluster_median_product_age=("product_age_days", "median"),
            cluster_avg_brand_strength=("brand_strength", "mean"),
            cluster_avg_conversion=("conversion_rate", "mean"),
        )
    )
    return profiles


def build_cosine_similarity(X) -> np.ndarray:
    distance_matrix = pairwise_distances(X, metric="cosine")
    cosine_sim = 1 - distance_matrix
    np.fill_diagonal(cosine_sim, 1.0)
    return cosine_sim


def extract_top_peers(df: pd.DataFrame, cosine_sim: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    peer_rows = []
    summary_rows = []
    product_ids = df["product_id"].astype(str).tolist()
    product_names = df["display_name"].tolist()
    clusters = df["similarity_cluster"].tolist()

    for i in range(len(df)):
        same_cluster_idx = [j for j in range(len(df)) if clusters[j] == clusters[i] and j != i]
        if len(same_cluster_idx) == 0:
            summary_rows.append({"product_id": product_ids[i]})
            continue
        sims = sorted([(j, cosine_sim[i, j]) for j in same_cluster_idx], key=lambda x: x[1], reverse=True)[: config.TOP_K_PEERS]
        peer_ids = []
        peer_names = []
        for rank, (j, sim_val) in enumerate(sims, start=1):
            peer_ids.append(product_ids[j])
            peer_names.append(product_names[j])
            peer_rows.append({
                "product_id": product_ids[i],
                "name": product_names[i],
                "similarity_cluster": clusters[i],
                "peer_rank": rank,
                "peer_product_id": product_ids[j],
                "peer_name": product_names[j],
                "peer_similarity_score": float(sim_val),
            })
        peer_df = df[df["product_id"].astype(str).isin(peer_ids)].copy()
        summary_rows.append({
            "product_id": product_ids[i],
            "peer_product_ids": "|".join(peer_ids),
            "peer_names": " | ".join(peer_names),
            "peer_avg_price": peer_df["price"].mean(),
            "peer_avg_rating": peer_df["rating"].mean(),
            "peer_avg_review_count": peer_df["review_count"].mean(),
            "peer_avg_image_count": peer_df["number_of_images"].mean(),
            "peer_avg_description_length": peer_df["description_length_words"].mean(),
            "peer_avg_conversion": peer_df["conversion_rate"].mean(),
            "top_similarity_score": sims[0][1] if sims else np.nan,
            "top_peer_product_id": peer_ids[0] if peer_ids else np.nan,
            "top_peer_name": peer_names[0] if peer_names else np.nan,
            "top_peer_image_url": peer_df.iloc[0]["image_url"] if len(peer_df) else np.nan,
        })
    return pd.DataFrame(peer_rows), pd.DataFrame(summary_rows)


def add_weakness_analysis(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["price_high_flag"] = (out["price"] > (out["cluster_median_price"] * (1 + PRICE_GAP_TH))).astype(int)
    out["weak_brand_flag"] = (out["brand_strength"] < (out["cluster_avg_brand_strength"] * (1 - BRAND_GAP_TH))).astype(int)
    out["category_mismatch_flag"] = (out["category"] != out["cluster_dominant_category"]).astype(int)
    out["low_rating_flag"] = (out["rating"] < (out["cluster_avg_rating"] - RATING_GAP_TH)).astype(int)
    out["low_visual_support_flag"] = (out["number_of_images"] < (out["cluster_median_images"] * IMG_GAP_RATIO)).astype(int)
    out["short_description_flag"] = (out["description_length_words"] < (out["cluster_median_desc_words"] * DESC_GAP_RATIO)).astype(int)
    median_reviews = out["cluster_median_review_count"].replace(0, 1)
    out["low_review_trust_flag"] = (out["review_count"] < (median_reviews * REVIEW_GAP_RATIO)).astype(int)
    median_age = out["cluster_median_product_age"].replace(0, 1)
    out["too_new_product_flag"] = (out["product_age_days"] < (median_age * NEWNESS_RATIO)).astype(int)

    def collect_reason_codes(row: pd.Series) -> list[str]:
        reasons = []
        if row["price_high_flag"] == 1:
            reasons.append("price_high")
        if row["weak_brand_flag"] == 1:
            reasons.append("weak_brand")
        if row["category_mismatch_flag"] == 1:
            reasons.append("category_mismatch")
        if row["low_rating_flag"] == 1:
            reasons.append("low_rating")
        if row["low_visual_support_flag"] == 1:
            reasons.append("low_visual_support")
        if row["short_description_flag"] == 1:
            reasons.append("short_description")
        if row["low_review_trust_flag"] == 1:
            reasons.append("low_review_trust")
        if row["too_new_product_flag"] == 1:
            reasons.append("too_new_product")
        if not reasons:
            reasons = ["no_clear_issue"]
        return reasons

    out["weakness_reason_codes"] = out.apply(collect_reason_codes, axis=1)
    out["weakness_reason_text_ar"] = out["weakness_reason_codes"].apply(make_arabic_reason_text)
    out["weakness_reason_count"] = out["weakness_reason_codes"].apply(len)

    out["price_vs_cluster_avg_pct"] = np.where(
        out["cluster_avg_price"] > 0,
        ((out["price"] - out["cluster_avg_price"]) / out["cluster_avg_price"]) * 100,
        0,
    )
    out["rating_gap_vs_cluster"] = out["rating"] - out["cluster_avg_rating"]
    out["images_gap_vs_cluster"] = out["number_of_images"] - out["cluster_avg_images"]
    out["desc_words_gap_vs_cluster"] = out["description_length_words"] - out["cluster_avg_desc_words"]
    out["review_count_gap_vs_cluster"] = out["review_count"] - out["cluster_avg_review_count"]
    out["brand_strength_gap_vs_cluster"] = out["brand_strength"] - out["cluster_avg_brand_strength"]

    class_penalty = {"Weak": 2.0, "Moderate": 1.0, "Strong": 0.3, "Unknown": 1.0}
    out["class_penalty"] = out["product_class"].map(class_penalty).fillna(1.0)
    out["context_priority_score"] = (
        out["class_penalty"] * 2.0 +
        out["price_high_flag"] * 1.2 +
        out["weak_brand_flag"] * 1.0 +
        out["category_mismatch_flag"] * 1.3 +
        out["low_rating_flag"] * 1.5 +
        out["low_visual_support_flag"] * 1.1 +
        out["short_description_flag"] * 1.1 +
        out["low_review_trust_flag"] * 0.8 -
        out["too_new_product_flag"] * 0.5
    )
    out["cluster_action_priority"] = out.groupby("similarity_cluster")["context_priority_score"].rank(method="dense", ascending=False)

    out["price_gap_flag"] = out["price_high_flag"].astype(bool)
    out["rating_gap_flag"] = out["low_rating_flag"].astype(bool)
    out["review_gap_flag"] = out["low_review_trust_flag"].astype(bool)
    out["image_gap_flag"] = out["low_visual_support_flag"].astype(bool)
    out["content_gap_flag"] = out["short_description_flag"].astype(bool)
    out["new_product_flag"] = out["too_new_product_flag"].astype(bool)
    out["category_context_flag"] = (~out["category_mismatch_flag"].astype(bool)).astype(bool)
    out["contextual_risk_score"] = out["context_priority_score"].round(2)

    primary = []
    secondary = []
    for row in out.itertuples(index=False):
        dims = []
        if row.price_high_flag == 1:
            dims.append("pricing")
        if row.low_rating_flag == 1 or row.low_review_trust_flag == 1:
            dims.append("trust")
        if row.low_visual_support_flag == 1 or row.short_description_flag == 1:
            dims.append("content")
        if row.too_new_product_flag == 1:
            dims.append("newness")
        if row.category_mismatch_flag == 1 and not dims:
            dims.append("context")
        primary.append(dims[0] if dims else "none")
        secondary.append(dims[1] if len(dims) > 1 else "none")
    out["context_primary_gap"] = primary
    out["context_secondary_gap"] = secondary
    out["contextual_weakness_reason"] = out["weakness_reason_text_ar"]
    return out


def build_scatter_data(df: pd.DataFrame, peer_rows: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for product_id in df["product_id"].astype(str).tolist():
        selected = df[df["product_id"].astype(str) == product_id].iloc[0]
        rows.append({
            "selected_product_id": product_id,
            "plot_product_id": product_id,
            "plot_product_name": selected["display_name"],
            "is_selected_product": True,
            "price": selected["price"],
            "purchase_conversion_rate": selected.get("conversion_rate", 0),
            "rating": selected.get("rating", 0),
            "category": selected.get("category", ""),
            "peer_group": "selected",
        })
        subset = peer_rows[peer_rows["product_id"].astype(str) == product_id].copy()
        for _, peer in subset.iterrows():
            peer_product = df[df["product_id"].astype(str) == str(peer["peer_product_id"])]
            if peer_product.empty:
                continue
            p = peer_product.iloc[0]
            rows.append({
                "selected_product_id": product_id,
                "plot_product_id": str(p["product_id"]),
                "plot_product_name": p["display_name"],
                "is_selected_product": False,
                "price": p["price"],
                "purchase_conversion_rate": p.get("conversion_rate", 0),
                "rating": p.get("rating", 0),
                "category": p.get("category", ""),
                "peer_group": "peer",
            })
    return pd.DataFrame(rows)


def run_layer2(layer0_dir: Path, layer1_dir: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    setup_logging()
    ensure_dir(output_dir)
    LOGGER.info("Starting Layer 2")

    df = load_layer_inputs(layer0_dir, layer1_dir)
    df = prepare_columns(df)
    df, _brand = compute_brand_strength(df)
    X = build_feature_matrix(df)
    cosine_sim = build_cosine_similarity(X)
    df = cluster_products(df, X)
    profiles = build_cluster_profiles(df)
    df = df.merge(profiles, on="similarity_cluster", how="left")
    peer_rows, peer_summary = extract_top_peers(df, cosine_sim)
    df = add_weakness_analysis(df)
    peer_product_file = df.merge(peer_summary, on="product_id", how="left")

    # UI-friendly names
    peer_product_file["name"] = peer_product_file["display_name"]

    # Sort like notebook
    class_order_map = {"Weak": 0, "Moderate": 1, "Strong": 2, "Unknown": 3}
    peer_product_file["product_class_order"] = peer_product_file["product_class"].map(class_order_map).fillna(99)
    peer_product_file = peer_product_file.sort_values(
        by=["product_class_order", "cluster_action_priority", "context_priority_score", "similarity_cluster", "product_id"],
        ascending=[True, True, False, True, True],
    ).drop(columns=["product_class_order"], errors="ignore").reset_index(drop=True)

    scatter = build_scatter_data(peer_product_file, peer_rows)

    safe_write_csv(peer_product_file, output_dir / config.LAYER2_PEERS_FILE)
    safe_write_csv(peer_rows, output_dir / config.LAYER2_SIMILARITY_FILE)
    safe_write_csv(profiles, output_dir / config.LAYER2_CLUSTERS_FILE)
    safe_write_csv(scatter, output_dir / config.LAYER2_SCATTER_FILE)
    save_json(
        {
            "products_evaluated": int(len(peer_product_file)),
            "cluster_count": int(peer_product_file["similarity_cluster"].nunique()) if not peer_product_file.empty else 0,
            "weak_products": int((peer_product_file["product_class"] == "Weak").sum()) if "product_class" in peer_product_file else 0,
            "output_style": "notebook_aligned",
        },
        output_dir / config.LAYER2_SUMMARY_FILE,
    )
    LOGGER.info("Layer 2 finished successfully")
    return {
        "product_peers": peer_product_file,
        "similarity": peer_rows,
        "cluster_profiles": profiles,
        "scatter": scatter,
    }
