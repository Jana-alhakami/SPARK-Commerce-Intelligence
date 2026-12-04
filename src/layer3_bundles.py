"""Layer 3: notebook-aligned multi-signal association mining with UI-ready bundle outputs."""

from __future__ import annotations

import logging
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

import config
from src.utils import ensure_dir, filter_df_by_date_range, safe_read_csv, safe_write_csv, save_json, setup_logging

LOGGER = logging.getLogger("spark.layer3")

NON_CANCELLED_STATUSES = {"completed", "paid", "delivered", "shipped", "processing", "success", "fulfilled"}
EVENT_WEIGHTS = {"purchase": 3, "cart": 2, "view": 1}
WEIGHT_THRESHOLD = 1
NOTEBOOK_MIN_SUPPORT = 0.005
NOTEBOOK_MIN_CONFIDENCE = 0.10
NOTEBOOK_MIN_LIFT = 1.5

BUNDLE_COLUMNS = [
    "antecedent_product_id",
    "antecedent_product_name",
    "antecedent_image_url",
    "consequent_product_id",
    "consequent_product_name",
    "consequent_image_url",
    "support",
    "confidence",
    "lift",
    "co_occurrence_count",
    "basket_source",
    "bundle_score",
    "bundle_type",
    "bundle_reason",
    "bundle_business_explanation",
    "antecedent_product_class",
    "consequent_product_class",
    "antecedent_category",
    "consequent_category",
]


def load_layer_inputs(layer0_dir: Path, layer1_dir: Path, layer2_dir: Path) -> dict[str, pd.DataFrame]:
    outputs = {
        "orders": safe_read_csv(layer0_dir / config.LAYER0_ORDERS_FILE, required=True),
        "order_items": safe_read_csv(layer0_dir / config.LAYER0_ORDER_ITEMS_FILE, required=True),
        "events": safe_read_csv(layer0_dir / config.LAYER0_EVENTS_FILE, required=True),
        "products": safe_read_csv(layer0_dir / config.LAYER0_PRODUCT_MASTER_FILE, required=True),
        "diagnostics": safe_read_csv(layer1_dir / config.LAYER1_DIAGNOSTICS_FILE, required=True),
        "peers": safe_read_csv(layer2_dir / config.LAYER2_PEERS_FILE, required=False),
    }
    for df in outputs.values():
        for col in ["product_id", "order_id", "user_id", "session_id", "user_session"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
    return outputs


def filter_inputs_by_analysis_window(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    events: pd.DataFrame,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    filtered_orders = filter_df_by_date_range(orders, "order_date", start_date, end_date)
    filtered_items = order_items[order_items["order_id"].isin(filtered_orders["order_id"])] if not filtered_orders.empty else order_items.iloc[0:0].copy()
    filtered_events = filter_df_by_date_range(events, "event_time", start_date, end_date)
    return filtered_orders, filtered_items, filtered_events


def build_transaction_baskets(order_items: pd.DataFrame, orders: pd.DataFrame) -> list[list[str]]:
    oi = order_items.copy()
    if not orders.empty and "status" in orders.columns:
        valid_orders = orders[orders["status"].astype(str).str.lower().isin(NON_CANCELLED_STATUSES)].copy()
        oi = oi.merge(valid_orders[["order_id"]], on="order_id", how="inner")
    if oi.empty:
        return []
    basket_sizes = oi.groupby("order_id")["product_id"].nunique().reset_index(name="basket_size")
    multi_item_orders = basket_sizes[basket_sizes["basket_size"] >= 2]["order_id"]
    tx_baskets = (
        oi[oi["order_id"].isin(multi_item_orders)]
        .groupby("order_id")["product_id"]
        .apply(lambda x: list(pd.unique(x.astype(str)))[: config.MAX_BASKET_SIZE])
        .tolist()
    )
    return tx_baskets


def build_behavioral_baskets(events: pd.DataFrame) -> list[list[str]]:
    if events.empty:
        return []
    session_col = next((c for c in ["user_session", "session_id", "user_id"] if c in events.columns), None)
    if session_col is None:
        return []

    arabic_map = {
        "مشاهدة": "view", "مشاهده": "view",
        "إضافة للسلة": "cart", "اضافة للسلة": "cart", "اضافه للسله": "cart", "إضافه للسله": "cart",
        "شراء": "purchase",
        "حذف من السلة": "remove_from_cart", "ازالة من السلة": "remove_from_cart", "ازاله من السله": "remove_from_cart",
        "remove_from_cart": "remove_from_cart",
    }

    temp = events.copy()
    temp["event_type_norm"] = (
        temp["event_type"].astype(str).str.lower().str.strip()
        .replace(arabic_map)
        .map(lambda x: x if x in EVENT_WEIGHTS else "view")
    )
    temp["event_weight"] = temp["event_type_norm"].map(EVENT_WEIGHTS)

    session_product_weight = (
        temp.groupby([session_col, "product_id"])["event_weight"]
        .sum()
        .reset_index()
    )
    filtered = session_product_weight[session_product_weight["event_weight"] >= WEIGHT_THRESHOLD].copy()
    if filtered.empty:
        return []
    beh_df = (
        filtered.groupby(session_col)["product_id"]
        .apply(lambda x: list(pd.unique(x.astype(str)))[: config.MAX_BASKET_SIZE])
        .reset_index()
    )
    beh_df = beh_df[beh_df["product_id"].apply(len) >= 2]
    return beh_df["product_id"].tolist()


def run_fpgrowth_on_baskets(all_baskets: list[list[str]]) -> tuple[pd.DataFrame, pd.DataFrame, int, float]:
    total_baskets = len(all_baskets)
    if total_baskets == 0:
        return pd.DataFrame(), pd.DataFrame(), 0, NOTEBOOK_MIN_SUPPORT

    pair_counter = Counter()
    for basket in all_baskets:
        for a, b in combinations(sorted(set(basket)), 2):
            pair_counter[(a, b)] += 1

    min_support = NOTEBOOK_MIN_SUPPORT
    min_support_implied = 2 / total_baskets if total_baskets > 0 else NOTEBOOK_MIN_SUPPORT
    if min_support_implied > min_support:
        min_support = round(min_support_implied, 4)

    te = TransactionEncoder()
    te_array = te.fit_transform(all_baskets)
    te_df = pd.DataFrame(te_array, columns=te.columns_)
    frequent_itemsets = fpgrowth(te_df, min_support=min_support, use_colnames=True, max_len=2)
    if frequent_itemsets.empty:
        return pd.DataFrame(), pd.DataFrame(), total_baskets, min_support

    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=NOTEBOOK_MIN_LIFT)
    rules = rules[(rules["confidence"] >= NOTEBOOK_MIN_CONFIDENCE) & (rules["support"] >= min_support)].copy()
    if rules.empty:
        return pd.DataFrame(), frequent_itemsets, total_baskets, min_support

    rules["bundle_pair"] = rules.apply(lambda row: frozenset([list(row["antecedents"])[0], list(row["consequents"])[0]]), axis=1)
    rules = rules.sort_values(["bundle_pair", "confidence"], ascending=[True, False])
    rules = rules.drop_duplicates(subset=["bundle_pair"], keep="first").drop(columns=["bundle_pair"])
    return rules, frequent_itemsets, total_baskets, min_support


def annotate_rules(
    rules: pd.DataFrame,
    total_baskets: int,
    products: pd.DataFrame,
    diagnostics: pd.DataFrame,
    peers: pd.DataFrame,
) -> pd.DataFrame:
    if rules.empty:
        return pd.DataFrame(columns=BUNDLE_COLUMNS)

    out = rules.copy()
    out["antecedent_product_id"] = out["antecedents"].apply(lambda x: str(list(x)[0]))
    out["consequent_product_id"] = out["consequents"].apply(lambda x: str(list(x)[0]))
    out["co_occurrence_count"] = (out["support"] * total_baskets).round().astype(int)

    pm = products[[c for c in ["product_id", "display_name", "category", "image_url"] if c in products.columns]].copy()
    if "display_name" not in pm.columns and "name" in products.columns:
        pm["display_name"] = products["name"]
    diag = diagnostics[[c for c in ["product_id", "product_class"] if c in diagnostics.columns]].copy()
    peer_cluster = peers[[c for c in ["product_id", "similarity_cluster"] if c in peers.columns]].copy() if not peers.empty else pd.DataFrame(columns=["product_id", "similarity_cluster"])

    out = out.merge(pm.add_prefix("a_"), left_on="antecedent_product_id", right_on="a_product_id", how="left").drop(columns=["a_product_id"], errors="ignore")
    out = out.merge(pm.add_prefix("b_"), left_on="consequent_product_id", right_on="b_product_id", how="left").drop(columns=["b_product_id"], errors="ignore")
    out = out.merge(diag.rename(columns={"product_id": "antecedent_product_id", "product_class": "antecedent_product_class"}), on="antecedent_product_id", how="left")
    out = out.merge(diag.rename(columns={"product_id": "consequent_product_id", "product_class": "consequent_product_class"}), on="consequent_product_id", how="left")
    out = out.merge(peer_cluster.rename(columns={"product_id": "antecedent_product_id", "similarity_cluster": "cluster_a"}), on="antecedent_product_id", how="left")
    out = out.merge(peer_cluster.rename(columns={"product_id": "consequent_product_id", "similarity_cluster": "cluster_b"}), on="consequent_product_id", how="left")

    def classify_bundle(row: pd.Series) -> str:
        if pd.notna(row.get("a_category")) and row.get("a_category") == row.get("b_category"):
            return "Substitute"
        return "Complement"

    out["bundle_type"] = out.apply(classify_bundle, axis=1)
    out["jaccard"] = out.apply(
        lambda r: r["support"] / ((r["antecedent support"] + r["consequent support"] - r["support"]) if (r["antecedent support"] + r["consequent support"] - r["support"]) > 0 else 1e-6),
        axis=1,
    )
    cat_compat = out.apply(
        lambda r: 1.0 if pd.notna(r.get("a_category")) and r.get("a_category") == r.get("b_category") else 0.5 if pd.notna(r.get("a_category")) else 0.0,
        axis=1,
    )
    lift_norm = (out["lift"] / out["lift"].max()).clip(upper=1.0) if out["lift"].max() else 0
    out["bundle_score"] = (
        0.35 * lift_norm +
        0.30 * out["confidence"] +
        0.20 * out["jaccard"] +
        0.15 * cat_compat
    ).round(4) * 100

    out["basket_source"] = np.where(out.get("cluster_a").notna() & out.get("cluster_b").notna(), "fused", "transaction")
    out["bundle_reason"] = np.where(
        out["bundle_type"] == "Substitute",
        "يظهر المنتجان معًا ضمن نفس الفئة وغالبًا يقارنهما العملاء.",
        "يتكرر ظهور المنتجين معًا، ما يشير إلى فرصة ربط أو زيادة قيمة السلة.",
    )
    out["bundle_business_explanation"] = np.where(
        out["bundle_type"] == "Substitute",
        "هذه إشارة مقارنة بين بدائل متقاربة، ويمكن استخدامها لتحسين العرض أو التوجيه داخل الصفحة.",
        "هذه فرصة عملية لاقتراح منتج مكمل ورفع متوسط قيمة السلة.",
    )

    out = out.rename(columns={
        "a_display_name": "antecedent_product_name",
        "a_image_url": "antecedent_image_url",
        "b_display_name": "consequent_product_name",
        "b_image_url": "consequent_image_url",
        "a_category": "antecedent_category",
        "b_category": "consequent_category",
    })
    for col in ["antecedent_product_name", "consequent_product_name"]:
        out[col] = out[col].fillna(out[col.replace("_product_name", "_product_id")])

    return out[BUNDLE_COLUMNS].sort_values(["bundle_score", "lift", "confidence"], ascending=[False, False, False]).reset_index(drop=True)


def build_product_bundle_opportunities(bundle_candidates: pd.DataFrame) -> pd.DataFrame:
    if bundle_candidates.empty:
        return pd.DataFrame(columns=[
            "product_id", "product_name", "bundle_partner_product_id", "bundle_partner_name", "bundle_partner_image_url",
            "bundle_source", "bundle_type", "support", "confidence", "lift", "bundle_score", "bundle_reason",
            "bundle_business_explanation", "bundle_rank",
        ])
    opportunities = bundle_candidates.rename(columns={
        "antecedent_product_id": "product_id",
        "antecedent_product_name": "product_name",
        "consequent_product_id": "bundle_partner_product_id",
        "consequent_product_name": "bundle_partner_name",
        "consequent_image_url": "bundle_partner_image_url",
        "basket_source": "bundle_source",
    }).copy()
    opportunities["bundle_rank"] = opportunities.groupby("product_id")["bundle_score"].rank(method="first", ascending=False)
    opportunities = opportunities[opportunities["bundle_rank"] <= config.TOP_BUNDLE_OPPORTUNITIES_PER_PRODUCT].copy()
    return opportunities[[
        "product_id", "product_name", "bundle_partner_product_id", "bundle_partner_name", "bundle_partner_image_url",
        "bundle_source", "bundle_type", "support", "confidence", "lift", "bundle_score", "bundle_reason",
        "bundle_business_explanation", "bundle_rank",
    ]].sort_values(["product_id", "bundle_rank"]).reset_index(drop=True)


def build_network_outputs(bundle_opportunities: pd.DataFrame, products: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if bundle_opportunities.empty:
        return (
            pd.DataFrame(columns=["node_id", "label", "category", "image_url"]),
            pd.DataFrame(columns=["source", "target", "weight", "lift", "confidence", "edge_type"]),
        )
    node_ids = set(bundle_opportunities["product_id"].astype(str)).union(set(bundle_opportunities["bundle_partner_product_id"].astype(str)))
    nodes = products[products["product_id"].astype(str).isin(node_ids)][["product_id", "display_name", "category", "image_url"]].drop_duplicates().rename(columns={"product_id": "node_id", "display_name": "label"})
    edges = bundle_opportunities.rename(columns={"product_id": "source", "bundle_partner_product_id": "target", "bundle_score": "weight", "bundle_type": "edge_type"})[["source", "target", "weight", "lift", "confidence", "edge_type"]].drop_duplicates()
    return nodes.reset_index(drop=True), edges.reset_index(drop=True)


def run_layer3(
    layer0_dir: Path,
    layer1_dir: Path,
    layer2_dir: Path,
    output_dir: Path,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    setup_logging()
    ensure_dir(output_dir)
    LOGGER.info("Starting Layer 3")

    inputs = load_layer_inputs(layer0_dir, layer1_dir, layer2_dir)
    orders, order_items, events = filter_inputs_by_analysis_window(inputs["orders"], inputs["order_items"], inputs["events"], start_date, end_date)

    tx_baskets = build_transaction_baskets(order_items, orders)
    beh_baskets = build_behavioral_baskets(events)
    all_baskets = tx_baskets + beh_baskets

    rules, itemsets, total_baskets, min_support_used = run_fpgrowth_on_baskets(all_baskets)
    bundle_candidates = annotate_rules(rules, total_baskets, inputs["products"], inputs["diagnostics"], inputs["peers"])
    opportunities = build_product_bundle_opportunities(bundle_candidates)
    nodes, edges = build_network_outputs(opportunities, inputs["products"])

    safe_write_csv(bundle_candidates, output_dir / config.LAYER3_BUNDLES_FILE)
    safe_write_csv(opportunities, output_dir / config.LAYER3_OPPORTUNITIES_FILE)
    safe_write_csv(nodes, output_dir / config.LAYER3_NODES_FILE)
    safe_write_csv(edges, output_dir / config.LAYER3_EDGES_FILE)
    save_json(
        {
            "analysis_start_date": str(start_date.date()) if start_date is not None else None,
            "analysis_end_date": str(end_date.date()) if end_date is not None else None,
            "transaction_baskets": int(len(tx_baskets)),
            "behavior_baskets": int(len(beh_baskets)),
            "fused_baskets": int(len(all_baskets)),
            "bundle_candidates": int(len(bundle_candidates)),
            "products_with_opportunities": int(opportunities["product_id"].nunique()) if not opportunities.empty else 0,
            "min_support_used": min_support_used,
        },
        output_dir / config.LAYER3_SUMMARY_FILE,
    )
    LOGGER.info("Layer 3 finished successfully")
    return {
        "bundle_candidates": bundle_candidates,
        "product_bundle_opportunities": opportunities,
        "bundle_network_nodes": nodes,
        "bundle_network_edges": edges,
    }
