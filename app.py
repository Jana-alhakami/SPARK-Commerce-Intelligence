from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import config
from src.layer0_data_processing import run_layer0
from src.layer1_diagnostics import run_layer1
from src.layer2_similarity import run_layer2
from src.layer3_bundles import run_layer3
from src.layer4_decision_engine import run_layer4, simulate_price_scenario
from src.layer5_genai_explainer import generate_one_explanation
from src.utils import ensure_dir, load_json, save_json, setup_logging

# -----------------------------------------------------------------------------
# App configuration
# -----------------------------------------------------------------------------
load_dotenv()
setup_logging()

st.set_page_config(
    page_title="SPARK",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700;800&display=swap');

        html, body, [class*="css"], [data-testid="stAppViewContainer"] {
            font-family: 'Tajawal', sans-serif !important;
            direction: rtl;
        }

        :root {
            --brand: #17b9a6;
            --brand-dark: #0f5f59;
            --brand-soft: #eefaf7;
            --text: #163833;
            --muted: #6c8c87;
            --border: #d8efea;
            --danger-bg: #fff1f1;
            --danger-tx: #b42318;
            --warn-bg: #fff7ea;
            --warn-tx: #b86212;
            --ok-bg: #eefaf0;
            --ok-tx: #15803d;
            --neutral-bg: #f6f8f9;
            --neutral-tx: #667085;
        }

        .stApp { background: linear-gradient(180deg, #f6fbfa 0%, #ffffff 100%); }
        .block-container { max-width: 1380px; padding-top: 1rem !important; padding-bottom: 3rem !important; }
        #MainMenu, footer, header, .stDeployButton { visibility: hidden; }

        .shell {
            background: rgba(255,255,255,0.97);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: 0 18px 42px rgba(10, 92, 86, 0.08);
            padding: 14px 18px;
            margin-bottom: 1rem;
        }

        .brand-wrap { display:flex; align-items:center; gap:14px; }
        .brand-icon {
            width: 48px; height: 48px; border-radius: 16px;
            background: linear-gradient(135deg, #14b8a6, #23d4bf);
            display:flex; align-items:center; justify-content:center;
            color:white; font-size:24px; font-weight:800;
            box-shadow: 0 12px 28px rgba(23,185,166,.25);
        }
        .brand-title { color: var(--text); font-size: 24px; font-weight: 800; margin-bottom: 3px; }
        .brand-sub { color: var(--muted); font-size: 13px; }
        .top-pill {
            display:inline-block; background: linear-gradient(135deg, #0f766e, #14b8a6);
            color:white; padding:6px 12px; border-radius:999px; font-size:12px; font-weight:700;
        }

        .hero {
            position: relative;
            overflow: hidden;
            border-radius: 34px;
            padding: 42px 42px 38px;
            min-height: 370px;
            color: white;
            background:
              radial-gradient(circle at 15% 20%, rgba(255,255,255,.10), transparent 30%),
              radial-gradient(circle at 80% 18%, rgba(255,255,255,.10), transparent 18%),
              radial-gradient(circle at 75% 78%, rgba(255,255,255,.10), transparent 16%),
              linear-gradient(135deg, #43d6c6 0%, #29ccb8 45%, #18b8a8 100%);
            box-shadow: 0 26px 56px rgba(20, 184, 166, 0.24);
            border: 1px solid rgba(255,255,255,.22);
        }
        .hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
              linear-gradient(rgba(255,255,255,.08) 1px, transparent 1px),
              linear-gradient(90deg, rgba(255,255,255,.08) 1px, transparent 1px);
            background-size: 110px 110px;
            opacity: .35;
            pointer-events: none;
        }
        .hero-tag {
            display:inline-flex; align-items:center; gap:8px;
            background: rgba(255,255,255,.14);
            border: 1px solid rgba(255,255,255,.18);
            border-radius: 999px; padding: 7px 14px;
            font-size: 12px; font-weight: 700;
        }
        .hero h1 { font-size: 52px; line-height: 1.25; margin: 18px 0 14px; font-weight: 800; }
        .hero p { font-size: 17px; line-height: 1.95; max-width: 740px; opacity: .96; margin: 0; }
        .hero-foot { font-size: 15px; font-weight: 700; margin-top: 26px; opacity: .95; }

        .card, .metric-card, .product-row, .soft-panel, .action-box {
            background: rgba(255,255,255,.98);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: 0 14px 34px rgba(11, 100, 91, 0.06);
        }
        .card { padding: 24px; }
        .soft-panel { padding: 20px; }
        .section-title { color: var(--text); font-size: 24px; font-weight: 800; margin-bottom: .4rem; }
        .section-sub { color: var(--muted); font-size: 14px; margin-bottom: 1rem; line-height: 1.9; }
        .metric-card { padding: 18px; min-height: 120px; }
        .metric-label { color: var(--muted); font-size: 13px; font-weight: 600; margin-bottom: 10px; }
        .metric-value { color: var(--text); font-size: 31px; font-weight: 800; line-height: 1.15; }
        .metric-note { color: #0f766e; font-size: 12px; font-weight: 600; margin-top: 10px; }
        .journey-card { padding: 24px 22px; min-height: 232px; position: relative; overflow: hidden; }
        .journey-step {
            position:absolute; top: 14px; left: 16px; font-size: 56px; color: #e9f7f4; font-weight: 800;
        }
        .journey-icon {
            width: 58px; height: 58px; border-radius: 18px; background: #edf9f6; color: #0f766e;
            display:flex; align-items:center; justify-content:center; font-size: 28px; margin-bottom: 22px;
        }
        .journey-title { color: var(--text); font-size: 26px; font-weight: 800; margin-bottom: 12px; }
        .journey-text { color: var(--muted); font-size: 15px; line-height: 1.9; }
        .journey-link { color: #10b8a4; font-size: 14px; font-weight: 700; margin-top: 18px; }

        .summary-chip, .filter-chip, .state-pill {
            display:inline-flex; align-items:center; gap:6px; padding: 6px 12px; border-radius: 999px;
            font-size: 12px; font-weight: 700; border: 1px solid transparent;
        }
        .summary-chip { background: #edf9f6; color: #0f766e; border-color: var(--border); }
        .state-urgent { background: var(--danger-bg); color: var(--danger-tx); border-color: #fecaca; }
        .state-improve { background: var(--warn-bg); color: var(--warn-tx); border-color: #fed7aa; }
        .state-good { background: var(--ok-bg); color: var(--ok-tx); border-color: #bbf7d0; }
        .state-info { background: var(--neutral-bg); color: var(--neutral-tx); border-color: #e4e7ec; }

        .product-row { padding: 18px; margin-bottom: 10px; }
        .prod-name { color: var(--text); font-size: 19px; font-weight: 800; margin-bottom: 8px; }
        .prod-meta { color: var(--muted); font-size: 13px; }
        .prod-tagline { color: #0f766e; font-size: 13px; font-weight: 600; margin-top: 6px; }

        .detail-header {
            background: linear-gradient(135deg, #f8fffd, #ffffff);
            border: 1px solid var(--border); border-radius: 28px;
            padding: 26px; box-shadow: 0 16px 38px rgba(11,100,91,.07);
            margin-bottom: 1rem;
        }
        .detail-title { color: var(--text); font-size: 31px; font-weight: 800; margin-bottom: 10px; }
        .detail-meta { color: var(--muted); font-size: 14px; }
        .detail-why { color: #194b45; font-size: 14px; margin-top: 10px; }
        .evidence-box, .decision-box {
            background: white; border: 1px solid var(--border); border-radius: 22px; padding: 18px;
        }
        .evidence-label { color: #0f766e; font-size: 12px; font-weight: 700; margin-bottom: 8px; }
        .evidence-text { color: var(--text); font-size: 15px; font-weight: 700; line-height: 1.8; }
        .decision-box {
            background: linear-gradient(180deg, #f7fffd 0%, #ffffff 100%);
        }
        .decision-title { color: var(--text); font-size: 20px; font-weight: 800; margin-bottom: 10px; }
        .decision-text { color: #244641; font-size: 15px; line-height: 1.95; }

        .chart-shell {
            background: white; border: 1px solid var(--border); border-radius: 24px; padding: 16px;
            box-shadow: 0 10px 26px rgba(11,100,91,.05);
        }
        .chart-title { color: var(--text); font-size: 18px; font-weight: 800; margin-bottom: 10px; }
        .chart-sub { color: var(--muted); font-size: 13px; margin-bottom: 8px; }

        .stButton > button, .stDownloadButton > button {
            border-radius: 16px !important; min-height: 46px !important; font-weight: 700 !important;
            border: 1px solid var(--border) !important;
        }
        .stButton > button[kind="primary"] {
            background: white !important; color: #0f766e !important; border: 1px solid rgba(255,255,255,.28) !important;
            box-shadow: 0 12px 26px rgba(0,0,0,.05);
        }
        div[data-testid="metric-container"] {
            background: white !important; border: 1px solid var(--border) !important; border-radius: 18px !important;
            padding: 14px !important; box-shadow: 0 8px 24px rgba(15,118,110,0.05) !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px; background: #f7fbfa; border-radius: 18px; padding: 6px; border: 1px solid var(--border);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 12px !important; height: 48px; padding: 0 16px; font-weight: 700; color: var(--muted);
        }
        .stTabs [aria-selected="true"] {
            background: white !important; color: #0f766e !important; box-shadow: 0 6px 14px rgba(15,118,110,0.08);
        }
        .stDateInput label, .stSelectbox label, .stTextInput label, .stNumberInput label {
            font-weight: 700 !important; color: var(--text) !important;
        }
        .small-note { color: var(--muted); font-size: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
def init_session_state() -> None:
    today = date.today()
    default_start = today - timedelta(days=30)

    st.session_state.setdefault("page", "home")
    st.session_state.setdefault("selected_product_id", None)
    st.session_state.setdefault("preset_label", "آخر 30 يوم")
    st.session_state.setdefault("analysis_start", default_start)
    st.session_state.setdefault("analysis_end", today)
    st.session_state.setdefault("date_start_input", default_start)
    st.session_state.setdefault("date_end_input", today)
    st.session_state.setdefault("data_refresh_key", datetime.now().isoformat())


init_session_state()


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def safe_text(value: Any, fallback: str = "—") -> str:
    if value is None:
        return fallback
    if isinstance(value, float) and pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text else fallback


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return float(value)
    except Exception:
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return default
        return int(round(float(value)))
    except Exception:
        return default


def fmt_number(value: Any) -> str:
    return f"{to_int(value):,}"


def fmt_currency(value: Any) -> str:
    return f"{to_float(value):,.0f} ر.س"


def fmt_pct(value: Any) -> str:
    v = to_float(value)
    if v <= 1.5:
        v *= 100
    return f"{v:.1f}%"


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def apply_preset(days: int, label: str) -> None:
    today = date.today()
    start = today - timedelta(days=days)
    st.session_state.analysis_start = start
    st.session_state.analysis_end = today
    st.session_state.date_start_input = start
    st.session_state.date_end_input = today
    st.session_state.preset_label = label


def sync_dates_from_inputs() -> None:
    start = st.session_state.get("date_start_input")
    end = st.session_state.get("date_end_input")
    if start and end:
        st.session_state.analysis_start = start
        st.session_state.analysis_end = end
        st.session_state.preset_label = "فترة مخصصة"


def status_bucket(row: pd.Series) -> tuple[str, str]:
    confidence = safe_text(row.get("confidence_level"))
    perf = safe_text(row.get("performance_status"))
    sub = safe_text(row.get("performance_substatus"))

    if confidence == "Low" and perf.startswith("Weak"):
        return "يحتاج تحسين", "state-urgent"
    if confidence == "Low" and perf.startswith("Moderate"):
        return "فرصة تحسين", "state-improve"
    if perf.startswith("Weak"):
        if safe_text(sub) not in {"—", "none", "None"}:
            return f"يحتاج تحسين • {sub}", "state-urgent"
        return "يحتاج تحسين", "state-urgent"
    if perf.startswith("Moderate"):
        if safe_text(sub) not in {"—", "none", "None"}:
            return f"فرصة تحسين • {sub}", "state-improve"
        return "فرصة تحسين", "state-improve"
    if perf.startswith("Strong"):
        return "أداء جيد", "state-good"
    return "يحتاج مراجعة", "state-info"


def root_cause_label(value: Any) -> str:
    mapping = {
        "pricing": "السعر",
        "content": "المحتوى",
        "trust": "الثقة",
        "visibility": "الظهور",
        "conversion_friction": "إكمال الشراء",
        "insufficient_data": "مؤشرات أولية",
        "mixed_context": "عوامل متعددة",
    }
    return mapping.get(str(value), safe_text(value))


def human_reason_short(row: pd.Series) -> str:
    sub = safe_text(row.get("performance_substatus"))
    root = root_cause_label(row.get("root_cause"))
    if sub != "—":
        return sub
    return root


def pill_html(text: str, css_class: str) -> str:
    return f"<span class='state-pill {css_class}'>{text}</span>"


def find_product_row(df: pd.DataFrame, product_id: int) -> pd.Series | None:
    if df.empty or "product_id" not in df.columns:
        return None
    rows = df[df["product_id"] == product_id]
    if rows.empty:
        return None
    return rows.iloc[0]


@st.cache_data(show_spinner=False)
def load_app_data(refresh_key: str) -> dict[str, Any]:
    base = config.OUTPUT_DIR
    layer1 = config.LAYER1_DIR
    layer2 = config.LAYER2_DIR
    layer3 = config.LAYER3_DIR
    layer4 = config.LAYER4_DIR
    layer5 = config.LAYER5_DIR

    payload = {
        "run_context": load_json(base / config.RUN_CONTEXT_FILE),
        "kpis": load_json(layer1 / config.LAYER1_KPI_SUMMARY_FILE),
        "overview": load_json(layer4 / config.LAYER4_OVERVIEW_FILE),
        "diagnostics": read_csv_if_exists(layer1 / config.LAYER1_DIAGNOSTICS_FILE),
        "matrix": read_csv_if_exists(layer1 / config.LAYER1_MATRIX_FILE),
        "peers": read_csv_if_exists(layer2 / config.LAYER2_PEERS_FILE),
        "scatter": read_csv_if_exists(layer2 / config.LAYER2_SCATTER_FILE),
        "bundle_opportunities": read_csv_if_exists(layer3 / config.LAYER3_OPPORTUNITIES_FILE),
        "recommendations": read_csv_if_exists(layer4 / config.LAYER4_RECOMMENDATIONS_FILE),
        "detail_view": read_csv_if_exists(layer4 / config.LAYER4_DETAIL_VIEW_FILE),
        "high_priority": read_csv_if_exists(layer4 / config.LAYER4_HIGH_PRIORITY_FILE),
        "genai_output": read_csv_if_exists(layer5 / config.LAYER5_RECOMMENDATIONS_FILE),
    }
    return payload


def run_pipeline_from_ui(start_date: date, end_date: date, preset_label: str | None = None) -> tuple[bool, str]:
    if start_date is None or end_date is None:
        return False, "يرجى تحديد تاريخ البداية والنهاية."
    if start_date > end_date:
        return False, "تاريخ البداية يجب أن يكون قبل تاريخ النهاية."

    try:
        ensure_dir(config.OUTPUT_DIR)
        layer0_dir = ensure_dir(config.LAYER0_DIR)
        layer1_dir = ensure_dir(config.LAYER1_DIR)
        layer2_dir = ensure_dir(config.LAYER2_DIR)
        layer3_dir = ensure_dir(config.LAYER3_DIR)
        layer4_dir = ensure_dir(config.LAYER4_DIR)
        ensure_dir(config.LAYER5_DIR)

        run_layer0(config.DATA_DIR, layer0_dir)
        save_json(
            {
                "analysis_start_date": str(start_date),
                "analysis_end_date": str(end_date),
                "preset_label": preset_label,
                "analysis_days": max((end_date - start_date).days, 0),
            },
            config.OUTPUT_DIR / config.RUN_CONTEXT_FILE,
        )
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        run_layer1(layer0_dir, layer1_dir, start_date=start_ts, end_date=end_ts)
        run_layer2(layer0_dir, layer1_dir, layer2_dir)
        run_layer3(layer0_dir, layer1_dir, layer2_dir, layer3_dir, start_date=start_ts, end_date=end_ts)
        run_layer4(layer1_dir, layer2_dir, layer3_dir, layer4_dir)
        st.cache_data.clear()
        st.session_state.data_refresh_key = datetime.now().isoformat()
        return True, "تم تحديث النتائج بنجاح."
    except Exception as exc:
        return False, f"تعذر تشغيل التحليل: {exc}"


# -----------------------------------------------------------------------------
# Charts
# -----------------------------------------------------------------------------
def build_priority_bar(df: pd.DataFrame) -> go.Figure:
    plot_df = df["priority_tier"].fillna("غير محدد").value_counts().reset_index()
    plot_df.columns = ["priority_tier", "count"]
    fig = px.bar(plot_df, x="priority_tier", y="count", text="count")
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="",
        yaxis_title="",
        font=dict(family="Tajawal, sans-serif"),
    )
    return fig


def build_reason_donut(df: pd.DataFrame) -> go.Figure:
    plot_df = df["root_cause"].fillna("other").map(root_cause_label).value_counts().reset_index()
    plot_df.columns = ["root_cause", "count"]
    fig = px.pie(plot_df, names="root_cause", values="count", hole=0.62)
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Tajawal, sans-serif"),
        legend_title="",
    )
    return fig


def build_funnel_chart(product: pd.Series) -> go.Figure:
    views = max(to_float(product.get("views"), 1), 1)
    carts = max(to_float(product.get("carts"), 0), 0)
    purchases = max(to_float(product.get("purchases"), 0), 0)
    fig = go.Figure(go.Funnel(y=["المشاهدات", "إضافات السلة", "المشتريات"], x=[views, carts, purchases], textinfo="value+percent initial"))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Tajawal, sans-serif"),
    )
    return fig


def build_context_scatter(scatter_df: pd.DataFrame, product_id: int) -> go.Figure | None:
    subset = scatter_df[scatter_df["selected_product_id"] == product_id].copy() if not scatter_df.empty else pd.DataFrame()
    if subset.empty:
        return None
    subset["highlight"] = subset["is_selected_product"].map({True: "المنتج المحدد", False: "منتجات مشابهة"})
    fig = px.scatter(
        subset,
        x="price",
        y="purchase_conversion_rate",
        size="rating" if "rating" in subset.columns else None,
        color="highlight",
        hover_name="plot_product_name",
        hover_data={"category": True, "price": ':.2f', "purchase_conversion_rate": ':.2f'},
    )
    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="السعر",
        yaxis_title="معدل التحويل",
        font=dict(family="Tajawal, sans-serif"),
        legend_title="",
    )
    return fig


def build_bundle_network_chart(opportunities: pd.DataFrame, product_id: int, product_name: str) -> go.Figure | None:
    subset = opportunities[opportunities["product_id"] == product_id].head(5).copy() if not opportunities.empty else pd.DataFrame()
    if subset.empty:
        return None

    fig = go.Figure()
    origin_y = 0.0
    fig.add_trace(go.Scatter(x=[0], y=[origin_y], mode="markers+text", marker=dict(size=28), text=[product_name], textposition="bottom center", showlegend=False))

    for idx, (_, row) in enumerate(subset.iterrows(), start=1):
        y = idx * 1.05
        fig.add_trace(go.Scatter(x=[0, 1], y=[origin_y, y], mode="lines", showlegend=False, hoverinfo="skip"))
        fig.add_trace(
            go.Scatter(
                x=[1], y=[y], mode="markers+text", marker=dict(size=22),
                text=[safe_text(row.get("bundle_partner_name"))], textposition="bottom center", showlegend=False,
            )
        )
        fig.add_annotation(
            x=0.5, y=(origin_y + y) / 2,
            text=f"تكرار قوي • lift {to_float(row.get('lift')):.2f}", showarrow=False, font=dict(size=11),
        )

    fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        font=dict(family="Tajawal, sans-serif"),
    )
    return fig


# -----------------------------------------------------------------------------
# Render blocks
# -----------------------------------------------------------------------------
def render_navbar(run_context: dict[str, Any]) -> None:
    start = safe_text(run_context.get("analysis_start_date"))
    end = safe_text(run_context.get("analysis_end_date"))
    preset = safe_text(run_context.get("preset_label"), fallback="فترة مخصصة")

    c1, c2, c3 = st.columns([4, 3, 2])
    with c1:
        st.markdown(
            """
            <div class="shell">
                <div class="brand-wrap">
                    <div class="brand-icon">⌄</div>
                    <div>
                        <div class="brand-title">SPARK Commerce Intelligence</div>
                        <div class="brand-sub">منصة تساعد التاجر على فهم الأداء، اكتشاف فرص النمو، واتخاذ قرار واضح.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="shell" style="text-align:center">
                <div class="top-pill">فترة التحليل</div>
                <div style="font-size:24px;font-weight:800;color:#163833;margin-top:10px">{preset}</div>
                <div class="brand-sub" style="margin-top:8px">من {start} إلى {end}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown('<div class="shell" style="text-align:center">', unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("الرئيسية", use_container_width=True):
                st.session_state.page = "home"
                st.rerun()
        with b2:
            if st.button("اللوحة", use_container_width=True):
                st.session_state.page = "dashboard"
                st.rerun()
        with b3:
            disabled = st.session_state.selected_product_id is None
            if st.button("التفاصيل", use_container_width=True, disabled=disabled):
                st.session_state.page = "details"
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-tag">نظام SPARK • يساعدك على تحسين مبيعات المنتجات</div>
            <h1>حوّل بيانات متجرك إلى قرارات ترفع النمو وتوضح فرص التحسين</h1>
            <p>
                افهم أين يتسرب الاهتمام قبل الشراء، وكيف يظهر منتجك أمام البدائل القريبة،
                وما الذي يمكن تنفيذه الآن لرفع المبيعات أو زيادة متوسط قيمة الطلب.
            </p>
            <div class="hero-foot">التحليل موجه للتاجر وصاحب القرار، وليس لفريق تقني فقط.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_journey_cards() -> None:
    st.markdown('<div class="section-title" style="text-align:center;margin-top:1.6rem">رحلة نمو مبيعاتك</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub" style="text-align:center">خطوات واضحة تبدأ من قراءة الأداء وتنتهي بإجراء يمكن تنفيذه مباشرة.</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    cards = [
        ("01", "📊", "فحص الأداء", "اكشف المنتجات التي تحتاج تدخلًا أو فرصة تحسين واضحة."),
        ("02", "🎯", "الموقع التنافسي", "افهم كيف يقف منتجك أمام البدائل القريبة في السعر والجاذبية."),
        ("03", "🔗", "فرص رفع قيمة السلة", "استفد من المنتجات التي يمكن ربطها لزيادة متوسط الطلب."),
        ("04", "✳️", "قرار مقترح", "احصل على إجراء عملي وملخص واضح يساعدك في التنفيذ."),
    ]
    for col, (step, icon, title, text) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="journey-card card">
                    <div class="journey-step">{step}</div>
                    <div class="journey-icon">{icon}</div>
                    <div class="journey-title">{title}</div>
                    <div class="journey-text">{text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_kpi_cards(kpis: dict[str, Any], recommendations: pd.DataFrame) -> None:
    total_revenue = to_float(recommendations.get("revenue", pd.Series(dtype=float)).sum()) if not recommendations.empty else 0.0
    values = [
        ("إجمالي المشاهدات", fmt_number(kpis.get("total_views", 0)), "حركة التصفح خلال الفترة"),
        ("إضافات السلة", fmt_number(kpis.get("total_carts", 0)), "منتجات جذبت اهتمامًا قبل الشراء"),
        ("إجمالي المبيعات", fmt_number(kpis.get("total_sales", 0)), "عدد المشتريات المرتبطة بالمنتجات"),
        ("معدل التحويل", fmt_pct(kpis.get("overall_conversion", 0)), "من المشاهدة إلى الشراء"),
        ("الإيرادات", fmt_currency(total_revenue), "إجمالي القيمة البيعية ضمن النتائج"),
    ]
    cols = st.columns(len(values))
    for col, (label, value, note) in zip(cols, values):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_product_rows(df: pd.DataFrame) -> None:
    if df.empty:
        st.warning("لا توجد منتجات مطابقة للفلاتر الحالية.")
        return

    for _, row in df.iterrows():
        ui_status, ui_class = status_bucket(row)
        c1, c2, c3, c4 = st.columns([5, 2, 2, 1.3])
        with c1:
            st.markdown(
                f"""
                <div class="product-row">
                    <div class="prod-name">{safe_text(row.get('display_name') or row.get('name'))}</div>
                    <div class="prod-meta">{safe_text(row.get('category'))} • {safe_text(row.get('brand'))}</div>
                    <div class="prod-tagline">السبب الأبرز: {human_reason_short(row)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="product-row" style="text-align:center">
                    <div class="metric-label">السعر</div>
                    <div class="metric-value" style="font-size:24px">{fmt_currency(row.get('price'))}</div>
                    <div class="small-note">التحويل {fmt_pct(row.get('purchase_conversion_rate'))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="product-row" style="text-align:center">
                    <div style="margin-bottom:10px">{pill_html(ui_status, ui_class)}</div>
                    <div style="margin-bottom:10px">{pill_html('أولوية ' + safe_text(row.get('priority_tier')), 'state-info')}</div>
                    <div>{pill_html('ثقة ' + {'High':'مرتفعة','Medium':'متوسطة','Low':'أولية'}.get(safe_text(row.get('confidence_level')), safe_text(row.get('confidence_level'))) , 'state-info')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
            if st.button("عرض التفاصيل", key=f"details_{row['product_id']}", use_container_width=True, type="primary"):
                st.session_state.selected_product_id = int(row["product_id"])
                st.session_state.page = "details"
                st.rerun()


def render_info_box(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="evidence-box">
            <div class="evidence-label">{label}</div>
            <div class="evidence-text">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Pages
# -----------------------------------------------------------------------------
def page_home(data: dict[str, Any]) -> None:
    render_navbar(data.get("run_context", {}))
    render_hero()

    left, right = st.columns([1.02, 0.98])
    with left:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">اختيار فترة التحليل</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">حددي الفترة التي تريدين بناء التوصيات عليها، أو استخدمي اختيارًا سريعًا جاهزًا.</div>', unsafe_allow_html=True)

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            if st.button("آخر 24 ساعة", use_container_width=True):
                apply_preset(1, "آخر 24 ساعة")
                st.rerun()
        with p2:
            if st.button("آخر 7 أيام", use_container_width=True):
                apply_preset(7, "آخر 7 أيام")
                st.rerun()
        with p3:
            if st.button("آخر 30 يوم", use_container_width=True):
                apply_preset(30, "آخر 30 يوم")
                st.rerun()
        with p4:
            if st.button("آخر 90 يوم", use_container_width=True):
                apply_preset(90, "آخر 90 يوم")
                st.rerun()

        st.markdown("<br>", unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        with d1:
            st.date_input("تاريخ البداية", key="date_start_input", on_change=sync_dates_from_inputs)
        with d2:
            st.date_input("تاريخ النهاية", key="date_end_input", on_change=sync_dates_from_inputs)

        period_note = f"الفترة الحالية: من {st.session_state.analysis_start} إلى {st.session_state.analysis_end}"
        st.caption(period_note)

        if st.button("تحديث النتائج من مخرجات SPARK", use_container_width=True, type="primary"):
            with st.spinner("جاري تحديث نتائج التحليل..."):
                ok, message = run_pipeline_from_ui(
                    st.session_state.analysis_start,
                    st.session_state.analysis_end,
                    st.session_state.preset_label,
                )
            if ok:
                st.success(message)
                st.session_state.page = "dashboard"
                st.rerun()
            st.error(message)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        recs = data.get("recommendations", pd.DataFrame())
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">نظرة سريعة</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">هذه الصفحة موجهة للتاجر وصاحب القرار. بعد التحديث ستنتقلين مباشرة إلى لوحة تعرض المنتجات التي تحتاج تدخلًا أو فرصة تحسين.</div>', unsafe_allow_html=True)
        info1, info2 = st.columns(2)
        with info1:
            render_info_box("ماذا ستجدين؟", "حالة كل منتج، أهم سبب للتراجع أو التحسن، وفرص رفع قيمة السلة.")
        with info2:
            render_info_box("كيف تقرئين النتائج؟", "ابدئي بلوحة المنتجات، ثم افتحي أي منتج لمعرفة السبب والإجراء المقترح.")
        if not recs.empty:
            st.markdown(
                f"""
                <div class="soft-panel" style="margin-top:14px">
                    <div class="evidence-label">آخر تشغيل جاهز</div>
                    <div class="evidence-text">{len(recs):,} منتجًا محللًا • {len(data.get('high_priority', pd.DataFrame())):,} ضمن أعلى أولوية</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

    render_journey_cards()


def page_dashboard(data: dict[str, Any]) -> None:
    recommendations = data.get("recommendations", pd.DataFrame())
    run_context = data.get("run_context", {})
    kpis = data.get("kpis", {})

    render_navbar(run_context)
    st.markdown('<div class="section-title">لوحة المنتجات</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">تابعي المنتجات التي تحتاج تدخلًا، وحددي ما الذي يستحق الاهتمام أولًا، ثم افتحي التفاصيل لأي منتج.</div>', unsafe_allow_html=True)

    if recommendations.empty:
        st.warning("لا توجد نتائج حاليًا. ارجعي إلى الرئيسية ثم حددي الفترة واضغطي تحديث النتائج.")
        return

    render_kpi_cards(kpis, recommendations)
    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">أولويات التدخل</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">كم عدد المنتجات التي تحتاج اهتمامًا أعلى أو متابعة عادية.</div>', unsafe_allow_html=True)
        st.plotly_chart(build_priority_bar(recommendations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">أبرز أسباب التحسين المطلوبة</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">ملخص سريع للعوامل التي تتكرر عبر المنتجات.</div>', unsafe_allow_html=True)
        st.plotly_chart(build_reason_donut(recommendations), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">قائمة المنتجات</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">استخدمي الفلاتر لتضييق القائمة حسب الحالة أو الفئة أو العلامة التجارية.</div>', unsafe_allow_html=True)

    df = recommendations.copy()
    temp = df.apply(status_bucket, axis=1, result_type="expand")
    df["ui_status_label"] = temp[0]
    df["ui_status_class"] = temp[1]

    f1, f2, f3, f4 = st.columns([1.3, 1.2, 1.2, 1.5])
    with f1:
        status_filter = st.selectbox("الحالة", ["الكل"] + sorted(df["ui_status_label"].dropna().unique().tolist()))
    with f2:
        category_filter = st.selectbox("الفئة", ["الكل"] + sorted(df["category"].dropna().unique().tolist()))
    with f3:
        brand_filter = st.selectbox("العلامة التجارية", ["الكل"] + sorted(df["brand"].dropna().unique().tolist()))
    with f4:
        search_term = st.text_input("بحث", placeholder="ابحثي باسم المنتج")

    filtered = df.copy()
    if status_filter != "الكل":
        filtered = filtered[filtered["ui_status_label"] == status_filter]
    if category_filter != "الكل":
        filtered = filtered[filtered["category"] == category_filter]
    if brand_filter != "الكل":
        filtered = filtered[filtered["brand"] == brand_filter]
    if search_term:
        pattern = str(search_term).strip()
        filtered = filtered[filtered["display_name"].fillna("").str.contains(pattern, case=False)]

    st.caption(f"عدد المنتجات المطابقة: {len(filtered):,}")
    render_product_rows(filtered.head(60))
    if len(filtered) > 60:
        st.info("يتم عرض أول 60 منتجًا فقط. استخدمي الفلاتر أو البحث لتضييق النتائج.")
    st.markdown('</div>', unsafe_allow_html=True)


def page_details(data: dict[str, Any]) -> None:
    recommendations = data.get("recommendations", pd.DataFrame())
    detail_view = data.get("detail_view", pd.DataFrame())
    peers = data.get("peers", pd.DataFrame())
    scatter = data.get("scatter", pd.DataFrame())
    opportunities = data.get("bundle_opportunities", pd.DataFrame())

    product_id = st.session_state.selected_product_id
    render_navbar(data.get("run_context", {}))

    if product_id is None:
        st.warning("اختاري منتجًا أولًا من لوحة المنتجات.")
        return

    product = find_product_row(detail_view, int(product_id))
    if product is None:
        product = find_product_row(recommendations, int(product_id))
    if product is None:
        st.error("تعذر العثور على بيانات هذا المنتج.")
        return

    ui_status, ui_class = status_bucket(product)
    product_name = safe_text(product.get("display_name") or product.get("name"))
    st.markdown(
        f"""
        <div class="detail-header">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap">
                <div>
                    <div class="top-pill">تفاصيل المنتج</div>
                    <div class="detail-title">{product_name}</div>
                    <div class="detail-meta">{safe_text(product.get('category'))} • {safe_text(product.get('brand'))} • السعر {fmt_currency(product.get('price'))}</div>
                    <div class="detail-why">السبب الأبرز: {human_reason_short(product)} • القرار المقترح مبني على أداء المنتج مقارنة بسياقه القريب.</div>
                </div>
                <div style="text-align:left">
                    <div style="margin-bottom:10px">{pill_html(ui_status, ui_class)}</div>
                    <div style="margin-bottom:10px">{pill_html('أولوية ' + safe_text(product.get('priority_tier')), 'state-info')}</div>
                    <div>{pill_html('ثقة ' + {'High':'مرتفعة','Medium':'متوسطة','Low':'أولية'}.get(safe_text(product.get('confidence_level')), safe_text(product.get('confidence_level'))) , 'state-info')}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(6)
    metric_payload = [
        ("المشاهدات", fmt_number(product.get("views"))),
        ("إضافات السلة", fmt_number(product.get("carts"))),
        ("المشتريات", fmt_number(product.get("purchases"))),
        ("الإيراد", fmt_currency(product.get("revenue"))),
        ("التحويل", fmt_pct(product.get("purchase_conversion_rate"))),
        ("مقارنة بالفئة", fmt_pct(product.get("relative_conversion_vs_category"))),
    ]
    for col, (label, value) in zip(metric_cols, metric_payload):
        with col:
            st.metric(label, value)

    tabs = st.tabs(["ملخص الأداء", "المقارنة مع السوق", "فرص رفع قيمة السلة", "القرار المقترح"])

    with tabs[0]:
        l1, l2 = st.columns([1.2, 1])
        with l1:
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">رحلة المنتج من المشاهدة إلى الشراء</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-sub">يوضح لك أين يتراجع الزخم قبل اكتمال الشراء.</div>', unsafe_allow_html=True)
            st.plotly_chart(build_funnel_chart(product), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with l2:
            st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">ما الذي يحدث؟</div>', unsafe_allow_html=True)
            render_info_box("الخلاصة", safe_text(product.get("diagnostic_reason")))
            render_info_box("مؤشر 1", safe_text(product.get("evidence_line_1")))
            render_info_box("مؤشر 2", safe_text(product.get("evidence_line_2")))
            render_info_box("مؤشر 3", safe_text(product.get("evidence_line_3")))
            st.markdown('</div>', unsafe_allow_html=True)

    with tabs[1]:
        l1, l2 = st.columns([1.2, 1])
        with l1:
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">موقع المنتج بين البدائل القريبة</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-sub">مقارنة سريعة بين السعر والتحويل للمنتج والبدائل المشابهة.</div>', unsafe_allow_html=True)
            fig = build_context_scatter(scatter, int(product_id))
            if fig is None:
                st.info("لا توجد بيانات كافية للمقارنة المرئية لهذا المنتج.")
            else:
                st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with l2:
            st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">ما الذي يفسر هذا الوضع؟</div>', unsafe_allow_html=True)
            render_info_box("العامل الأبرز", root_cause_label(product.get("context_primary_gap")))
            render_info_box("عامل إضافي", root_cause_label(product.get("context_secondary_gap")))
            render_info_box("قراءة سريعة", safe_text(product.get("contextual_weakness_reason")))
            render_info_box("متوسط سعر البدائل", fmt_currency(product.get("peer_avg_price")))
            st.markdown('</div>', unsafe_allow_html=True)

        peer_subset = peers[peers["product_id"] == int(product_id)].copy() if not peers.empty else pd.DataFrame()
        if not peer_subset.empty:
            show_cols = [col for col in ["top_peer_name", "top_similarity_score", "peer_avg_price", "peer_avg_conversion"] if col in peer_subset.columns]
            st.markdown('<div class="soft-panel" style="margin-top:1rem">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">ملخص المقارنة</div>', unsafe_allow_html=True)
            st.dataframe(peer_subset[show_cols], use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)

    with tabs[2]:
        l1, l2 = st.columns([1.05, 0.95])
        with l1:
            st.markdown('<div class="chart-shell">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">فرص ربط يمكن أن ترفع قيمة السلة</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-sub">شبكة مبسطة توضح أكثر المنتجات التي يمكن ربطها مع هذا المنتج.</div>', unsafe_allow_html=True)
            fig = build_bundle_network_chart(opportunities, int(product_id), product_name)
            if fig is None:
                st.info("لا توجد فرصة ربط واضحة لهذا المنتج ضمن الفترة المحددة.")
            else:
                st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with l2:
            st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">أفضل فرصة حالية</div>', unsafe_allow_html=True)
            render_info_box("هل توجد فرصة؟", "نعم" if bool(product.get("has_bundle_opportunity")) else "لا")
            render_info_box("الشريك المقترح", safe_text(product.get("bundle_partner_name")))
            render_info_box("طريقة الاستفادة", safe_text(product.get("bundle_strategy")))
            render_info_box("لماذا هذه الفرصة؟", safe_text(product.get("bundle_business_explanation")))
            st.markdown('</div>', unsafe_allow_html=True)

    with tabs[3]:
        l1, l2 = st.columns([1.05, 0.95])
        with l1:
            st.markdown('<div class="decision-box">', unsafe_allow_html=True)
            st.markdown('<div class="decision-title">الإجراء المقترح</div>', unsafe_allow_html=True)
            st.markdown(f"<div class='decision-text'><b>الإجراء الرئيسي:</b> {safe_text(product.get('recommended_action_ar'))}</div>", unsafe_allow_html=True)
            if safe_text(product.get("recommended_action_secondary_ar")) != "—":
                st.markdown(f"<div class='decision-text'><b>خطوة إضافية:</b> {safe_text(product.get('recommended_action_secondary_ar'))}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='decision-text'><b>درجة الأولوية:</b> {safe_text(product.get('priority_tier'))} • <b>مستوى الحاجة للتدخل:</b> {safe_text(product.get('urgency_level'))}</div>", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">تجربة سعر مختلفة</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">استخدميها لتقدير ما إذا كان السعر الجديد يقرّب المنتج من البدائل القريبة أو يبعده عنها.</div>', unsafe_allow_html=True)
            new_price = st.number_input("السعر المقترح", min_value=0.0, value=max(to_float(product.get("price")), 0.0), step=1.0)
            if st.button("اعرض أثر السعر المقترح", use_container_width=True):
                scenario = simulate_price_scenario(product, new_price=new_price)
                st.success(safe_text(scenario.get("scenario_note")))
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("السعر الحالي", fmt_currency(scenario.get("current_price")))
                with c2:
                    st.metric("السعر المقترح", fmt_currency(scenario.get("new_price")))
                with c3:
                    st.metric("متوسط البدائل", fmt_currency(scenario.get("peer_avg_price")))
            st.markdown('</div>', unsafe_allow_html=True)

        with l2:
            st.markdown('<div class="soft-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title" style="font-size:20px">ملخص القرار</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-sub">يمكن تجهيز ملخص أوضح لهذا القرار عند الحاجة، مع الالتزام الكامل بنفس التوصية دون تغيير معناها.</div>', unsafe_allow_html=True)

            existing_genai = data.get("genai_output", pd.DataFrame())
            genai_row = find_product_row(existing_genai, int(product_id)) if not existing_genai.empty else None

            if st.button("حضّر ملخصًا أوضح", type="primary", use_container_width=True):
                with st.spinner("جاري تجهيز الملخص..."):
                    result = generate_one_explanation(product, use_cache=True, output_dir=config.LAYER5_DIR)
                st.success("تم تجهيز الملخص بنجاح.")
                st.session_state.data_refresh_key = datetime.now().isoformat()
                st.cache_data.clear()
                genai_row = pd.Series(result)

            if genai_row is None:
                st.info("لا يوجد ملخص محفوظ لهذا المنتج بعد.")
            else:
                row = genai_row if isinstance(genai_row, pd.Series) else genai_row.iloc[0]
                render_info_box("خلاصة مختصرة", safe_text(row.get("executive_summary_ar_short") or row.get("executive_summary_ar")))
                render_info_box("سبب التوصية", safe_text(row.get("reasoning_ar")))
                render_info_box("الأثر المتوقع", safe_text(row.get("expected_impact_ar")))
                render_info_box("تنبيه مهم", safe_text(row.get("risk_note_ar")))
            st.markdown('</div>', unsafe_allow_html=True)


def main() -> None:
    data = load_app_data(st.session_state.data_refresh_key)
    if st.session_state.page == "home":
        page_home(data)
    elif st.session_state.page == "dashboard":
        page_dashboard(data)
    elif st.session_state.page == "details":
        page_details(data)
    else:
        st.session_state.page = "home"
        page_home(data)


if __name__ == "__main__":
    main()
