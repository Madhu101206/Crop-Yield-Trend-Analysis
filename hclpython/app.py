"""
app.py — Main Streamlit Application for Crop Yield Trend Analysis
==================================================================

A professional agricultural analytics dashboard that lets users upload
crop production datasets (CSV/Excel) and automatically generates:
  • Data cleaning & quality reports
  • Exploratory Data Analysis with interactive charts
  • Crop yield trend analysis
  • Regional productivity classification
  • ML-based yield prediction
  • Downloadable PDF reports
"""

import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

# ── Local module imports ────────────────────────────────────────────────
from utils import (
    load_data,
    detect_columns,
    compute_yield,
    get_summary_stats,
    filter_data,
    get_unique_values,
    generate_insights,
    classify_regions,
)
from data_cleaning import clean_dataset, get_missing_summary
from visualization import (
    plot_production_distribution,
    plot_yield_distribution,
    plot_yearwise_trend,
    plot_seasonal_performance,
    plot_regional_productivity,
    plot_top_crops,
    plot_crop_pie,
    plot_heatmap,
    plot_rainfall_vs_yield,
    plot_area_vs_production,
    plot_yield_trend_by_crop,
    plot_regional_category,
    plot_prediction_chart,
    plot_feature_importance,
)
from ml_model import (
    prepare_features,
    train_model,
    evaluate_model,
    predict_future,
    get_feature_importance as get_fi,
)
from report_generator import generate_pdf_report


# =====================================================================
# 🎨  PAGE CONFIG & CUSTOM CSS
# =====================================================================

st.set_page_config(
    page_title="🌾 Crop Yield Trend Analysis",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject professional, agriculture-themed CSS ─────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ─────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global ───────────────────────────────────────────────────── */
html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar ──────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1B5E20 0%, #2E7D32 40%, #388E3C 100%);
    color: white;
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stRadio label span,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #E8F5E9 !important;
}
section[data-testid="stSidebar"] .stRadio label[data-checked="true"] span {
    color: #FFC107 !important;
    font-weight: 700;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.2); }

/* ── Header banner ────────────────────────────────────────────── */
.main-header {
    background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 50%, #43A047 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
    box-shadow: 0 4px 20px rgba(46,125,50,0.3);
}
.main-header h1 { margin: 0; font-size: 2rem; font-weight: 800; }
.main-header p  { margin: 0.4rem 0 0 0; opacity: 0.85; font-size: 0.95rem; }

/* ── Metric cards ─────────────────────────────────────────────── */
.metric-card {
    background: white;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    border-left: 4px solid #2E7D32;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 20px rgba(0,0,0,0.1);
}
.metric-card .value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #1B5E20;
    line-height: 1.2;
}
.metric-card .label {
    font-size: 0.82rem;
    color: #616161;
    margin-top: 0.3rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

/* ── Section headers ──────────────────────────────────────────── */
.section-header {
    background: linear-gradient(90deg, #E8F5E9, transparent);
    padding: 0.6rem 1rem;
    border-left: 4px solid #2E7D32;
    border-radius: 0 8px 8px 0;
    margin: 1.5rem 0 1rem 0;
    font-size: 1.2rem;
    font-weight: 700;
    color: #1B5E20;
}

/* ── Insight card ─────────────────────────────────────────────── */
.insight-card {
    background: #F1F8E9;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.8rem;
    border-left: 4px solid #66BB6A;
    font-size: 0.92rem;
    color: #33691E;
    line-height: 1.5;
}

/* ── Success / Warning boxes ──────────────────────────────────── */
.success-box {
    background: #E8F5E9; border-left: 4px solid #43A047;
    padding: 0.8rem 1.2rem; border-radius: 8px; color: #1B5E20;
    margin-bottom: 0.8rem;
}
.warning-box {
    background: #FFF3E0; border-left: 4px solid #FB8C00;
    padding: 0.8rem 1.2rem; border-radius: 8px; color: #E65100;
    margin-bottom: 0.8rem;
}

/* ── Hide default Streamlit branding ──────────────────────────── */
#MainMenu {visibility: hidden;}
footer    {visibility: hidden;}

/* ── Plotly chart container ────────────────────────────────────── */
.stPlotlyChart { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# 🗂  SESSION STATE HELPERS
# =====================================================================

def _init_state():
    """Ensure all required session-state keys exist."""
    defaults = {
        "df_raw": None,
        "df_cleaned": None,
        "col_mapping": None,
        "cleaning_report": None,
        "ml_model": None,
        "ml_metrics": None,
        "ml_feature_names": None,
        "ml_label_encoders": None,
        "ml_y_test": None,
        "ml_y_pred": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# =====================================================================
# 🔧  HELPER: resolve the "active" dataframe & yield column
# =====================================================================

def _active_df() -> pd.DataFrame:
    """Return cleaned df if available, else raw."""
    return st.session_state.df_cleaned if st.session_state.df_cleaned is not None else st.session_state.df_raw

def _yield_col(cm: dict) -> str | None:
    """Return the best yield column name."""
    df = _active_df()
    if df is None:
        return None
    yc = cm.get("yield")
    if yc and yc in df.columns:
        return yc
    if "Computed_Yield" in df.columns:
        return "Computed_Yield"
    return None

def _invert_mapping(cm: dict) -> dict:
    """Invert {role: col_name} → {col_name: role} for data_cleaning module."""
    return {v: k for k, v in cm.items() if v is not None}


# =====================================================================
# 🏠  SIDEBAR NAVIGATION
# =====================================================================

with st.sidebar:
    st.markdown("## 🌾 Navigation")
    st.markdown("---")
    page = st.radio(
        "Go to",
        [
            "📤 Upload & Configure",
            "🧹 Data Cleaning",
            "📊 Exploratory Analysis",
            "📈 Yield Trends",
            "🗺️ Regional Analysis",
            "🤖 ML Predictions",
            "💡 Insights & Recommendations",
            "📥 Downloads",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")

    # ── Global filters (only when data is loaded) ────────────────────
    if st.session_state.df_raw is not None and st.session_state.col_mapping is not None:
        st.markdown("### 🔍 Filters")
        cm = st.session_state.col_mapping
        df_src = _active_df()

        crop_filter = None
        region_filter = None
        season_filter = None
        year_range = None

        if cm.get("crop") and cm["crop"] in df_src.columns:
            opts = get_unique_values(df_src, cm["crop"])
            crop_filter = st.multiselect("Crop", opts, default=[], key="sb_crop")
            if not crop_filter:
                crop_filter = None

        if cm.get("state") and cm["state"] in df_src.columns:
            opts = get_unique_values(df_src, cm["state"])
            region_filter = st.multiselect("Region / State", opts, default=[], key="sb_region")
            if not region_filter:
                region_filter = None

        if cm.get("season") and cm["season"] in df_src.columns:
            opts = get_unique_values(df_src, cm["season"])
            season_filter = st.multiselect("Season", opts, default=[], key="sb_season")
            if not season_filter:
                season_filter = None

        if cm.get("year") and cm["year"] in df_src.columns:
            years = pd.to_numeric(df_src[cm["year"]], errors="coerce").dropna()
            if len(years) > 0:
                mn, mx = int(years.min()), int(years.max())
                if mn < mx:
                    year_range = st.slider("Year Range", mn, mx, (mn, mx), key="sb_year")

        # Store filters in session state for other pages
        st.session_state["_filters"] = {
            "crop": crop_filter,
            "region": region_filter,
            "season": season_filter,
            "year_range": year_range,
        }
    else:
        st.session_state["_filters"] = {}

    st.markdown("---")
    st.markdown(
        "<small style='color:#A5D6A7;'>Crop Yield Trend Analysis v1.0<br>"
        "Built with Python & Streamlit</small>",
        unsafe_allow_html=True,
    )


# ── apply sidebar filters to get working df ─────────────────────────
def _filtered_df() -> pd.DataFrame | None:
    df = _active_df()
    cm = st.session_state.col_mapping
    if df is None or cm is None:
        return None
    f = st.session_state.get("_filters", {})
    if any(f.get(k) is not None for k in ("crop", "region", "season", "year_range")):
        df = filter_data(
            df, cm,
            crop_filter=f.get("crop"),
            region_filter=f.get("region"),
            season_filter=f.get("season"),
            year_range=f.get("year_range"),
        )
    return df


# =====================================================================
# 📤  PAGE 1 — UPLOAD & CONFIGURE
# =====================================================================

if page == "📤 Upload & Configure":
    st.markdown(
        '<div class="main-header">'
        '<h1>🌾 Crop Yield Trend Analysis</h1>'
        '<p>Upload your agricultural dataset and configure column mappings to begin analysis</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "📂 Upload your dataset (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        help="Maximum file size: 200 MB",
    )

    if uploaded_file is not None:
        df, err = load_data(uploaded_file)
        if err:
            st.error(f"❌ {err}")
        else:
            st.session_state.df_raw = df
            st.markdown('<div class="success-box">✅ Dataset loaded successfully!</div>', unsafe_allow_html=True)

            # ── Dataset preview ──────────────────────────────────────
            st.markdown('<div class="section-header">📋 Dataset Preview</div>', unsafe_allow_html=True)
            stats = get_summary_stats(df)

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="value">{stats["num_rows"]:,}</div><div class="label">Total Rows</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="value">{stats["num_cols"]}</div><div class="label">Columns</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="value">{stats["duplicate_count"]}</div><div class="label">Duplicates</div></div>', unsafe_allow_html=True)
            with c4:
                total_missing = sum(stats["missing_values"].values())
                st.markdown(f'<div class="metric-card"><div class="value">{total_missing}</div><div class="label">Missing Values</div></div>', unsafe_allow_html=True)

            st.dataframe(df.head(20), use_container_width=True, height=300)

            # ── Column data types ────────────────────────────────────
            with st.expander("📊 Column Data Types"):
                dtype_df = pd.DataFrame(
                    [(col, str(dtype)) for col, dtype in stats["dtypes"].items()],
                    columns=["Column", "Data Type"],
                )
                st.dataframe(dtype_df, use_container_width=True, hide_index=True)

            # ── Column mapping ───────────────────────────────────────
            st.markdown('<div class="section-header">🔗 Column Mapping</div>', unsafe_allow_html=True)

            auto_mapping = detect_columns(df)

            st.info("🤖 Auto-detected column mappings are shown below. Adjust as needed.")

            col_options = ["-- Not Available --"] + list(df.columns)

            map_cols = st.columns(2)

            def _select(label, key, col_idx):
                default_val = auto_mapping.get(key)
                idx = col_options.index(default_val) if default_val and default_val in col_options else 0
                with map_cols[col_idx]:
                    return st.selectbox(label, col_options, index=idx, key=f"map_{key}")

            crop_c   = _select("🌾 Crop Name", "crop", 0)
            state_c  = _select("📍 Region / State", "state", 1)
            season_c = _select("🗓️ Season", "season", 0)
            year_c   = _select("📅 Year", "year", 1)
            prod_c   = _select("📦 Production", "production", 0)
            area_c   = _select("📐 Area Cultivated", "area", 1)
            yield_c  = _select("📈 Yield", "yield", 0)
            rain_c   = _select("🌧️ Rainfall (optional)", "rainfall", 1)
            temp_c   = _select("🌡️ Temperature (optional)", "temperature", 0)
            dist_c   = _select("🏘️ District (optional)", "district", 1)

            # Build final mapping
            none_val = "-- Not Available --"
            final_mapping = {
                "crop":        crop_c   if crop_c   != none_val else None,
                "state":       state_c  if state_c  != none_val else None,
                "district":    dist_c   if dist_c   != none_val else None,
                "season":      season_c if season_c != none_val else None,
                "year":        year_c   if year_c   != none_val else None,
                "production":  prod_c   if prod_c   != none_val else None,
                "area":        area_c   if area_c   != none_val else None,
                "yield":       yield_c  if yield_c  != none_val else None,
                "rainfall":    rain_c   if rain_c   != none_val else None,
                "temperature": temp_c   if temp_c   != none_val else None,
            }

            if st.button("✅ Confirm Column Mapping", type="primary", use_container_width=True):
                st.session_state.col_mapping = final_mapping

                # Auto-compute yield if missing
                if final_mapping["yield"] is None and final_mapping["production"] and final_mapping["area"]:
                    try:
                        st.session_state.df_raw = compute_yield(
                            st.session_state.df_raw,
                            final_mapping["production"],
                            final_mapping["area"],
                        )
                        final_mapping["yield"] = "Computed_Yield"
                        st.session_state.col_mapping = final_mapping
                        st.markdown('<div class="success-box">📐 Yield column computed automatically (Production ÷ Area)</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.warning(f"⚠️ Could not compute yield: {e}")

                # Warnings for missing important columns
                critical = ["crop", "year", "production"]
                missing_critical = [k for k in critical if final_mapping.get(k) is None]
                if missing_critical:
                    st.markdown(
                        f'<div class="warning-box">⚠️ Missing important columns: {", ".join(missing_critical)}. '
                        f'Some analyses may be unavailable.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown('<div class="success-box">✅ Column mapping confirmed! Navigate to other sections using the sidebar.</div>', unsafe_allow_html=True)
                st.rerun()


# =====================================================================
# 🧹  PAGE 2 — DATA CLEANING
# =====================================================================

elif page == "🧹 Data Cleaning":
    st.markdown(
        '<div class="main-header">'
        '<h1>🧹 Data Cleaning</h1>'
        '<p>Inspect data quality issues and apply automated cleaning</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.df_raw is None:
        st.warning("⚠️ Please upload a dataset first on the **Upload & Configure** page.")
    elif st.session_state.col_mapping is None:
        st.warning("⚠️ Please confirm column mapping first on the **Upload & Configure** page.")
    else:
        df = st.session_state.df_raw
        cm = st.session_state.col_mapping

        # ── Missing value summary ────────────────────────────────────
        st.markdown('<div class="section-header">🔍 Missing Value Summary</div>', unsafe_allow_html=True)
        missing = get_missing_summary(df)
        if missing.empty:
            st.markdown('<div class="success-box">✅ No missing values detected!</div>', unsafe_allow_html=True)
        else:
            st.dataframe(missing, use_container_width=True, hide_index=True)

        # ── Run cleaning ─────────────────────────────────────────────
        st.markdown('<div class="section-header">🧽 Run Data Cleaning</div>', unsafe_allow_html=True)

        if st.button("🚀 Clean Dataset", type="primary", use_container_width=True):
            with st.spinner("Cleaning dataset..."):
                inv_map = _invert_mapping(cm)
                cleaned_df, report = clean_dataset(df, inv_map)
                st.session_state.df_cleaned = cleaned_df
                st.session_state.cleaning_report = report

            st.markdown('<div class="success-box">✅ Dataset cleaned successfully!</div>', unsafe_allow_html=True)

            # Display report metrics
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f'<div class="metric-card"><div class="value">{report["rows_before"]:,}</div><div class="label">Rows Before</div></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-card"><div class="value">{report["rows_after"]:,}</div><div class="label">Rows After</div></div>', unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="metric-card"><div class="value">{report["duplicates_removed"]}</div><div class="label">Duplicates Removed</div></div>', unsafe_allow_html=True)

            # Cleaning actions
            if report["missing_actions"]:
                with st.expander("📝 Missing Value Actions"):
                    for col, action in report["missing_actions"].items():
                        st.write(f"• **{col}**: {action}")

            if report["type_corrections"]:
                with st.expander("🔢 Type Corrections"):
                    st.write(f"Columns corrected: {', '.join(report['type_corrections'])}")

            if report["standardizations"]:
                with st.expander("✏️ Name Standardizations"):
                    st.write(f"Columns standardized: {', '.join(report['standardizations'])}")

            # Preview
            st.markdown('<div class="section-header">📋 Cleaned Dataset Preview</div>', unsafe_allow_html=True)
            st.dataframe(cleaned_df.head(20), use_container_width=True, height=300)

        elif st.session_state.df_cleaned is not None:
            st.markdown('<div class="success-box">✅ Dataset has already been cleaned.</div>', unsafe_allow_html=True)
            st.dataframe(st.session_state.df_cleaned.head(20), use_container_width=True, height=300)


# =====================================================================
# 📊  PAGE 3 — EXPLORATORY ANALYSIS
# =====================================================================

elif page == "📊 Exploratory Analysis":
    st.markdown(
        '<div class="main-header">'
        '<h1>📊 Exploratory Data Analysis</h1>'
        '<p>Interactive charts and visualizations for deep agricultural insights</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _filtered_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        yield_col = _yield_col(cm)
        prod_col  = cm.get("production")
        crop_col  = cm.get("crop")
        state_col = cm.get("state")
        season_col = cm.get("season")
        year_col  = cm.get("year")
        area_col  = cm.get("area")
        rain_col  = cm.get("rainfall")

        # ── Key metrics ──────────────────────────────────────────────
        mc = st.columns(4)
        with mc[0]:
            if prod_col and prod_col in df.columns:
                total_prod = pd.to_numeric(df[prod_col], errors="coerce").sum()
                st.markdown(f'<div class="metric-card"><div class="value">{total_prod:,.0f}</div><div class="label">Total Production</div></div>', unsafe_allow_html=True)
        with mc[1]:
            if yield_col and yield_col in df.columns:
                avg_yield = pd.to_numeric(df[yield_col], errors="coerce").mean()
                st.markdown(f'<div class="metric-card"><div class="value">{avg_yield:,.2f}</div><div class="label">Avg Yield</div></div>', unsafe_allow_html=True)
        with mc[2]:
            if crop_col and crop_col in df.columns:
                n_crops = df[crop_col].nunique()
                st.markdown(f'<div class="metric-card"><div class="value">{n_crops}</div><div class="label">Unique Crops</div></div>', unsafe_allow_html=True)
        with mc[3]:
            if state_col and state_col in df.columns:
                n_regions = df[state_col].nunique()
                st.markdown(f'<div class="metric-card"><div class="value">{n_regions}</div><div class="label">Regions</div></div>', unsafe_allow_html=True)

        st.markdown("")  # spacer

        # ── Charts arranged in a 2-column grid ───────────────────────
        # Row 1: Production Distribution + Yield Distribution
        if prod_col and prod_col in df.columns:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_production_distribution(df, prod_col), use_container_width=True)
            with col2:
                if yield_col and yield_col in df.columns:
                    st.plotly_chart(plot_yield_distribution(df, yield_col, crop_col), use_container_width=True)

        # Row 2: Year-wise Trend + Seasonal Performance
        col1, col2 = st.columns(2)
        with col1:
            if year_col and year_col in df.columns and prod_col and prod_col in df.columns:
                st.plotly_chart(plot_yearwise_trend(df, year_col, prod_col, "Production"), use_container_width=True)
        with col2:
            if season_col and season_col in df.columns and prod_col and prod_col in df.columns:
                st.plotly_chart(plot_seasonal_performance(df, season_col, prod_col, "Production"), use_container_width=True)

        # Row 3: Top Crops + Crop Pie
        col1, col2 = st.columns(2)
        with col1:
            if crop_col and crop_col in df.columns and prod_col and prod_col in df.columns:
                st.plotly_chart(plot_top_crops(df, crop_col, prod_col), use_container_width=True)
        with col2:
            if crop_col and crop_col in df.columns and prod_col and prod_col in df.columns:
                st.plotly_chart(plot_crop_pie(df, crop_col, prod_col), use_container_width=True)

        # Row 4: Regional Productivity + Heatmap
        col1, col2 = st.columns(2)
        with col1:
            if state_col and state_col in df.columns and yield_col and yield_col in df.columns:
                st.plotly_chart(plot_regional_productivity(df, state_col, yield_col), use_container_width=True)
        with col2:
            if crop_col and state_col and yield_col:
                if all(c in df.columns for c in [crop_col, state_col, yield_col]):
                    st.plotly_chart(plot_heatmap(df, crop_col, state_col, yield_col), use_container_width=True)

        # Row 5: Rainfall vs Yield + Area vs Production
        col1, col2 = st.columns(2)
        with col1:
            if rain_col and rain_col in df.columns and yield_col and yield_col in df.columns:
                st.plotly_chart(plot_rainfall_vs_yield(df, rain_col, yield_col, crop_col), use_container_width=True)
        with col2:
            if area_col and area_col in df.columns and prod_col and prod_col in df.columns:
                st.plotly_chart(plot_area_vs_production(df, area_col, prod_col, crop_col), use_container_width=True)


# =====================================================================
# 📈  PAGE 4 — YIELD TRENDS
# =====================================================================

elif page == "📈 Yield Trends":
    st.markdown(
        '<div class="main-header">'
        '<h1>📈 Crop Yield Trend Analysis</h1>'
        '<p>Track yield performance over time across crops, regions, and seasons</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _filtered_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        yield_col  = _yield_col(cm)
        crop_col   = cm.get("crop")
        year_col   = cm.get("year")
        season_col = cm.get("season")
        state_col  = cm.get("state")

        if yield_col is None or year_col is None:
            st.warning("⚠️ Yield and Year columns are required for trend analysis.")
        else:
            # ── Multi-crop yield trend ───────────────────────────────
            st.markdown('<div class="section-header">🌾 Crop-wise Yield Trends</div>', unsafe_allow_html=True)
            if crop_col and crop_col in df.columns:
                st.plotly_chart(
                    plot_yield_trend_by_crop(df, year_col, yield_col, crop_col),
                    use_container_width=True,
                )

            # ── Overall yield trend ──────────────────────────────────
            st.markdown('<div class="section-header">📈 Overall Yield Trend</div>', unsafe_allow_html=True)
            st.plotly_chart(
                plot_yearwise_trend(df, year_col, yield_col, "Yield"),
                use_container_width=True,
            )

            # ── Seasonal yield comparison ────────────────────────────
            if season_col and season_col in df.columns:
                st.markdown('<div class="section-header">🗓️ Seasonal Yield Comparison</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    plot_seasonal_performance(df, season_col, yield_col, "Yield"),
                    use_container_width=True,
                )

            # ── Highlight tables ─────────────────────────────────────
            st.markdown('<div class="section-header">🏆 Key Highlights</div>', unsafe_allow_html=True)
            hl_cols = st.columns(3)

            with hl_cols[0]:
                if crop_col and crop_col in df.columns:
                    top = (
                        df.groupby(crop_col)[yield_col].mean()
                        .nlargest(5).reset_index()
                    )
                    top.columns = ["Crop", "Avg Yield"]
                    top["Avg Yield"] = top["Avg Yield"].round(2)
                    st.markdown("**🥇 Highest Yielding Crops**")
                    st.dataframe(top, use_container_width=True, hide_index=True)

            with hl_cols[1]:
                if state_col and state_col in df.columns:
                    bottom = (
                        df.groupby(state_col)[yield_col].mean()
                        .nsmallest(5).reset_index()
                    )
                    bottom.columns = ["Region", "Avg Yield"]
                    bottom["Avg Yield"] = bottom["Avg Yield"].round(2)
                    st.markdown("**📉 Lowest Productivity Regions**")
                    st.dataframe(bottom, use_container_width=True, hide_index=True)

            with hl_cols[2]:
                if crop_col and crop_col in df.columns and year_col in df.columns:
                    # Fastest growing: biggest yield increase first vs last year
                    temp = df[[crop_col, year_col, yield_col]].dropna()
                    temp[year_col] = pd.to_numeric(temp[year_col], errors="coerce")
                    first_yr = temp[year_col].min()
                    last_yr = temp[year_col].max()
                    first = temp[temp[year_col] == first_yr].groupby(crop_col)[yield_col].mean()
                    last = temp[temp[year_col] == last_yr].groupby(crop_col)[yield_col].mean()
                    growth = (last - first).dropna().nlargest(5).reset_index()
                    growth.columns = ["Crop", "Yield Growth"]
                    growth["Yield Growth"] = growth["Yield Growth"].round(2)
                    st.markdown("**🚀 Fastest Growing Crops**")
                    st.dataframe(growth, use_container_width=True, hide_index=True)


# =====================================================================
# 🗺️  PAGE 5 — REGIONAL ANALYSIS
# =====================================================================

elif page == "🗺️ Regional Analysis":
    st.markdown(
        '<div class="main-header">'
        '<h1>🗺️ Regional Productivity Analysis</h1>'
        '<p>Classify and compare agricultural productivity across regions</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _filtered_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        yield_col = _yield_col(cm)
        state_col = cm.get("state")
        crop_col  = cm.get("crop")
        prod_col  = cm.get("production")
        area_col  = cm.get("area")

        if state_col is None or state_col not in df.columns:
            st.warning("⚠️ Region/State column is required for regional analysis.")
        else:
            # ── Regional productivity ranking ────────────────────────
            if yield_col and yield_col in df.columns:
                st.markdown('<div class="section-header">📊 Regional Productivity Ranking</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    plot_regional_productivity(df, state_col, yield_col),
                    use_container_width=True,
                )

            # ── Productivity classification ──────────────────────────
            st.markdown('<div class="section-header">🏷️ Productivity Classification</div>', unsafe_allow_html=True)
            cat_df = classify_regions(df, cm)
            if cat_df.empty:
                st.info("Not enough data for classification.")
            else:
                cc1, cc2 = st.columns([1, 1])
                with cc1:
                    st.plotly_chart(plot_regional_category(cat_df), use_container_width=True)
                with cc2:
                    # Summary percentages
                    total = len(cat_df)
                    for cat in ["High", "Medium", "Low"]:
                        cnt = len(cat_df[cat_df["category"] == cat])
                        pct = cnt / total * 100 if total else 0
                        emoji = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}[cat]
                        st.markdown(
                            f'<div class="metric-card" style="margin-bottom:0.8rem;">'
                            f'<div class="value">{emoji} {pct:.1f}%</div>'
                            f'<div class="label">{cat} Productivity ({cnt} regions)</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                st.markdown('<div class="section-header">📋 Region-wise Summary</div>', unsafe_allow_html=True)
                display_cat = cat_df.copy()
                display_cat["avg_yield"] = display_cat["avg_yield"].round(2)
                st.dataframe(display_cat, use_container_width=True, hide_index=True)

            # ── Heatmap ──────────────────────────────────────────────
            if crop_col and yield_col and all(
                c in df.columns for c in [crop_col, state_col, yield_col]
            ):
                st.markdown('<div class="section-header">🔥 Crop-Region Heatmap</div>', unsafe_allow_html=True)
                st.plotly_chart(
                    plot_heatmap(df, crop_col, state_col, yield_col),
                    use_container_width=True,
                )


# =====================================================================
# 🤖  PAGE 6 — ML PREDICTIONS
# =====================================================================

elif page == "🤖 ML Predictions":
    st.markdown(
        '<div class="main-header">'
        '<h1>🤖 Machine Learning Predictions</h1>'
        '<p>Train regression models and predict future crop yields</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _active_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        yield_col = _yield_col(cm)
        if yield_col is None:
            st.warning("⚠️ Yield column is required for ML prediction.")
        else:
            # ── Model configuration ──────────────────────────────────
            st.markdown('<div class="section-header">⚙️ Model Configuration</div>', unsafe_allow_html=True)
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                model_type = st.selectbox(
                    "Model Type",
                    ["random_forest", "linear_regression"],
                    format_func=lambda x: "🌲 Random Forest" if x == "random_forest" else "📏 Linear Regression",
                )
            with mc2:
                test_size = st.slider("Test Size (%)", 10, 40, 20) / 100
            with mc3:
                years_ahead = st.number_input("Predict Years Ahead", 1, 10, 3)

            if st.button("🚀 Train Model & Predict", type="primary", use_container_width=True):
                with st.spinner("Training model..."):
                    try:
                        X, y, feat_names, encoders = prepare_features(df, cm, target="yield")
                        model, X_train, X_test, y_train, y_test = train_model(
                            X, y, model_type=model_type, test_size=test_size
                        )
                        metrics = evaluate_model(model, X_test, y_test)
                        y_pred = model.predict(X_test)

                        st.session_state.ml_model = model
                        st.session_state.ml_metrics = metrics
                        st.session_state.ml_feature_names = feat_names
                        st.session_state.ml_label_encoders = encoders
                        st.session_state.ml_y_test = y_test
                        st.session_state.ml_y_pred = y_pred

                        st.markdown('<div class="success-box">✅ Model trained successfully!</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error training model: {e}")

            # ── Display results ──────────────────────────────────────
            if st.session_state.ml_metrics is not None:
                metrics = st.session_state.ml_metrics
                st.markdown('<div class="section-header">📊 Model Performance</div>', unsafe_allow_html=True)

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    r2_pct = metrics["r2_score"] * 100
                    st.markdown(f'<div class="metric-card"><div class="value">{r2_pct:.1f}%</div><div class="label">R² Score</div></div>', unsafe_allow_html=True)
                with m2:
                    st.markdown(f'<div class="metric-card"><div class="value">{metrics["mae"]:.2f}</div><div class="label">MAE</div></div>', unsafe_allow_html=True)
                with m3:
                    st.markdown(f'<div class="metric-card"><div class="value">{metrics["rmse"]:.2f}</div><div class="label">RMSE</div></div>', unsafe_allow_html=True)
                with m4:
                    st.markdown(f'<div class="metric-card"><div class="value">{metrics["mape"]:.1f}%</div><div class="label">MAPE</div></div>', unsafe_allow_html=True)

                # Actual vs Predicted chart
                col1, col2 = st.columns(2)
                with col1:
                    st.plotly_chart(
                        plot_prediction_chart(
                            st.session_state.ml_y_test,
                            st.session_state.ml_y_pred,
                            "Actual vs Predicted Yield",
                        ),
                        use_container_width=True,
                    )
                with col2:
                    importances = get_fi(st.session_state.ml_model, st.session_state.ml_feature_names)
                    st.plotly_chart(
                        plot_feature_importance(importances, list(importances.keys())),
                        use_container_width=True,
                    )

                # ── Future predictions ───────────────────────────────
                st.markdown('<div class="section-header">🔮 Future Yield Predictions</div>', unsafe_allow_html=True)
                try:
                    future_df = predict_future(
                        st.session_state.ml_model,
                        df,
                        cm,
                        st.session_state.ml_label_encoders,
                        years_ahead=years_ahead,
                    )
                    if not future_df.empty:
                        st.dataframe(future_df.head(50), use_container_width=True, hide_index=True)
                    else:
                        st.info("No future predictions generated.")
                except Exception as e:
                    st.warning(f"⚠️ Could not generate future predictions: {e}")


# =====================================================================
# 💡  PAGE 7 — INSIGHTS & RECOMMENDATIONS
# =====================================================================

elif page == "💡 Insights & Recommendations":
    st.markdown(
        '<div class="main-header">'
        '<h1>💡 Insights & Recommendations</h1>'
        '<p>Automatically generated agricultural observations and planning advice</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _filtered_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        # ── Auto-generated insights ──────────────────────────────────
        st.markdown('<div class="section-header">🔎 Data-Driven Insights</div>', unsafe_allow_html=True)
        insights = generate_insights(df, cm)
        for ins in insights:
            st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)

        # ── Agricultural recommendations ─────────────────────────────
        st.markdown('<div class="section-header">🌱 Agricultural Recommendations</div>', unsafe_allow_html=True)

        recommendations = []
        yield_col  = _yield_col(cm)
        crop_col   = cm.get("crop")
        state_col  = cm.get("state")
        season_col = cm.get("season")
        rain_col   = cm.get("rainfall")
        prod_col   = cm.get("production")

        # Generate contextual recommendations
        if crop_col and yield_col and crop_col in df.columns and yield_col in df.columns:
            top_crop = df.groupby(crop_col)[yield_col].mean().idxmax()
            recommendations.append(
                f"🌾 **Focus on {top_crop}**: It shows the highest average yield. "
                f"Consider expanding its cultivation area for improved returns."
            )
            bottom_crop = df.groupby(crop_col)[yield_col].mean().idxmin()
            recommendations.append(
                f"⚠️ **Review {bottom_crop} cultivation**: It has the lowest average yield. "
                f"Investigate soil conditions, irrigation, and seed quality."
            )

        if season_col and prod_col and season_col in df.columns and prod_col in df.columns:
            best_season = df.groupby(season_col)[prod_col].sum().idxmax()
            recommendations.append(
                f"🗓️ **{best_season} season** shows the highest total production. "
                f"Prioritize resource allocation during this season."
            )

        if state_col and yield_col and state_col in df.columns and yield_col in df.columns:
            bottom_region = df.groupby(state_col)[yield_col].mean().idxmin()
            recommendations.append(
                f"📍 **{bottom_region}** has the lowest average yield. "
                f"Targeted agricultural extension services and infrastructure investment recommended."
            )

        if rain_col and yield_col and rain_col in df.columns and yield_col in df.columns:
            corr = df[[rain_col, yield_col]].corr().iloc[0, 1]
            if corr > 0.3:
                recommendations.append(
                    f"🌧️ Rainfall shows a **positive correlation** ({corr:.2f}) with yield. "
                    f"Regions with higher rainfall tend to produce better crops. Consider irrigation in dry regions."
                )
            elif corr < -0.1:
                recommendations.append(
                    f"🌧️ Excessive rainfall may **negatively impact** yield (correlation: {corr:.2f}). "
                    f"Implement proper drainage systems in high-rainfall areas."
                )

        recommendations.append(
            "📊 **Data-driven farming**: Regularly update crop records and use analytics "
            "to make informed decisions about crop selection, timing, and resource allocation."
        )
        recommendations.append(
            "🧪 **Soil testing**: Conduct periodic soil health assessments in low-productivity "
            "regions to identify nutrient deficiencies and optimize fertilizer usage."
        )

        for rec in recommendations:
            st.markdown(f'<div class="insight-card">{rec}</div>', unsafe_allow_html=True)


# =====================================================================
# 📥  PAGE 8 — DOWNLOADS
# =====================================================================

elif page == "📥 Downloads":
    st.markdown(
        '<div class="main-header">'
        '<h1>📥 Downloads</h1>'
        '<p>Download cleaned datasets, analytics reports, and PDF summaries</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    df = _active_df()
    cm = st.session_state.col_mapping

    if df is None or cm is None:
        st.warning("⚠️ Please upload a dataset and confirm column mapping first.")
    else:
        dl_cols = st.columns(3)

        # ── Download cleaned CSV ─────────────────────────────────────
        with dl_cols[0]:
            st.markdown('<div class="section-header">📄 Cleaned Dataset</div>', unsafe_allow_html=True)
            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download CSV",
                csv_data,
                file_name="cleaned_crop_data.csv",
                mime="text/csv",
                use_container_width=True,
            )

        # ── Download Excel ───────────────────────────────────────────
        with dl_cols[1]:
            st.markdown('<div class="section-header">📊 Excel Report</div>', unsafe_allow_html=True)
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="Cleaned Data", index=False)
                # Add summary sheet
                summary_data = {
                    "Metric": ["Total Rows", "Total Columns", "Unique Crops", "Unique Regions"],
                    "Value": [
                        len(df),
                        len(df.columns),
                        df[cm["crop"]].nunique() if cm.get("crop") and cm["crop"] in df.columns else "N/A",
                        df[cm["state"]].nunique() if cm.get("state") and cm["state"] in df.columns else "N/A",
                    ],
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name="Summary", index=False)
            st.download_button(
                "⬇️ Download Excel",
                buf.getvalue(),
                file_name="crop_analytics_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        # ── Download PDF ─────────────────────────────────────────────
        with dl_cols[2]:
            st.markdown('<div class="section-header">📑 PDF Report</div>', unsafe_allow_html=True)
            if st.button("📝 Generate PDF Report", use_container_width=True):
                with st.spinner("Generating PDF..."):
                    yield_col = _yield_col(cm)
                    crop_col  = cm.get("crop")
                    state_col = cm.get("state")
                    season_col = cm.get("season")
                    prod_col  = cm.get("production")

                    # Build summary data for PDF
                    pdf_data = {
                        "title": "Crop Yield Trend Analysis Report",
                        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "dataset_info": {
                            "num_rows": len(df),
                            "num_cols": len(df.columns),
                            "crops_count": df[crop_col].nunique() if crop_col and crop_col in df.columns else "N/A",
                            "regions_count": df[state_col].nunique() if state_col and state_col in df.columns else "N/A",
                        },
                        "top_crops": [],
                        "top_regions": [],
                        "seasonal_summary": [],
                        "insights": generate_insights(df, cm),
                        "recommendations": [
                            "Focus on high-yielding crops for improved agricultural productivity.",
                            "Invest in irrigation infrastructure for low-rainfall regions.",
                            "Implement data-driven farming practices for better resource allocation.",
                            "Conduct periodic soil health assessments in low-productivity regions.",
                            "Diversify crop portfolio to reduce risk from climate variability.",
                        ],
                        "ml_metrics": None,
                    }

                    if crop_col and yield_col and crop_col in df.columns and yield_col in df.columns:
                        top_c = df.groupby(crop_col)[yield_col].mean().nlargest(10)
                        pdf_data["top_crops"] = list(top_c.items())

                    if state_col and yield_col and state_col in df.columns and yield_col in df.columns:
                        top_r = df.groupby(state_col)[yield_col].mean().nlargest(10)
                        pdf_data["top_regions"] = list(top_r.items())

                    if season_col and prod_col and season_col in df.columns and prod_col in df.columns:
                        season_s = df.groupby(season_col)[prod_col].mean()
                        pdf_data["seasonal_summary"] = list(season_s.items())

                    if st.session_state.ml_metrics:
                        m = st.session_state.ml_metrics
                        pdf_data["ml_metrics"] = {
                            "r2": m.get("r2_score"),
                            "mae": m.get("mae"),
                            "rmse": m.get("rmse"),
                        }

                    try:
                        pdf_bytes = generate_pdf_report(pdf_data)
                        st.download_button(
                            "⬇️ Download PDF",
                            pdf_bytes,
                            file_name="crop_analysis_report.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                        st.markdown('<div class="success-box">✅ PDF report generated successfully!</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error generating PDF: {e}")
