"""
visualization.py — Visualization module for Crop Yield Trend Analysis.

All charts are built with Plotly for full interactivity inside Streamlit.
A unified agriculture-themed color palette and layout template ensure
visual consistency across the entire dashboard.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ──────────────────────────────────────────────
# 🎨  Agriculture-themed color palette
# ──────────────────────────────────────────────

COLORS = {
    "primary": "#2E7D32",    # Dark green
    "secondary": "#66BB6A",  # Light green
    "accent": "#FFC107",     # Gold / amber
    "earth": "#8D6E63",      # Brown
    "sky": "#42A5F5",        # Blue
    "sunset": "#FF7043",     # Orange
    "berry": "#AB47BC",      # Purple
    "text": "#263238",       # Dark text
    "bg": "#FAFAFA",         # Light background
}

COLOR_SEQUENCE = [
    "#2E7D32", "#66BB6A", "#FFC107", "#42A5F5",
    "#FF7043", "#AB47BC", "#8D6E63", "#EF5350",
    "#26C6DA", "#9CCC65",
]

# ──────────────────────────────────────────────
# 🔧  Shared layout template
# ──────────────────────────────────────────────

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color=COLORS["text"]),
    height=450,
    hovermode="x unified",
    margin=dict(l=60, r=30, t=60, b=50),
    legend=dict(
        bgcolor="rgba(255,255,255,0.7)",
        bordercolor="#E0E0E0",
        borderwidth=1,
        font=dict(size=11),
    ),
    xaxis=dict(
        gridcolor="#E0E0E0",
        zeroline=False,
        showline=True,
        linecolor="#E0E0E0",
    ),
    yaxis=dict(
        gridcolor="#E0E0E0",
        zeroline=False,
        showline=True,
        linecolor="#E0E0E0",
    ),
)


def _apply_layout(fig: go.Figure, title: str, **overrides) -> go.Figure:
    """Apply the common layout template and any per-chart overrides."""
    merged = {**_LAYOUT_DEFAULTS, **overrides}
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=18, color=COLORS["text"], family="Inter, sans-serif"),
            x=0.02,
            xanchor="left",
        ),
        **merged,
    )
    return fig


# ──────────────────────────────────────────────
# 📊  1. Production Distribution (histogram + KDE)
# ──────────────────────────────────────────────

def plot_production_distribution(df: pd.DataFrame, prod_col: str) -> go.Figure:
    """Histogram of production values overlaid with a KDE-style curve.

    Parameters
    ----------
    df : pd.DataFrame
        Source dataframe.
    prod_col : str
        Column name containing production values.

    Returns
    -------
    go.Figure
    """
    values = df[prod_col].dropna()

    fig = go.Figure()

    # Histogram bars
    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=40,
            marker=dict(
                color=COLORS["primary"],
                opacity=0.70,
                line=dict(color=COLORS["secondary"], width=1),
            ),
            name="Frequency",
            hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
        )
    )

    # KDE-like smooth curve via numpy
    try:
        from scipy.stats import gaussian_kde

        kde_x = np.linspace(values.min(), values.max(), 200)
        kde_obj = gaussian_kde(values, bw_method=0.3)
        kde_y = kde_obj(kde_x)
        # Scale KDE to histogram counts
        bin_width = (values.max() - values.min()) / 40
        kde_y_scaled = kde_y * len(values) * bin_width

        fig.add_trace(
            go.Scatter(
                x=kde_x,
                y=kde_y_scaled,
                mode="lines",
                line=dict(color=COLORS["sunset"], width=3, shape="spline"),
                name="Density Curve",
                hoverinfo="skip",
            )
        )
    except ImportError:
        # scipy not available — skip the KDE overlay
        pass

    _apply_layout(fig, "Crop Production Distribution", bargap=0.05)
    fig.update_xaxes(title_text="Production")
    fig.update_yaxes(title_text="Frequency")
    return fig


# ──────────────────────────────────────────────
# 📊  2. Yield Distribution (box plot)
# ──────────────────────────────────────────────

def plot_yield_distribution(
    df: pd.DataFrame,
    yield_col: str,
    crop_col: str | None = None,
) -> go.Figure:
    """Box plot of yield values, optionally grouped by crop.

    Parameters
    ----------
    df : pd.DataFrame
    yield_col : str
    crop_col : str or None
        If provided, one box per crop.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    if crop_col and crop_col in df.columns:
        crops = df[crop_col].value_counts().head(10).index.tolist()
        subset = df[df[crop_col].isin(crops)]
        for i, crop in enumerate(crops):
            crop_data = subset.loc[subset[crop_col] == crop, yield_col].dropna()
            fig.add_trace(
                go.Box(
                    y=crop_data,
                    name=str(crop),
                    marker_color=COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)],
                    boxmean="sd",
                    hoverinfo="y+name",
                )
            )
    else:
        fig.add_trace(
            go.Box(
                y=df[yield_col].dropna(),
                name="Yield",
                marker_color=COLORS["primary"],
                boxmean="sd",
                fillcolor="rgba(46,125,50,0.25)",
            )
        )

    _apply_layout(fig, "Yield Distribution", hovermode="closest")
    fig.update_yaxes(title_text="Yield")
    return fig


# ──────────────────────────────────────────────
# 📊  3. Year-wise Trend (line chart)
# ──────────────────────────────────────────────

def plot_yearwise_trend(
    df: pd.DataFrame,
    year_col: str,
    value_col: str,
    value_name: str = "Production",
) -> go.Figure:
    """Line chart with markers showing trend over years.

    Parameters
    ----------
    df : pd.DataFrame
    year_col, value_col : str
    value_name : str
        Human-readable label for the value axis.

    Returns
    -------
    go.Figure
    """
    trend = (
        df.groupby(year_col)[value_col]
        .mean()
        .reset_index()
        .sort_values(year_col)
    )

    fig = go.Figure()

    # Gradient-style area fill beneath the line
    fig.add_trace(
        go.Scatter(
            x=trend[year_col],
            y=trend[value_col],
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(46,125,50,0.12)",
            line=dict(color="rgba(0,0,0,0)", width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Main line
    fig.add_trace(
        go.Scatter(
            x=trend[year_col],
            y=trend[value_col],
            mode="lines+markers",
            line=dict(color=COLORS["primary"], width=3, shape="spline"),
            marker=dict(
                size=8,
                color=COLORS["secondary"],
                line=dict(color=COLORS["primary"], width=2),
            ),
            name=value_name,
            hovertemplate=f"Year: %{{x}}<br>{value_name}: %{{y:,.2f}}<extra></extra>",
        )
    )

    _apply_layout(fig, f"Year-wise {value_name} Trend")
    fig.update_xaxes(title_text="Year", dtick=1)
    fig.update_yaxes(title_text=value_name)
    return fig


# ──────────────────────────────────────────────
# 📊  4. Seasonal Performance (grouped bar)
# ──────────────────────────────────────────────

def plot_seasonal_performance(
    df: pd.DataFrame,
    season_col: str,
    value_col: str,
    value_name: str = "Production",
) -> go.Figure:
    """Grouped bar chart by season.

    Parameters
    ----------
    df : pd.DataFrame
    season_col, value_col : str
    value_name : str

    Returns
    -------
    go.Figure
    """
    season_stats = (
        df.groupby(season_col)[value_col]
        .agg(["mean", "median", "sum"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=season_stats[season_col],
            y=season_stats["mean"],
            name=f"Mean {value_name}",
            marker=dict(
                color=COLORS["primary"],
                line=dict(color=COLORS["text"], width=0.5),
            ),
            hovertemplate="%{x}<br>Mean: %{y:,.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Bar(
            x=season_stats[season_col],
            y=season_stats["median"],
            name=f"Median {value_name}",
            marker=dict(
                color=COLORS["secondary"],
                line=dict(color=COLORS["text"], width=0.5),
            ),
            hovertemplate="%{x}<br>Median: %{y:,.2f}<extra></extra>",
        )
    )

    _apply_layout(fig, f"Seasonal {value_name} Performance", barmode="group")
    fig.update_xaxes(title_text="Season")
    fig.update_yaxes(title_text=value_name)
    return fig


# ──────────────────────────────────────────────
# 📊  5. Regional Productivity (horizontal bar)
# ──────────────────────────────────────────────

def plot_regional_productivity(
    df: pd.DataFrame,
    region_col: str,
    value_col: str,
    top_n: int = 15,
) -> go.Figure:
    """Horizontal bar chart of top N regions by average value.

    Parameters
    ----------
    df : pd.DataFrame
    region_col, value_col : str
    top_n : int

    Returns
    -------
    go.Figure
    """
    region_avg = (
        df.groupby(region_col)[value_col]
        .mean()
        .nlargest(top_n)
        .sort_values()
        .reset_index()
    )

    # Build a gradient-like color list from dark green to light green
    n = len(region_avg)
    bar_colors = [
        f"rgba({46 + int((102 - 46) * i / max(n - 1, 1))},"
        f"{125 + int((187 - 125) * i / max(n - 1, 1))},"
        f"{50 + int((106 - 50) * i / max(n - 1, 1))},0.85)"
        for i in range(n)
    ]

    fig = go.Figure(
        go.Bar(
            x=region_avg[value_col],
            y=region_avg[region_col],
            orientation="h",
            marker=dict(color=bar_colors, line=dict(color=COLORS["text"], width=0.4)),
            hovertemplate="%{y}<br>Avg: %{x:,.2f}<extra></extra>",
        )
    )

    _apply_layout(fig, "Regional Productivity Ranking", hovermode="closest")
    fig.update_xaxes(title_text="Average Value")
    fig.update_yaxes(title_text="")
    return fig


# ──────────────────────────────────────────────
# 📊  6. Top Performing Crops (bar chart)
# ──────────────────────────────────────────────

def plot_top_crops(
    df: pd.DataFrame,
    crop_col: str,
    value_col: str,
    top_n: int = 10,
) -> go.Figure:
    """Vertical bar chart of top N crops by total value.

    Parameters
    ----------
    df : pd.DataFrame
    crop_col, value_col : str
    top_n : int

    Returns
    -------
    go.Figure
    """
    crop_totals = (
        df.groupby(crop_col)[value_col]
        .sum()
        .nlargest(top_n)
        .reset_index()
        .sort_values(value_col, ascending=False)
    )

    fig = go.Figure(
        go.Bar(
            x=crop_totals[crop_col],
            y=crop_totals[value_col],
            marker=dict(
                color=COLOR_SEQUENCE[: len(crop_totals)],
                line=dict(color=COLORS["text"], width=0.5),
            ),
            hovertemplate="%{x}<br>Total: %{y:,.0f}<extra></extra>",
        )
    )

    _apply_layout(fig, "Top Performing Crops")
    fig.update_xaxes(title_text="Crop", tickangle=-35)
    fig.update_yaxes(title_text="Total Value")
    return fig


# ──────────────────────────────────────────────
# 📊  7. Production Share (donut / pie chart)
# ──────────────────────────────────────────────

def plot_crop_pie(
    df: pd.DataFrame,
    crop_col: str,
    value_col: str,
) -> go.Figure:
    """Donut chart showing production share by crop.

    Parameters
    ----------
    df : pd.DataFrame
    crop_col, value_col : str

    Returns
    -------
    go.Figure
    """
    shares = (
        df.groupby(crop_col)[value_col]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig = go.Figure(
        go.Pie(
            labels=shares[crop_col],
            values=shares[value_col],
            hole=0.45,
            marker=dict(
                colors=COLOR_SEQUENCE[: len(shares)],
                line=dict(color="#FFFFFF", width=2),
            ),
            textinfo="percent+label",
            textfont=dict(size=11),
            hovertemplate="%{label}<br>Value: %{value:,.0f}<br>Share: %{percent}<extra></extra>",
            pull=[0.03] * len(shares),  # slight "explode" for premium feel
        )
    )

    _apply_layout(fig, "Production Share by Crop", hovermode="closest")
    return fig


# ──────────────────────────────────────────────
# 📊  8. Crop-Region Heatmap
# ──────────────────────────────────────────────

def plot_heatmap(
    df: pd.DataFrame,
    crop_col: str,
    region_col: str,
    value_col: str,
) -> go.Figure:
    """Heatmap of crop × region average value.

    Parameters
    ----------
    df : pd.DataFrame
    crop_col, region_col, value_col : str

    Returns
    -------
    go.Figure
    """
    pivot = (
        df.groupby([crop_col, region_col])[value_col]
        .mean()
        .reset_index()
        .pivot_table(index=crop_col, columns=region_col, values=value_col)
    )

    # Limit dimensions for readability
    top_crops = df[crop_col].value_counts().head(15).index
    top_regions = df[region_col].value_counts().head(15).index
    pivot = pivot.loc[
        pivot.index.isin(top_crops), pivot.columns.isin(top_regions)
    ].dropna(how="all", axis=0).dropna(how="all", axis=1)

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale=[
                [0.0, "#E8F5E9"],
                [0.25, "#A5D6A7"],
                [0.5, "#66BB6A"],
                [0.75, "#2E7D32"],
                [1.0, "#1B5E20"],
            ],
            colorbar=dict(title="Avg Value", tickfont=dict(size=10)),
            hovertemplate="Crop: %{y}<br>Region: %{x}<br>Value: %{z:,.2f}<extra></extra>",
        )
    )

    _apply_layout(
        fig,
        "Crop-Region Yield Heatmap",
        height=max(450, len(pivot) * 28),
        hovermode="closest",
    )
    fig.update_xaxes(title_text="Region", tickangle=-40)
    fig.update_yaxes(title_text="Crop")
    return fig


# ──────────────────────────────────────────────
# 📊  9. Rainfall vs Yield (scatter + trendline)
# ──────────────────────────────────────────────

def plot_rainfall_vs_yield(
    df: pd.DataFrame,
    rain_col: str,
    yield_col: str,
    crop_col: str | None = None,
) -> go.Figure:
    """Scatter plot of rainfall vs yield with OLS trendline.

    Parameters
    ----------
    df : pd.DataFrame
    rain_col, yield_col : str
    crop_col : str or None
        Color points by crop when provided.

    Returns
    -------
    go.Figure
    """
    plot_df = df[[rain_col, yield_col]].dropna()
    if crop_col and crop_col in df.columns:
        plot_df = df[[rain_col, yield_col, crop_col]].dropna()

    fig = go.Figure()

    if crop_col and crop_col in df.columns:
        top_crops = plot_df[crop_col].value_counts().head(8).index.tolist()
        filtered = plot_df[plot_df[crop_col].isin(top_crops)]
        for i, crop in enumerate(top_crops):
            crop_df = filtered[filtered[crop_col] == crop]
            fig.add_trace(
                go.Scatter(
                    x=crop_df[rain_col],
                    y=crop_df[yield_col],
                    mode="markers",
                    marker=dict(
                        size=6,
                        color=COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)],
                        opacity=0.7,
                        line=dict(width=0.5, color="#FFFFFF"),
                    ),
                    name=str(crop),
                    hovertemplate=(
                        f"Crop: {crop}<br>"
                        f"Rainfall: %{{x:,.1f}}<br>"
                        f"Yield: %{{y:,.2f}}<extra></extra>"
                    ),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=plot_df[rain_col],
                y=plot_df[yield_col],
                mode="markers",
                marker=dict(
                    size=7,
                    color=COLORS["sky"],
                    opacity=0.65,
                    line=dict(width=0.5, color="#FFFFFF"),
                ),
                name="Data",
                hovertemplate="Rainfall: %{x:,.1f}<br>Yield: %{y:,.2f}<extra></extra>",
            )
        )

    # OLS trendline (overall)
    rain_vals = plot_df[rain_col].values
    yield_vals = plot_df[yield_col].values
    if len(rain_vals) > 2:
        coeffs = np.polyfit(rain_vals, yield_vals, 1)
        trend_x = np.linspace(rain_vals.min(), rain_vals.max(), 100)
        trend_y = np.polyval(coeffs, trend_x)
        fig.add_trace(
            go.Scatter(
                x=trend_x,
                y=trend_y,
                mode="lines",
                line=dict(color=COLORS["sunset"], width=2.5, dash="dash"),
                name="Trend",
                hoverinfo="skip",
            )
        )

    _apply_layout(fig, "Rainfall vs Yield Analysis", hovermode="closest")
    fig.update_xaxes(title_text="Rainfall")
    fig.update_yaxes(title_text="Yield")
    return fig


# ──────────────────────────────────────────────
# 📊  10. Area vs Production (scatter + trendline)
# ──────────────────────────────────────────────

def plot_area_vs_production(
    df: pd.DataFrame,
    area_col: str,
    prod_col: str,
    crop_col: str | None = None,
) -> go.Figure:
    """Scatter plot of cultivated area vs production with trendline.

    Parameters
    ----------
    df : pd.DataFrame
    area_col, prod_col : str
    crop_col : str or None

    Returns
    -------
    go.Figure
    """
    cols = [area_col, prod_col] + ([crop_col] if crop_col and crop_col in df.columns else [])
    plot_df = df[cols].dropna()

    fig = go.Figure()

    if crop_col and crop_col in df.columns:
        top_crops = plot_df[crop_col].value_counts().head(8).index.tolist()
        filtered = plot_df[plot_df[crop_col].isin(top_crops)]
        for i, crop in enumerate(top_crops):
            crop_df = filtered[filtered[crop_col] == crop]
            fig.add_trace(
                go.Scatter(
                    x=crop_df[area_col],
                    y=crop_df[prod_col],
                    mode="markers",
                    marker=dict(
                        size=6,
                        color=COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)],
                        opacity=0.7,
                        line=dict(width=0.5, color="#FFFFFF"),
                    ),
                    name=str(crop),
                    hovertemplate=(
                        f"Crop: {crop}<br>"
                        f"Area: %{{x:,.1f}}<br>"
                        f"Production: %{{y:,.2f}}<extra></extra>"
                    ),
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=plot_df[area_col],
                y=plot_df[prod_col],
                mode="markers",
                marker=dict(
                    size=7,
                    color=COLORS["primary"],
                    opacity=0.6,
                    line=dict(width=0.5, color="#FFFFFF"),
                ),
                name="Data",
                hovertemplate="Area: %{x:,.1f}<br>Production: %{y:,.2f}<extra></extra>",
            )
        )

    # OLS trendline
    area_vals = plot_df[area_col].values
    prod_vals = plot_df[prod_col].values
    if len(area_vals) > 2:
        coeffs = np.polyfit(area_vals, prod_vals, 1)
        trend_x = np.linspace(area_vals.min(), area_vals.max(), 100)
        trend_y = np.polyval(coeffs, trend_x)
        fig.add_trace(
            go.Scatter(
                x=trend_x,
                y=trend_y,
                mode="lines",
                line=dict(color=COLORS["accent"], width=2.5, dash="dash"),
                name="Trend",
                hoverinfo="skip",
            )
        )

    _apply_layout(fig, "Area vs Production Analysis", hovermode="closest")
    fig.update_xaxes(title_text="Area")
    fig.update_yaxes(title_text="Production")
    return fig


# ──────────────────────────────────────────────
# 📊  11. Yield Trend by Crop (multi-line)
# ──────────────────────────────────────────────

def plot_yield_trend_by_crop(
    df: pd.DataFrame,
    year_col: str,
    yield_col: str,
    crop_col: str,
    top_n: int = 8,
) -> go.Figure:
    """Multi-line chart showing per-crop yield trends over years.

    Parameters
    ----------
    df : pd.DataFrame
    year_col, yield_col, crop_col : str
    top_n : int
        Number of top crops (by frequency) to include.

    Returns
    -------
    go.Figure
    """
    top_crops = df[crop_col].value_counts().head(top_n).index.tolist()
    subset = df[df[crop_col].isin(top_crops)]

    fig = go.Figure()

    for i, crop in enumerate(top_crops):
        crop_trend = (
            subset[subset[crop_col] == crop]
            .groupby(year_col)[yield_col]
            .mean()
            .reset_index()
            .sort_values(year_col)
        )
        fig.add_trace(
            go.Scatter(
                x=crop_trend[year_col],
                y=crop_trend[yield_col],
                mode="lines+markers",
                line=dict(
                    color=COLOR_SEQUENCE[i % len(COLOR_SEQUENCE)],
                    width=2.5,
                    shape="spline",
                ),
                marker=dict(size=5),
                name=str(crop),
                hovertemplate=(
                    f"Crop: {crop}<br>"
                    f"Year: %{{x}}<br>"
                    f"Yield: %{{y:,.2f}}<extra></extra>"
                ),
            )
        )

    _apply_layout(fig, "Crop Yield Trends Over Years")
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Yield")
    return fig


# ──────────────────────────────────────────────
# 📊  12. Regional Productivity Classification (pie)
# ──────────────────────────────────────────────

def plot_regional_category(category_df: pd.DataFrame) -> go.Figure:
    """Pie chart of High / Medium / Low productivity categories.

    Parameters
    ----------
    category_df : pd.DataFrame
        Must contain columns: region, avg_yield, category.

    Returns
    -------
    go.Figure
    """
    cat_counts = category_df["category"].value_counts().reset_index()
    cat_counts.columns = ["category", "count"]

    # Map each category label to a meaningful color
    cat_color_map = {
        "High": COLORS["primary"],
        "Medium": COLORS["accent"],
        "Low": COLORS["sunset"],
    }
    cat_colors = [
        cat_color_map.get(c, COLORS["earth"]) for c in cat_counts["category"]
    ]

    fig = go.Figure(
        go.Pie(
            labels=cat_counts["category"],
            values=cat_counts["count"],
            hole=0.40,
            marker=dict(
                colors=cat_colors,
                line=dict(color="#FFFFFF", width=2),
            ),
            textinfo="percent+label",
            textfont=dict(size=13, color=COLORS["text"]),
            hovertemplate="%{label}<br>Regions: %{value}<br>Share: %{percent}<extra></extra>",
            pull=[0.04 if c == "High" else 0 for c in cat_counts["category"]],
        )
    )

    _apply_layout(fig, "Regional Productivity Classification", hovermode="closest")
    return fig


# ──────────────────────────────────────────────
# 📊  13. Prediction Chart (actual vs predicted)
# ──────────────────────────────────────────────

def plot_prediction_chart(
    y_actual,
    y_predicted,
    title: str = "Model Predictions",
) -> go.Figure:
    """Scatter plot of actual vs predicted values with a 45° reference line.

    Parameters
    ----------
    y_actual : array-like
        Ground-truth values.
    y_predicted : array-like
        Model predictions.
    title : str
        Chart title.

    Returns
    -------
    go.Figure
    """
    y_actual = np.asarray(y_actual)
    y_predicted = np.asarray(y_predicted)

    fig = go.Figure()

    # 45-degree reference line
    min_val = min(y_actual.min(), y_predicted.min())
    max_val = max(y_actual.max(), y_predicted.max())
    pad = (max_val - min_val) * 0.05
    ref = [min_val - pad, max_val + pad]

    fig.add_trace(
        go.Scatter(
            x=ref,
            y=ref,
            mode="lines",
            line=dict(color="#B0BEC5", width=2, dash="dot"),
            name="Perfect Prediction",
            hoverinfo="skip",
        )
    )

    # Data points
    fig.add_trace(
        go.Scatter(
            x=y_actual,
            y=y_predicted,
            mode="markers",
            marker=dict(
                size=7,
                color=COLORS["primary"],
                opacity=0.65,
                line=dict(width=0.5, color="#FFFFFF"),
            ),
            name="Predictions",
            hovertemplate="Actual: %{x:,.2f}<br>Predicted: %{y:,.2f}<extra></extra>",
        )
    )

    _apply_layout(fig, title, hovermode="closest")
    fig.update_xaxes(title_text="Actual", range=ref)
    fig.update_yaxes(title_text="Predicted", range=ref, scaleanchor="x", scaleratio=1)
    return fig


# ──────────────────────────────────────────────
# 📊  14. Feature Importance (horizontal bar)
# ──────────────────────────────────────────────

def plot_feature_importance(
    importances,
    feature_names,
) -> go.Figure:
    """Horizontal bar chart of feature importances.

    Parameters
    ----------
    importances : array-like
        Numeric importance scores.
    feature_names : list[str]
        Corresponding feature names.

    Returns
    -------
    go.Figure
    """
    # Handle dict input: {feature_name: importance_score}
    if isinstance(importances, dict):
        names = np.asarray(list(importances.keys()))
        imp = np.asarray(list(importances.values()), dtype=float)
    else:
        imp = np.asarray(importances, dtype=float)
        names = np.asarray(feature_names)

    # Sort ascending (plotly draws bottom-to-top)
    order = np.argsort(imp)
    imp = imp[order]
    names = names[order]

    # Gradient-like bar colors from earth to primary
    n = len(imp)
    bar_colors = [
        f"rgba({46 + int((141 - 46) * i / max(n - 1, 1))},"
        f"{125 + int((110 - 125) * i / max(n - 1, 1))},"
        f"{50 + int((99 - 50) * i / max(n - 1, 1))},0.85)"
        for i in range(n)
    ]

    fig = go.Figure(
        go.Bar(
            x=imp,
            y=names,
            orientation="h",
            marker=dict(color=bar_colors, line=dict(color=COLORS["text"], width=0.4)),
            hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
        )
    )

    _apply_layout(fig, "Feature Importance", hovermode="closest")
    fig.update_xaxes(title_text="Importance Score")
    fig.update_yaxes(title_text="")
    return fig
