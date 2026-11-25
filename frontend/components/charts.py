"""Plotly Visualizations for FreshCheck AI.

Provides interactive, modern charts matching the active (Light/Dark) design theme.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from frontend.config import CLASS_COLORS, FRESHNESS_CLASSES, SUPPORTED_CATEGORIES
from frontend.theme import get_current_theme, get_theme_palette


def create_confidence_gauge(confidence: float, predicted_class: str, theme_name: Optional[str] = None) -> go.Figure:
    """Create a semi-circle gauge for model confidence adapting to active theme."""
    palette = get_theme_palette(theme_name or get_current_theme())
    is_dark = palette["name"] == "dark"

    conf_pct = round(confidence * 100 if confidence <= 1.0 else confidence, 1)
    bar_color = CLASS_COLORS.get(predicted_class, "#10B981")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=conf_pct,
            number={"suffix": "%", "font": {"size": 36, "color": palette["text_primary"], "family": "Plus Jakarta Sans"}},
            title={"text": "Model Confidence", "font": {"size": 14, "color": palette["text_muted"], "family": "Plus Jakarta Sans"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": palette["border_color"]},
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": palette["bg_surface_subtle"],
                "borderwidth": 1,
                "bordercolor": palette["border_color"],
                "steps": [
                    {"range": [0, 50], "color": "rgba(255,255,255,0.03)" if is_dark else "#F8FAFC"},
                    {"range": [50, 75], "color": "rgba(255,255,255,0.06)" if is_dark else "#F1F5F9"},
                    {"range": [75, 100], "color": "rgba(255,255,255,0.1)" if is_dark else "#E2E8F0"},
                ],
            },
        )
    )

    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_probability_bar_chart(probabilities: Dict[str, float], theme_name: Optional[str] = None) -> go.Figure:
    """Create a horizontal bar chart displaying prediction probabilities for all 3 classes."""
    palette = get_theme_palette(theme_name or get_current_theme())
    classes = list(FRESHNESS_CLASSES)
    values = [round(float(probabilities.get(cls, 0.0)) * 100, 1) for cls in classes]
    colors = [CLASS_COLORS[cls] for cls in classes]
    text_labels = [f"<b>{val}%</b>" for val in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=classes,
            orientation="h",
            marker=dict(color=colors, line=dict(color=palette["bg_surface"], width=1.5)),
            text=text_labels,
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=13, family="Plus Jakarta Sans"),
            hoverinfo="x+y",
        )
    )

    fig.update_layout(
        title=dict(
            text="Class Probability Distribution",
            font=dict(size=14, color=palette["text_primary"], family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            range=[0, 105],
            showgrid=True,
            gridcolor=palette["border_color"],
            title=dict(text="Probability (%)", font=dict(size=12, color=palette["text_muted"])),
            ticksuffix="%",
            tickfont=dict(color=palette["text_muted"]),
        ),
        yaxis=dict(
            autorange="reversed",
            tickfont=dict(size=13, color=palette["text_primary"], family="Plus Jakarta Sans"),
        ),
        height=220,
        margin=dict(l=10, r=20, t=35, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_category_distribution_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create an interactive donut chart of food categories in scan history."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Category Distribution", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No scan data available", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    if "category" not in df.columns:
        df["category"] = "Unknown"

    def format_cat_name(cat: str) -> str:
        if cat in SUPPORTED_CATEGORIES:
            return cat
        return f"{cat} (Legacy)"

    df["display_cat"] = df["category"].apply(format_cat_name)
    cat_counts = df["display_cat"].value_counts().reset_index()
    cat_counts.columns = ["Category", "Count"]

    color_palette = ["#10B981", "#059669", "#6366F1", "#94A3B8", "#F59E0B"]

    fig = px.pie(
        cat_counts,
        values="Count",
        names="Category",
        hole=0.55,
        color_discrete_sequence=color_palette,
    )

    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hoverinfo="label+value+percent",
        marker=dict(line=dict(color=palette["bg_surface"], width=2)),
    )

    fig.update_layout(
        title=dict(text="Category Distribution", font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans")),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color=palette["text_muted"]),
        ),
        height=300,
        margin=dict(l=20, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_freshness_donut_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create a donut chart showing proportions of Fresh, Moderate, and Spoiled items."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Freshness Distribution", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No scan data available", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    counts = {cls: 0 for cls in FRESHNESS_CLASSES}
    actual_counts = df["predicted_class"].value_counts().to_dict()
    for cls, cnt in actual_counts.items():
        if cls in counts:
            counts[cls] = cnt

    labels = [cls for cls, cnt in counts.items() if cnt > 0]
    values = [cnt for cls, cnt in counts.items() if cnt > 0]
    colors = [CLASS_COLORS[cls] for cls in labels]

    if not values:
        labels = list(FRESHNESS_CLASSES)
        values = [0, 0, 0]
        colors = [CLASS_COLORS[cls] for cls in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.6,
            marker=dict(colors=colors, line=dict(color=palette["bg_surface"], width=2)),
            textinfo="percent+value",
            hoverinfo="label+value+percent",
        )
    )

    fig.update_layout(
        title=dict(text="Freshness Quality Breakdown", font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans")),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color=palette["text_muted"]),
        ),
        height=300,
        margin=dict(l=20, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_timeline_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create a chronological timeline of scans by category and freshness."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Scan Activity History", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No scans recorded yet", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    if "timestamp" not in df.columns or df["timestamp"].isna().all():
        df["index_order"] = range(1, len(df) + 1)
        x_col = "index_order"
        x_title = "Scan Index"
    else:
        try:
            df["parsed_time"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("parsed_time")
            x_col = "parsed_time"
            x_title = "Scan Timestamp"
        except Exception:
            df["index_order"] = range(1, len(df) + 1)
            x_col = "index_order"
            x_title = "Scan Index"

    fig = px.scatter(
        df,
        x=x_col,
        y="category",
        color="predicted_class",
        color_discrete_map=CLASS_COLORS,
        size=[12] * len(df),
        hover_data=["predicted_class", "confidence", "category"],
    )

    fig.update_layout(
        title=dict(text="Scan Activity Over Time", font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans")),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color=palette["text_muted"])),
            showgrid=True,
            gridcolor=palette["border_color"],
            tickfont=dict(color=palette["text_muted"]),
        ),
        yaxis=dict(
            title=dict(text="Category", font=dict(color=palette["text_muted"])),
            showgrid=True,
            gridcolor=palette["border_color"],
            tickfont=dict(color=palette["text_muted"]),
        ),
        legend=dict(font=dict(color=palette["text_muted"])),
        height=260,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
