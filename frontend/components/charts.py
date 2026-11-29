"""Plotly Visualizations for FreshCheck AI.

Provides interactive, modern charts matching the active (Dark/Light) design theme.
Includes dataset distributions, binary freshness donuts, food-wise grouped comparisons,
and model probability gauges.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from frontend.config import (
    CATEGORY_METRICS,
    CLASS_COLORS,
    DATASET_SPLITS,
    FRESHNESS_CLASSES,
    SUPPORTED_CATEGORIES,
    TOTAL_DATASET_IMAGES,
    TOTAL_FRESH_IMAGES,
    TOTAL_SPOILED_IMAGES,
)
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
    """Create a horizontal bar chart displaying binary prediction probabilities (Fresh & Spoiled)."""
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
            text="Binary Probability Distribution",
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
        height=180,
        margin=dict(l=10, r=20, t=35, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_dataset_freshness_donut(theme_name: Optional[str] = None) -> go.Figure:
    """Create a high-impact donut chart displaying the actual 19,522 image Freshness distribution."""
    palette = get_theme_palette(theme_name or get_current_theme())

    labels = ["Fresh (8,793)", "Spoiled (10,729)"]
    values = [TOTAL_FRESH_IMAGES, TOTAL_SPOILED_IMAGES]
    colors = ["#10B981", "#EF4444"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker=dict(colors=colors, line=dict(color=palette["bg_surface"], width=2.5)),
                textinfo="percent+label",
                textposition="outside",
                textfont=dict(size=12, color=palette["text_primary"], family="Plus Jakarta Sans"),
                hoverinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        title=dict(
            text="Overall Freshness Distribution (19,522 Images)",
            font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans"),
        ),
        annotations=[
            dict(
                text="<b>19,522</b><br><span style='font-size:11px;color:#94A3B8'>Total Images</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color=palette["text_primary"], family="Plus Jakarta Sans"),
                showarrow=False,
            )
        ],
        showlegend=False,
        height=320,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_food_distribution_bar_chart(theme_name: Optional[str] = None) -> go.Figure:
    """Create a grouped bar chart comparing Fresh and Spoiled image counts across all 6 food categories."""
    palette = get_theme_palette(theme_name or get_current_theme())

    categories = list(SUPPORTED_CATEGORIES)
    fresh_counts = [CATEGORY_METRICS[c]["fresh"] for c in categories]
    spoiled_counts = [CATEGORY_METRICS[c]["spoiled"] for c in categories]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fresh",
            x=categories,
            y=fresh_counts,
            marker_color="#10B981",
            text=[f"{v:,}" for v in fresh_counts],
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=11, family="Plus Jakarta Sans"),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Spoiled",
            x=categories,
            y=spoiled_counts,
            marker_color="#EF4444",
            text=[f"{v:,}" for v in spoiled_counts],
            textposition="auto",
            textfont=dict(color="#FFFFFF", size=11, family="Plus Jakarta Sans"),
        )
    )

    fig.update_layout(
        barmode="group",
        title=dict(
            text="Food-Wise Distribution: Fresh vs. Spoiled (6 Categories)",
            font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            title=dict(text="Food Category", font=dict(color=palette["text_muted"])),
            tickfont=dict(color=palette["text_primary"], size=12),
            gridcolor=palette["border_color"],
        ),
        yaxis=dict(
            title=dict(text="Number of Images", font=dict(color=palette["text_muted"])),
            tickfont=dict(color=palette["text_muted"]),
            gridcolor=palette["border_color"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=palette["text_primary"]),
        ),
        height=360,
        margin=dict(l=20, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_dataset_splits_chart(theme_name: Optional[str] = None) -> go.Figure:
    """Create stacked bar chart showing Training, Validation, and Testing splits."""
    palette = get_theme_palette(theme_name or get_current_theme())

    splits = ["Training (70%)", "Validation (15%)", "Testing (15%)"]
    fresh = [DATASET_SPLITS["Training"]["fresh"], DATASET_SPLITS["Validation"]["fresh"], DATASET_SPLITS["Testing"]["fresh"]]
    spoiled = [DATASET_SPLITS["Training"]["spoiled"], DATASET_SPLITS["Validation"]["spoiled"], DATASET_SPLITS["Testing"]["spoiled"]]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Fresh",
            x=splits,
            y=fresh,
            marker_color="#10B981",
            text=[f"Fresh: {v:,}" for v in fresh],
            textposition="inside",
            textfont=dict(color="#FFFFFF", size=11),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Spoiled",
            x=splits,
            y=spoiled,
            marker_color="#EF4444",
            text=[f"Spoiled: {v:,}" for v in spoiled],
            textposition="inside",
            textfont=dict(color="#FFFFFF", size=11),
        )
    )

    fig.update_layout(
        barmode="stack",
        title=dict(
            text="Dataset Split Distribution (13,659 Train · 2,924 Val · 2,939 Test)",
            font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans"),
        ),
        xaxis=dict(
            tickfont=dict(color=palette["text_primary"], size=12),
            gridcolor=palette["border_color"],
        ),
        yaxis=dict(
            title=dict(text="Total Images", font=dict(color=palette["text_muted"])),
            tickfont=dict(color=palette["text_muted"]),
            gridcolor=palette["border_color"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=palette["text_primary"]),
        ),
        height=340,
        margin=dict(l=20, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_category_distribution_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create an interactive donut chart of user evaluation records."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Evaluation History Breakdown", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No scan records found", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    col_name = "food_category" if "food_category" in df.columns else "category"
    if col_name not in df.columns:
        df[col_name] = "Unknown"

    cat_counts = df[col_name].value_counts().reset_index()
    cat_counts.columns = ["Category", "Count"]

    color_palette = ["#10B981", "#3B82F6", "#F59E0B", "#8B5CF6", "#EC4899", "#14B8A6"]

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
        title=dict(text="User Scans by Category", font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans")),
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
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_freshness_donut_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create donut chart comparing Fresh vs Spoiled for user scans."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Freshness Ratio", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No scan records found", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=280,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    col_name = "prediction_result" if "prediction_result" in df.columns else "predicted_class"
    if col_name not in df.columns:
        df[col_name] = "Unknown"

    counts = df[col_name].value_counts().reset_index()
    counts.columns = ["Status", "Count"]

    color_map = {"Fresh": "#10B981", "Spoiled": "#EF4444"}
    colors = [color_map.get(s, "#94A3B8") for s in counts["Status"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["Status"],
                values=counts["Count"],
                hole=0.55,
                marker=dict(colors=colors, line=dict(color=palette["bg_surface"], width=2)),
                textinfo="percent+label",
                textposition="inside",
                hoverinfo="label+value+percent",
            )
        ]
    )

    fig.update_layout(
        title=dict(text="User Scans Fresh vs. Spoiled", font=dict(size=15, color=palette["text_primary"], family="Plus Jakarta Sans")),
        showlegend=False,
        height=300,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_timeline_chart(history: List[Dict[str, Any]], theme_name: Optional[str] = None) -> go.Figure:
    """Create a timeline chart of past scans."""
    palette = get_theme_palette(theme_name or get_current_theme())
    if not history:
        fig = go.Figure()
        fig.update_layout(
            title=dict(text="Evaluation Activity Timeline", font=dict(size=15, color=palette["text_primary"])),
            annotations=[dict(text="No activity data recorded", showarrow=False, font=dict(size=13, color=palette["text_muted"]))],
            height=260,
            paper_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    df = pd.DataFrame(history)
    ts_col = "created_at" if "created_at" in df.columns else "timestamp"
    res_col = "prediction_result" if "prediction_result" in df.columns else "predicted_class"

    fig = go.Figure()
    if ts_col in df.columns:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(df))),
                y=df.get("confidence", [0.9] * len(df)),
                mode="lines+markers",
                marker=dict(color="#10B981", size=8),
                line=dict(color="#3B82F6", width=2),
                text=df.get(res_col, "Fresh"),
                name="Confidence",
            )
        )

    fig.update_layout(
        title=dict(text="Recent Scan Confidence Timeline", font=dict(size=15, color=palette["text_primary"])),
        xaxis=dict(title="Scan Index", gridcolor=palette["border_color"], tickfont=dict(color=palette["text_muted"])),
        yaxis=dict(title="Confidence", range=[0, 1.05], gridcolor=palette["border_color"], tickfont=dict(color=palette["text_muted"])),
        height=260,
        margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig
