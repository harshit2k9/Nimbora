"""Plotly chart builders with consistent Nimbora styling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from nimbora.utils.aqi import CATEGORY_BREAKPOINTS, CATEGORY_COLORS, CATEGORY_ICONS, CATEGORY_NAMES, aqi_category


def aqi_color(value: float) -> str:
    return CATEGORY_COLORS.get(aqi_category(value), "#999999")


def add_category_lines(fig: go.Figure) -> go.Figure:
    for edge, name in zip(CATEGORY_BREAKPOINTS[1:-1], CATEGORY_NAMES):
        fig.add_hline(y=edge, line_dash="dot", line_color="rgba(120,120,120,0.5)", line_width=1,
                      annotation_text=name, annotation_position="top left", annotation_font_size=10)
    return fig


def fig_station_map(df: pd.DataFrame, value_col: str = "latest_aqi", label_col: str = "station_name",
                    height: int = 560, color_title: str = "Latest AQI (observed)") -> go.Figure:
    d = df.dropna(subset=["latitude", "longitude"]).copy()
    if value_col not in d.columns:
        d[value_col] = np.nan
    d["category"] = d[value_col].apply(lambda v: aqi_category(v) if pd.notna(v) else "No data")
    d["icon"] = d["category"].map(lambda c: CATEGORY_ICONS.get(c, "○"))
    d["label"] = d[label_col].astype(str) + " " + d["icon"]
    hover = {"City": "City", "State": "State", "category": "Category"}
    if value_col in d.columns:
        hover[value_col] = value_col
    fig = px.scatter_map(
        d, lat="latitude", lon="longitude", color=value_col, hover_name="label",
        hover_data=hover, zoom=3.3, height=height, center={"lat": 22.5, "lon": 79.5},
        color_continuous_scale=[
            (0.0, CATEGORY_COLORS["Good"]), (0.10, CATEGORY_COLORS["Good"]),
            (0.20, CATEGORY_COLORS["Satisfactory"]), (0.40, CATEGORY_COLORS["Moderate"]),
            (0.60, CATEGORY_COLORS["Poor"]), (0.80, CATEGORY_COLORS["Very Poor"]),
            (1.0, CATEGORY_COLORS["Severe"]),
        ], range_color=[0, 500], size_max=16,
    )
    fig.update_traces(marker=dict(size=11, opacity=0.9))
    fig.update_layout(map_style="carto-positron", margin=dict(l=0, r=0, t=10, b=0),
                      coloraxis_colorbar=dict(title=color_title))
    return fig


def fig_forecast(history: pd.DataFrame, trajectory: pd.DataFrame, title: str = "Observed history and forecast",
                 yaxis_title: str = "AQI (CPCB scale, 0-500)", add_lines: bool = True) -> go.Figure:
    """Observed history (solid) plus forecast trajectory (dashed) with prediction interval band."""
    fig = go.Figure()
    if history is not None and len(history):
        fig.add_trace(go.Scatter(
            x=history["ts"], y=history["value"], mode="lines+markers", name="Observed (measured)",
            line=dict(color="#1f3b57", width=2), marker=dict(size=3),
        ))
    if trajectory is not None and len(trajectory):
        t = trajectory.sort_values("ts")
        fig.add_trace(go.Scatter(x=t["ts"], y=t["upper"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=t["ts"], y=t["lower"], mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(42,111,151,0.18)", name="90% prediction interval", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=t["ts"], y=t["predicted"], mode="lines+markers", name="Forecast (predicted)",
            line=dict(color="#e07a1f", width=2.5, dash="dash"), marker=dict(size=7, symbol="diamond"),
        ))
        fig.add_vline(x=t["ts"].iloc[0], line_dash="dash", line_color="gray")
    fig.update_layout(title=title, xaxis_title="Time (IST)", yaxis_title=yaxis_title,
                      legend=dict(orientation="h", y=-0.2), margin=dict(l=10, r=10, t=50, b=10), height=430)
    if add_lines:
        add_category_lines(fig)
    return fig


def fig_live_aqi(history: pd.DataFrame, forecast: pd.DataFrame,
                 title: str = "Last 24 hours and next 24 hours") -> go.Figure:
    """Live AQI chart: past hours (solid) and forecast hours (dashed)."""
    fig = go.Figure()
    if history is not None and len(history):
        fig.add_trace(go.Scatter(
            x=history["ts"], y=history["value"], mode="lines+markers", name="Last 24 h (live)",
            line=dict(color="#0f172a", width=2.5, shape="spline"), marker=dict(size=4),
        ))
    if forecast is not None and len(forecast):
        fig.add_trace(go.Scatter(
            x=forecast["ts"], y=forecast["value"], mode="lines+markers", name="Next 24 h (forecast)",
            line=dict(color="#0f766e", width=2.5, dash="dash", shape="spline"),
            marker=dict(size=4, symbol="diamond"),
        ))
        if len(history):
            fig.add_vline(x=history["ts"].iloc[-1], line_dash="dot", line_color="#94a3b8")
    fig.update_layout(title=title, xaxis_title="Time (IST)", yaxis_title="AQI (CPCB scale, 0-500)",
                      legend=dict(orientation="h", y=-0.22), margin=dict(l=10, r=10, t=50, b=10), height=420,
                      hovermode="x unified")
    add_category_lines(fig)
    return fig


def fig_line(df: pd.DataFrame, x: str, y: str, title: str, yaxis: str = "AQI", color: str | None = None):
    fig = px.line(df, x=x, y=y, title=title, color=color)
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), height=380, xaxis_title="Time (IST)", yaxis_title=yaxis)
    return fig


def fig_category_colors(values) -> list[str]:
    return [aqi_color(v) for v in values]
