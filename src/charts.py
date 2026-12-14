"""Plotly chart builders. Each function returns a figure; the pages display them.

Colours are set explicitly for meaning (green = good, amber = warning, red = bad)
while backgrounds stay transparent so the charts work in light and dark themes.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config

PRIMARY = "#2563eb"
GOOD = "#16a34a"
WARN = "#d97706"
BAD = "#dc2626"
MUTED = "#6b7280"
REFERENCE_COLOR = "#6b7280"


def _base_layout(fig: go.Figure, height: int = 320, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(text=title, font=dict(size=15)) if title else None,
        margin=dict(l=10, r=10, t=40 if title else 15, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.18)", zeroline=False)
    return fig


def to_local(series: pd.Series) -> pd.Series:
    """Convert a UTC datetime series to the computer's local time zone for display."""
    local_tz = datetime.now().astimezone().tzinfo
    ts = pd.to_datetime(series)
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize("UTC")
    return ts.dt.tz_convert(local_tz).dt.tz_localize(None)


def label(feature: str) -> str:
    return config.FEATURE_LABELS.get(feature, feature)


# --------------------------------------------------------------------------- #
# Overview / monitoring
# --------------------------------------------------------------------------- #
def reliability_gauge(score: float | None) -> go.Figure:
    value = 0.0 if score is None else float(score)
    color = MUTED if score is None else (GOOD if value >= 85 else WARN if value >= 60 else BAD)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"font": {"size": 38}, "valueformat": ".0f" if score is not None else ""},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 60], "color": "rgba(220,38,38,0.16)"},
                {"range": [60, 85], "color": "rgba(217,119,6,0.16)"},
                {"range": [85, 100], "color": "rgba(22,163,74,0.16)"},
            ],
        },
    ))
    fig.update_layout(height=190, margin=dict(l=25, r=25, t=15, b=5), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def reliability_trend(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=to_local(history["ts"]), y=history["reliability_score"], mode="lines+markers",
        line=dict(color=PRIMARY, width=2), marker=dict(size=5), name="Reliability",
        hovertemplate="%{x|%d %b %H:%M}<br>Score %{y:.1f}<extra></extra>",
    ))
    fig.add_hline(y=85, line_dash="dot", line_color=GOOD, opacity=0.6)
    fig.add_hline(y=60, line_dash="dot", line_color=WARN, opacity=0.6)
    fig.update_yaxes(range=[0, 100], title="Score (0-100)")
    fig.update_xaxes(title="Local time")
    return _base_layout(fig, 300, "Reliability score over time (heuristic)")


def quality_trend(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=to_local(history["ts"]), y=history["quality_score"], mode="lines+markers",
        name="Quality score", line=dict(color=PRIMARY, width=2), marker=dict(size=5),
    ))
    fig.add_trace(go.Scatter(
        x=to_local(history["ts"]), y=history["completeness_pct"], mode="lines",
        name="Completeness %", line=dict(color=GOOD, width=1.5, dash="dot"),
    ))
    fig.update_yaxes(range=[0, 101], title="%")
    return _base_layout(fig, 300, "Data quality over time")


def probability_timeline(predictions: pd.DataFrame) -> go.Figure:
    df = predictions.sort_values("observation_time")
    colors = np.where(df["predicted_class"] == 1, BAD, GOOD)
    fig = go.Figure(go.Scatter(
        x=df["observation_time"], y=df["probability"] * 100, mode="lines+markers",
        line=dict(color=PRIMARY, width=2), marker=dict(color=colors, size=8),
        hovertemplate="%{x|%d %b %H:%M} UTC<br>Rain probability %{y:.0f}%<extra></extra>",
        name="Rain probability",
    ))
    fig.add_hline(
        y=config.DECISION_THRESHOLD * 100, line_dash="dot", line_color=MUTED,
        annotation_text="decision threshold", annotation_position="top left",
    )
    fig.update_yaxes(range=[0, 100], title="Model rain probability (%)")
    fig.update_xaxes(title="Hour of the input data (UTC)")
    return _base_layout(fig, 300, "Prediction history (red = rain predicted)")


def window_timeseries(df: pd.DataFrame, features: list[str]) -> go.Figure:
    features = [f for f in features if f in df.columns]
    rows = int(np.ceil(len(features) / 2)) or 1
    fig = make_subplots(rows=rows, cols=2, subplot_titles=[label(f) for f in features], vertical_spacing=0.12)
    for i, feature in enumerate(features):
        fig.add_trace(
            go.Scatter(x=df[config.TIME_COL], y=df[feature], mode="lines",
                       line=dict(color=PRIMARY, width=1.6), showlegend=False,
                       hovertemplate="%{x|%d %b %H:%M} UTC<br>%{y:.2f}<extra></extra>"),
            row=i // 2 + 1, col=i % 2 + 1,
        )
    return _base_layout(fig, 200 * rows + 40)


# --------------------------------------------------------------------------- #
# Model lab
# --------------------------------------------------------------------------- #
def confusion_matrix_fig(cm: list[list[int]]) -> go.Figure:
    z = np.array(cm)
    names = ["No rain", "Rain"]
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"Predicted: {n}" for n in names], y=[f"Actual: {n}" for n in names],
        text=z, texttemplate="%{text}", textfont={"size": 20},
        colorscale=[[0, "rgba(37,99,235,0.07)"], [1, PRIMARY]], showscale=False,
        hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _base_layout(fig, 320, "Confusion matrix (test period)")


def feature_importance_fig(importance: dict[str, float]) -> go.Figure:
    items = sorted(importance.items(), key=lambda kv: kv[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[label(k) for k, _ in items], orientation="h",
        marker_color=PRIMARY, hovertemplate="%{y}: %{x:.3f}<extra></extra>",
    ))
    fig.update_xaxes(title="Importance (share of total)")
    return _base_layout(fig, 320, "Feature importance (from training)")


# --------------------------------------------------------------------------- #
# Drift / data explorer
# --------------------------------------------------------------------------- #
def drift_bar(drift_frame: pd.DataFrame) -> go.Figure:
    tested = drift_frame[drift_frame["tested"]]
    colors = [BAD if d else GOOD for d in tested["drifted"]]
    fig = go.Figure(go.Bar(
        x=[label(f) for f in tested["feature"]], y=tested["ks_statistic"], marker_color=colors,
        customdata=tested["p_value"],
        hovertemplate="%{x}<br>KS statistic %{y:.3f}<br>p-value %{customdata:.4f}<extra></extra>",
    ))
    fig.update_yaxes(title="KS statistic (0 = same, 1 = very different)", range=[0, 1])
    return _base_layout(fig, 300, "Drift per feature (red = possible drift)")


def missing_bar(missing: dict[str, int], n_rows: int) -> go.Figure:
    cols = list(missing)
    pct = [100 * missing[c] / n_rows if n_rows else 0 for c in cols]
    fig = go.Figure(go.Bar(
        x=cols, y=pct, marker_color=[BAD if p > 20 else WARN if p > 0 else GOOD for p in pct],
        customdata=[missing[c] for c in cols],
        hovertemplate="%{x}<br>%{y:.1f}% missing (%{customdata} values)<extra></extra>",
    ))
    fig.update_yaxes(title="% missing", range=[0, max(5, max(pct, default=0) * 1.1)])
    return _base_layout(fig, 280, "Missing values per column")


def histogram_overlay(reference: pd.Series, incoming: pd.Series, feature: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=pd.to_numeric(reference, errors="coerce").dropna(), histnorm="probability density",
        name="Training / reference", marker_color=REFERENCE_COLOR, opacity=0.6, nbinsx=40,
    ))
    fig.add_trace(go.Histogram(
        x=pd.to_numeric(incoming, errors="coerce").dropna(), histnorm="probability density",
        name="Incoming", marker_color=PRIMARY, opacity=0.6, nbinsx=40,
    ))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=label(feature))
    fig.update_yaxes(title="Density")
    return _base_layout(fig, 300, f"{label(feature)}: training vs incoming")


def distribution_hist(values: pd.Series, feature: str) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=pd.to_numeric(values, errors="coerce").dropna(), marker_color=PRIMARY, nbinsx=40,
    ))
    fig.update_xaxes(title=label(feature))
    fig.update_yaxes(title="Count")
    return _base_layout(fig, 280, f"Distribution of {label(feature)}")


def penalties_bar(penalties: dict[str, float]) -> go.Figure:
    names = {
        "missing_or_invalid_cells": "Missing / invalid",
        "implausible_cells": "Implausible values",
        "duplicate_rows": "Duplicates",
        "outlier_cells": "Outliers",
    }
    fig = go.Figure(go.Bar(
        x=[names.get(k, k) for k in penalties], y=list(penalties.values()), marker_color=WARN,
        hovertemplate="%{x}: -%{y:.2f} points<extra></extra>",
    ))
    fig.update_yaxes(title="Points deducted from 100")
    return _base_layout(fig, 260, "Why the quality score is not 100")


def component_bars(components: list[dict[str, Any]]) -> go.Figure:
    measured = [c for c in components if c["score"] is not None]
    fig = go.Figure(go.Bar(
        x=[c["score"] for c in measured][::-1], y=[c["name"] for c in measured][::-1], orientation="h",
        marker_color=[GOOD if c["score"] >= 85 else WARN if c["score"] >= 60 else BAD for c in measured][::-1],
        hovertemplate="%{y}: %{x:.0f}/100<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 100], title="Component score (0-100)")
    return _base_layout(fig, 240, "Reliability components")
