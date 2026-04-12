"""Risk contribution chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def _risk_color(value: float) -> str:
    if value > 40:
        return "#e63946"
    if value >= 20:
        return "#f4a261"
    return "#2d6a4f"


def build_risk_contribution_chart(risk_contrib_df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart for stock-level risk contribution."""
    fig = go.Figure()
    if risk_contrib_df.empty:
        fig.update_layout(title="Risk Contribution by Stock")
        return fig

    data = risk_contrib_df.copy().sort_values("risk_contribution_pct", ascending=True)
    colors = [_risk_color(float(v)) for v in data["risk_contribution_pct"].tolist()]

    fig.add_trace(
        go.Bar(
            x=data["risk_contribution_pct"],
            y=data["ticker"],
            orientation="h",
            marker=dict(color=colors),
            hovertemplate="Stock: %{y}<br>Risk contribution: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Risk Contribution by Stock",
        xaxis_title="Risk contribution (%)",
        yaxis_title="Ticker",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False)
    fig.update_yaxes(showgrid=False, showline=False, zeroline=False)
    return fig
