"""Sector exposure chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_sector_chart(sector_df: pd.DataFrame) -> go.Figure:
    """Build a sector exposure pie chart."""
    fig = go.Figure()
    if sector_df.empty:
        fig.update_layout(title="Portfolio Sector Exposure")
        return fig

    fig = px.pie(
        sector_df,
        names="sector",
        values="exposure_pct",
        title="Portfolio Sector Exposure",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate="Sector: %{label}<br>Exposure: %{value:.1f}%<extra></extra>",
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig
