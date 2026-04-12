"""Efficient frontier chart utilities for RiskLens."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_frontier_chart(frontier_df, current, max_sharpe_idx, min_vol_idx) -> go.Figure:
    """Build efficient frontier scatter chart with highlighted portfolio markers."""
    fig = go.Figure()

    if frontier_df is None or frontier_df.empty:
        fig.update_layout(
            title="Efficient Frontier",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            template="plotly_white",
        )
        return fig

    x = frontier_df["annual_vol"] * 100.0
    y = frontier_df["annual_return"] * 100.0
    sharpe = frontier_df["sharpe_ratio"]

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name="Simulated portfolios",
            marker=dict(
                size=5,
                color=sharpe,
                colorscale="RdYlGn",
                colorbar=dict(title="Sharpe Ratio"),
                showscale=True,
                opacity=0.65,
            ),
            hovertemplate="Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<br>Sharpe: %{marker.color:.2f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[float(current.get("annual_vol", np.nan)) * 100.0],
            y=[float(current.get("annual_return", np.nan)) * 100.0],
            mode="markers",
            name="Your portfolio",
            marker=dict(symbol="star", size=16, color="#2563eb", line=dict(width=1, color="#1e3a8a")),
            hovertemplate="Your portfolio<br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
        )
    )

    if max_sharpe_idx is not None and max_sharpe_idx in frontier_df.index:
        row = frontier_df.loc[max_sharpe_idx]
        fig.add_trace(
            go.Scatter(
                x=[float(row["annual_vol"]) * 100.0],
                y=[float(row["annual_return"]) * 100.0],
                mode="markers",
                name="Max Sharpe",
                marker=dict(symbol="triangle-up", size=15, color="#fbbf24", line=dict(width=1, color="#b45309")),
                hovertemplate="Max Sharpe<br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
            )
        )

    if min_vol_idx is not None and min_vol_idx in frontier_df.index:
        row = frontier_df.loc[min_vol_idx]
        fig.add_trace(
            go.Scatter(
                x=[float(row["annual_vol"]) * 100.0],
                y=[float(row["annual_return"]) * 100.0],
                mode="markers",
                name="Min Volatility",
                marker=dict(symbol="diamond", size=14, color="#0f766e", line=dict(width=1, color="#134e4a")),
                hovertemplate="Min Volatility<br>Volatility: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
            )
        )

    fig.update_layout(
        title="Efficient Frontier",
        xaxis_title="Annual Volatility (%)",
        yaxis_title="Annual Return (%)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False)

    return fig
