"""Monte Carlo VaR histogram chart for RiskLens."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def build_monte_carlo_var_chart(simulated_returns, var_pct, confidence=0.95):
    """Build histogram chart of simulated returns with VaR cut-off marker."""
    values = np.asarray(simulated_returns, dtype=float)
    if values.size == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="No Monte Carlo simulation data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14),
        )
        fig.update_layout(
            height=420,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    var_x = -abs(float(var_pct)) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=values * 100.0,
            nbinsx=70,
            marker=dict(color="#2f6f93", line=dict(width=0)),
            opacity=0.82,
            name="Simulated returns",
        )
    )

    fig.add_vline(
        x=var_x,
        line_width=2,
        line_dash="dash",
        line_color="#e63946",
    )

    fig.add_annotation(
        x=var_x,
        y=1.02,
        yref="paper",
        text=f"VaR {confidence * 100:.0f}%: {abs(var_x):.2f}%",
        showarrow=False,
        font=dict(size=12, color="#e63946"),
        xanchor="left",
    )

    fig.update_layout(
        title="Monte Carlo Return Distribution",
        xaxis=dict(title="Simulated Portfolio Return (%)"),
        yaxis=dict(title="Frequency"),
        bargap=0.03,
        height=460,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=30, r=20, t=55, b=35),
        showlegend=False,
    )

    return fig
