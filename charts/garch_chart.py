"""GARCH forecast chart utilities for RiskLens."""

from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build_garch_forecast_chart(forecast_results):
    """Build combined per-stock and portfolio GARCH forecast figure."""
    per_stock = forecast_results.get("per_stock", {}) if forecast_results else {}
    portfolio = forecast_results.get("portfolio") if forecast_results else None

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=[
            "Volatility: current vs 5-day forecast",
            "Portfolio volatility — next 5 days",
        ],
        vertical_spacing=0.15,
    )

    tickers = []
    current_vals = []
    forecast_vals = []
    forecast_colors = []

    for ticker, f in per_stock.items():
        if f is None:
            continue
        tickers.append(str(ticker).replace(".NS", "").replace(".BO", ""))
        current_vals.append(float(f.get("current_vol", 0.0)) * 100.0)
        forecast_vals.append(float(f.get("day_5_forecast", 0.0)) * 100.0)
        trend = f.get("vol_trend", "stable")
        if trend == "increasing":
            forecast_colors.append("#e63946")
        elif trend == "decreasing":
            forecast_colors.append("#2d6a4f")
        else:
            forecast_colors.append("#1e88e5")

    fig.add_trace(
        go.Bar(
            x=tickers,
            y=current_vals,
            name="Current volatility",
            marker=dict(color="#9ca3af"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=tickers,
            y=forecast_vals,
            name="5-day forecast",
            marker=dict(color=forecast_colors),
        ),
        row=1,
        col=1,
    )

    if portfolio is not None:
        horizon = int(portfolio.get("horizon", 5))
        x_days = [f"Day {i}" for i in range(1, horizon + 1)]
        y_vals = [float(v) * 100.0 for v in portfolio.get("forecast_vols", [])]

        fig.add_trace(
            go.Scatter(
                x=x_days,
                y=y_vals,
                mode="lines+markers",
                name="Portfolio forecast",
                line=dict(color="#1e88e5", width=2),
                marker=dict(size=7, color="#1e88e5"),
            ),
            row=2,
            col=1,
        )

        fig.add_hline(
            y=float(portfolio.get("current_vol", 0.0)) * 100.0,
            line_dash="dash",
            line_color="#9ca3af",
            row=2,
            col=1,
        )

    fig.update_layout(
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
        showlegend=True,
        legend=dict(x=0.98, y=0.98, xanchor="right", yanchor="top"),
    )

    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", row=1, col=1)
    fig.update_yaxes(title_text="Annualised volatility (%)", showgrid=True, gridcolor="rgba(128,128,128,0.15)", row=1, col=1)

    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", row=2, col=1)
    fig.update_yaxes(title_text="Annualised volatility (%)", showgrid=True, gridcolor="rgba(128,128,128,0.15)", row=2, col=1)

    return fig


def build_garch_persistence_chart(forecast_results):
    """Build horizontal bar chart of GARCH persistence per stock."""
    per_stock = forecast_results.get("per_stock", {}) if forecast_results else {}

    tickers = []
    persistence_vals = []
    colors = []

    for ticker, f in per_stock.items():
        if f is None:
            continue
        p = float(f.get("persistence", 0.0))
        tickers.append(str(ticker).replace(".NS", "").replace(".BO", ""))
        persistence_vals.append(p)
        if p > 0.95:
            colors.append("#e63946")
        elif p > 0.85:
            colors.append("#f4a261")
        else:
            colors.append("#2d6a4f")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=persistence_vals,
            y=tickers,
            orientation="h",
            marker=dict(color=colors),
            name="Persistence",
        )
    )

    fig.add_vline(
        x=0.95,
        line_dash="dash",
        line_color="#e63946",
        annotation_text="High persistence threshold",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Volatility persistence by stock",
        xaxis_title="Persistence (alpha + beta)",
        yaxis_title="Ticker",
        xaxis=dict(range=[0, 1]),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=50, b=60),
        annotations=[
            dict(
                text="Persistence = α + β. Values near 1 mean volatility shocks last longer.",
                xref="paper",
                yref="paper",
                x=0,
                y=-0.22,
                showarrow=False,
                align="left",
                font=dict(size=12),
            )
        ],
    )

    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(showgrid=False)

    return fig
