"""Equity curve chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


BENCHMARK_TICKER = "^NSEI"


def build_equity_curve(portfolio_value: pd.Series) -> go.Figure:
	"""Build a portfolio equity curve from actual transaction-based values."""
	fig = go.Figure()

	if portfolio_value.empty:
		fig.update_layout(title="Portfolio Equity Curve")
		return fig

	fig.add_trace(
		go.Scatter(
			x=portfolio_value.index,
			y=portfolio_value.values,
			mode="lines",
			name="Portfolio Value",
			line=dict(color="#1E88E5", width=2),
			fill="tozeroy",
			fillcolor="rgba(30, 136, 229, 0.18)",
			hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: ₹%{y}<extra></extra>",
		)
	)
	fig.update_layout(
		title="Portfolio Equity Curve",
		xaxis_title="Date",
		yaxis_title="Portfolio Value (₹)",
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
	fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False, tickfont=dict(size=11))
	fig.update_yaxes(
		showgrid=True,
		gridcolor="rgba(128,128,128,0.15)",
		showline=False,
		zeroline=False,
		tickfont=dict(size=11),
		tickprefix="₹",
	)
	return fig
