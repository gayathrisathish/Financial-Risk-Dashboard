"""Volatility bar chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def _volatility_color(vol: float) -> str:
	"""Map volatility values to risk-level colors."""
	if vol < 0.2:
		return "#2E7D32"
	if vol <= 0.4:
		return "#FFB300"
	return "#C62828"


def build_volatility_chart(volatility: pd.Series) -> go.Figure:
	"""Build a horizontal volatility bar chart with risk-level coloring."""
	fig = go.Figure()

	if volatility.empty:
		fig.update_layout(title="Annualised Volatility by Stock")
		return fig

	vol = volatility.dropna().sort_values(ascending=True)
	if vol.empty:
		fig.update_layout(title="Annualised Volatility by Stock")
		return fig

	colors = [_volatility_color(float(v)) for v in vol.values]
	fig.add_trace(
		go.Bar(
			x=vol.values,
			y=vol.index.tolist(),
			orientation="h",
			marker=dict(color=colors),
			hovertemplate="Stock: %{y}<br>Volatility: %{x:.2%}<extra></extra>",
		)
	)
	fig.update_layout(
		title="Annualised Volatility by Stock",
		xaxis_title="Volatility (%)",
		yaxis_title="Ticker",
		plot_bgcolor="white",
		paper_bgcolor="white",
		font=dict(family="Inter, sans-serif", color="#1a1a2e"),
		margin=dict(l=20, r=20, t=40, b=20),
		legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
	)
	fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0", showline=False, tickfont=dict(size=11), tickformat=".0%")
	fig.update_yaxes(showgrid=True, gridcolor="#f0f0f0", showline=False, tickfont=dict(size=11))
	return fig
