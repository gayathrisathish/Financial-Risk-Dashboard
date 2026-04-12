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
			hovertemplate="Stock: %{y}<br>Volatility: %{x}<extra></extra>",
		)
	)
	fig.update_layout(
		title="Annualised Volatility by Stock",
		xaxis_title="Volatility (%)",
		yaxis_title="Ticker",
		plot_bgcolor="rgba(0,0,0,0)",
		paper_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		margin=dict(l=20, r=20, t=40, b=20),
		showlegend=False,
	)
	fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False, tickfont=dict(size=11))
	fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False, tickfont=dict(size=11))
	return fig
