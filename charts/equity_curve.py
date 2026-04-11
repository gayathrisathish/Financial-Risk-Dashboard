"""Equity curve chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


BENCHMARK_TICKER = "^NSEI"


def build_equity_curve(prices: pd.DataFrame, starting_value: float = 100000) -> go.Figure:
	"""Build an equally weighted portfolio equity curve from stock prices."""
	fig = go.Figure()

	if prices.empty:
		fig.update_layout(title="Portfolio Equity Curve")
		return fig

	stock_prices = prices.drop(columns=[BENCHMARK_TICKER], errors="ignore").dropna(how="all")
	if stock_prices.empty:
		fig.update_layout(title="Portfolio Equity Curve")
		return fig

	normalized = stock_prices.div(stock_prices.iloc[0]).dropna(how="all")
	portfolio_index = normalized.mean(axis=1)
	portfolio_value = portfolio_index * starting_value

	fig.add_trace(
		go.Scatter(
			x=portfolio_value.index,
			y=portfolio_value.values,
			mode="lines",
			name="Portfolio Value",
			line=dict(color="#1E88E5", width=2),
			fill="tozeroy",
			fillcolor="rgba(30, 136, 229, 0.18)",
			hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: ₹%{y:,.0f}<extra></extra>",
		)
	)
	fig.add_hline(
		y=starting_value,
		line=dict(color="#616161", width=1, dash="dash"),
		annotation_text="Starting Value",
		annotation_position="top left",
	)
	fig.update_layout(
		title="Portfolio Equity Curve",
		xaxis_title="Date",
		yaxis_title="Portfolio Value (₹)",
		plot_bgcolor="white",
		paper_bgcolor="white",
		font=dict(family="Inter, sans-serif", color="#1a1a2e"),
		margin=dict(l=20, r=20, t=40, b=20),
		legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
	)
	fig.update_xaxes(showgrid=True, gridcolor="#f0f0f0", showline=False, tickfont=dict(size=11))
	fig.update_yaxes(
		showgrid=True,
		gridcolor="#f0f0f0",
		showline=False,
		tickfont=dict(size=11),
		tickprefix="₹",
		tickformat=",.0f",
	)
	return fig
