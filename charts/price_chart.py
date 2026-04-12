"""Price chart utilities for RiskLens."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


BENCHMARK_TICKER = "^NSEI"


def build_price_chart(prices: pd.DataFrame) -> go.Figure:
	"""Build an interactive multi-line price chart for non-benchmark tickers."""
	fig = go.Figure()

	if prices.empty:
		fig.update_layout(title="Price History")
		return fig

	stock_prices = prices.drop(columns=[BENCHMARK_TICKER], errors="ignore").dropna(how="all")
	if stock_prices.empty:
		fig.update_layout(title="Price History")
		return fig

	long_df = stock_prices.reset_index().melt(
		id_vars=stock_prices.index.name or "index",
		var_name="Ticker",
		value_name="Price",
	)
	date_col = stock_prices.index.name or "index"
	long_df = long_df.rename(columns={date_col: "Date"}).dropna(subset=["Price"])

	fig = px.line(
		long_df,
		x="Date",
		y="Price",
		color="Ticker",
		title="Price History",
	)
	fig.update_traces(
		hovertemplate="Date: %{x|%Y-%m-%d}<br>Stock: %{fullData.name}<br>Price: ₹%{y}<extra></extra>"
	)
	fig.update_layout(
		xaxis_title="Date",
		yaxis_title="Price (₹)",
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
	fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", showline=False, zeroline=False, tickfont=dict(size=11))
	return fig
