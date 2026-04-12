"""Jensen's Alpha visualization for RiskLens."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from risk.metrics import calculate_alpha


def build_alpha_comparison_chart(
	portfolio_return_dict: dict,
	benchmark_return_dict: dict,
	alpha_dict: dict,
	market_config: dict,
) -> go.Figure:
	"""Build a side-by-side grouped bar chart comparing portfolio vs benchmark returns.
	
	Left chart: Portfolio vs benchmark vs CAPM expected return
	Right chart: Per-stock returns vs Nifty 50 return
	"""
	fig = make_subplots(
		rows=1,
		cols=2,
		subplot_titles=[
			"Portfolio vs Benchmark Return",
			"Individual Stock Returns vs Nifty 50",
		],
		specs=[[{}, {}]],
	)
	
	# Left chart: Return comparison
	portfolio_ann_ret = (
		alpha_dict.get("ann_portfolio_return", 0) * 100
	)
	market_ann_ret = (
		alpha_dict.get("ann_market_return", 0) * 100
	)
	expected_ret = (
		alpha_dict.get("expected_return", 0) * 100
	)
	
	# Determine color for portfolio return
	portfolio_color = "#2d6a4f" if portfolio_ann_ret > 0 else "#e63946"
	
	fig.add_trace(
		go.Bar(
			x=["Annualised Return"],
			y=[portfolio_ann_ret],
			name="Portfolio",
			marker_color=portfolio_color,
			text=f"{portfolio_ann_ret:.1f}%",
			textposition="auto",
		),
		row=1,
		col=1,
	)
	
	fig.add_trace(
		go.Bar(
			x=["Annualised Return"],
			y=[market_ann_ret],
			name=market_config.get("benchmark_name", "Nifty 50"),
			marker_color="#808080",
			text=f"{market_ann_ret:.1f}%",
			textposition="auto",
		),
		row=1,
		col=1,
	)
	
	fig.add_trace(
		go.Bar(
			x=["Annualised Return"],
			y=[expected_ret],
			name="CAPM Expected",
			marker=dict(
				color="rgba(70,130,180,0.3)",
				line=dict(color="#4682b4", width=2)
			),
			text=f"{expected_ret:.1f}%",
			textposition="auto",
		),
		row=1,
		col=1,
	)
	
	# Right chart: Per-stock vs benchmark
	per_stock_returns = portfolio_return_dict.get("per_stock_returns", {})
	benchmark_return = benchmark_return_dict.get("total_return", 0) * 100
	
	tickers = list(per_stock_returns.keys())
	returns_pct = [
		per_stock_returns[t] * 100 for t in tickers
	]
	
	colors = [
		"#2d6a4f" if ret >= benchmark_return else "#e63946"
		for ret in returns_pct
	]
	
	fig.add_trace(
		go.Bar(
			x=tickers,
			y=returns_pct,
			name="Stock Return",
			marker_color=colors,
			text=[f"{ret:.1f}%" for ret in returns_pct],
			textposition="auto",
		),
		row=1,
		col=2,
	)
	
	# Add benchmark line
	fig.add_hline(
		y=benchmark_return,
		line_dash="dash",
		line_color="#808080",
		annotation_text=f"{market_config.get('benchmark_name', 'Nifty 50')} ({benchmark_return:.1f}%)",
		annotation_position="right",
		row=1,
		col=2,
	)
	
	# Update layout
	fig.update_xaxes(title_text="", row=1, col=1)
	fig.update_xaxes(title_text="Ticker", row=1, col=2)
	fig.update_yaxes(title_text="Return (%)", row=1, col=1)
	fig.update_yaxes(title_text="Return (%)", row=1, col=2)
	
	fig.update_layout(
		plot_bgcolor="rgba(0,0,0,0)",
		paper_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		height=380,
		margin=dict(l=20, r=20, t=60, b=20),
		showlegend=True,
		barmode="group",
	)
	
	return fig


def build_rolling_alpha_chart(
	portfolio_returns_series: pd.Series,
	market_returns_series: pd.Series,
	risk_free_rate: float = 0.065,
	window: int = 60,
) -> go.Figure:
	"""Build a line chart showing rolling window alpha over time.
	
	Calculates rolling alpha for each window and displays it as a colored
	scatter plot with green above 0 and red below 0.
	"""
	fig = go.Figure()
	
	if len(portfolio_returns_series) < window:
		fig.add_annotation(
			text="Insufficient data for rolling alpha calculation",
			showarrow=False,
		)
		fig.update_layout(
			title="Rolling 60-day Alpha vs Nifty 50",
			plot_bgcolor="rgba(0,0,0,0)",
			paper_bgcolor="rgba(0,0,0,0)",
			font=dict(family="Inter, sans-serif"),
		)
		return fig
	
	# Align series
	aligned = pd.concat(
		[portfolio_returns_series, market_returns_series],
		axis=1,
		keys=["portfolio", "market"],
		join="inner"
	).dropna()
	
	if len(aligned) < window:
		fig.add_annotation(
			text="Insufficient data for rolling alpha calculation",
			showarrow=False,
		)
		fig.update_layout(
			title="Rolling 60-day Alpha vs Nifty 50",
			plot_bgcolor="rgba(0,0,0,0)",
			paper_bgcolor="rgba(0,0,0,0)",
			font=dict(family="Inter, sans-serif"),
		)
		return fig
	
	dates = []
	alphas = []
	colors = []
	
	# Calculate rolling alpha
	for i in range(len(aligned) - window + 1):
		window_data = aligned.iloc[i : i + window]
		window_port = window_data["portfolio"]
		window_market = window_data["market"]
		
		alpha_result = calculate_alpha(
			window_port,
			window_market,
			risk_free_rate
		)
		
		alpha_value = alpha_result["alpha"]
		alphas.append(alpha_value * 100)  # Convert to percentage
		colors.append("#2d6a4f" if alpha_value > 0 else "#e63946")
		dates.append(window_data.index[-1])
	
	# Create scatter plot with color by alpha value
	fig.add_trace(
		go.Scatter(
			x=dates,
			y=alphas,
			mode="lines+markers",
			name="Rolling Alpha",
			line=dict(color="rgba(70,130,180,0.5)", width=2),
			marker=dict(
				size=6,
				color=colors,
				line=dict(width=0),
			),
		)
	)
	
	# Add shaded regions
	fig.add_hline(y=0, line_dash="dash", line_color="rgba(128,128,128,0.5)")
	
	# Add shaded area above 0 (green)
	fig.add_hrect(
		y0=0,
		y1=max(alphas) if alphas else 5,
		annotation_text="Outperforming",
		annotation_position="right",
		fillcolor="rgba(45,106,79,0.2)",
		layer="below",
		line_width=0,
	)
	
	# Add shaded area below 0 (red)
	fig.add_hrect(
		y0=min(alphas) if alphas else -5,
		y1=0,
		annotation_text="Underperforming",
		annotation_position="right",
		fillcolor="rgba(230,57,70,0.2)",
		layer="below",
		line_width=0,
	)
	
	fig.update_layout(
		title="Rolling 60-day Alpha vs Nifty 50",
		xaxis_title="Date",
		yaxis_title="Alpha (%)",
		plot_bgcolor="rgba(0,0,0,0)",
		paper_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		height=380,
		margin=dict(l=20, r=20, t=40, b=20),
		hovermode="x unified",
		showlegend=True,
	)
	
	fig.update_yaxes(zeroline=True, zerolinewidth=1, zerolinecolor="rgba(128,128,128,0.3)")
	
	return fig
