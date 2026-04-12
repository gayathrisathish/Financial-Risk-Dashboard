"""Stress test chart for RiskLens."""

from __future__ import annotations

import plotly.graph_objects as go


def build_stress_chart(daily_returns, benchmark_returns, period_name) -> go.Figure:
	"""Build stress test performance chart comparing portfolio vs Nifty 50."""

	fig = go.Figure()

	# Add portfolio line (blue)
	if daily_returns is not None and not daily_returns.empty:
		fig.add_trace(
			go.Scatter(
				x=daily_returns.index,
				y=daily_returns.values,
				mode="lines",
				name="Portfolio",
				line=dict(color="#1e3a8a", width=2.5),
				hovertemplate="<b>Portfolio</b><br>Date: %{x|%Y-%m-%d}<br>Indexed value: %{y:.2f}<extra></extra>",
			)
		)

	# Add benchmark line (grey dashed)
	if benchmark_returns is not None and not benchmark_returns.empty:
		fig.add_trace(
			go.Scatter(
				x=benchmark_returns.index,
				y=benchmark_returns.values,
				mode="lines",
				name="Nifty 50",
				line=dict(color="#9ca3af", width=2.5, dash="dash"),
				hovertemplate="<b>Nifty 50</b><br>Date: %{x|%Y-%m-%d}<br>Indexed value: %{y:.2f}<extra></extra>",
			)
		)

	# Add shaded area when portfolio is below benchmark
	if (
		daily_returns is not None
		and not daily_returns.empty
		and benchmark_returns is not None
		and not benchmark_returns.empty
	):
		common_index = daily_returns.index.intersection(benchmark_returns.index)
		if not common_index.empty:
			portfolio_vals = daily_returns.loc[common_index]
			benchmark_vals = benchmark_returns.loc[common_index]

			# Create fill between where portfolio < benchmark
			fig.add_trace(
				go.Scatter(
					x=common_index.tolist() + common_index.tolist()[::-1],
					y=portfolio_vals.tolist() + benchmark_vals.tolist()[::-1],
					fill="toself",
					fillcolor="rgba(220, 38, 38, 0.15)",
					line=dict(color="rgba(255,255,255,0)"),
					showlegend=False,
					hoverinfo="skip",
					name="Underperformance",
				)
			)

	fig.update_layout(
		title=dict(
			text=f"<b>Portfolio vs Nifty 50 during {period_name}</b>",
			font=dict(size=18),
		),
		xaxis=dict(
			title=dict(text="Date", font=dict(size=12)),
			tickfont=dict(size=11),
			gridcolor="rgba(128,128,128,0.15)",
			showgrid=True,
			showline=False,
			zeroline=False,
		),
		yaxis=dict(
			title=dict(text="Indexed value (100 = start)", font=dict(size=12)),
			tickfont=dict(size=11),
			gridcolor="rgba(128,128,128,0.15)",
			showgrid=True,
			showline=False,
			zeroline=False,
		),
		plot_bgcolor="rgba(0,0,0,0)",
		paper_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		hovermode="x unified",
		legend=dict(
			orientation="h",
			yanchor="top",
			y=0.99,
			xanchor="left",
			x=0.01,
			bgcolor="rgba(0,0,0,0)",
			bordercolor="rgba(0,0,0,0)",
			borderwidth=1,
		),
		margin=dict(l=20, r=20, t=40, b=20),
		height=380,
	)

	return fig
