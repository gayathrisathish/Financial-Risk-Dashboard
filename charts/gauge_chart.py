"""Diversification gauge chart utilities for RiskLens."""

from __future__ import annotations

import plotly.graph_objects as go


def build_diversification_gauge(score: float, label: str) -> go.Figure:
	"""Build a gauge chart for portfolio diversification score."""
	clamped_score = max(0.0, min(100.0, float(score)))
	fig = go.Figure(
		go.Indicator(
			mode="gauge",
			value=clamped_score,
			domain={"x": [0.08, 0.92], "y": [0.24, 0.96]},
			gauge={
				"shape": "angular",
				"axis": {
					"range": [0, 100],
					"tickmode": "array",
					"tickvals": [0, 33, 66, 100],
					"ticktext": ["0", "33", "66", "100"],
					"tickcolor": "#90A4AE",
					"tickwidth": 1,
					"tickfont": {"size": 12, "color": "#607D8B"},
				},
				"bar": {"color": "#1F2937", "thickness": 0.26},
				"steps": [
					{"range": [0, 33], "color": "#F44336"},
					{"range": [33, 66], "color": "#FFB300"},
					{"range": [66, 100], "color": "#43A047"},
				],
				"bgcolor": "rgba(0,0,0,0)",
			},
		)
	)
	fig.update_layout(
		paper_bgcolor="rgba(0,0,0,0)",
		plot_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		margin=dict(l=20, r=20, t=30, b=20),
		height=280,
		annotations=[
			{
				"x": 0.5,
				"y": 0.36,
				"xref": "paper",
				"yref": "paper",
				"text": f"<b>{clamped_score}</b>",
				"showarrow": False,
				"xanchor": "center",
				"yanchor": "middle",
				"font": {"size": 26},
			},
			{
				"x": 0.5,
				"y": 0.2,
				"xref": "paper",
				"yref": "paper",
				"text": label,
				"showarrow": False,
				"xanchor": "center",
				"yanchor": "middle",
				"font": {"size": 14},
			},
			{
				"x": 0.5,
				"y": 0.09,
				"xref": "paper",
				"yref": "paper",
				"text": "Diversification Score",
				"showarrow": False,
				"xanchor": "center",
				"yanchor": "middle",
				"font": {"size": 12},
			}
		],
	)
	return fig


def build_risklens_gauge(score: float, verdict: str) -> go.Figure:
	"""Build a prominent gauge chart for the overall RiskLens score."""
	clamped_score = int(round(max(0.0, min(100.0, float(score)))))
	fig = go.Figure(
		go.Indicator(
			mode="gauge",
			value=clamped_score,
			domain={"x": [0.04, 0.96], "y": [0.3, 0.98]},
			gauge={
				"shape": "angular",
				"axis": {
					"range": [0, 100],
					"tickmode": "array",
					"tickvals": [0, 33, 66, 100],
					"ticktext": ["0", "33", "66", "100"],
					"tickcolor": "#90A4AE",
					"tickwidth": 1,
					"tickfont": {"size": 14, "color": "#607D8B"},
				},
				"bar": {"color": "#0F172A", "thickness": 0.32},
				"steps": [
					{"range": [0, 33], "color": "#F44336"},
					{"range": [33, 66], "color": "#FFB300"},
					{"range": [66, 100], "color": "#43A047"},
				],
				"bgcolor": "rgba(0,0,0,0)",
			},
		)
	)
	fig.update_layout(
		paper_bgcolor="rgba(0,0,0,0)",
		plot_bgcolor="rgba(0,0,0,0)",
		font=dict(family="Inter, sans-serif"),
		margin=dict(l=20, r=20, t=30, b=20),
		height=280,
		annotations=[
			{
				"x": 0.5,
				"y": 0.42,
				"xref": "paper",
				"yref": "paper",
				"text": f"<b>{clamped_score}</b>",
				"showarrow": False,
				"xanchor": "center",
				"yanchor": "middle",
				"font": {"size": 32},
			},
			{
				"x": 0.5,
				"y": 0.24,
				"xref": "paper",
				"yref": "paper",
				"text": verdict,
				"showarrow": False,
				"xanchor": "center",
				"yanchor": "middle",
				"font": {"size": 16},
			},
		],
	)
	return fig
