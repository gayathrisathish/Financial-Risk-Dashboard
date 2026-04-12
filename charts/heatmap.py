"""Heatmap chart utilities for RiskLens."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure


def build_heatmap(correlation: pd.DataFrame) -> Figure:
	"""Build a seaborn correlation heatmap figure."""
	fig, ax = plt.subplots(figsize=(7, 5))
	fig.patch.set_alpha(0)
	ax.set_facecolor((0, 0, 0, 0))

	if correlation.empty:
		ax.set_title("Correlation Heatmap")
		ax.axis("off")
		return fig

	sns.heatmap(
		correlation,
		ax=ax,
		cmap="coolwarm",
		annot=True,
		fmt=".2f",
		vmin=-1,
		vmax=1,
		center=0,
		square=True,
		linewidths=0,
		cbar_kws={"shrink": 0.8},
	)
	ax.set_title("Correlation Heatmap")
	ax.set_xlabel("Ticker")
	ax.set_ylabel("Ticker")
	for spine in ax.spines.values():
		spine.set_visible(False)
	fig.tight_layout()
	return fig
