"""Portfolio alpha API routes."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException

from services import data as data_service


class AlphaRequest(BaseModel):
	"""Request model for alpha calculation."""

	tickers: list[str]
	weights: list[float]
	start_date: str
	end_date: str
	risk_free_rate: float = 0.065
	benchmark: str = "^NSEI"


router = APIRouter(tags=["alpha"], prefix="/v1/portfolio")


@router.post("/alpha")
def get_portfolio_alpha(request: AlphaRequest):
	"""Calculate Jensen's Alpha and related metrics for a portfolio."""
	if not request.tickers:
		raise HTTPException(status_code=400, detail="No tickers provided")

	if len(request.tickers) != len(request.weights):
		raise HTTPException(
			status_code=400,
			detail="Tickers and weights must have the same length"
		)

	if any(w < 0 for w in request.weights) or sum(request.weights) <= 0:
		raise HTTPException(
			status_code=400,
			detail="Weights must be non-negative and add up to more than zero"
		)

	try:
		# Fetch price data including benchmark
		benchmark_ticker = request.benchmark
		all_tickers = request.tickers + [benchmark_ticker]
		
		prices = data_service.get_price_data(
			tickers=all_tickers,
			start=request.start_date,
			end=request.end_date,
			redis_client=None,
		)
		
		if prices.empty:
			raise ValueError("Unable to fetch price history")
		
		from risk.metrics import (
			calculate_returns,
			calculate_alpha,
			calculate_portfolio_return,
			calculate_benchmark_return,
		)
		
		missing = [t for t in all_tickers if t not in prices.columns]
		if missing:
			raise ValueError(f"No price history for: {', '.join(missing)}")

		returns = calculate_returns(prices)

		# Weighted portfolio returns (weights are normalised to sum to 1).
		weights = pd.Series(request.weights, index=request.tickers, dtype=float)
		weights = weights / weights.sum()
		portfolio_returns = returns[request.tickers].mul(weights, axis=1).sum(axis=1, min_count=1).dropna()
		market_returns = returns[benchmark_ticker]
		
		alpha = calculate_alpha(
			portfolio_returns,
			market_returns,
			request.risk_free_rate,
		)
		
		portfolio_ret = calculate_portfolio_return(
			prices, weights.to_numpy(), request.tickers
		)

		benchmark_ret = calculate_benchmark_return(prices, benchmark_ticker)
		
		return {
			"alpha": alpha,
			"portfolio_return": portfolio_ret,
			"benchmark_return": benchmark_ret,
		}
	except HTTPException:
		raise
	except Exception as exc:
		raise HTTPException(
			status_code=500,
			detail=f"Alpha calculation failed: {str(exc)}"
		)
