"""Risk metric calculations for RiskLens."""

from __future__ import annotations

import numpy as np
import pandas as pd


BENCHMARK_TICKER = "^NSEI"
TRADING_DAYS = 252


def _exclude_benchmark(frame: pd.DataFrame) -> pd.DataFrame:
	"""Return a DataFrame without the benchmark column when present."""
	return frame.drop(columns=[BENCHMARK_TICKER], errors="ignore")


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
	"""Calculate daily percentage returns and drop initial NaN rows."""
	if prices.empty:
		return pd.DataFrame()
	# Keep rows where at least one symbol has valid return data.
	return prices.pct_change().dropna(how="all")


def calculate_volatility(returns: pd.DataFrame) -> pd.Series:
	"""Calculate annualized volatility per stock excluding benchmark."""
	if returns.empty:
		return pd.Series(dtype=float)
	stock_returns = _exclude_benchmark(returns)
	return stock_returns.std() * np.sqrt(TRADING_DAYS)


def calculate_var(returns: pd.DataFrame, confidence: float = 0.95) -> float:
	"""Historical VaR for equally weighted portfolio as positive loss percentage."""
	if returns.empty:
		return float("nan")

	stock_returns = _exclude_benchmark(returns)
	if stock_returns.empty:
		return float("nan")

	portfolio_returns = stock_returns.mean(axis=1)
	loss_quantile = portfolio_returns.quantile(1 - confidence)
	return float(max(0.0, -loss_quantile))


def calculate_beta(returns: pd.DataFrame) -> pd.Series:
	"""Calculate beta of each stock against the benchmark."""
	if returns.empty or BENCHMARK_TICKER not in returns.columns:
		return pd.Series(dtype=float)

	market_returns = returns[BENCHMARK_TICKER]
	market_variance = market_returns.var()
	if market_variance == 0 or np.isnan(market_variance):
		return pd.Series(dtype=float)

	stock_returns = _exclude_benchmark(returns)
	# Compute covariance of each stock return series against market returns.
	covariance = stock_returns.apply(lambda series: series.cov(market_returns))
	return covariance / market_variance


def calculate_sharpe(returns: pd.DataFrame, risk_free_rate: float = 0.065) -> pd.Series:
	"""Calculate annualized Sharpe ratio per stock excluding benchmark."""
	if returns.empty:
		return pd.Series(dtype=float)

	stock_returns = _exclude_benchmark(returns)
	if stock_returns.empty:
		return pd.Series(dtype=float)

	daily_risk_free = risk_free_rate / TRADING_DAYS
	excess_mean_return = stock_returns.mean() - daily_risk_free
	volatility = stock_returns.std()
	sharpe = (excess_mean_return / volatility) * np.sqrt(TRADING_DAYS)
	return sharpe.replace([np.inf, -np.inf], np.nan)


def calculate_max_drawdown(prices: pd.DataFrame) -> pd.Series:
	"""Calculate max drawdown per stock as a positive value, excluding benchmark."""
	if prices.empty:
		return pd.Series(dtype=float)

	stock_prices = _exclude_benchmark(prices)
	if stock_prices.empty:
		return pd.Series(dtype=float)

	rolling_peak = stock_prices.cummax()
	drawdown = (stock_prices - rolling_peak) / rolling_peak
	return -drawdown.min()


def calculate_correlation(returns: pd.DataFrame) -> pd.DataFrame:
	"""Calculate pairwise Pearson correlation matrix excluding benchmark."""
	if returns.empty:
		return pd.DataFrame()
	stock_returns = _exclude_benchmark(returns)
	if stock_returns.empty:
		return pd.DataFrame()
	return stock_returns.corr(method="pearson")


def calculate_diversification_score(corr: pd.DataFrame) -> tuple[int, str]:
	"""Convert a correlation matrix into a diversification score and label."""
	if corr.empty:
		avg_correlation = 1.0
	else:
		corr_clean = corr.drop(index=[BENCHMARK_TICKER], columns=[BENCHMARK_TICKER], errors="ignore")
		if corr_clean.shape[0] < 2:
			avg_correlation = 1.0
		else:
			upper_triangle_idx = np.triu_indices(corr_clean.shape[0], k=1)
			upper_triangle_values = corr_clean.to_numpy()[upper_triangle_idx]
			upper_triangle_values = upper_triangle_values[~np.isnan(upper_triangle_values)]
			avg_correlation = float(upper_triangle_values.mean()) if upper_triangle_values.size else 1.0

	score = int(round((1 - avg_correlation) * 100))
	score = max(0, min(100, score))

	if score <= 33:
		label = "Poorly diversified — your stocks move together"
	elif score <= 66:
		label = "Moderately diversified — some independence between stocks"
	else:
		label = "Well diversified — your stocks behave independently"

	return score, label


def _mean_scalar(value) -> float:
	"""Convert scalar/Series inputs to a single float for scoring."""
	if isinstance(value, pd.Series):
		clean = value.dropna()
		return float(clean.mean()) if not clean.empty else float("nan")
	if isinstance(value, np.ndarray):
		clean = value[~np.isnan(value)]
		return float(clean.mean()) if clean.size else float("nan")
	try:
		return float(value)
	except (TypeError, ValueError):
		return float("nan")


def calculate_risklens_score(
	volatility,
	var,
	beta,
	max_drawdown,
	diversification_score,
) -> tuple[int, str]:
	"""Combine key risk metrics into a single 0-100 RiskLens score and verdict."""
	vol = _mean_scalar(volatility)
	portfolio_var = _mean_scalar(var)
	beta_value = _mean_scalar(beta)
	drawdown_value = _mean_scalar(max_drawdown)
	div_score = _mean_scalar(diversification_score)

	if np.isnan(vol):
		vol_sub = 0
	elif vol < 0.15:
		vol_sub = 20
	elif vol <= 0.25:
		vol_sub = 15
	elif vol <= 0.35:
		vol_sub = 10
	elif vol <= 0.5:
		vol_sub = 5
	else:
		vol_sub = 0

	if np.isnan(portfolio_var):
		var_sub = 0
	elif portfolio_var < 0.01:
		var_sub = 20
	elif portfolio_var <= 0.02:
		var_sub = 15
	elif portfolio_var <= 0.03:
		var_sub = 10
	elif portfolio_var <= 0.05:
		var_sub = 5
	else:
		var_sub = 0

	if np.isnan(beta_value):
		beta_sub = 0
	elif beta_value < 0.5:
		beta_sub = 20
	elif beta_value <= 0.8:
		beta_sub = 17
	elif beta_value <= 1.0:
		beta_sub = 14
	elif beta_value <= 1.3:
		beta_sub = 8
	elif beta_value <= 1.6:
		beta_sub = 4
	else:
		beta_sub = 0

	if np.isnan(drawdown_value):
		drawdown_sub = 0
	elif drawdown_value < 0.1:
		drawdown_sub = 20
	elif drawdown_value <= 0.2:
		drawdown_sub = 15
	elif drawdown_value <= 0.3:
		drawdown_sub = 10
	elif drawdown_value <= 0.5:
		drawdown_sub = 5
	else:
		drawdown_sub = 0

	if np.isnan(div_score):
		diversification_sub = 0
	else:
		diversification_sub = max(0, min(20, int(round(div_score / 5))))

	total_score = int(vol_sub + var_sub + beta_sub + drawdown_sub + diversification_sub)
	total_score = max(0, min(100, total_score))

	if total_score <= 33:
		verdict = "High Risk — this portfolio carries significant downside exposure"
	elif total_score <= 66:
		verdict = "Moderate Risk — balanced but watch your concentrated positions"
	else:
		verdict = "Low Risk — this portfolio is well managed and diversified"

	return total_score, verdict


def get_plain_english(
	metric_name: str, value: float, portfolio_value: float = 100000
) -> str:
	"""Convert metric values into simple human-readable explanations."""
	metric_key = metric_name.strip().lower()

	if metric_key == "var":
		return (
			f"On a bad day, your portfolio could lose ₹{value * portfolio_value:,.0f} "
			f"out of every ₹{portfolio_value:,.0f}"
		)
	if metric_key == "volatility":
		return f"Your portfolio swings by roughly {value * 100:.1f}% per year on average"
	if metric_key == "beta":
		return f"Your portfolio moves {value:.2f}x as much as the Nifty 50"
	if metric_key == "sharpe":
		return (
			f"You earn {value:.2f} units of return for every unit of risk you take"
		)
	if metric_key in {"drawdown", "max_drawdown"}:
		return f"The worst historical drop from a peak was {value * 100:.1f}%"
	if metric_key == "correlation":
		return f"Average stock-to-stock correlation is {value:.2f}"
	if metric_key == "return":
		return f"Average daily return is {value * 100:.2f}%"

	return f"{metric_name} value: {value:.4f}"
