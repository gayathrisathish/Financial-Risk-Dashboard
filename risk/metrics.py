"""Risk metric calculations for RiskLens."""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
import warnings
import yfinance as yf


warnings.filterwarnings("ignore")


BENCHMARK_TICKER = "^NSEI"
TRADING_DAYS = 252

# Volatility alert settings (heuristics, not calibrated).
REALISED_VOL_WINDOW = 21  # about one trading month
ELEVATED_VOL_RATIO = 1.2  # forecast must be 20% above recent realised volatility


def _fmt_no_round(value: float) -> str:
	"""Format float text to two decimals for user-facing captions."""
	if value != value:
		return "nan"
	return f"{float(value):.2f}"


def _exclude_benchmark(frame: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER) -> pd.DataFrame:
	"""Return a DataFrame without the benchmark column when present."""
	return frame.drop(columns=[benchmark_ticker], errors="ignore")


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
	"""Calculate daily percentage returns and drop initial NaN rows."""
	if prices.empty:
		return pd.DataFrame()
	# Keep rows where at least one symbol has valid return data.
	return prices.pct_change().dropna(how="all")


def calculate_volatility(returns: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER) -> pd.Series:
	"""Calculate annualized volatility per stock excluding benchmark."""
	if returns.empty:
		return pd.Series(dtype=float)
	stock_returns = _exclude_benchmark(returns, benchmark_ticker=benchmark_ticker)
	return stock_returns.std() * np.sqrt(TRADING_DAYS)


def _align_weights(weights, tickers: list[str]) -> pd.Series:
	"""Turn weights (Series, dict, list or array) into a normalised Series indexed by tickers.

	A plain list/array is matched to tickers by position. Missing or non-positive
	weights fall back to an equal-weight portfolio.
	"""
	if weights is None:
		w = pd.Series(1.0, index=tickers)
	elif isinstance(weights, pd.Series):
		w = weights.astype(float).reindex(tickers)
	elif isinstance(weights, dict):
		w = pd.Series(weights, dtype=float).reindex(tickers)
	else:
		values = np.asarray(weights, dtype=float).ravel()
		if values.size != len(tickers):
			raise ValueError(
				f"Got {values.size} weights for {len(tickers)} tickers; pass a Series or dict to match by name."
			)
		w = pd.Series(values, index=tickers)

	w = w.fillna(0.0)
	if w.sum() <= 0:
		return pd.Series(1.0 / len(tickers), index=tickers)
	return w / w.sum()


def calculate_var(
	returns: pd.DataFrame,
	confidence: float = 0.95,
	benchmark_ticker: str = BENCHMARK_TICKER,
	weights=None,
) -> float:
	"""1-day historical VaR of the portfolio as a positive loss fraction.

	Uses the given portfolio weights; with no weights it assumes an
	equal-weight portfolio.
	"""
	if returns.empty:
		return float("nan")

	stock_returns = _exclude_benchmark(returns, benchmark_ticker=benchmark_ticker)
	if stock_returns.empty:
		return float("nan")

	w = _align_weights(weights, list(stock_returns.columns))
	portfolio_returns = stock_returns.mul(w, axis=1).sum(axis=1, min_count=1).dropna()
	if portfolio_returns.empty:
		return float("nan")
	loss_quantile = portfolio_returns.quantile(1 - confidence)
	return float(max(0.0, -loss_quantile))


def calculate_beta(returns: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER) -> pd.Series:
	"""Calculate beta of each stock against the benchmark."""
	if returns.empty or benchmark_ticker not in returns.columns:
		return pd.Series(dtype=float)

	market_returns = returns[benchmark_ticker]
	market_variance = market_returns.var()
	if market_variance == 0 or np.isnan(market_variance):
		return pd.Series(dtype=float)

	stock_returns = _exclude_benchmark(returns, benchmark_ticker=benchmark_ticker)
	# Compute covariance of each stock return series against market returns.
	covariance = stock_returns.apply(lambda series: series.cov(market_returns))
	return covariance / market_variance


def calculate_sharpe(
	returns: pd.DataFrame,
	risk_free_rate: float = 0.065,
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> pd.Series:
	"""Calculate annualized Sharpe ratio per stock excluding benchmark."""
	if returns.empty:
		return pd.Series(dtype=float)

	stock_returns = _exclude_benchmark(returns, benchmark_ticker=benchmark_ticker)
	if stock_returns.empty:
		return pd.Series(dtype=float)

	daily_risk_free = risk_free_rate / TRADING_DAYS
	excess_mean_return = stock_returns.mean() - daily_risk_free
	volatility = stock_returns.std()
	sharpe = (excess_mean_return / volatility) * np.sqrt(TRADING_DAYS)
	return sharpe.replace([np.inf, -np.inf], np.nan)


def calculate_max_drawdown(prices: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER) -> pd.Series:
	"""Calculate max drawdown per stock as a positive value, excluding benchmark."""
	if prices.empty:
		return pd.Series(dtype=float)

	stock_prices = _exclude_benchmark(prices, benchmark_ticker=benchmark_ticker)
	if stock_prices.empty:
		return pd.Series(dtype=float)

	rolling_peak = stock_prices.cummax()
	drawdown = (stock_prices - rolling_peak) / rolling_peak
	return -drawdown.min()


def calculate_correlation(returns: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER) -> pd.DataFrame:
	"""Calculate pairwise Pearson correlation matrix excluding benchmark."""
	if returns.empty:
		return pd.DataFrame()
	stock_returns = _exclude_benchmark(returns, benchmark_ticker=benchmark_ticker)
	if stock_returns.empty:
		return pd.DataFrame()
	return stock_returns.corr(method="pearson")


def calculate_diversification_score(
	corr: pd.DataFrame, benchmark_ticker: str = BENCHMARK_TICKER
) -> tuple[float, str]:
	"""Convert a correlation matrix into a diversification score and label."""
	if corr.empty:
		avg_correlation = 1.0
	else:
		corr_clean = corr.drop(index=[benchmark_ticker], columns=[benchmark_ticker], errors="ignore")
		if corr_clean.shape[0] < 2:
			avg_correlation = 1.0
		else:
			upper_triangle_idx = np.triu_indices(corr_clean.shape[0], k=1)
			upper_triangle_values = corr_clean.to_numpy()[upper_triangle_idx]
			upper_triangle_values = upper_triangle_values[~np.isnan(upper_triangle_values)]
			avg_correlation = float(upper_triangle_values.mean()) if upper_triangle_values.size else 1.0

	score = float((1 - avg_correlation) * 100)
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
) -> tuple[float, str]:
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
		diversification_sub = max(0.0, min(20.0, float(div_score / 5.0)))

	total_score = float(vol_sub + var_sub + beta_sub + drawdown_sub + diversification_sub)
	total_score = max(0, min(100, total_score))
	total_score = round(total_score)

	if total_score <= 33:
		verdict = "High Risk — this portfolio carries significant downside exposure"
	elif total_score <= 66:
		verdict = "Moderate Risk — balanced but watch your concentrated positions"
	else:
		verdict = "Low Risk — this portfolio is well managed and diversified"

	return total_score, verdict


def calculate_avg_cost_basis(transactions_df: pd.DataFrame, ticker: str) -> dict:
	"""Calculate FIFO average cost basis and realised P&L for a ticker."""
	if transactions_df.empty:
		return {
			"avg_buy_price": 0.0,
			"total_quantity": 0,
			"total_invested": 0.0,
			"realised_pnl": 0.0,
		}

	rows = transactions_df[transactions_df["ticker"] == ticker].copy()
	if rows.empty:
		return {
			"avg_buy_price": 0.0,
			"total_quantity": 0,
			"total_invested": 0.0,
			"realised_pnl": 0.0,
		}

	rows = rows.sort_values("date")
	buy_lots: list[list[float]] = []
	realised_pnl = 0.0

	for _, row in rows.iterrows():
		qty = float(row["quantity"])
		price = float(row["price"])
		txn_type = str(row["transaction_type"]).strip().upper()

		if qty <= 0:
			continue

		if txn_type == "BUY":
			buy_lots.append([qty, price])
		elif txn_type == "SELL":
			remaining_to_sell = qty
			while remaining_to_sell > 0 and buy_lots:
				lot_qty, lot_price = buy_lots[0]
				matched_qty = min(remaining_to_sell, lot_qty)
				realised_pnl += (price - lot_price) * matched_qty
				lot_qty -= matched_qty
				remaining_to_sell -= matched_qty

				if lot_qty <= 0:
					buy_lots.pop(0)
				else:
					buy_lots[0][0] = lot_qty

	total_quantity = float(sum(lot[0] for lot in buy_lots))
	total_invested = float(sum(lot[0] * lot[1] for lot in buy_lots))
	avg_buy_price = float(total_invested / total_quantity) if total_quantity > 0 else 0.0

	return {
		"avg_buy_price": avg_buy_price,
		"total_quantity": total_quantity,
		"total_invested": total_invested,
		"realised_pnl": float(realised_pnl),
	}


def calculate_portfolio_summary(
	transactions_df: pd.DataFrame, current_prices: dict
) -> tuple[pd.DataFrame, dict]:
	"""Build per-ticker and total portfolio summary from transaction history."""
	if transactions_df.empty:
		empty_cols = [
			"ticker",
			"quantity",
			"avg_buy_price",
			"current_price",
			"invested_value",
			"current_value",
			"unrealised_pnl",
			"unrealised_pnl_pct",
			"realised_pnl",
		]
		return pd.DataFrame(columns=empty_cols), {
			"total_invested": 0.0,
			"total_current_value": 0.0,
			"total_unrealised_pnl": 0.0,
			"total_realised_pnl": 0.0,
		}

	summary_rows = []
	for ticker in sorted(transactions_df["ticker"].dropna().unique()):
		basis = calculate_avg_cost_basis(transactions_df, ticker)
		qty = basis["total_quantity"]
		avg_buy_price = basis["avg_buy_price"]
		invested_value = basis["total_invested"]
		realised_pnl = basis["realised_pnl"]

		current_price = float(current_prices.get(ticker, np.nan))
		if np.isnan(current_price):
			current_value = float("nan")
			unrealised_pnl = float("nan")
			unrealised_pnl_pct = float("nan")
		else:
			current_value = float(qty * current_price)
			unrealised_pnl = float(current_value - invested_value)
			unrealised_pnl_pct = (
				float((unrealised_pnl / invested_value) * 100)
				if invested_value > 0
				else float("nan")
			)

		summary_rows.append(
			{
				"ticker": ticker,
				"quantity": qty,
				"avg_buy_price": float(avg_buy_price),
				"current_price": current_price,
				"invested_value": float(invested_value),
				"current_value": current_value,
				"unrealised_pnl": unrealised_pnl,
				"unrealised_pnl_pct": unrealised_pnl_pct,
				"realised_pnl": float(realised_pnl),
			}
		)

	summary_df = pd.DataFrame(summary_rows)
	total_invested = float(summary_df["invested_value"].sum()) if not summary_df.empty else 0.0
	total_current_value = float(summary_df["current_value"].fillna(0.0).sum()) if not summary_df.empty else 0.0
	total_unrealised_pnl = float(summary_df["unrealised_pnl"].fillna(0.0).sum()) if not summary_df.empty else 0.0
	total_realised_pnl = float(summary_df["realised_pnl"].sum()) if not summary_df.empty else 0.0

	totals = {
		"total_invested": total_invested,
		"total_current_value": total_current_value,
		"total_unrealised_pnl": total_unrealised_pnl,
		"total_realised_pnl": total_realised_pnl,
	}

	return summary_df, totals


def calculate_portfolio_equity_curve(
	transactions_df: pd.DataFrame,
	price_data: pd.DataFrame,
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> pd.Series:
	"""Rupee value of the holdings over time, following each buy and sell.

	Good for charting what the account was worth. Not suitable for drawdown,
	because buys and sells move the value too; use calculate_returns_drawdown.
	"""
	if transactions_df.empty or price_data.empty:
		return pd.Series(dtype=float)

	stocks_prices = price_data.drop(columns=[benchmark_ticker], errors="ignore")
	if stocks_prices.empty:
		return pd.Series(dtype=float)

	tx = transactions_df.copy()
	tx["date"] = pd.to_datetime(tx["date"])
	tx = tx.sort_values("date")
	if "pricing_symbol" not in tx.columns:
		tx["pricing_symbol"] = tx["ticker"]
	else:
		tx["pricing_symbol"] = tx["pricing_symbol"].fillna(tx["ticker"])

	holdings = {symbol: 0.0 for symbol in tx["pricing_symbol"].unique()}
	tx_rows = list(tx.itertuples(index=False))
	next_tx = 0

	curve_index = stocks_prices.index
	curve_values = []

	for current_date in curve_index:
		day_key = pd.Timestamp(current_date).normalize()
		# Apply every trade dated on or before this day. A trade whose date has
		# no price row (weekend, holiday, missing data) still counts from the
		# next available day instead of being skipped.
		while next_tx < len(tx_rows) and pd.Timestamp(tx_rows[next_tx].date).normalize() <= day_key:
			row = tx_rows[next_tx]
			next_tx += 1
			ticker = row.pricing_symbol
			qty = float(row.quantity)
			txn_type = str(row.transaction_type).strip().upper()
			if txn_type == "BUY":
				holdings[ticker] = holdings.get(ticker, 0.0) + qty
			elif txn_type == "SELL":
				holdings[ticker] = max(0.0, holdings.get(ticker, 0.0) - qty)

		portfolio_value = 0.0
		for ticker, qty in holdings.items():
			if qty <= 0:
				continue
			if ticker not in stocks_prices.columns:
				continue
			price = stocks_prices.at[current_date, ticker]
			if pd.isna(price):
				continue
			portfolio_value += qty * float(price)

		curve_values.append(portfolio_value)

	curve = pd.Series(curve_values, index=curve_index, name="portfolio_value")
	return curve


def calculate_returns_drawdown(portfolio_returns: pd.Series) -> float:
	"""Max drawdown of a daily return series as a positive fraction.

	Built from returns, so adding or withdrawing money doesn't look like a gain or a loss.
	"""
	clean = pd.Series(portfolio_returns, dtype=float).dropna()
	if clean.empty:
		return float("nan")
	growth = (1.0 + clean).cumprod()
	drawdown = growth / growth.cummax() - 1.0
	return float(max(0.0, -drawdown.min()))


def run_stress_test(
	tickers,
	weights,
	stress_period,
	current_portfolio_value: float | None = None,
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> dict:
	"""Run a historical stress test for a portfolio."""
	from data.fetcher import STRESS_PERIODS

	if stress_period not in STRESS_PERIODS:
		raise ValueError(f"Unknown stress period: {stress_period}")

	period = STRESS_PERIODS[stress_period]
	start_date = period["start"]
	end_date = period["end"]
	def _download(symbol: str) -> pd.Series:
		data = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=False)
		if data.empty:
			warnings.warn(f"Skipping unavailable ticker during stress test: {symbol}")
			return pd.Series(dtype=float)
		if isinstance(data.columns, pd.MultiIndex):
			if "Close" not in data.columns.get_level_values(0):
				warnings.warn(f"Skipping unavailable ticker during stress test: {symbol}")
				return pd.Series(dtype=float)
			close = data.xs("Close", axis=1, level=0)
			if isinstance(close, pd.DataFrame):
				close = close.iloc[:, 0]
		else:
			if "Close" not in data.columns:
				warnings.warn(f"Skipping unavailable ticker during stress test: {symbol}")
				return pd.Series(dtype=float)
			close = data["Close"]
			if isinstance(close, pd.DataFrame):
				close = close.iloc[:, 0]

		close = pd.Series(close).dropna()
		if close.empty:
			warnings.warn(f"Skipping unavailable ticker during stress test: {symbol}")
		close.name = symbol
		return close

	import warnings

	all_symbols = list(dict.fromkeys(list(tickers) + [benchmark_ticker]))
	price_series = {}
	for symbol in all_symbols:
		series = _download(symbol)
		if not series.empty:
			price_series[symbol] = series

	if benchmark_ticker not in price_series:
		return {
			"portfolio_return": float("nan"),
			"benchmark_return": float("nan"),
			"portfolio_loss_inr": float("nan"),
			"worst_stock": "N/A",
			"best_stock": "N/A",
			"daily_returns": pd.Series(dtype=float),
			"benchmark_returns": pd.Series(dtype=float),
		}

	price_df = pd.concat(price_series.values(), axis=1).sort_index()
	portfolio_symbols = [symbol for symbol in tickers if symbol in price_df.columns]
	if not portfolio_symbols:
		return {
			"portfolio_return": float("nan"),
			"benchmark_return": float("nan"),
			"portfolio_loss_inr": float("nan"),
			"worst_stock": "N/A",
			"best_stock": "N/A",
			"daily_returns": pd.Series(dtype=float),
			"benchmark_returns": pd.Series(dtype=float),
		}

	# Match weights to the requested tickers first (lists line up by position),
	# then keep the ones with price data in this period.
	portfolio_weights = _align_weights(weights, list(dict.fromkeys(tickers))).reindex(portfolio_symbols)
	portfolio_weights = _align_weights(portfolio_weights, portfolio_symbols)

	portfolio_prices = price_df[portfolio_symbols].dropna(how="all")
	benchmark_prices = price_df[benchmark_ticker].dropna()
	common_index = portfolio_prices.index.intersection(benchmark_prices.index)
	portfolio_prices = portfolio_prices.loc[common_index]
	benchmark_prices = benchmark_prices.loc[common_index]

	portfolio_prices = portfolio_prices.dropna(axis=0, how="all")
	if portfolio_prices.empty or benchmark_prices.empty:
		return {
			"portfolio_return": float("nan"),
			"benchmark_return": float("nan"),
			"portfolio_loss_inr": float("nan"),
			"worst_stock": "N/A",
			"best_stock": "N/A",
			"daily_returns": pd.Series(dtype=float),
			"benchmark_returns": pd.Series(dtype=float),
		}

	portfolio_prices = portfolio_prices.ffill().bfill()
	benchmark_prices = benchmark_prices.ffill().bfill()

	start_portfolio = portfolio_prices.iloc[0]
	start_benchmark = float(benchmark_prices.iloc[0])

	normalized_portfolio = (portfolio_prices / start_portfolio) * 100.0
	normalized_benchmark = (benchmark_prices / start_benchmark) * 100.0

	weighted_daily_value = (normalized_portfolio * portfolio_weights).sum(axis=1)
	daily_returns = pd.Series(weighted_daily_value, index=weighted_daily_value.index, name="portfolio")
	benchmark_returns = pd.Series(normalized_benchmark, index=normalized_benchmark.index, name="benchmark")

	portfolio_return = float((daily_returns.iloc[-1] - 100.0) / 100.0)
	benchmark_return = float((benchmark_returns.iloc[-1] - 100.0) / 100.0)

	stock_returns = {}
	for symbol in portfolio_symbols:
		series = portfolio_prices[symbol].dropna()
		if series.empty:
			continue
		stock_returns[symbol] = float((series.iloc[-1] - series.iloc[0]) / series.iloc[0])

	if stock_returns:
		worst_stock = min(stock_returns, key=stock_returns.get)
		best_stock = max(stock_returns, key=stock_returns.get)
	else:
		worst_stock = "N/A"
		best_stock = "N/A"

	portfolio_value = current_portfolio_value if current_portfolio_value is not None else 100000.0
	portfolio_loss_inr = float(portfolio_return * portfolio_value)

	return {
		"portfolio_return": portfolio_return,
		"benchmark_return": benchmark_return,
		"portfolio_loss_inr": portfolio_loss_inr,
		"worst_stock": worst_stock,
		"best_stock": best_stock,
		"daily_returns": daily_returns,
		"benchmark_returns": benchmark_returns,
		"period_name": stress_period,
		"description": period["description"],
	}


def calculate_sector_exposure(holdings_df: pd.DataFrame, sector_info_df: pd.DataFrame):
	"""Calculate portfolio sector exposure from holdings and sector metadata."""
	if holdings_df.empty:
		empty = pd.DataFrame(columns=["sector", "tickers_in_sector", "total_value", "exposure_pct"])
		return empty, False, ""

	base = holdings_df.copy()
	if "ticker" not in base.columns:
		empty = pd.DataFrame(columns=["sector", "tickers_in_sector", "total_value", "exposure_pct"])
		return empty, False, ""

	if "current_value" in base.columns:
		base["holding_value"] = pd.to_numeric(base["current_value"], errors="coerce").fillna(0.0)
	elif "invested_value" in base.columns:
		base["holding_value"] = pd.to_numeric(base["invested_value"], errors="coerce").fillna(0.0)
	else:
		base["holding_value"] = 0.0

	if sector_info_df is None or sector_info_df.empty:
		sector_meta = pd.DataFrame({"ticker": base["ticker"], "sector": "Unknown", "industry": "Unknown"})
	else:
		sector_meta = sector_info_df.copy()
		sector_meta["sector"] = sector_meta["sector"].fillna("Unknown")
		sector_meta["industry"] = sector_meta["industry"].fillna("Unknown")

	merged = base.merge(sector_meta[["ticker", "sector", "industry"]], on="ticker", how="left")
	merged["sector"] = merged["sector"].fillna("Unknown")

	total_portfolio_value = float(merged["holding_value"].sum())
	if total_portfolio_value <= 0:
		empty = pd.DataFrame(columns=["sector", "tickers_in_sector", "total_value", "exposure_pct"])
		return empty, False, ""

	def _ticker_list(series: pd.Series) -> str:
		vals = sorted({str(v) for v in series.dropna().tolist()})
		return ", ".join(vals)

	sector_df = (
		merged.groupby("sector", dropna=False)
		.agg(
			total_value=("holding_value", "sum"),
			tickers_in_sector=("ticker", _ticker_list),
		)
		.reset_index()
	)
	sector_df["exposure_pct"] = (sector_df["total_value"] / total_portfolio_value) * 100.0
	sector_df = sector_df.sort_values("exposure_pct", ascending=False).reset_index(drop=True)

	concentration_warning = bool((sector_df["exposure_pct"] > 40.0).any())
	warning_sector = ""
	if concentration_warning:
		warning_sector = str(sector_df.loc[sector_df["exposure_pct"].idxmax(), "sector"])

	return sector_df, concentration_warning, warning_sector


def calculate_risk_contribution(
	returns_df: pd.DataFrame,
	weights,
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> pd.DataFrame:
	"""Calculate per-stock contribution to total portfolio volatility."""
	if returns_df.empty:
		return pd.DataFrame(columns=["ticker", "risk_contribution_pct", "marginal_contribution"])

	if isinstance(weights, pd.Series):
		w = weights.astype(float).copy()
	else:
		w = pd.Series(weights, dtype=float)

	stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore")
	common_tickers = [t for t in w.index if t in stock_returns.columns]
	if not common_tickers:
		return pd.DataFrame(columns=["ticker", "risk_contribution_pct", "marginal_contribution"])

	aligned_returns = stock_returns[common_tickers].dropna(how="all")
	if aligned_returns.empty:
		return pd.DataFrame(columns=["ticker", "risk_contribution_pct", "marginal_contribution"])

	w = w.reindex(common_tickers).fillna(0.0)
	if w.sum() == 0:
		w = pd.Series(1.0 / len(common_tickers), index=common_tickers)
	else:
		w = w / w.sum()

	cov_matrix = aligned_returns.cov()
	w_vec = w.values
	portfolio_var = float(w_vec.T @ cov_matrix.values @ w_vec)
	if portfolio_var <= 0:
		return pd.DataFrame(columns=["ticker", "risk_contribution_pct", "marginal_contribution"])

	portfolio_vol = float(np.sqrt(portfolio_var))
	marginal_contrib = (cov_matrix.values @ w_vec) / portfolio_vol
	risk_contrib = w_vec * marginal_contrib
	risk_contrib_pct = (risk_contrib / portfolio_vol) * 100.0

	risk_df = pd.DataFrame(
		{
			"ticker": common_tickers,
			"risk_contribution_pct": risk_contrib_pct,
			"marginal_contribution": marginal_contrib,
		}
	)
	risk_df = risk_df.sort_values("risk_contribution_pct", ascending=False).reset_index(drop=True)
	return risk_df


def calculate_monte_carlo_var(
	returns_df: pd.DataFrame,
	weights,
	simulations: int = 10000,
	horizon: int = 1,
	confidence: float = 0.95,
	benchmark_ticker: str = BENCHMARK_TICKER,
	current_portfolio_value: float = 100000.0,
) -> dict:
	"""Simulate portfolio return distribution and compute Monte Carlo VaR."""
	if returns_df.empty:
		return {"var_pct": float("nan"), "var_inr": float("nan"), "simulated_returns": np.array([])}

	stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore").dropna(how="all")
	if stock_returns.empty:
		return {"var_pct": float("nan"), "var_inr": float("nan"), "simulated_returns": np.array([])}

	if isinstance(weights, (pd.Series, dict)):
		named = pd.Series(weights, dtype=float)
		common_tickers = [ticker for ticker in named.index if ticker in stock_returns.columns]
	else:
		# Positional weights line up with the stock columns.
		named = weights
		common_tickers = list(stock_returns.columns)
	if not common_tickers:
		return {"var_pct": float("nan"), "var_inr": float("nan"), "simulated_returns": np.array([])}

	aligned = stock_returns[common_tickers].dropna(how="any")
	if aligned.empty:
		return {"var_pct": float("nan"), "var_inr": float("nan"), "simulated_returns": np.array([])}

	w = _align_weights(named, common_tickers)

	mu = aligned.mean().to_numpy()
	cov = aligned.cov().to_numpy()

	if horizon < 1:
		horizon = 1

	# An h-day return is the sum of h independent daily draws, so its mean and
	# covariance both scale with h (square-root-of-time rule for volatility).
	horizon = int(horizon)
	simulated_paths = np.random.multivariate_normal(mu * horizon, cov * horizon, int(simulations))
	portfolio_horizon = simulated_paths @ w.to_numpy()

	cutoff = np.percentile(portfolio_horizon, (1 - confidence) * 100)
	var_pct = float(max(0.0, -cutoff))
	var_inr = float(var_pct * float(current_portfolio_value))

	return {
		"var_pct": var_pct,
		"var_inr": var_inr,
		"simulated_returns": portfolio_horizon,
	}


def calculate_efficient_frontier(
	returns_df: pd.DataFrame,
	weights,
	risk_free_rate: float,
	num_portfolios: int = 5000,
	benchmark_ticker: str = BENCHMARK_TICKER,
):
	"""Simulate random portfolios and return efficient frontier statistics."""
	stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore").dropna(how="any")
	if stock_returns.empty:
		empty = pd.DataFrame(columns=["weights", "annual_return", "annual_vol", "sharpe_ratio"])
		current_portfolio = {
			"annual_return": float("nan"),
			"annual_vol": float("nan"),
			"sharpe_ratio": float("nan"),
		}
		return empty, current_portfolio, None, None

	tickers = stock_returns.columns.tolist()
	n_stocks = len(tickers)

	mean_returns = stock_returns.mean().to_numpy()
	cov_matrix = stock_returns.cov().to_numpy()

	weight_matrix = np.random.dirichlet(np.ones(n_stocks), int(num_portfolios))
	annual_returns = weight_matrix @ mean_returns * TRADING_DAYS
	annual_vols = np.sqrt(np.einsum("ij,jk,ik->i", weight_matrix, cov_matrix, weight_matrix)) * np.sqrt(TRADING_DAYS)
	with np.errstate(divide="ignore", invalid="ignore"):
		sharpe_ratios = (annual_returns - risk_free_rate) / annual_vols
	sharpe_ratios = np.where(np.isfinite(sharpe_ratios), sharpe_ratios, np.nan)

	frontier_df = pd.DataFrame(
		{
			"weights": [row.tolist() for row in weight_matrix],
			"annual_return": annual_returns,
			"annual_vol": annual_vols,
			"sharpe_ratio": sharpe_ratios,
		}
	)

	current_w = _align_weights(weights, tickers)

	curr_vec = current_w.to_numpy()
	curr_return = float(np.dot(curr_vec, mean_returns) * TRADING_DAYS)
	curr_vol = float(np.sqrt(curr_vec @ cov_matrix @ curr_vec) * np.sqrt(TRADING_DAYS))
	curr_sharpe = float((curr_return - risk_free_rate) / curr_vol) if curr_vol > 0 else float("nan")

	current_portfolio = {
		"annual_return": curr_return,
		"annual_vol": curr_vol,
		"sharpe_ratio": curr_sharpe,
	}

	max_sharpe_idx = int(frontier_df["sharpe_ratio"].idxmax()) if not frontier_df.empty else None
	min_vol_idx = int(frontier_df["annual_vol"].idxmin()) if not frontier_df.empty else None

	return frontier_df, current_portfolio, max_sharpe_idx, min_vol_idx


def get_optimised_weights(
	returns_df: pd.DataFrame,
	risk_free_rate: float,
	objective: str = "max_sharpe",
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> dict:
	"""Optimise portfolio weights under no-short constraints using SLSQP."""
	stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore").dropna(how="any")
	if stock_returns.empty:
		return {}

	tickers = stock_returns.columns.tolist()
	n_stocks = len(tickers)
	mean_returns = stock_returns.mean().to_numpy()
	cov_matrix = stock_returns.cov().to_numpy()

	def _portfolio_stats(w: np.ndarray) -> tuple[float, float, float]:
		annual_return = float(np.dot(w, mean_returns) * TRADING_DAYS)
		annual_vol = float(np.sqrt(w @ cov_matrix @ w) * np.sqrt(TRADING_DAYS))
		sharpe = float((annual_return - risk_free_rate) / annual_vol) if annual_vol > 0 else -1e9
		return annual_return, annual_vol, sharpe

	def _neg_sharpe(w: np.ndarray) -> float:
		return -_portfolio_stats(w)[2]

	def _volatility(w: np.ndarray) -> float:
		return _portfolio_stats(w)[1]

	objective_fn = _neg_sharpe if objective == "max_sharpe" else _volatility
	constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
	bounds = tuple((0.0, 1.0) for _ in range(n_stocks))
	initial_guess = np.array([1.0 / n_stocks] * n_stocks)

	result = minimize(
		objective_fn,
		initial_guess,
		method="SLSQP",
		bounds=bounds,
		constraints=constraints,
	)

	if not result.success or result.x is None:
		opt_weights = initial_guess
	else:
		opt_weights = result.x

	opt_weights = np.clip(opt_weights, 0.0, 1.0)
	opt_weights = opt_weights / opt_weights.sum() if opt_weights.sum() > 0 else initial_guess

	return {ticker: float(weight) for ticker, weight in zip(tickers, opt_weights)}


def compare_current_vs_optimised(
	returns_df: pd.DataFrame,
	current_weights,
	optimised_weights,
	risk_free_rate: float,
	benchmark_ticker: str = BENCHMARK_TICKER,
) -> dict:
	"""Compare annualised risk-return stats and weight changes for two portfolios."""
	stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore").dropna(how="any")
	if stock_returns.empty:
		return {
			"current": {"return": float("nan"), "volatility": float("nan"), "sharpe": float("nan")},
			"optimised": {"return": float("nan"), "volatility": float("nan"), "sharpe": float("nan")},
			"weight_changes": [],
		}

	tickers = stock_returns.columns.tolist()
	mean_returns = stock_returns.mean().to_numpy()
	cov_matrix = stock_returns.cov().to_numpy()

	curr = _align_weights(current_weights, tickers)

	opt = pd.Series(optimised_weights, dtype=float).reindex(tickers).fillna(0.0)
	if opt.sum() <= 0:
		opt = pd.Series(1.0 / len(tickers), index=tickers)
	else:
		opt = opt / opt.sum()

	def _stats(w_series: pd.Series) -> dict:
		w = w_series.to_numpy()
		annual_return = float(np.dot(w, mean_returns) * TRADING_DAYS)
		annual_vol = float(np.sqrt(w @ cov_matrix @ w) * np.sqrt(TRADING_DAYS))
		sharpe = float((annual_return - risk_free_rate) / annual_vol) if annual_vol > 0 else float("nan")
		return {"return": annual_return, "volatility": annual_vol, "sharpe": sharpe}

	current_stats = _stats(curr)
	optimised_stats = _stats(opt)

	weight_changes = []
	for ticker in tickers:
		current_pct = float(curr[ticker] * 100.0)
		optimised_pct = float(opt[ticker] * 100.0)
		weight_changes.append(
			{
				"ticker": ticker,
				"current_pct": current_pct,
				"optimised_pct": optimised_pct,
				"change_pct": float(optimised_pct - current_pct),
			}
		)

	return {
		"current": current_stats,
		"optimised": optimised_stats,
		"weight_changes": weight_changes,
	}


def fit_garch_model(returns_series, ticker):
	"""Fit a GARCH(1,1) model for a single return series."""
	series = pd.Series(returns_series).dropna()
	if len(series) < 100:
		warnings.warn(f"GARCH forecast unavailable for {ticker} — insufficient price history.")
		return None

	try:
		model = arch_model(
			series * 100,
			vol="Garch",
			p=1,
			q=1,
			mean="constant",
			dist="normal",
		)
		result = model.fit(
			disp="off",
			show_warning=False,
			options={"maxiter": 500},
		)
		return result
	except Exception:
		return None


def forecast_volatility(returns_series, ticker, horizon=5):
	"""Forecast annualised volatility for the next horizon days using GARCH."""
	result = fit_garch_model(returns_series, ticker)
	if result is None:
		return None

	try:
		series = pd.Series(returns_series).dropna()
		forecast = result.forecast(horizon=horizon, reindex=False)
		variance_values = forecast.variance.iloc[-1].to_numpy(dtype=float)
		daily_vol = np.sqrt(variance_values) / 100.0
		annualised_vol = daily_vol * np.sqrt(TRADING_DAYS)

		day_1 = float(annualised_vol[0]) if annualised_vol.size > 0 else float("nan")
		day_5 = float(annualised_vol[min(4, annualised_vol.size - 1)]) if annualised_vol.size > 0 else float("nan")
		current_vol = float(series.std() * np.sqrt(TRADING_DAYS))
		recent_vol = float(series.tail(REALISED_VOL_WINDOW).std() * np.sqrt(TRADING_DAYS))
		forecast_avg = float(np.mean(annualised_vol)) if annualised_vol.size > 0 else float("nan")

		# Alert signal: is volatility picking up compared with what we've just seen?
		# The forecast must beat recent (1-month) realised volatility by ELEVATED_VOL_RATIO
		# AND sit above the long-run level. The second check stops a false alarm after a
		# calm month, when GARCH simply drifts back up towards its long-run average.
		if forecast_avg >= recent_vol * ELEVATED_VOL_RATIO and forecast_avg > current_vol:
			vol_signal = "elevated"
		elif forecast_avg <= recent_vol / ELEVATED_VOL_RATIO:
			vol_signal = "subdued"
		else:
			vol_signal = "normal"

		if day_5 > day_1 * 1.05:
			trend = "increasing"
		elif day_5 < day_1 * 0.95:
			trend = "decreasing"
		else:
			trend = "stable"

		alpha = float(result.params.get("alpha[1]", np.nan))
		beta = float(result.params.get("beta[1]", np.nan))
		persistence = float(alpha + beta) if alpha == alpha and beta == beta else float("nan")

		return {
			"ticker": str(ticker),
			"horizon": int(horizon),
			"current_vol": current_vol,
			"forecast_vols": [float(v) for v in annualised_vol.tolist()],
			"day_1_forecast": day_1,
			"day_5_forecast": day_5,
			"vol_trend": trend,
			"recent_realised_vol": recent_vol,
			"forecast_avg_vol": forecast_avg,
			"vol_signal": vol_signal,
			"alpha": alpha,
			"beta": beta,
			"persistence": persistence,
		}
	except Exception:
		return None


def forecast_portfolio_volatility(returns_df, weights, horizon=5):
	"""Run per-stock and portfolio-level GARCH forecasts."""
	if returns_df is None or returns_df.empty:
		return None

	all_cols = list(returns_df.columns)
	tickers = [c for c in all_cols if c != BENCHMARK_TICKER and not str(c).startswith("^")]
	if not tickers:
		return None

	w = _align_weights(weights, tickers)

	per_stock = {}
	for ticker in tickers:
		series = pd.Series(returns_df[ticker]).dropna()
		per_stock[ticker] = forecast_volatility(series, ticker, horizon=horizon)

	portfolio_returns = returns_df[tickers].fillna(0.0) @ w
	portfolio_forecast = forecast_volatility(portfolio_returns, "Portfolio", horizon=horizon)

	valid_items = {k: v for k, v in per_stock.items() if v is not None}
	most_volatile_tomorrow = None
	if valid_items:
		most_volatile_tomorrow = max(valid_items, key=lambda t: valid_items[t]["day_1_forecast"])

	increasing_count = sum(1 for v in valid_items.values() if v.get("vol_trend") == "increasing")
	decreasing_count = sum(1 for v in valid_items.values() if v.get("vol_trend") == "decreasing")

	return {
		"per_stock": per_stock,
		"portfolio": portfolio_forecast,
		"most_volatile_tomorrow": most_volatile_tomorrow,
		"increasing_count": int(increasing_count),
		"decreasing_count": int(decreasing_count),
	}


def get_garch_plain_english(forecast_dict):
	"""Return a plain-English interpretation for a GARCH forecast dictionary."""
	if forecast_dict is None:
		return "GARCH forecast unavailable — insufficient price history."

	trend = forecast_dict.get("vol_trend", "stable")
	current_vol = float(forecast_dict.get("current_vol", float("nan")))
	day_5_forecast = float(forecast_dict.get("day_5_forecast", float("nan")))
	day_1_forecast = float(forecast_dict.get("day_1_forecast", float("nan")))
	persistence = float(forecast_dict.get("persistence", float("nan")))

	if trend == "increasing":
		text = (
			"Volatility is forecasted to INCREASE over the next "
			"5 days — from "
			f"{day_1_forecast * 100:.1f}% to "
			f"{day_5_forecast * 100:.1f}% annualised. Expect larger "
			"price swings than usual."
		)
	elif trend == "decreasing":
		text = (
			"Volatility is forecasted to DECREASE over the next "
			"5 days — from "
			f"{day_1_forecast * 100:.1f}% to "
			f"{day_5_forecast * 100:.1f}% annualised. Price movements "
			"should calm down."
		)
	else:
		text = (
			"Volatility is forecasted to remain STABLE over the "
			f"next 5 days at around {day_1_forecast * 100:.1f}% "
			"annualised. No significant change in price swings "
			"expected."
		)

	if persistence == persistence and persistence > 0.95:
		text += (
			" Note: high volatility persistence "
			f"({persistence:.2f}) means current conditions are "
			"likely to continue for an extended period."
		)

	return text


def get_plain_english(
	metric_name: str,
	value: float,
	portfolio_value: float = 100000,
	currency_symbol: str = "₹",
	benchmark_name: str = "benchmark",
) -> str:
	"""Convert metric values into simple human-readable explanations."""
	metric_key = metric_name.strip().lower()

	if metric_key == "var":
		return (
			f"On a bad day, your portfolio could lose {currency_symbol}{_fmt_no_round(value * portfolio_value)} "
			f"out of every {currency_symbol}{_fmt_no_round(portfolio_value)}"
		)
	if metric_key == "volatility":
		return f"Your portfolio swings by roughly {_fmt_no_round(value * 100)}% per year on average"
	if metric_key == "beta":
		return f"Your portfolio moves {_fmt_no_round(value)}x as much as the {benchmark_name}"
	if metric_key == "sharpe":
		return (
			f"You earn {_fmt_no_round(value)} units of return for every unit of risk you take"
		)
	if metric_key in {"drawdown", "max_drawdown"}:
		return f"The worst historical drop from a peak was {_fmt_no_round(value * 100)}%"
	if metric_key == "correlation":
		return f"Average stock-to-stock correlation is {_fmt_no_round(value)}"
	if metric_key == "return":
		return f"Average daily return is {_fmt_no_round(value * 100)}%"

	return f"{metric_name} value: {_fmt_no_round(value)}"


def calculate_portfolio_return(
	prices_df: pd.DataFrame,
	weights: list[float] | np.ndarray,
	tickers: list[str],
) -> dict:
	"""Calculate total and annualised portfolio return over the analysis period.
	
	Args:
		prices_df: DataFrame with OHLCV data (closing prices used)
		weights: Portfolio weights for each ticker
		tickers: List of tickers (excluding benchmark)
	
	Returns:
		Dictionary with:
			total_return: total return over the period (decimal)
			annualised_return: annualised return (decimal)
			period_days: number of trading days analysed
			per_stock_returns: dict of {ticker: total_return}
			best_performer: ticker with highest return
			worst_performer: ticker with lowest return
	"""
	if prices_df.empty or not tickers:
		return {
			"total_return": 0.0,
			"annualised_return": 0.0,
			"period_days": 0,
			"per_stock_returns": {},
			"best_performer": None,
			"worst_performer": None,
		}
	
	weights = np.array(weights, dtype=float)
	
	# Calculate per-stock total returns
	per_stock_returns = {}
	computable_tickers: list[str] = []
	for ticker in tickers:
		if ticker not in prices_df.columns:
			per_stock_returns[ticker] = 0.0
			continue
		
		prices = prices_df[ticker].dropna()
		if len(prices) < 2:
			per_stock_returns[ticker] = 0.0
			continue
		
		start_price = prices.iloc[0]
		end_price = prices.iloc[-1]
		if start_price == 0:
			per_stock_returns[ticker] = 0.0
		else:
			per_stock_returns[ticker] = (end_price - start_price) / start_price
			computable_tickers.append(ticker)
	
	# Calculate weighted portfolio return
	valid_tickers = [t for t in tickers if t in per_stock_returns]
	if not valid_tickers:
		return {
			"total_return": 0.0,
			"annualised_return": 0.0,
			"period_days": 0,
			"per_stock_returns": per_stock_returns,
			"best_performer": None,
			"worst_performer": None,
		}
	
	valid_weights = weights[:len(valid_tickers)]
	if valid_weights.sum() > 0:
		valid_weights = valid_weights / valid_weights.sum()
	
	total_return = sum(
		valid_weights[i] * per_stock_returns[valid_tickers[i]]
		for i in range(len(valid_tickers))
	)
	
	# Calculate annualised return
	n_days = len(prices_df.dropna(how="all"))
	if n_days < 2:
		annualised_return = total_return
	else:
		annualised_return = (1 + total_return) ** (TRADING_DAYS / n_days) - 1
	
	# Find best and worst performers from tickers with real return calculations.
	if computable_tickers:
		best_performer = max(computable_tickers, key=lambda t: per_stock_returns[t])
		worst_performer = min(computable_tickers, key=lambda t: per_stock_returns[t])

		# If all computable returns are the same, worst is not meaningful.
		all_values = [per_stock_returns[t] for t in computable_tickers]
		if np.isclose(max(all_values), min(all_values)):
			worst_performer = None
	else:
		best_performer = None
		worst_performer = None
	
	return {
		"total_return": float(total_return),
		"annualised_return": float(annualised_return),
		"period_days": int(n_days),
		"per_stock_returns": per_stock_returns,
		"best_performer": best_performer,
		"worst_performer": worst_performer,
	}


def calculate_benchmark_return(
	prices_df: pd.DataFrame,
	benchmark_ticker: str = "^NSEI",
) -> dict:
	"""Calculate total and annualised benchmark (Nifty 50 or ^GSPC) return.
	
	Args:
		prices_df: DataFrame with OHLCV data
		benchmark_ticker: Ticker for the benchmark (e.g. "^NSEI" or "^GSPC")
	
	Returns:
		Dictionary with:
			total_return: total return over the period (decimal)
			annualised_return: annualised return (decimal)
			period_days: number of trading days analysed
	"""
	if prices_df.empty or benchmark_ticker not in prices_df.columns:
		return {
			"total_return": 0.0,
			"annualised_return": 0.0,
			"period_days": 0,
		}
	
	prices = prices_df[benchmark_ticker].dropna()
	if len(prices) < 2:
		return {
			"total_return": 0.0,
			"annualised_return": 0.0,
			"period_days": 0,
		}
	
	start_price = prices.iloc[0]
	end_price = prices.iloc[-1]
	
	if start_price == 0:
		total_return = 0.0
	else:
		total_return = (end_price - start_price) / start_price
	
	# Calculate annualised return
	n_days = len(prices_df.dropna(how="all"))
	if n_days < 2:
		annualised_return = total_return
	else:
		annualised_return = (1 + total_return) ** (TRADING_DAYS / n_days) - 1
	
	return {
		"total_return": float(total_return),
		"annualised_return": float(annualised_return),
		"period_days": int(n_days),
	}


def calculate_alpha(
	portfolio_returns_series: pd.Series,
	market_returns_series: pd.Series,
	risk_free_rate: float = 0.065,
) -> dict:
	"""Calculate Jensen's Alpha and related metrics.
	
	Args:
		portfolio_returns_series: Daily portfolio returns as pd.Series
		market_returns_series: Daily market (benchmark) returns as pd.Series
		risk_free_rate: Annual risk-free rate (default 6.5%)
	
	Returns:
		Dictionary with:
			alpha: Jensen's Alpha as a decimal
			alpha_pct: alpha * 100 as a percentage
			beta: portfolio beta against the market
			ann_portfolio_return: annualised portfolio return
			ann_market_return: annualised market return
			expected_return: CAPM expected return
			information_ratio: IR value
			outperforming: True if alpha > 0
			verdict: one of four labels
			plain_english: full human-readable explanation
	"""
	if portfolio_returns_series.empty or market_returns_series.empty:
		return {
			"alpha": 0.0,
			"alpha_pct": 0.0,
			"beta": 0.0,
			"ann_portfolio_return": 0.0,
			"ann_market_return": 0.0,
			"expected_return": 0.0,
			"information_ratio": 0.0,
			"outperforming": False,
			"verdict": "Insufficient data",
			"plain_english": "Insufficient price history to calculate alpha.",
		}
	
	# Align the series
	aligned = pd.concat(
		[portfolio_returns_series, market_returns_series],
		axis=1,
		keys=["portfolio", "market"],
		join="inner"
	)
	aligned = aligned.dropna()
	
	if len(aligned) < 2:
		return {
			"alpha": 0.0,
			"alpha_pct": 0.0,
			"beta": 0.0,
			"ann_portfolio_return": 0.0,
			"ann_market_return": 0.0,
			"expected_return": 0.0,
			"information_ratio": 0.0,
			"outperforming": False,
			"verdict": "Insufficient data",
			"plain_english": "Insufficient price history to calculate alpha.",
		}
	
	port_ret = aligned["portfolio"]
	market_ret = aligned["market"]
	
	# Calculate annualised returns
	ann_portfolio_return = port_ret.mean() * TRADING_DAYS
	ann_market_return = market_ret.mean() * TRADING_DAYS
	
	# Calculate beta
	# Sample covariance and sample variance (both ddof=1) so beta is consistent.
	covariance = np.cov(port_ret.values, market_ret.values, ddof=1)[0][1]
	market_variance = np.var(market_ret.values, ddof=1)
	
	if market_variance == 0:
		beta = 1.0
	else:
		beta = covariance / market_variance
	
	# Calculate expected return (CAPM)
	expected_return = risk_free_rate + beta * (ann_market_return - risk_free_rate)
	
	# Calculate Jensen's Alpha
	alpha = ann_portfolio_return - expected_return
	alpha_pct = alpha * 100
	
	# Calculate Information Ratio
	active_returns = port_ret - market_ret
	active_mean = active_returns.mean() * TRADING_DAYS
	active_std = active_returns.std() * np.sqrt(TRADING_DAYS)
	
	if active_std == 0:
		information_ratio = 0.0
	else:
		information_ratio = active_mean / active_std
	
	# Determine verdict
	if alpha > 0.03:
		verdict = "Strong outperformance"
	elif alpha > 0:
		verdict = "Marginal outperformance"
	elif alpha >= -0.03:
		verdict = "Marginal underperformance"
	else:
		verdict = "Significant underperformance"
	
	outperforming = alpha > 0
	
	# Generate plain-English explanation
	if outperforming:
		if ann_portfolio_return < ann_market_return:
			plain_english = (
				f"Your portfolio generated an alpha of +{alpha_pct:.1f}% — meaning "
				f"you outperformed what your level of market risk would predict by "
				f"{alpha_pct:.1f}% per year on a CAPM basis. However, the benchmark "
				f"still delivered a higher absolute return this period. For context, "
				f"the Nifty 50 returned {ann_market_return*100:.1f}% annualised while "
				f"your portfolio returned {ann_portfolio_return*100:.1f}%."
			)
		else:
			plain_english = (
				f"Your portfolio generated an alpha of +{alpha_pct:.1f}% — meaning "
				f"you outperformed what your level of market risk would predict by "
				f"{alpha_pct:.1f}% per year. Your portfolio is adding genuine value "
				f"beyond market exposure. For context, the Nifty 50 returned "
				f"{ann_market_return*100:.1f}% annualised while your portfolio returned "
				f"{ann_portfolio_return*100:.1f}%."
			)
	else:
		plain_english = (
			f"Your portfolio generated an alpha of {alpha_pct:.1f}% — meaning "
			f"despite taking on market risk you underperformed your expected return "
			f"by {abs(alpha_pct):.1f}% per year. A passive Nifty 50 index fund would "
			f"have served you better over this period. The Nifty 50 returned "
			f"{ann_market_return*100:.1f}% annualised while your portfolio returned "
			f"{ann_portfolio_return*100:.1f}%."
		)
	
	# Add Information Ratio interpretation
	ir_interpretation = "consistent" if abs(information_ratio) > 0.5 else "inconsistent"
	perf_type = "outperformance" if active_mean >= 0 else "underperformance"
	plain_english += (
		f" Your Information Ratio of {information_ratio:.2f} indicates {ir_interpretation} "
		f"{perf_type} relative to the benchmark."
	)
	
	return {
		"alpha": float(alpha),
		"alpha_pct": float(alpha_pct),
		"beta": float(beta),
		"ann_portfolio_return": float(ann_portfolio_return),
		"ann_market_return": float(ann_market_return),
		"expected_return": float(expected_return),
		"information_ratio": float(information_ratio),
		"outperforming": bool(outperforming),
		"verdict": verdict,
		"plain_english": plain_english,
	}
