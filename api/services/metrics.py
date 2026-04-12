"""Pure risk engine calculations for FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from models import Holding, RiskReport


BENCHMARK_TICKER = "^NSEI"
TRADING_DAYS = 252


@dataclass
class AnalysisInputs:
    tickers: List[str]
    weights: pd.Series
    start_date: date
    end_date: date


def _clean_stock_returns(returns_df: pd.DataFrame) -> pd.DataFrame:
    return returns_df.drop(columns=[BENCHMARK_TICKER], errors="ignore")


def _portfolio_returns(returns_df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    stock_returns = _clean_stock_returns(returns_df)
    common = [t for t in weights.index if t in stock_returns.columns]
    if not common:
        return pd.Series(dtype=float)
    w = weights.reindex(common).fillna(0.0)
    if w.sum() <= 0:
        w = pd.Series(1.0 / len(common), index=common)
    else:
        w = w / w.sum()
    return stock_returns[common].mul(w, axis=1).sum(axis=1, min_count=1).dropna()


def _subscore_volatility(vol: float) -> float:
    if np.isnan(vol):
        return 0.0
    if vol < 0.15:
        return 20.0
    if vol <= 0.25:
        return 15.0
    if vol <= 0.35:
        return 10.0
    if vol <= 0.50:
        return 5.0
    return 0.0


def _subscore_var(var95: float) -> float:
    if np.isnan(var95):
        return 0.0
    if var95 < 0.01:
        return 20.0
    if var95 <= 0.02:
        return 15.0
    if var95 <= 0.03:
        return 10.0
    if var95 <= 0.05:
        return 5.0
    return 0.0


def _subscore_beta(beta: float) -> float:
    if np.isnan(beta):
        return 0.0
    if beta < 0.5:
        return 20.0
    if beta <= 0.8:
        return 15.0
    if beta <= 1.0:
        return 12.0
    if beta <= 1.3:
        return 8.0
    if beta <= 1.6:
        return 5.0
    return 0.0


def _subscore_drawdown(dd: float) -> float:
    if np.isnan(dd):
        return 0.0
    if dd < 0.10:
        return 20.0
    if dd <= 0.20:
        return 15.0
    if dd <= 0.30:
        return 10.0
    if dd <= 0.50:
        return 5.0
    return 0.0


def _subscore_diversification(div_score: float) -> float:
    if np.isnan(div_score):
        return 0.0
    return float(max(0.0, min(20.0, div_score / 5.0)))


def _verdict(score: float) -> str:
    if score <= 33:
        return "High Risk"
    if score <= 66:
        return "Moderate Risk"
    return "Low Risk"


def build_analysis_inputs(holdings: List[Holding]) -> AnalysisInputs:
    tickers = [h.ticker.strip().upper() for h in holdings]
    costs = {h.ticker.strip().upper(): float(h.quantity * h.buy_price) for h in holdings}
    weights = pd.Series(costs, dtype=float)
    total = float(weights.sum())
    weights = (weights / total) if total > 0 else pd.Series(1.0 / len(weights), index=weights.index)

    min_buy_date = min(h.buy_date for h in holdings)
    end_date = date.today()
    start_date = min(min_buy_date, end_date - timedelta(days=365 * 3))

    return AnalysisInputs(
        tickers=tickers,
        weights=weights,
        start_date=start_date,
        end_date=end_date,
    )


def calculate_risk_report(
    holdings: List[Holding],
    prices_df: pd.DataFrame,
    live_prices: Dict[str, float],
    data_source: str,
) -> RiskReport:
    """Compute complete risk report from holdings and close prices."""
    inputs = build_analysis_inputs(holdings)

    returns_df = prices_df.pct_change().dropna(how="all")
    portfolio_returns = _portfolio_returns(returns_df, inputs.weights)

    if portfolio_returns.empty:
        raise ValueError("Insufficient return history to compute risk metrics")

    volatility = float(portfolio_returns.std() * np.sqrt(TRADING_DAYS))
    historical_var = float(max(0.0, -portfolio_returns.quantile(0.05)))

    stock_returns = _clean_stock_returns(returns_df)
    common_tickers = [t for t in inputs.weights.index if t in stock_returns.columns]
    sim_returns = stock_returns[common_tickers].dropna(how="any")
    w = inputs.weights.reindex(common_tickers).fillna(0.0)
    if w.sum() <= 0:
        w = pd.Series(1.0 / len(common_tickers), index=common_tickers)
    else:
        w = w / w.sum()

    if sim_returns.empty:
        monte_carlo_var = float("nan")
    else:
        mu = sim_returns.mean().to_numpy()
        cov = sim_returns.cov().to_numpy()
        sims = np.random.multivariate_normal(mu, cov, 10000)
        port_sims = sims @ w.to_numpy()
        monte_carlo_var = float(max(0.0, -np.percentile(port_sims, 5)))

    market_returns = returns_df.get(BENCHMARK_TICKER, pd.Series(dtype=float)).dropna()
    common_idx = portfolio_returns.index.intersection(market_returns.index)
    if common_idx.empty or market_returns.loc[common_idx].var() == 0:
        beta = float("nan")
    else:
        beta = float(
            portfolio_returns.loc[common_idx].cov(market_returns.loc[common_idx])
            / market_returns.loc[common_idx].var()
        )

    stock_prices = prices_df.drop(columns=[BENCHMARK_TICKER], errors="ignore")
    per_stock_drawdown = {}
    for ticker in stock_prices.columns:
        series = stock_prices[ticker].dropna()
        if series.empty:
            continue
        dd = ((series - series.cummax()) / series.cummax()).min()
        per_stock_drawdown[ticker] = float(abs(dd))

    cumulative = (1.0 + portfolio_returns).cumprod()
    max_drawdown = float(abs(((cumulative - cumulative.cummax()) / cumulative.cummax()).min()))

    corr = stock_returns.corr(method="pearson") if not stock_returns.empty else pd.DataFrame()
    if corr.empty or corr.shape[0] < 2:
        avg_pairwise_corr = 1.0
    else:
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack()
        avg_pairwise_corr = float(upper.mean()) if not upper.empty else 1.0
    diversification_score = float(max(0.0, min(100.0, round((1.0 - avg_pairwise_corr) * 100.0))))

    risklens_score = (
        _subscore_volatility(volatility)
        + _subscore_var(historical_var)
        + _subscore_beta(beta)
        + _subscore_drawdown(max_drawdown)
        + _subscore_diversification(diversification_score)
    )
    risklens_score = float(max(0.0, min(100.0, round(risklens_score, 2))))

    correlation_matrix = (
        corr.fillna(0.0).to_dict(orient="index")
        if not corr.empty
        else {}
    )

    return RiskReport(
        risklens_score=risklens_score,
        verdict=_verdict(risklens_score),
        volatility=volatility,
        historical_var=historical_var,
        monte_carlo_var=float(monte_carlo_var),
        beta=beta,
        max_drawdown=max_drawdown,
        per_stock_drawdown=per_stock_drawdown,
        diversification_score=diversification_score,
        correlation_matrix=correlation_matrix,
        live_prices=live_prices,
        data_source=data_source,
    )
