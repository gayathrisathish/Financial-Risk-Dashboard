"""Pydantic request/response models for RiskLens API."""

from __future__ import annotations

from datetime import date
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class Holding(BaseModel):
    """Single portfolio position input."""

    ticker: str = Field(..., description="NSE ticker e.g. RELIANCE.NS")
    quantity: float
    buy_price: float
    buy_date: date
    sell_date: Optional[date] = None


class PortfolioRequest(BaseModel):
    """Portfolio analysis request payload."""

    holdings: List[Holding]


class RiskReport(BaseModel):
    """Normalized risk analysis response."""

    risklens_score: float
    verdict: str
    volatility: float
    historical_var: float
    monte_carlo_var: float
    beta: float
    max_drawdown: float
    per_stock_drawdown: Dict[str, float]
    diversification_score: float
    correlation_matrix: Dict[str, Dict[str, float]]
    live_prices: Dict[str, float]
    data_source: str
