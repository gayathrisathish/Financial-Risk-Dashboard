"""Portfolio analysis API routes."""

from __future__ import annotations

import hashlib
import json

from fastapi import APIRouter, HTTPException, Request

from cache.redis_client import get_json, set_json
from models import PortfolioRequest, RiskReport
from services import data as data_service
from services import metrics as metrics_service


router = APIRouter(tags=["analysis"])


def _portfolio_hash(payload: PortfolioRequest) -> str:
    items = [
        {
            "ticker": h.ticker,
            "quantity": h.quantity,
            "buy_price": h.buy_price,
            "buy_date": str(h.buy_date),
            "sell_date": str(h.sell_date) if h.sell_date else None,
        }
        for h in payload.holdings
    ]
    packed = json.dumps(sorted(items, key=lambda x: x["ticker"]), sort_keys=True)
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


@router.post("/analyse", response_model=RiskReport)
def analyse_portfolio(payload: PortfolioRequest, request: Request):
    if not payload.holdings:
        raise HTTPException(status_code=400, detail="No holdings provided")

    redis_client = request.app.state.redis_client
    cache_key = f"risk:{_portfolio_hash(payload)}"
    cached = get_json(redis_client, cache_key)
    if isinstance(cached, dict):
        return RiskReport(**cached)

    try:
        inputs = metrics_service.build_analysis_inputs(payload.holdings)
        prices_df = data_service.get_price_data(
            tickers=inputs.tickers,
            start=str(inputs.start_date),
            end=str(inputs.end_date),
            redis_client=redis_client,
        )
        if prices_df.empty:
            raise ValueError("Unable to fetch price history")

        live_prices, data_source = data_service.get_live_prices(inputs.tickers, redis_client=redis_client)
        report = metrics_service.calculate_risk_report(
            holdings=payload.holdings,
            prices_df=prices_df,
            live_prices=live_prices,
            data_source=data_source,
        )
        set_json(redis_client, cache_key, report.model_dump(), ttl_seconds=30 * 60)
        return report
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")
