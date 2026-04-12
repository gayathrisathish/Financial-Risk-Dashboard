"""Live price API routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from services import data as data_service


router = APIRouter(tags=["prices"])


@router.get("/live-price/{ticker}")
def get_live_price_endpoint(ticker: str, request: Request):
    redis_client = request.app.state.redis_client
    price, source = data_service.get_live_price(ticker.upper(), redis_client=redis_client)
    if price is None:
        raise HTTPException(status_code=404, detail=f"Price unavailable for {ticker}")
    return {"ticker": ticker.upper(), "price": price, "data_source": source}
