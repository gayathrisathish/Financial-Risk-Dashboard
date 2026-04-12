"""FastAPI entrypoint for RiskLens backend."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cache.redis_client import get_redis_client
from routers.alpha import router as alpha_router
from routers.analyse import router as analyse_router
from routers.prices import router as prices_router
from routers.upload import router as upload_router


app = FastAPI(title="RiskLens API", version="1.0.0")


class SentimentRequest(BaseModel):
    tickers: list[str]


@app.on_event("startup")
def _startup() -> None:
    app.state.redis_client = get_redis_client()


@app.get("/health")
def health():
    client = getattr(app.state, "redis_client", None)
    redis_status = "down"
    if client is not None:
        try:
            client.ping()
            redis_status = "up"
        except Exception:
            redis_status = "down"
    return {"service": "ok", "redis": redis_status}


@app.post("/v1/portfolio/sentiment")
def get_portfolio_sentiment(request: SentimentRequest):
    try:
        from data.sentiment import analyse_portfolio_sentiment

        results = analyse_portfolio_sentiment(request.tickers)
        return results
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


app.include_router(alpha_router)
app.include_router(analyse_router)
app.include_router(upload_router)
app.include_router(prices_router)
