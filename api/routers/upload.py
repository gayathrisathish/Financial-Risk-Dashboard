"""CSV upload routes for Groww files."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from models import PortfolioRequest, RiskReport
from routers.analyse import analyse_portfolio
from services.parser import parse_groww_csv_to_holdings


router = APIRouter(tags=["upload"])


@router.post("/upload-csv", response_model=RiskReport)
async def upload_csv(request: Request, file: UploadFile = File(...)):
    if file is None:
        raise HTTPException(status_code=400, detail="File is required")

    try:
        content = await file.read()
        holdings = parse_groww_csv_to_holdings(content)
        if not holdings:
            raise HTTPException(status_code=400, detail="No active holdings found in uploaded file")
        payload = PortfolioRequest(holdings=holdings)
        return analyse_portfolio(payload=payload, request=request)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"CSV parsing failed: {exc}")
