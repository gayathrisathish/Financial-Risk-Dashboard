"""Groww CSV parser service for upload endpoint."""

from __future__ import annotations

from datetime import date
from io import BytesIO
import re
from typing import List

import pandas as pd

from models import Holding
from utils.helpers import map_name_to_symbol


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cmap = {_norm(c): c for c in df.columns}
    keys = list(cmap.keys())
    for c in candidates:
        k = _norm(c)
        if k in cmap:
            return cmap[k]
    for c in candidates:
        k = _norm(c)
        for key in keys:
            if k in key or key in k:
                return cmap[key]
    return None


def parse_groww_csv_to_holdings(file_bytes: bytes) -> List[Holding]:
    """Parse uploaded Groww CSV file into active holdings list."""
    df = pd.read_csv(BytesIO(file_bytes))
    if df.empty:
        return []

    ticker_col = _pick_column(df, ["ticker", "symbol", "stock", "security", "trading symbol"])
    type_col = _pick_column(df, ["transaction type", "type", "action", "buy/sell"])
    qty_col = _pick_column(df, ["quantity", "qty", "units"])
    price_col = _pick_column(df, ["price", "buy price", "avg price", "rate"])
    date_col = _pick_column(df, ["date", "transaction date", "order date"])

    if not ticker_col or not qty_col or not price_col:
        raise ValueError("Could not parse CSV. Missing ticker/quantity/price columns.")

    parsed = pd.DataFrame(
        {
            "ticker": df[ticker_col].astype(str).str.strip().str.upper(),
            "tx_type": (
                df[type_col].astype(str).str.strip().str.upper()
                if type_col
                else "BUY"
            ),
            "qty": pd.to_numeric(df[qty_col], errors="coerce"),
            "price": pd.to_numeric(df[price_col], errors="coerce"),
            "date": pd.to_datetime(df[date_col], errors="coerce") if date_col else pd.Timestamp.today(),
        }
    ).dropna(subset=["ticker", "qty", "price"])

    if parsed.empty:
        return []

    parsed["tx_type"] = parsed["tx_type"].replace(
        {
            "B": "BUY",
            "S": "SELL",
            "PURCHASE": "BUY",
            "REDEEM": "SELL",
            "REDEMPTION": "SELL",
            "SELL ORDER": "SELL",
            "BUY ORDER": "BUY",
        }
    )

    holdings: list[Holding] = []
    for ticker, g in parsed.groupby("ticker"):
        buys = g[g["tx_type"] == "BUY"]
        sells = g[g["tx_type"] == "SELL"]
        buy_qty = float(buys["qty"].clip(lower=0).sum())
        sell_qty = float(sells["qty"].clip(lower=0).sum())
        net_qty = buy_qty - sell_qty
        if net_qty <= 0:
            continue

        if buys.empty:
            continue

        invested = float((buys["qty"].clip(lower=0) * buys["price"]).sum())
        avg_buy_price = invested / buy_qty if buy_qty > 0 else float(buys["price"].mean())
        buy_date_val = pd.to_datetime(buys["date"].min(), errors="coerce")
        buy_date = buy_date_val.date() if pd.notna(buy_date_val) else date.today()

        holdings.append(
            Holding(
                # Groww exports plain names (e.g. RELIANCE); yfinance needs RELIANCE.NS.
                ticker=map_name_to_symbol(ticker) or ticker,
                quantity=float(net_qty),
                buy_price=float(avg_buy_price),
                buy_date=buy_date,
            )
        )

    return holdings
