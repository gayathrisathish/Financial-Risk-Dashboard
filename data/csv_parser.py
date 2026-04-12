"""CSV/Excel parsing utilities for RiskLens transaction imports."""

from __future__ import annotations

from io import BytesIO
import re

import pandas as pd


TICKER_CANDIDATES = [
    "ticker",
    "symbol",
    "stock",
    "instrument",
    "security",
    "security name",
    "trading symbol",
    "nse symbol",
    "scrip",
    "scheme",
    "stock name",
    "company",
    "issuer",
    "script name",
]
TYPE_CANDIDATES = [
    "transaction type",
    "type",
    "action",
    "order type",
    "side",
    "trade type",
    "txn type",
    "buy/sell",
]
QTY_CANDIDATES = [
    "quantity",
    "qty",
    "units",
    "executed quantity",
    "order quantity",
    "net quantity",
]
PRICE_CANDIDATES = [
    "price",
    "buy price",
    "sell price",
    "avg price",
    "average price",
    "rate",
    "trade price",
    "avg buy",
    "avg cost",
    "average cost",
    "buy avg",
    "buy value per unit",
]
CURRENT_PRICE_CANDIDATES = [
    "current price",
    "latest price",
    "ltp",
    "closing price",
    "close price",
    "close",
    "nav",
    "current nav",
    "market price",
]
DATE_CANDIDATES = [
    "date",
    "transaction date",
    "order date",
    "created at",
    "trade date",
    "execution date",
]
AMOUNT_CANDIDATES = ["amount", "value", "net amount", "total amount", "total value"]


def _norm(text: str) -> str:
    """Normalize text for fuzzy header matching."""
    return re.sub(r"[^a-z0-9]+", "", str(text).strip().lower())


def _pick_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the best matching column name using exact/partial matching."""
    columns_map = {_norm(col): col for col in df.columns}
    normalized_cols = list(columns_map.keys())

    # Exact normalized match first.
    for name in candidates:
        key = _norm(name)
        if key in columns_map:
            return columns_map[key]

    # Then partial contains match.
    for name in candidates:
        key = _norm(name)
        for col_key in normalized_cols:
            if key in col_key or col_key in key:
                return columns_map[col_key]

    return None


def _as_bytes(file_input) -> bytes:
    """Return upload content as bytes for repeated parsing passes."""
    if hasattr(file_input, "getvalue"):
        return file_input.getvalue()
    with open(file_input, "rb") as handle:  # pragma: no cover
        return handle.read()


def _extract_candidate_frames(file_input) -> list[pd.DataFrame]:
    """Extract multiple candidate dataframes from CSV/Excel uploads."""
    content = _as_bytes(file_input)
    file_name = getattr(file_input, "name", "")
    lower_name = file_name.lower()

    frames: list[pd.DataFrame] = []
    if lower_name.endswith(".xlsx") or lower_name.endswith(".xls"):
        sheets = pd.read_excel(BytesIO(content), sheet_name=None)
        for _, frame in sheets.items():
            if frame is not None and not frame.empty:
                frames.append(frame.dropna(how="all").copy())

        sheets_no_header = pd.read_excel(BytesIO(content), sheet_name=None, header=None)
        for _, frame in sheets_no_header.items():
            if frame is not None and not frame.empty:
                frames.append(frame.dropna(how="all").copy())
    else:
        csv_frame = pd.read_csv(BytesIO(content))
        if not csv_frame.empty:
            frames.append(csv_frame.dropna(how="all").copy())

        csv_no_header = pd.read_csv(BytesIO(content), header=None)
        if not csv_no_header.empty:
            frames.append(csv_no_header.dropna(how="all").copy())

    return frames


def _find_likely_date_column(raw: pd.DataFrame) -> str | None:
    """Pick a likely date column when date header is non-standard."""
    for col in raw.columns:
        parsed = pd.to_datetime(raw[col], errors="coerce")
        if parsed.notna().mean() >= 0.6:
            return col
    return None


def _try_reheader(raw_no_header: pd.DataFrame) -> pd.DataFrame:
    """Detect the actual header row in files with leading metadata rows."""
    max_scan_rows = min(40, len(raw_no_header))
    for idx in range(max_scan_rows):
        header_values = [str(v).strip() for v in raw_no_header.iloc[idx].tolist()]
        temp = raw_no_header.iloc[idx + 1 :].copy()
        temp.columns = header_values
        temp = temp.dropna(how="all")

        ticker_col = _pick_column(temp, TICKER_CANDIDATES)
        qty_col = _pick_column(temp, QTY_CANDIDATES)
        price_col = _pick_column(temp, PRICE_CANDIDATES)
        amount_col = _pick_column(temp, AMOUNT_CANDIDATES)

        # Keep relaxed: date/type may be absent in holdings-style exports.
        if all([ticker_col, qty_col]) and (price_col or amount_col):
            return temp
    return pd.DataFrame()


def parse_groww_csv(csv_input) -> pd.DataFrame:
    """Parse Groww transaction file and keep each transaction row intact."""
    frames = _extract_candidate_frames(csv_input)
    parsed_candidates = []
    for frame in frames:
        parsed = _attempt_parse_frame(frame)
        if not parsed.empty:
            parsed_candidates.append(parsed)

    if not parsed_candidates:
        raise ValueError(
            "Transaction file format not recognized. Required fields: ticker/symbol, transaction type, "
            "quantity, price, and date."
        )

    best = max(parsed_candidates, key=len)
    best = best.sort_values("date").reset_index(drop=True)
    return best


def _attempt_parse_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Convert candidate frame into canonical transaction format when possible."""
    # Handle sheets where pandas assigned numeric/unnamed columns due to leading metadata rows.
    normalized_col_names = [_norm(col) for col in raw.columns]
    has_only_numeric_cols = all(isinstance(col, (int, float)) for col in raw.columns)
    mostly_unnamed_cols = normalized_col_names and sum(name.startswith("unnamed") for name in normalized_col_names) >= max(1, len(normalized_col_names) // 2)
    if has_only_numeric_cols or mostly_unnamed_cols:
        reheadered = _try_reheader(raw)
        if not reheadered.empty:
            raw = reheadered

    ticker_col = _pick_column(raw, TICKER_CANDIDATES)
    type_col = _pick_column(raw, TYPE_CANDIDATES)
    qty_col = _pick_column(raw, QTY_CANDIDATES)
    price_col = _pick_column(raw, PRICE_CANDIDATES)
    current_price_col = _pick_column(raw, CURRENT_PRICE_CANDIDATES)
    date_col = _pick_column(raw, DATE_CANDIDATES) or _find_likely_date_column(raw)
    amount_col = _pick_column(raw, AMOUNT_CANDIDATES)

    if not all([ticker_col, qty_col]):
        return pd.DataFrame()

    quantity = pd.to_numeric(raw[qty_col], errors="coerce")
    if quantity.notna().sum() == 0:
        return pd.DataFrame()

    if type_col:
        tx_type = raw[type_col].astype(str).str.strip().str.upper()
    else:
        # In holdings-style files, transaction type may be absent; default to BUY.
        tx_type = quantity.apply(lambda q: "SELL" if pd.notna(q) and q < 0 else "BUY")

    if price_col:
        price = pd.to_numeric(raw[price_col], errors="coerce")
    elif amount_col:
        amount = pd.to_numeric(raw[amount_col], errors="coerce").abs()
        price = amount / quantity.abs().replace(0, pd.NA)
    else:
        return pd.DataFrame()

    if current_price_col:
        current_price_file = pd.to_numeric(raw[current_price_col], errors="coerce")
    else:
        current_price_file = pd.Series([pd.NA] * len(raw), index=raw.index)

    if date_col:
        parsed_dates = pd.to_datetime(raw[date_col], errors="coerce")
    else:
        parsed_dates = pd.Series([pd.Timestamp.today().normalize()] * len(raw), index=raw.index)

    tx = pd.DataFrame(
        {
            "ticker": raw[ticker_col].astype(str).str.strip().str.upper(),
            "transaction_type": tx_type,
            "quantity": quantity.abs(),
            "price": price,
            "current_price_file": current_price_file,
            "date": parsed_dates,
        }
    )

    tx["transaction_type"] = tx["transaction_type"].replace(
        {
            "B": "BUY",
            "S": "SELL",
            "PURCHASE": "BUY",
            "REDEEM": "SELL",
            "REDEMPTION": "SELL",
            "BUY ORDER": "BUY",
            "SELL ORDER": "SELL",
        }
    )

    tx = tx.dropna(subset=["ticker", "transaction_type", "quantity", "price"]).copy()
    tx["date"] = tx["date"].fillna(pd.Timestamp.today().normalize())
    tx = tx[tx["quantity"] > 0]
    tx = tx[tx["transaction_type"].isin(["BUY", "SELL"])]
    if tx.empty:
        return pd.DataFrame()

    return tx
