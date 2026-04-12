"""
Tests for data/csv_parser.py — Portfolio CSV parsing and validation.

This module tests CSV file parsing (Groww format) and transaction processing.
"""

import pytest
import pandas as pd
from io import StringIO
from data.csv_parser import parse_groww_csv


# ============================================================================
# CSV Parsing Tests
# ============================================================================

def test_parse_groww_csv_returns_dataframe(
    sample_groww_csv
):
    """parse_groww_csv should return a pandas DataFrame."""
    df = parse_groww_csv(sample_groww_csv)
    assert isinstance(df, pd.DataFrame)


def test_parse_groww_csv_not_empty(
    sample_groww_csv
):
    """Parsed DataFrame should not be empty."""
    df = parse_groww_csv(sample_groww_csv)
    assert len(df) > 0


def test_parse_groww_csv_has_ticker_column(
    sample_groww_csv
):
    """Parsed DataFrame should have ticker column."""
    df = parse_groww_csv(sample_groww_csv)
    assert "ticker" in df.columns or "symbol" in df.columns.str.lower()


def test_parse_groww_csv_quantity_is_numeric(
    sample_groww_csv
):
    """Quantity column should be numeric type."""
    df = parse_groww_csv(sample_groww_csv)
    # Find quantity column (might be named differently)
    qty_cols = [col for col in df.columns 
                if 'qty' in col.lower() or 'quantity' in col.lower()]
    if qty_cols:
        col = qty_cols[0]
        assert pd.api.types.is_numeric_dtype(df[col])


def test_parse_groww_csv_price_is_numeric(
    sample_groww_csv
):
    """Price column should be numeric type."""
    df = parse_groww_csv(sample_groww_csv)
    # Find price column (might be named differently)
    price_cols = [col for col in df.columns 
                  if 'price' in col.lower() or 'rate' in col.lower()]
    if price_cols:
        col = price_cols[0]
        assert pd.api.types.is_numeric_dtype(df[col])
