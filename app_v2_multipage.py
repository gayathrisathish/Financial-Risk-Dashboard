"""Streamlit entry point for RiskLens — multi-page version with top navigation."""

from __future__ import annotations

from datetime import date, timedelta
import time
import warnings

import numpy as np
import pandas as pd
import streamlit as st

from charts.equity_curve import build_equity_curve
from charts.gauge_chart import build_diversification_gauge, build_risklens_gauge
from charts.heatmap import build_heatmap
from charts.price_chart import build_price_chart
from charts.stress_chart import build_stress_chart
from charts.volatility_bar import build_volatility_chart
from data.csv_parser import parse_groww_csv
from data.fetcher import get_live_prices, get_price_data, is_market_open, STRESS_PERIODS
from risk.metrics import (
    calculate_beta,
    calculate_avg_cost_basis,
    calculate_correlation,
    calculate_diversification_score,
    calculate_max_drawdown,
    calculate_portfolio_equity_curve,
    calculate_portfolio_summary,
    calculate_risklens_score,
    calculate_returns,
    calculate_sharpe,
    calculate_var,
    calculate_volatility,
    get_plain_english,
    run_stress_test,
)
from utils.helpers import get_market_config, map_name_to_symbol


market = get_market_config("india")
FETCH_CACHE_VERSION = "2026-04-10-v2-multipage"

st.set_page_config(page_title="RiskLens", layout="wide")
st.markdown(
    """
<style>
    .main { background-color: #f8f9fa; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem;
                       max-width: 1200px; }
    h1 { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
    h2 { font-size: 1.2rem; font-weight: 600; color: #16213e;
         border-bottom: 2px solid #e63946; padding-bottom: 6px;
         margin-top: 2rem; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        border: 1px solid #e8e8e8;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-bottom: 0.5rem;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #1a1a2e; }
    .metric-label { font-size: 0.75rem; font-weight: 600;
                    color: #888; text-transform: uppercase;
                    letter-spacing: 0.05em; margin-bottom: 4px; }
    .metric-caption { font-size: 0.82rem; color: #666; margin-top: 4px; }
    .alert-red { background: #fff0f0; border-left: 4px solid #e63946;
                 padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
                 margin-bottom: 0.5rem; font-size: 0.85rem; color: #c1121f; }
    .alert-yellow { background: #fffbf0; border-left: 4px solid #f4a261;
                    padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
                    margin-bottom: 0.5rem; font-size: 0.85rem; color: #e76f51; }
    .alert-green { background: #f0fff4; border-left: 4px solid #2d6a4f;
                   padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
                   margin-bottom: 0.5rem; font-size: 0.85rem; color: #2d6a4f; }
    .section-divider { height: 1px; background: #eee;
                       margin: 2rem 0; border: none; }
    [data-testid="stSidebar"] { background-color: #1a1a2e; }
    [data-testid="stSidebar"] * { color: white !important; }
    [data-testid="stSidebar"] .stTextInput input {
        background: #16213e; border-color: #444; color: white; }
    [data-testid="stSidebar"] .stDateInput input {
        background: #16213e; border-color: #444; color: white; }
    [data-testid="stSidebar"] .stNumberInput input {
        background: white !important; border-color: #444 !important; color: black !important; }
    div[data-testid="column"] button {
        width: 100%;
        border: none;
        border-radius: 0;
        background: transparent;
        color: #1a1a2e;
        font-size: 0.85rem;
        font-weight: 500;
        padding: 0.6rem 0.5rem;
        border-bottom: 2px solid transparent;
        transition: all 0.2s;
    }
    div[data-testid="column"] button:hover {
        border-bottom: 2px solid #e63946;
        color: #e63946;
        background: transparent;
    }
    div[data-testid="column"] button:focus,
    div[data-testid="column"] button[kind="primary"] {
        border-bottom: 2px solid #e63946;
        color: #e63946;
        background: transparent;
        box-shadow: none;
    }
    .nav-container {
        border-bottom: 1px solid #eee;
        margin-bottom: 2rem;
        padding-bottom: 0;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
    <h1>RiskLens</h1>
    <p style='color:#888; margin-top:-0.5rem; margin-bottom:1.5rem;
       font-size:0.95rem;'>
       India-first financial risk dashboard —
       benchmark ^NSEI, currency ₹, risk-free rate 6.5%
    </p>
""",
    unsafe_allow_html=True,
)


def metric_card(label, value, caption=""):
    """Render a custom metric card."""
    st.markdown(
        f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def format_float_display(value, prefix="", suffix=""):
    """Format numeric values to exactly two decimal places for UI display."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(num):
        return "N/A"
    return f"{prefix}{num:,.2f}{suffix}"


def pnl_metric_card(label, value, positive=True):
    """Render a compact P&L card using existing alert color classes."""
    css_class = "alert-green" if positive else "alert-red"
    st.markdown(
        f"""
    <div class="{css_class}">
        <div style="font-size:0.75rem; font-weight:600; text-transform:uppercase; letter-spacing:0.05em;">{label}</div>
        <div style="font-size:1.3rem; font-weight:700; margin-top:4px;">{value}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_price_data(cache_version, tickers, start_date, end_date, api_key):
    """Cache wrapper for price downloads to avoid repeated API calls."""
    return get_price_data(list(tickers), start_date, end_date, api_key=api_key)


# ==============================================================================
# SIDEBAR: Simplified with only portfolio entry and Run Analysis
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
    <div style='padding: 1rem 0; border-bottom: 1px solid #333;
                margin-bottom: 1rem;'>
        <div style='font-size: 1.3rem; font-weight: 700;'>RiskLens</div>
        <div style='font-size: 0.75rem; color: #aaa;'>
             Portfolio Risk Analyser</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("### Portfolio")
    default_tickers = ", ".join(market["default_tickers"])
    ticker_input = st.text_input("Stock Tickers (comma-separated)", value=default_tickers)
    mf_input = st.text_input("Mutual Fund Symbols (comma-separated)", value="")

    transactions_csv = st.file_uploader(
        "Upload Groww transactions file (CSV/Excel, optional)",
        type=["csv", "xlsx", "xls"],
    )
    st.caption("Name and Client Code columns are ignored. Only transaction rows are used.")

st.sidebar.markdown("<br>", unsafe_allow_html=True)
run_analysis = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

# ==============================================================================
# TOP NAVIGATION BAR
# ==============================================================================
pages = ["Overview", "Risk Metrics", "Portfolio", "Stress Testing", "Optimisation", "Settings"]

if "current_page" not in st.session_state:
    st.session_state.current_page = "Overview"

st.markdown('<div class="nav-container">', unsafe_allow_html=True)
cols = st.columns(len(pages))
for i, page in enumerate(pages):
    if cols[i].button(
        page,
        key=f"nav_{page}",
        type="primary" if st.session_state.current_page == page else "secondary",
        use_container_width=True,
    ):
        st.session_state.current_page = page
        st.rerun()
st.markdown("</div>", unsafe_allow_html=True)

# ==============================================================================
# MAIN APP LOGIC
# ==============================================================================
if run_analysis:
    # Initialize analyzed data in session state
    sidebar_stocks = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    sidebar_mfs = [m.strip().upper() for m in mf_input.split(",") if m.strip()]
    sidebar_assets = list(dict.fromkeys(sidebar_stocks + sidebar_mfs))

    if not sidebar_assets:
        st.error("Please enter at least one stock ticker or mutual fund symbol.")
        st.stop()

    end_default = date.today()
    start_default = end_default - timedelta(days=365 * 3)

    parsed_transactions = pd.DataFrame()
    if transactions_csv is not None:
        try:
            parsed_transactions = parse_groww_csv(transactions_csv)
            if not parsed_transactions.empty:
                parsed_transactions["mapped_symbol"] = parsed_transactions["ticker"].apply(map_name_to_symbol)
                unresolved = (
                    parsed_transactions[parsed_transactions["mapped_symbol"].isna()]["ticker"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
                if unresolved:
                    st.warning(
                        "Could not auto-map these instruments to market symbols: "
                        + ", ".join(unresolved[:10])
                    )
            else:
                st.warning("Uploaded file has no valid BUY/SELL transactions.")
        except Exception as exc:
            st.error(f"Could not parse transactions file: {exc}")
            st.stop()

    # Determine tickers and date range
    if not parsed_transactions.empty:
        tickers = sorted(parsed_transactions["ticker"].unique().tolist())
        start_date = pd.to_datetime(parsed_transactions["date"].min()).date()
        end_date = date.today()
    else:
        tickers = sidebar_assets
        start_date = start_default
        end_date = end_default

    # Build active positions
    active_positions = []
    if not parsed_transactions.empty:
        for ticker in sorted(parsed_transactions["ticker"].unique()):
            basis = calculate_avg_cost_basis(parsed_transactions, ticker)
            if basis["total_quantity"] <= 0:
                continue
            buy_rows = parsed_transactions[
                (parsed_transactions["ticker"] == ticker)
                & (parsed_transactions["transaction_type"] == "BUY")
            ]
            if buy_rows.empty:
                continue
            first_buy_date = pd.to_datetime(buy_rows["date"].min()).date()
            mapped_symbol_values = parsed_transactions.loc[
                parsed_transactions["ticker"] == ticker, "mapped_symbol"
            ].dropna().unique().tolist()
            pricing_symbol = mapped_symbol_values[0] if mapped_symbol_values else None
            active_positions.append(
                {
                    "ticker": ticker,
                    "pricing_symbol": pricing_symbol,
                    "quantity": float(basis["total_quantity"]),
                    "buy_price": float(basis["avg_buy_price"]),
                    "buy_date": first_buy_date,
                }
            )
    else:
        for ticker in tickers:
            active_positions.append(
                {
                    "ticker": ticker,
                    "pricing_symbol": ticker,
                    "quantity": 1.0,
                    "buy_price": 100.0,
                    "buy_date": start_date,
                }
            )

    if not active_positions:
        st.error("Please set quantity greater than zero for at least one asset.")
        st.stop()

    earliest_buy_date = min(pos["buy_date"] for pos in active_positions)
    pricing_symbols = sorted(
        list(
            dict.fromkeys(
                [pos.get("pricing_symbol") or pos["ticker"] for pos in active_positions]
            )
        )
    )
    fetch_start_date = min(start_date, earliest_buy_date)

    with st.spinner("Fetching closing prices..."):
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            api_key = None  # Will be set from Settings page if needed
            prices_df = load_price_data(
                FETCH_CACHE_VERSION,
                tuple(pricing_symbols),
                fetch_start_date,
                end_date,
                api_key,
            )

    for caught in caught_warnings:
        st.warning(str(caught.message))

    if prices_df.empty:
        st.warning("No valid data returned. Check your tickers and date range.")
        st.stop()

    # Build transactions dataframe
    if not parsed_transactions.empty:
        transactions_df = parsed_transactions.copy()
    else:
        transactions_df = pd.DataFrame(
            [
                {
                    "ticker": pos["ticker"],
                    "transaction_type": "BUY",
                    "quantity": float(pos["quantity"]),
                    "price": float(pos["buy_price"]),
                    "date": pd.to_datetime(pos["buy_date"]),
                    "pricing_symbol": pos.get("pricing_symbol", pos["ticker"]),
                }
                for pos in active_positions
            ]
        )

    if "pricing_symbol" not in transactions_df.columns:
        transactions_df["pricing_symbol"] = transactions_df["ticker"]
    else:
        transactions_df["pricing_symbol"] = transactions_df["pricing_symbol"].fillna(
            transactions_df["ticker"]
        )

    # Get current prices
    current_prices = {}
    for ticker in transactions_df["ticker"].unique():
        pricing_symbol_values = (
            transactions_df.loc[transactions_df["ticker"] == ticker, "pricing_symbol"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        pricing_symbol = pricing_symbol_values[0] if pricing_symbol_values else None

        if pricing_symbol and pricing_symbol in prices_df.columns and not prices_df[pricing_symbol].dropna().empty:
            current_prices[ticker] = float(prices_df[pricing_symbol].dropna().iloc[-1])
        else:
            if "current_price_file" in transactions_df.columns:
                file_current_prices = (
                    transactions_df.loc[transactions_df["ticker"] == ticker, "current_price_file"]
                    .dropna()
                )
                if not file_current_prices.empty:
                    current_prices[ticker] = float(file_current_prices.iloc[-1])
                    continue

            file_prices = transactions_df.loc[transactions_df["ticker"] == ticker, "price"].dropna()
            if not file_prices.empty:
                current_prices[ticker] = float(file_prices.sort_index().iloc[-1])

    portfolio_summary_df, portfolio_totals = calculate_portfolio_summary(
        transactions_df,
        current_prices,
    )

    # Calculate metrics
    prices_df_filtered = prices_df.loc[prices_df.index.date >= start_date]
    adjusted_prices_df = prices_df_filtered.copy()
    for pos in active_positions:
        pricing_symbol = pos.get("pricing_symbol") or pos["ticker"]
        if pricing_symbol in adjusted_prices_df.columns:
            adjusted_prices_df.loc[adjusted_prices_df.index.date < pos["buy_date"], pricing_symbol] = float("nan")

    returns_df = calculate_returns(adjusted_prices_df)
    volatility = calculate_volatility(returns_df)
    beta = calculate_beta(returns_df)
    sharpe = calculate_sharpe(returns_df, risk_free_rate=market["risk_free_rate"])
    max_drawdown = calculate_max_drawdown(adjusted_prices_df)
    correlation = calculate_correlation(returns_df)
    diversification_score, diversification_label = calculate_diversification_score(correlation)

    # Portfolio-level metrics
    risk_positions = [
        pos for pos in active_positions
        if (pos.get("pricing_symbol") or pos["ticker"]) in prices_df_filtered.columns
    ]
    if not risk_positions:
        risk_positions = active_positions

    position_costs = {
        (pos.get("pricing_symbol") or pos["ticker"]): pos["quantity"] * pos["buy_price"]
        for pos in risk_positions
    }
    total_cost = sum(position_costs.values())
    weights = pd.Series(position_costs, dtype=float)
    weights = weights / total_cost if total_cost > 0 else weights

    stock_returns = returns_df.drop(columns=[market["benchmark"]], errors="ignore")
    weighted_returns = stock_returns.reindex(columns=weights.index).mul(weights, axis=1)
    portfolio_returns = weighted_returns.sum(axis=1, min_count=1).dropna()

    if portfolio_returns.empty:
        portfolio_var_95 = float("nan")
        portfolio_volatility = float("nan")
        portfolio_sharpe = float("nan")
    else:
        loss_quantile = portfolio_returns.quantile(0.05)
        portfolio_var_95 = float(max(0.0, -loss_quantile))
        portfolio_volatility = float(portfolio_returns.std() * (252 ** 0.5))
        portfolio_sharpe = float(
            ((portfolio_returns.mean() - (market["risk_free_rate"] / 252)) / portfolio_returns.std())
            * (252 ** 0.5)
        )

    market_returns = returns_df.get(market["benchmark"], pd.Series(dtype=float)).dropna()
    common_index = portfolio_returns.index.intersection(market_returns.index)
    if common_index.empty or market_returns.loc[common_index].var() == 0:
        portfolio_beta = float("nan")
    else:
        portfolio_beta = float(
            portfolio_returns.loc[common_index].cov(market_returns.loc[common_index])
            / market_returns.loc[common_index].var()
        )

    portfolio_value = calculate_portfolio_equity_curve(transactions_df, prices_df_filtered)
    if not portfolio_value.empty:
        rolling_peak = portfolio_value.cummax()
        drawdown_series = (portfolio_value - rolling_peak) / rolling_peak
        portfolio_drawdown = float(abs(drawdown_series.min()))
    else:
        portfolio_drawdown = float("nan")

    risklens_score, risklens_verdict = calculate_risklens_score(
        volatility=portfolio_volatility,
        var=portfolio_var_95,
        beta=portfolio_beta,
        max_drawdown=portfolio_drawdown,
        diversification_score=diversification_score,
    )

    # Store in session state for page access
    st.session_state.analysis_complete = True
    st.session_state.portfolio_summary_df = portfolio_summary_df
    st.session_state.portfolio_totals = portfolio_totals
    st.session_state.returns_df = returns_df
    st.session_state.prices_df = prices_df_filtered
    st.session_state.adjusted_prices_df = adjusted_prices_df
    st.session_state.volatility = volatility
    st.session_state.beta = beta
    st.session_state.sharpe = sharpe
    st.session_state.max_drawdown = max_drawdown
    st.session_state.correlation = correlation
    st.session_state.diversification_score = diversification_score
    st.session_state.diversification_label = diversification_label
    st.session_state.portfolio_var_95 = portfolio_var_95
    st.session_state.portfolio_volatility = portfolio_volatility
    st.session_state.portfolio_sharpe = portfolio_sharpe
    st.session_state.portfolio_beta = portfolio_beta
    st.session_state.portfolio_drawdown = portfolio_drawdown
    st.session_state.risklens_score = risklens_score
    st.session_state.risklens_verdict = risklens_verdict
    st.session_state.portfolio_value = portfolio_value
    st.session_state.active_positions = active_positions
    st.session_state.tickers = tickers
    st.session_state.pricing_symbols = pricing_symbols
    st.session_state.transactions_df = transactions_df
    st.session_state.current_prices = current_prices
    st.session_state.weights = weights

    # Force rerun to show pages
    st.rerun()

# ==============================================================================
# PAGE: OVERVIEW
# ==============================================================================
if st.session_state.current_page == "Overview":
    if not st.session_state.get("analysis_complete", False):
        st.info("Configure your portfolio in the sidebar and click 'Run Analysis'.")
    else:
        portfolio_summary_df = st.session_state.portfolio_summary_df
        portfolio_totals = st.session_state.portfolio_totals
        risklens_score = st.session_state.risklens_score
        risklens_verdict = st.session_state.risklens_verdict
        portfolio_summary_df_display = portfolio_summary_df
        current_prices = st.session_state.current_prices
        portfolio_value = st.session_state.portfolio_value

        # RiskLens Score
        st.markdown("<h2>RiskLens Score</h2>", unsafe_allow_html=True)
        st.caption("Your portfolio's overall risk rating")
        risklens_fig = build_risklens_gauge(risklens_score, risklens_verdict)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(risklens_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Portfolio Summary
        st.markdown("<h2>Portfolio Summary</h2>", unsafe_allow_html=True)
        if not portfolio_summary_df.empty:
            summary_table = portfolio_summary_df.rename(
                columns={
                    "ticker": "Stock",
                    "quantity": "Qty",
                    "avg_buy_price": "Avg buy price",
                    "current_price": "Current price",
                    "invested_value": "Invested",
                    "current_value": "Current value",
                    "unrealised_pnl": "Unrealised P&L",
                    "unrealised_pnl_pct": "Unrealised P&L %",
                }
            )[
                [
                    "Stock",
                    "Qty",
                    "Avg buy price",
                    "Current price",
                    "Invested",
                    "Current value",
                    "Unrealised P&L",
                    "Unrealised P&L %",
                ]
            ]

            summary_table_display = summary_table.copy()
            for col in ["Avg buy price", "Current price", "Invested", "Current value", "Unrealised P&L"]:
                summary_table_display[col] = summary_table_display[col].map(
                    lambda v: format_float_display(v, prefix="₹")
                )
            summary_table_display["Unrealised P&L %"] = summary_table_display["Unrealised P&L %"].map(
                lambda v: format_float_display(v, suffix="%")
            )

            def _summary_row_style(row):
                idx = row.name
                pnl_value = summary_table.loc[idx, "Unrealised P&L"]
                pnl_pct_value = summary_table.loc[idx, "Unrealised P&L %"]
                return [
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "color: #2d6a4f" if pnl_value >= 0 else "color: #c1121f",
                    "color: #2d6a4f" if pnl_pct_value >= 0 else "color: #c1121f",
                ]

            st.dataframe(
                summary_table_display.style.apply(_summary_row_style, axis=1),
                use_container_width=True,
            )

            totals_cols = st.columns(4)
            total_unrealised_pct = (
                (portfolio_totals["total_unrealised_pnl"] / portfolio_totals["total_invested"] * 100)
                if portfolio_totals["total_invested"] > 0
                else float("nan")
            )

            with totals_cols[0]:
                metric_card("Total invested", format_float_display(portfolio_totals["total_invested"], prefix="₹"))
            with totals_cols[1]:
                metric_card(
                    "Current portfolio value",
                    format_float_display(portfolio_totals["total_current_value"], prefix="₹"),
                )
            with totals_cols[2]:
                pnl_metric_card(
                    "Total unrealised P&L",
                    (
                        f"{format_float_display(portfolio_totals['total_unrealised_pnl'], prefix='₹')} ({format_float_display(total_unrealised_pct, suffix='%')})"
                        if total_unrealised_pct == total_unrealised_pct
                        else format_float_display(portfolio_totals["total_unrealised_pnl"], prefix="₹")
                    ),
                    positive=portfolio_totals["total_unrealised_pnl"] >= 0,
                )
            with totals_cols[3]:
                pnl_metric_card(
                    "Total realised P&L",
                    format_float_display(portfolio_totals["total_realised_pnl"], prefix="₹"),
                    positive=portfolio_totals["total_realised_pnl"] >= 0,
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Live snapshot if market is open
        market_is_open = is_market_open()
        if market_is_open:
            st.markdown("<h2>Live Portfolio Snapshot</h2>", unsafe_allow_html=True)
            st.caption("Real-time prices from Alpha Vantage (market hours only)")

# ==============================================================================
# PAGE: RISK METRICS
# ==============================================================================
elif st.session_state.current_page == "Risk Metrics":
    if not st.session_state.get("analysis_complete", False):
        st.info("Configure your portfolio in the sidebar and click 'Run Analysis'.")
    else:
        returns_df = st.session_state.returns_df
        volatility = st.session_state.volatility
        beta = st.session_state.beta
        sharpe = st.session_state.sharpe
        max_drawdown = st.session_state.max_drawdown
        correlation = st.session_state.correlation
        portfolio_var_95 = st.session_state.portfolio_var_95
        portfolio_volatility = st.session_state.portfolio_volatility
        portfolio_sharpe = st.session_state.portfolio_sharpe
        portfolio_beta = st.session_state.portfolio_beta
        portfolio_drawdown = st.session_state.portfolio_drawdown

        st.markdown("<h2>Portfolio Risk Metrics</h2>", unsafe_allow_html=True)

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            metric_card(
                "VaR (95%)",
                format_float_display(portfolio_var_95 * 100, suffix="%") if portfolio_var_95 == portfolio_var_95 else "N/A",
                get_plain_english("var", portfolio_var_95)
                if portfolio_var_95 == portfolio_var_95
                else "No VaR data",
            )
        with col2:
            metric_card(
                "Volatility",
                format_float_display(portfolio_volatility * 100, suffix="%") if portfolio_volatility == portfolio_volatility else "N/A",
                get_plain_english("volatility", portfolio_volatility)
                if portfolio_volatility == portfolio_volatility
                else "No volatility data",
            )
        with col3:
            metric_card(
                "Beta",
                format_float_display(portfolio_beta) if portfolio_beta == portfolio_beta else "N/A",
                get_plain_english("beta", portfolio_beta)
                if portfolio_beta == portfolio_beta
                else "No beta data",
            )
        with col4:
            metric_card(
                "Sharpe Ratio",
                format_float_display(portfolio_sharpe) if portfolio_sharpe == portfolio_sharpe else "N/A",
                get_plain_english("sharpe", portfolio_sharpe)
                if portfolio_sharpe == portfolio_sharpe
                else "No Sharpe data",
            )
        with col5:
            metric_card(
                "Max Drawdown",
                format_float_display(portfolio_drawdown * 100, suffix="%") if portfolio_drawdown == portfolio_drawdown else "N/A",
                get_plain_english("drawdown", portfolio_drawdown)
                if portfolio_drawdown == portfolio_drawdown
                else "No drawdown data",
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not volatility.empty:
            st.markdown("<h2>Volatility by Stock</h2>", unsafe_allow_html=True)
            vol_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(volatility.dropna().items()):
                with vol_cols[idx % 4]:
                    metric_card(
                        f"{ticker}",
                        format_float_display(value * 100, suffix="%"),
                        get_plain_english("volatility", float(value)),
                    )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not beta.empty:
            st.markdown("<h2>Beta by Stock</h2>", unsafe_allow_html=True)
            beta_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(beta.dropna().items()):
                with beta_cols[idx % 4]:
                    metric_card(f"{ticker}", format_float_display(value), get_plain_english("beta", float(value)))

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not sharpe.empty:
            st.markdown("<h2>Sharpe Ratio by Stock</h2>", unsafe_allow_html=True)
            sharpe_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(sharpe.dropna().items()):
                with sharpe_cols[idx % 4]:
                    metric_card(f"{ticker}", format_float_display(value), get_plain_english("sharpe", float(value)))

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not max_drawdown.empty:
            st.markdown("<h2>Max Drawdown by Stock</h2>", unsafe_allow_html=True)
            dd_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(max_drawdown.dropna().items()):
                with dd_cols[idx % 4]:
                    metric_card(
                        f"{ticker}",
                        format_float_display(value * 100, suffix="%"),
                        get_plain_english("drawdown", float(value)),
                    )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not correlation.empty:
            corr_values = correlation.where(~correlation.eq(1.0)).stack()
            if not corr_values.empty:
                avg_corr = float(corr_values.mean())
                metric_card(
                    "Average Pairwise Correlation",
                    format_float_display(avg_corr),
                    get_plain_english("correlation", avg_corr),
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not returns_df.empty:
            avg_daily_return = returns_df.drop(columns=[market["benchmark"]], errors="ignore").mean().mean()
            if avg_daily_return == avg_daily_return:
                metric_card(
                    "Average Daily Return",
                    format_float_display(avg_daily_return * 100, suffix="%"),
                    get_plain_english("return", float(avg_daily_return)),
                )

# ==============================================================================
# PAGE: PORTFOLIO
# ==============================================================================
elif st.session_state.current_page == "Portfolio":
    if not st.session_state.get("analysis_complete", False):
        st.info("Configure your portfolio in the sidebar and click 'Run Analysis'.")
    else:
        diversification_score = st.session_state.diversification_score
        diversification_label = st.session_state.diversification_label
        volatility = st.session_state.volatility
        max_drawdown = st.session_state.max_drawdown
        correlation = st.session_state.correlation
        prices_df = st.session_state.prices_df
        portfolio_value = st.session_state.portfolio_value

        st.markdown("<h2>Diversification Score</h2>", unsafe_allow_html=True)
        diversification_fig = build_diversification_gauge(diversification_score, diversification_label)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(diversification_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("<h2>Portfolio Equity Curve</h2>", unsafe_allow_html=True)
        equity_fig = build_equity_curve(portfolio_value)
        st.plotly_chart(equity_fig, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("<h2>Charts</h2>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1])
        with col_left:
            if not volatility.empty:
                volatility_fig = build_volatility_chart(volatility)
                st.plotly_chart(volatility_fig, use_container_width=True)
        with col_right:
            if not correlation.empty:
                heatmap_fig = build_heatmap(correlation)
                st.pyplot(heatmap_fig, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        price_fig = build_price_chart(prices_df)
        st.plotly_chart(price_fig, use_container_width=True)

# ==============================================================================
# PAGE: STRESS TESTING
# ==============================================================================
elif st.session_state.current_page == "Stress Testing":
    if not st.session_state.get("analysis_complete", False):
        st.warning("Please enter your portfolio in the sidebar and click Run Analysis first.")
    else:
        st.markdown("<h2>Stress Testing</h2>", unsafe_allow_html=True)
        st.caption("See how your current portfolio would have performed during real historical market crashes.")

        if "selected_stress" not in st.session_state:
            st.session_state.selected_stress = None

        cols = st.columns(5)
        for i, (key, val) in enumerate(STRESS_PERIODS.items()):
            if cols[i].button(
                key,
                use_container_width=True,
                type="primary" if st.session_state.selected_stress == key else "secondary",
                key=f"stress_btn_{key}",
            ):
                st.session_state.selected_stress = key
                st.rerun()

        if st.session_state.selected_stress:
            selected = st.session_state.selected_stress
            st.info(STRESS_PERIODS[selected]["description"])

            tickers = st.session_state.tickers
            weights = st.session_state.weights
            portfolio_totals = st.session_state.portfolio_totals

            with st.spinner("Running stress test..."):
                result = run_stress_test(
                    tickers,
                    weights,
                    selected,
                    current_portfolio_value=portfolio_totals.get("total_current_value", 1000000.0),
                )

            if result["portfolio_return"] == result["portfolio_return"]:  # Check if not NaN
                # Metric cards
                metric_cols = st.columns(4)
                with metric_cols[0]:
                    pnl_metric_card(
                        "Portfolio return",
                        format_float_display(result["portfolio_return"] * 100, suffix="%"),
                        positive=result["portfolio_return"] >= 0,
                    )
                with metric_cols[1]:
                    pnl_metric_card(
                        "Nifty 50 return",
                        format_float_display(result["benchmark_return"] * 100, suffix="%"),
                        positive=result["benchmark_return"] >= 0,
                    )
                with metric_cols[2]:
                    metric_card(
                        "Estimated ₹ impact",
                        format_float_display(result["portfolio_loss_inr"], prefix="₹"),
                        f"Based on current portfolio value of ₹{format_float_display(portfolio_totals.get('total_current_value', 0.0))}",
                    )
                with metric_cols[3]:
                    metric_card(
                        "Worst performer",
                        result["worst_stock"],
                        f"(Best: {result['best_stock']})",
                    )

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

                stress_fig = build_stress_chart(result)
                st.plotly_chart(stress_fig, use_container_width=True)

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

                # Plain English summary
                portfolio_ret = result["portfolio_return"]
                benchmark_ret = result["benchmark_return"]
                worst = result["worst_stock"]
                period_name = result["period_name"]

                if portfolio_ret > benchmark_ret:
                    performance_text = "Your portfolio held up better than the broader market."
                else:
                    performance_text = "Your portfolio underperformed the broader market during this period."

                summary_text = f"""
During the **{period_name}**, your portfolio would have **{("gained" if portfolio_ret >= 0 else "lost")}** 
{format_float_display(abs(portfolio_ret) * 100, suffix="%")} compared to the Nifty 50 which 
{("rose" if benchmark_ret >= 0 else "fell")} {format_float_display(abs(benchmark_ret) * 100, suffix="%")}. 
Your worst performer was **{worst}**. {performance_text}
                """

                st.markdown(summary_text)
            else:
                st.warning("Could not run stress test for this period. Insufficient data for some tickers.")
        else:
            st.markdown("""
        <div style='text-align:center; padding: 3rem;
        color: #888; border: 1px dashed #ddd; border-radius: 12px;'>
        Select a market event above to run the stress test
        </div>
        """, unsafe_allow_html=True)

# ==============================================================================
# PAGE: OPTIMISATION (Placeholder)
# ==============================================================================
elif st.session_state.current_page == "Optimisation":
    st.info("Portfolio optimisation coming in the next update.")

# ==============================================================================
# PAGE: SETTINGS
# ==============================================================================
elif st.session_state.current_page == "Settings":
    st.markdown("<h2>Settings</h2>", unsafe_allow_html=True)

    st.markdown("### Market Configuration")
    st.caption("Market settings for risk calculations")
    selected_market = st.selectbox("Market", ["India", "USA"], index=0)

    st.markdown("### API Keys")
    st.caption("Third-party integrations (all optional)")
    api_key = st.text_input("Alpha Vantage API Key", type="password")
    if api_key:
        st.caption("This enables live prices during NSE market hours (9:15am-3:30pm IST)")

    claude_key = st.text_input("Claude API Key (for v3 AI features)", type="password")
    if claude_key:
        st.caption("Required for AI-powered portfolio insights and recommendations")

    st.markdown("### Risk Parameters")
    st.caption("Customize risk calculation inputs")
    risk_free_rate = st.slider("Risk-free rate (%)", 0.0, 20.0, 6.5, step=0.1)

    st.markdown("### Portfolio Input Method")
    st.caption("Choose how you enter your portfolio")
    input_method = st.radio(
        "Input method",
        ["Manual entry", "CSV/Excel upload", "Plain English description"],
        horizontal=True,
    )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    st.markdown("### Help & Documentation")
    st.caption("Learn more about RiskLens")
    st.markdown(
        """
- **Risk Metrics**: [Understanding VaR, Beta, Sharpe Ratio](#)
- **Stress Testing**: [How historical crashes are selected](#)
- **Portfolio Optimization**: [Efficient frontier and rebalancing](#)
- **FAQ**: [Common questions and answers](#)
        """
    )
