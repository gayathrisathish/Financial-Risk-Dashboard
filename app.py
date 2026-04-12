"""Streamlit entry point for RiskLens — multi-page version with top navigation."""

from __future__ import annotations

from datetime import date, timedelta
import time
import warnings

import numpy as np
import pandas as pd
import streamlit as st

from charts.alpha_chart import build_alpha_comparison_chart, build_rolling_alpha_chart
from charts.equity_curve import build_equity_curve
from charts.frontier_chart import build_frontier_chart
from charts.gauge_chart import build_diversification_gauge, build_risklens_gauge
from charts.garch_chart import build_garch_forecast_chart, build_garch_persistence_chart
from charts.heatmap import build_heatmap
from charts.monte_carlo_chart import build_monte_carlo_var_chart
from charts.price_chart import build_price_chart
from charts.risk_contrib_chart import build_risk_contribution_chart
from charts.sector_chart import build_sector_chart
from charts.sentiment_chart import build_sentiment_headline_table, build_sentiment_overview_chart
from charts.stress_chart import build_stress_chart
from charts.volatility_bar import build_volatility_chart
from data.csv_parser import parse_groww_csv
from data.fetcher import (
    STRESS_PERIODS,
    get_live_prices,
    get_price_data,
    get_sector_info,
    is_market_open,
)
from data.sentiment import analyse_portfolio_sentiment, get_combined_signal
from risk.metrics import (
    calculate_alpha,
    calculate_avg_cost_basis,
    calculate_benchmark_return,
    calculate_beta,
    calculate_correlation,
    calculate_diversification_score,
    calculate_efficient_frontier,
    calculate_portfolio_return,
    compare_current_vs_optimised,
    get_optimised_weights,
    calculate_max_drawdown,
    calculate_portfolio_equity_curve,
    calculate_portfolio_summary,
    forecast_portfolio_volatility,
    get_garch_plain_english,
    calculate_risklens_score,
    calculate_monte_carlo_var,
    calculate_risk_contribution,
    calculate_returns,
    calculate_sector_exposure,
    calculate_sharpe,
    calculate_var,
    calculate_volatility,
    get_plain_english,
    run_stress_test,
)
from utils.helpers import MARKETS, map_name_to_symbol


FETCH_CACHE_VERSION = "2026-04-10-v2-multipage"

st.set_page_config(page_title="RiskLens", layout="wide")

if "selected_market" not in st.session_state:
    st.session_state.selected_market = "India (NSE)"

market_config = MARKETS.get(st.session_state.selected_market, MARKETS["India (NSE)"])
benchmark_ticker = market_config["benchmark"]
benchmark_name = market_config.get("benchmark_name", benchmark_ticker)
currency_symbol = market_config.get("currency_symbol", "₹")
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* NAV BAR */
    .nav-wrapper {
        display: flex;
        gap: 4px;
        border-bottom: 1px solid rgba(128,128,128,0.2);
        padding-bottom: 0;
        margin-bottom: 2rem;
        margin-top: 0.5rem;
    }
    .nav-wrapper div[data-testid="column"] {
        padding: 0 !important;
        min-width: 0;
    }
    .nav-wrapper div[data-testid="column"] button {
        width: 100% !important;
        border: none !important;
        border-radius: 6px 6px 0 0 !important;
        background: transparent !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.55rem 0.75rem !important;
        border-bottom: 2px solid transparent !important;
        color: inherit !important;
        box-shadow: none !important;
        transition: all 0.15s !important;
        white-space: nowrap !important;
    }
    .nav-wrapper div[data-testid="column"] button:hover {
        border-bottom: 2px solid rgba(230,57,70,0.5) !important;
        background: rgba(230,57,70,0.06) !important;
    }
    .nav-wrapper div[data-testid="column"] button[kind="primary"] {
        border-bottom: 2px solid #e63946 !important;
        color: #e63946 !important;
        background: rgba(230,57,70,0.08) !important;
        font-weight: 600 !important;
    }

    /* METRIC CARDS — theme aware */
    .metric-card {
        border: 1px solid rgba(128,128,128,0.15);
        border-radius: 10px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.5rem;
        background: rgba(128,128,128,0.04);
        height: 100%;
    }
    .metric-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        opacity: 0.55;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.1;
    }
    .metric-caption {
        font-size: 0.78rem;
        opacity: 0.6;
        margin-top: 5px;
        line-height: 1.4;
    }

    .metric-details {
        margin-bottom: 0.5rem;
    }
    .metric-details > summary {
        list-style: none;
        cursor: pointer;
        outline: none;
    }
    .metric-details > summary::-webkit-details-marker {
        display: none;
    }
    .metric-details[open] .metric-card {
        border-color: rgba(45,106,79,0.55);
        box-shadow: 0 0 0 1px rgba(45,106,79,0.12);
    }
    .metric-card-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }
    .metric-info-badge {
        width: 1.35rem;
        height: 1.35rem;
        border-radius: 999px;
        border: 1px solid rgba(45,106,79,0.45);
        color: #2d6a4f;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.78rem;
        font-weight: 700;
        line-height: 1;
        flex: 0 0 auto;
        background: rgba(45,106,79,0.08);
    }
    .metric-explainer {
        margin-top: 0.7rem;
        padding-top: 0.7rem;
        border-top: 1px solid rgba(128,128,128,0.15);
        font-size: 0.82rem;
        line-height: 1.55;
        opacity: 0.9;
    }
    .metric-explainer strong {
        display: block;
        margin-bottom: 0.25rem;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.65;
    }

    /* GAUGE CARD — theme aware, no white box */
    .gauge-card {
        border: 1px solid rgba(128,128,128,0.15);
        border-radius: 12px;
        padding: 1.25rem;
        background: rgba(128,128,128,0.04);
        margin-bottom: 1rem;
    }

    /* ALERT BANNERS */
    .alert-red {
        background: rgba(230,57,70,0.1);
        border-left: 3px solid #e63946;
        padding: 0.65rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.75rem;
        font-size: 0.83rem;
        color: #e63946;
    }
    .alert-yellow {
        background: rgba(244,162,97,0.1);
        border-left: 3px solid #f4a261;
        padding: 0.65rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.75rem;
        font-size: 0.83rem;
        color: #f4a261;
    }
    .alert-green {
        background: rgba(45,106,79,0.1);
        border-left: 3px solid #2d6a4f;
        padding: 0.65rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.75rem;
        font-size: 0.83rem;
        color: #2d6a4f;
    }

    /* SECTION HEADERS */
    .section-header {
        font-size: 1.15rem;
        font-weight: 600;
        margin: 1.75rem 0 0.2rem 0;
        padding-bottom: 6px;
        border-bottom: 2px solid #e63946;
        display: inline-block;
    }

    /* SECTION DIVIDER */
    .section-divider {
        border: none;
        border-top: 1px solid rgba(128,128,128,0.15);
        margin: 2rem 0;
    }

    /* SIDEBAR — fix file uploader chip visibility */
    [data-testid="stSidebar"] {
        background-color: #0f1117;
    }
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }
    [data-testid="stSidebar"] .stTextInput input,
    [data-testid="stSidebar"] .stDateInput input {
        background: #1e2130 !important;
        border: 1px solid #333 !important;
        color: #e0e0e0 !important;
        border-radius: 6px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #1e2130 !important;
        border: 1px dashed #444 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #aaa !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
        background: #2a2d3e !important;
        border: 1px solid #444 !important;
        border-radius: 6px !important;
        padding: 6px 10px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
        color: #e0e0e0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderFile"]
    [data-testid="stFileUploaderFileData"] {
        color: #e0e0e0 !important;
    }
    [data-testid="stSidebar"] .stButton button {
        background: #e63946 !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        width: 100% !important;
        padding: 0.6rem !important;
        margin-top: 0.5rem !important;
    }
    [data-testid="stSidebar"] .stButton button:hover {
        background: #c1121f !important;
    }
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label,
    [data-testid="stSidebar"] .stFileUploader label {
        color: #aaa !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
    }

    /* CHARTS — theme-aware panel backgrounds */
    [data-testid="stPlotlyChart"],
    [data-testid="stImage"] {
        border: 1px solid rgba(128,128,128,0.18) !important;
        border-radius: 12px !important;
        padding: 0.35rem !important;
    }

    html[data-theme="dark"] [data-testid="stPlotlyChart"],
    html[data-theme="dark"] [data-testid="stImage"],
    body[data-theme="dark"] [data-testid="stPlotlyChart"],
    body[data-theme="dark"] [data-testid="stImage"] {
        background: rgba(30, 35, 46, 0.85) !important;
    }

    html[data-theme="light"] [data-testid="stPlotlyChart"],
    html[data-theme="light"] [data-testid="stImage"],
    body[data-theme="light"] [data-testid="stPlotlyChart"],
    body[data-theme="light"] [data-testid="stImage"] {
        background: rgba(242, 244, 248, 0.96) !important;
    }

    .js-plotly-plot .plotly .bg {
        fill: transparent !important;
    }

    html[data-theme="dark"] .js-plotly-plot .plotly .bg,
    body[data-theme="dark"] .js-plotly-plot .plotly .bg {
        fill: rgba(30, 35, 46, 0.85) !important;
    }

    html[data-theme="light"] .js-plotly-plot .plotly .bg,
    body[data-theme="light"] .js-plotly-plot .plotly .bg {
        fill: rgba(242, 244, 248, 0.96) !important;
    }

    /* TABLE STYLING */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(128,128,128,0.15) !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <h1>RiskLens</h1>
    <p style='color:#888; margin-top:-0.5rem; margin-bottom:1.5rem;
       font-size:0.95rem;'>
       Market-aware financial risk dashboard —
       benchmark {benchmark_name} ({benchmark_ticker}), currency {currency_symbol}, risk-free rate {market_config['risk_free_rate'] * 100:.1f}%
    </p>
""",
    unsafe_allow_html=True,
)


def metric_card(label, value, caption=""):
    """Render a custom metric card."""
    def _plain_definition(metric_label: str) -> str:
        key = metric_label.strip().lower()
        if "volatility" in key:
            return "How much the price tends to swing around its average. Higher values mean bigger day-to-day moves."
        if "beta" in key:
            return "How strongly this portfolio or stock moves relative to the market benchmark."
        if "sharpe" in key:
            return "How much return you are getting for each unit of risk taken. Higher is better."
        if "var" in key:
            return "A loss estimate that says how much you could lose on a bad day with a chosen confidence level."
        if "drawdown" in key:
            return "The biggest drop from a previous high point. It shows downside pain during declines."
        if "correlation" in key:
            return "How similarly the stocks move together. Higher correlation means less diversification benefit."
        if "diversification" in key:
            return "A score that reflects how independent your holdings are from each other."
        if "risklens" in key:
            return "A composite score that combines several risk measures into one simple number."
        if "portfolio value" in key or "invested" in key:
            return "The rupee amount you have put into the portfolio or currently hold."
        if "return" in key:
            return "The percentage gain or loss over a period."
        if "most volatile" in key:
            return "The stock expected to have the largest price swings."
        if "portfolio vol" in key:
            return "The expected level of movement for the full portfolio."
        return "A risk or performance measure used to summarize how this portfolio is behaving."

    explanation = _plain_definition(label)
    portfolio_note = caption.strip() if caption else "No portfolio-specific note available."
    st.markdown(
        f"""
    <details class="metric-details">
        <summary>
            <div class="metric-card">
                <div class="metric-card-top">
                    <div class="metric-label">{label}</div>
                    <div class="metric-info-badge" aria-hidden="true">i</div>
                </div>
                <div class="metric-value">{value}</div>
                <div class="metric-caption">Click for details</div>
            </div>
        </summary>
        <div class="metric-card" style="margin-top:0.45rem;">
            <div class="metric-explainer">
                <strong>What this means</strong>
                {explanation}
            </div>
            <div class="metric-explainer">
                <strong>For your portfolio</strong>
                {portfolio_note}
            </div>
        </div>
    </details>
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


def section_header(title):
    st.markdown(
        f'<div class="section-header">{title}</div>'
        f'<div style="margin-bottom:1rem;"></div>',
        unsafe_allow_html=True,
    )


def render_stock_cards(metric_series, label, caption_fn, cards_per_row=4):
    tickers = list(metric_series.index)
    for row_start in range(0, len(tickers), cards_per_row):
        row_tickers = tickers[row_start:row_start + cards_per_row]
        cols = st.columns(cards_per_row)
        for i, ticker in enumerate(row_tickers):
            value = metric_series[ticker]
            with cols[i]:
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-label">{ticker}</div>
                    <div class="metric-value">{label(value)}</div>
                    <div class="metric-caption">{caption_fn(value)}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
        for i in range(len(row_tickers), cards_per_row):
            with cols[i]:
                st.markdown(
                    '<div class="metric-card" style="opacity:0;pointer-events:none;"></div>',
                    unsafe_allow_html=True,
                )


@st.cache_data(show_spinner=False)
def load_price_data(cache_version, tickers, start_date, end_date, api_key, benchmark, market_key):
    """Cache wrapper for price downloads to avoid repeated API calls."""
    return get_price_data(
        list(tickers),
        start_date,
        end_date,
        api_key=api_key,
        benchmark_ticker=benchmark,
        market_key=market_key,
    )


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
    default_tickers = ", ".join(market_config["default_tickers"])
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

st.markdown('<div class="nav-wrapper">', unsafe_allow_html=True)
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
                benchmark_ticker,
                st.session_state.selected_market,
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
    volatility = calculate_volatility(returns_df, benchmark_ticker=benchmark_ticker)
    beta = calculate_beta(returns_df, benchmark_ticker=benchmark_ticker)
    sharpe = calculate_sharpe(
        returns_df,
        risk_free_rate=market_config["risk_free_rate"],
        benchmark_ticker=benchmark_ticker,
    )
    max_drawdown = calculate_max_drawdown(adjusted_prices_df, benchmark_ticker=benchmark_ticker)
    correlation = calculate_correlation(returns_df, benchmark_ticker=benchmark_ticker)
    diversification_score, diversification_label = calculate_diversification_score(
        correlation,
        benchmark_ticker=benchmark_ticker,
    )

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

    stock_returns = returns_df.drop(columns=[benchmark_ticker], errors="ignore")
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
            ((portfolio_returns.mean() - (market_config["risk_free_rate"] / 252)) / portfolio_returns.std())
            * (252 ** 0.5)
        )

    market_returns = returns_df.get(benchmark_ticker, pd.Series(dtype=float)).dropna()
    common_index = portfolio_returns.index.intersection(market_returns.index)
    if common_index.empty or market_returns.loc[common_index].var() == 0:
        portfolio_beta = float("nan")
    else:
        portfolio_beta = float(
            portfolio_returns.loc[common_index].cov(market_returns.loc[common_index])
            / market_returns.loc[common_index].var()
        )

    portfolio_value = calculate_portfolio_equity_curve(
        transactions_df,
        prices_df_filtered,
        benchmark_ticker=benchmark_ticker,
    )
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

    mc_var_result = calculate_monte_carlo_var(
        returns_df,
        weights,
        simulations=10000,
        horizon=1,
        confidence=0.95,
        benchmark_ticker=benchmark_ticker,
        current_portfolio_value=portfolio_totals.get("total_current_value", market_config["starting_value"]),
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
    st.session_state.risklens_score = int(round(risklens_score))
    st.session_state.risklens_verdict = risklens_verdict
    st.session_state.portfolio_value = portfolio_value
    st.session_state.active_positions = active_positions
    st.session_state.tickers = tickers
    st.session_state.pricing_symbols = pricing_symbols
    st.session_state.transactions_df = transactions_df
    st.session_state.current_prices = current_prices
    st.session_state.weights = weights
    st.session_state.market_key = st.session_state.selected_market
    st.session_state.market_config = market_config
    st.session_state.benchmark_ticker = benchmark_ticker
    st.session_state.benchmark_name = benchmark_name
    st.session_state.currency_symbol = currency_symbol
    st.session_state.monte_carlo_var = mc_var_result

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
        risklens_score = int(round(st.session_state.risklens_score))
        risklens_verdict = st.session_state.risklens_verdict
        portfolio_summary_df_display = portfolio_summary_df
        current_prices = st.session_state.current_prices
        portfolio_value = st.session_state.portfolio_value

        # RiskLens Score
        section_header("RiskLens Score")
        st.caption("Your portfolio's overall risk rating")
        risklens_fig = build_risklens_gauge(int(risklens_score), risklens_verdict)
        st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
        st.plotly_chart(risklens_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if "garch_results" in st.session_state and st.session_state.garch_results is not None:
            garch = st.session_state.garch_results
            increasing = garch["increasing_count"]
            total = len(garch["per_stock"])
            if garch.get("portfolio") is not None:
                portfolio_trend = garch["portfolio"]["vol_trend"]

                if portfolio_trend == "increasing":
                    st.markdown(
                        f'<div class="alert-red">'
                        f'Volatility alert — portfolio volatility is '
                        f'forecasted to increase over the next 5 days. '
                        f'{increasing} of {total} stocks show rising '
                        f'volatility. Consider reducing exposure or '
                        f'hedging risk positions.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                elif portfolio_trend == "decreasing":
                    st.markdown(
                        f'<div class="alert-green">'
                        f'Volatility outlook — portfolio volatility is '
                        f'forecasted to decrease over the next 5 days. '
                        f'Market conditions appear to be stabilising.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Alpha Section
        section_header("Portfolio Alpha")
        st.caption(
            "Alpha is most meaningful over periods of 1 year or more. "
            "Short-period alpha may reflect luck rather than skill."
        )

        prices_df = st.session_state.prices_df
        returns_df = st.session_state.returns_df
        weights = st.session_state.weights
        pricing_symbols = st.session_state.pricing_symbols

        alpha_symbols = [
            symbol
            for symbol in pricing_symbols
            if symbol in returns_df.columns and symbol != benchmark_ticker
        ]

        if not alpha_symbols:
            st.warning("Unable to compute alpha because no valid portfolio symbols were found in return data.")
            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        else:
            alpha_weights = pd.Series(weights, dtype=float).reindex(alpha_symbols).fillna(0.0)

            if alpha_weights.sum() > 0:
                alpha_weights = alpha_weights / alpha_weights.sum()
            else:
                alpha_weights = pd.Series(1.0 / len(alpha_symbols), index=alpha_symbols)

            # Calculate alpha
            portfolio_daily_returns = returns_df[alpha_symbols].mul(alpha_weights, axis=1).sum(axis=1)
            market_daily_returns = returns_df[benchmark_ticker]

            alpha_results = calculate_alpha(
                portfolio_daily_returns,
                market_daily_returns,
                market_config["risk_free_rate"],
            )

            portfolio_return_data = calculate_portfolio_return(prices_df, alpha_weights.values, alpha_symbols)
            benchmark_return_data = calculate_benchmark_return(prices_df, benchmark_ticker)

            # Display four metric cards
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                alpha_val = alpha_results["alpha_pct"]
                colour = "color:#2d6a4f" if alpha_val > 0 else "color:#e63946"
                st.markdown(
                    f"""
            <div class="metric-card">
                <div class="metric-label">Jensen's Alpha</div>
                <div class="metric-value" style="{colour}">
                    {'+' if alpha_val > 0 else ''}
                    {alpha_val:.2f}%
                </div>
                <div class="metric-caption">
                    {alpha_results["verdict"]}
                </div>
            </div>
            """,
                    unsafe_allow_html=True,
                )

            with col2:
                port_ret = alpha_results["ann_portfolio_return"] * 100
                colour = "color:#2d6a4f" if port_ret > 0 else "color:#e63946"
                st.markdown(
                    f"""
            <div class="metric-card">
                <div class="metric-label">
                    Portfolio return (ann.)
                </div>
                <div class="metric-value" style="{colour}">
                    {'+' if port_ret > 0 else ''}{port_ret:.1f}%
                </div>
                <div class="metric-caption">
                    {benchmark_name}: 
                    {alpha_results["ann_market_return"]*100:.1f}%
                </div>
            </div>
            """,
                    unsafe_allow_html=True,
                )

            with col3:
                exp_ret = alpha_results["expected_return"] * 100
                st.markdown(
                    f"""
            <div class="metric-card">
                <div class="metric-label">
                    CAPM expected return
                </div>
                <div class="metric-value">
                    {exp_ret:.1f}%
                </div>
                <div class="metric-caption">
                    Based on Beta of 
                    {alpha_results["beta"]:.2f}
                </div>
            </div>
            """,
                    unsafe_allow_html=True,
                )

            with col4:
                ir = alpha_results["information_ratio"]
                colour = "color:#2d6a4f" if ir > 0 else "color:#e63946"
                st.markdown(
                    f"""
            <div class="metric-card">
                <div class="metric-label">
                    Information Ratio
                </div>
                <div class="metric-value" style="{colour}">
                    {ir:.2f}
                </div>
                <div class="metric-caption">
                    {'Consistent' if abs(ir) > 0.5 else 'Inconsistent'} 
                    {'outperformance' if alpha_results["outperforming"] else 'underperformance'}
                </div>
            </div>
            """,
                    unsafe_allow_html=True,
                )

            # Show plain-English interpretation
            st.markdown(
                f'<div class="metric-card" style="margin: 1rem 0;">'
                f'{alpha_results["plain_english"]}'
                f"</div>",
                unsafe_allow_html=True,
            )

            # Show comparison chart
            st.plotly_chart(
                build_alpha_comparison_chart(
                    portfolio_return_data,
                    benchmark_return_data,
                    alpha_results,
                    market_config,
                ),
                use_container_width=True,
            )

            # Show rolling alpha chart in expander
            with st.expander("Rolling 60-day alpha — click to expand"):
                st.caption(
                    "Shows whether your portfolio was beating the "
                    f"{benchmark_name} on a risk-adjusted basis over "
                    "rolling 60-day windows throughout the analysis period."
                )
                if len(portfolio_daily_returns) >= 60:
                    st.plotly_chart(
                        build_rolling_alpha_chart(
                            portfolio_daily_returns,
                            market_daily_returns,
                            market_config["risk_free_rate"],
                        ),
                        use_container_width=True,
                    )
                else:
                    st.caption(
                        "Need at least 60 days of data to show rolling alpha. "
                        "Extend your date range."
                    )

            st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # News Sentiment
        section_header("News Sentiment")
        st.caption(
            "FinBERT sentiment analysis on recent news headlines for each stock in your portfolio. "
            "FinBERT is a transformer model trained specifically on financial text — significantly "
            "more accurate than general sentiment models for market-related content."
        )

        if "sentiment_results" not in st.session_state:
            st.session_state.sentiment_results = None
        if "sentiment_ticker_hash" not in st.session_state:
            st.session_state.sentiment_ticker_hash = None

        sentiment_tickers = st.session_state.get("pricing_symbols", []) or st.session_state.get("tickers", [])
        current_sentiment_hash = str(hash(tuple(sorted(sentiment_tickers))))
        if st.session_state.sentiment_ticker_hash != current_sentiment_hash:
            st.session_state.sentiment_results = None
            st.session_state.sentiment_ticker_hash = current_sentiment_hash

        col_refresh, col_note = st.columns([1, 3])
        with col_refresh:
            run_sentiment = st.button(
                "Analyse sentiment",
                key="run_sentiment",
                use_container_width=True,
            )
        with col_note:
            st.caption(
                "Fetches latest headlines and runs FinBERT analysis. "
                "Takes 20-40 seconds on first run while the model loads."
            )

        if run_sentiment:
            with st.spinner(
                "Loading FinBERT model — downloading on first run, loading from cache on subsequent runs"
            ):
                sentiment = analyse_portfolio_sentiment(sentiment_tickers)
                if "garch_results" in st.session_state and st.session_state.garch_results is not None:
                    sentiment["combined_alerts"] = get_combined_signal(
                        sentiment,
                        st.session_state.garch_results,
                    )
                st.session_state.sentiment_results = sentiment

        if st.session_state.sentiment_results is not None:
            sentiment = st.session_state.sentiment_results

            if sentiment.get("combined_alerts"):
                for alert in sentiment["combined_alerts"]:
                    st.markdown(
                        f'<div class="alert-red">Combined signal — {alert}</div>',
                        unsafe_allow_html=True,
                    )

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                label = sentiment.get("portfolio_label", "neutral")
                colour = (
                    "color:#2d6a4f" if label == "positive" else "color:#e63946" if label == "negative" else "color:#888"
                )
                headlines_total = sum(
                    int(stock.get("headline_count", 0))
                    for stock in sentiment.get("per_stock", {}).values()
                )
                st.markdown(
                    f"""
                <div class="metric-card">
                    <div class="metric-label">Portfolio sentiment</div>
                    <div class="metric-value" style="font-size:1.4rem;{colour}">
                        {str(label).capitalize()}
                    </div>
                    <div class="metric-caption">
                        Based on {headlines_total} headlines analysed
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

            with col2:
                most_negative = str(sentiment.get("most_negative_stock", "") or "N/A")
                metric_card(
                    "Most negative stock",
                    most_negative.replace(".NS", "").replace(".BO", ""),
                    "Highest negative news sentiment in your portfolio",
                )

            with col3:
                most_positive = str(sentiment.get("most_positive_stock", "") or "N/A")
                metric_card(
                    "Most positive stock",
                    most_positive.replace(".NS", "").replace(".BO", ""),
                    "Highest positive news sentiment in your portfolio",
                )

            with col4:
                negative_count = int(sentiment.get("negative_count", 0))
                per_stock_len = len(sentiment.get("per_stock", {}))
                metric_card(
                    "Negative signals",
                    f"{negative_count} of {per_stock_len}",
                    "Stocks with predominantly negative news coverage",
                )

            st.plotly_chart(
                build_sentiment_overview_chart(sentiment),
                use_container_width=True,
            )

            with st.expander("Headline breakdown by stock — click to expand"):
                options = list(sentiment.get("per_stock", {}).keys())
                if options:
                    selected_ticker = st.selectbox(
                        "Select stock",
                        options=options,
                        format_func=lambda x: x.replace(".NS", "").replace(".BO", ""),
                    )

                    if selected_ticker in sentiment["per_stock"]:
                        stock_sent = sentiment["per_stock"][selected_ticker]
                        model_label = stock_sent.get("model_used", "FinBERT")
                        if model_label == "keyword_fallback":
                            st.caption("Model: keyword analysis (fallback)")
                        elif model_label == "mutual_fund_na":
                            st.caption("Model: N/A — mutual fund")
                        else:
                            st.caption(f"Model: {model_label}")

                        st.plotly_chart(
                            build_sentiment_headline_table(stock_sent),
                            use_container_width=True,
                        )

                        if stock_sent.get("top_negative_headline"):
                            st.markdown(
                                f'<div class="alert-red">Most negative headline: {stock_sent["top_negative_headline"]}</div>',
                                unsafe_allow_html=True,
                            )

                        if stock_sent.get("top_positive_headline"):
                            st.markdown(
                                f'<div class="alert-green">Most positive headline: {stock_sent["top_positive_headline"]}</div>',
                                unsafe_allow_html=True,
                            )
                else:
                    st.caption("No stock-level sentiment available yet.")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Portfolio Summary
        section_header("Portfolio Summary")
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
                    lambda v: format_float_display(v, prefix=currency_symbol)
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
                metric_card("Total invested", format_float_display(portfolio_totals["total_invested"], prefix=currency_symbol))
            with totals_cols[1]:
                metric_card(
                    "Current portfolio value",
                    format_float_display(portfolio_totals["total_current_value"], prefix=currency_symbol),
                )
            with totals_cols[2]:
                pnl_metric_card(
                    "Total unrealised P&L",
                    (
                        f"{format_float_display(portfolio_totals['total_unrealised_pnl'], prefix=currency_symbol)} ({format_float_display(total_unrealised_pct, suffix='%')})"
                        if total_unrealised_pct == total_unrealised_pct
                        else format_float_display(portfolio_totals["total_unrealised_pnl"], prefix=currency_symbol)
                    ),
                    positive=portfolio_totals["total_unrealised_pnl"] >= 0,
                )
            with totals_cols[3]:
                pnl_metric_card(
                    "Total realised P&L",
                    format_float_display(portfolio_totals["total_realised_pnl"], prefix=currency_symbol),
                    positive=portfolio_totals["total_realised_pnl"] >= 0,
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        # Live snapshot if market is open
        market_is_open = is_market_open(market_config)
        if market_is_open:
            section_header("Live Portfolio Snapshot")
            st.caption("Real-time prices from Alpha Vantage (market hours only)")

# ==============================================================================
# PAGE: RISK METRICS
# ==============================================================================
elif st.session_state.current_page == "Risk Metrics":
    if not st.session_state.get("analysis_complete", False):
        st.info("Configure your portfolio in the sidebar and click 'Run Analysis'.")
    else:
        returns_df = st.session_state.returns_df
        weights = st.session_state.weights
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
        monte_carlo_var = st.session_state.get("monte_carlo_var", {})
        mc_var_pct = monte_carlo_var.get("var_pct", float("nan"))
        mc_var_abs = monte_carlo_var.get("var_inr", float("nan"))
        mc_simulated = monte_carlo_var.get("simulated_returns", np.array([]))

        section_header("Portfolio Risk Metrics")

        col_var1, col_var2 = st.columns(2)
        with col_var1:
            metric_card(
                "Historical VaR (95%)",
                format_float_display(portfolio_var_95 * 100, suffix="%") if portfolio_var_95 == portfolio_var_95 else "N/A",
                get_plain_english(
                    "var",
                    portfolio_var_95,
                    portfolio_value=st.session_state.portfolio_totals.get("total_current_value", market_config["starting_value"]),
                    currency_symbol=currency_symbol,
                    benchmark_name=benchmark_name,
                )
                if portfolio_var_95 == portfolio_var_95
                else "No VaR data",
            )
        with col_var2:
            metric_card(
                "Monte Carlo VaR (95%)",
                (
                    f"{format_float_display(mc_var_pct * 100, suffix='%')}"
                    f" ({format_float_display(mc_var_abs, prefix=currency_symbol)})"
                )
                if mc_var_pct == mc_var_pct
                else "N/A",
                (
                    f"Model simulated 10,000 one-day outcomes. Potential one-day loss: {currency_symbol}{format_float_display(mc_var_abs)}"
                )
                if mc_var_pct == mc_var_pct
                else "No Monte Carlo VaR data",
            )

        st.plotly_chart(
            build_monte_carlo_var_chart(mc_simulated, mc_var_pct, confidence=0.95),
            use_container_width=True,
        )

        st.caption(
            "Historical VaR uses observed returns only. Monte Carlo VaR samples thousands of potential paths and can reveal fatter-tail risk scenarios."
        )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        col2, col3, col4, col5 = st.columns(4)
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
                get_plain_english("beta", portfolio_beta, benchmark_name=benchmark_name)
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

        section_header("Volatility Forecast — Next 5 Days")

        st.caption(
            "GARCH(1,1) forward-looking volatility forecast. "
            "Unlike historical volatility which looks backward, "
            "this model predicts how volatile your stocks are "
            "likely to be over the next 5 trading days based on "
            "recent return patterns."
        )

        current_ticker_hash = str(hash(tuple(sorted(st.session_state.get("tickers", [])))))
        if "garch_ticker_hash" not in st.session_state:
            st.session_state.garch_ticker_hash = None

        if "garch_results" not in st.session_state or st.session_state.garch_ticker_hash != current_ticker_hash or st.button("Refresh forecast", key="refresh_garch"):
            with st.spinner("Fitting GARCH models — this takes 10-20 seconds..."):
                st.session_state.garch_results = forecast_portfolio_volatility(
                    returns_df,
                    weights,
                    horizon=5,
                )
                st.session_state.garch_ticker_hash = current_ticker_hash

        garch = st.session_state.garch_results

        if garch is None or garch["portfolio"] is None:
            st.warning(
                "Could not fit GARCH model — insufficient data. "
                "Try extending your date range to at least 2 years."
            )
        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                portfolio_forecast = garch["portfolio"]
                trend = portfolio_forecast["vol_trend"]
                trend_emoji = "↑" if trend == "increasing" else "↓" if trend == "decreasing" else "→"
                metric_card(
                    "Portfolio vol tomorrow",
                    f"{portfolio_forecast['day_1_forecast']*100:.1f}%",
                    f"Current: "
                    f"{portfolio_forecast['current_vol']*100:.1f}% "
                    f"| Trend: {trend_emoji} {trend}",
                )

            with col2:
                metric_card(
                    "Stocks with rising volatility",
                    f"{garch['increasing_count']} of "
                    f"{len(garch['per_stock'])}",
                    "Stocks forecasted to become more volatile "
                    "in next 5 days",
                )

            with col3:
                most_vol = garch["most_volatile_tomorrow"]
                if most_vol and most_vol in garch["per_stock"] and garch["per_stock"][most_vol] is not None:
                    mv_val = garch["per_stock"][most_vol]["day_1_forecast"] * 100
                    metric_card(
                        "Most volatile tomorrow",
                        most_vol.replace(".NS", "").replace(".BO", ""),
                        f"Forecasted at {mv_val:.1f}% annualised",
                    )

            st.markdown(
                f'<div class="metric-card" style="margin:1rem 0">'
                f'{get_garch_plain_english(portfolio_forecast)}'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                build_garch_forecast_chart(garch),
                use_container_width=True,
            )

            with st.expander("Volatility persistence details — click to expand"):
                st.caption(
                    "Persistence (α + β) measures how long a "
                    "volatility shock lasts. High persistence means "
                    "once your stock becomes volatile it stays "
                    "volatile for longer."
                )
                st.plotly_chart(
                    build_garch_persistence_chart(garch),
                    use_container_width=True,
                )

                for ticker, forecast in garch["per_stock"].items():
                    if forecast is not None:
                        clean_ticker = ticker.replace(".NS", "").replace(".BO", "")
                        st.markdown(
                            f"**{clean_ticker}** — "
                            f"{get_garch_plain_english(forecast)}"
                        )
                    else:
                        st.markdown(
                            f"GARCH forecast unavailable for {ticker} — "
                            f"insufficient price history."
                        )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not volatility.empty:
            section_header("Volatility by Stock")
            render_stock_cards(
                volatility.dropna(),
                lambda value: format_float_display(value * 100, suffix="%"),
                lambda value: get_plain_english("volatility", float(value)),
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not beta.empty:
            section_header("Beta by Stock")
            render_stock_cards(
                beta.dropna(),
                lambda value: format_float_display(value),
                lambda value: get_plain_english("beta", float(value)),
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not sharpe.empty:
            section_header("Sharpe Ratio by Stock")
            render_stock_cards(
                sharpe.dropna(),
                lambda value: format_float_display(value),
                lambda value: get_plain_english("sharpe", float(value)),
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not max_drawdown.empty:
            section_header("Max Drawdown by Stock")
            render_stock_cards(
                max_drawdown.dropna(),
                lambda value: format_float_display(value * 100, suffix="%"),
                lambda value: get_plain_english("drawdown", float(value)),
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
            avg_daily_return = returns_df.drop(columns=[benchmark_ticker], errors="ignore").mean().mean()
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
        portfolio_summary = st.session_state.portfolio_summary_df
        returns = st.session_state.returns_df
        weights = st.session_state.weights
        tickers = st.session_state.tickers

        section_header("Diversification Score")
        diversification_fig = build_diversification_gauge(diversification_score, diversification_label)
        st.markdown('<div class="gauge-card">', unsafe_allow_html=True)
        st.plotly_chart(diversification_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        section_header("Sector Exposure")

        with st.spinner("Fetching sector data..."):
            sector_info = get_sector_info(tickers)
            sector_df, concentration_warning, warning_sector = calculate_sector_exposure(
                portfolio_summary,
                sector_info,
            )

        if concentration_warning:
            st.markdown(
                (
                    f'<div class="alert-red">Concentration warning — over 40% of your portfolio is in '
                    f"{warning_sector}. Consider diversifying across sectors.</div>"
                ),
                unsafe_allow_html=True,
            )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_sector_chart(sector_df), use_container_width=True)
        with col2:
            if not sector_df.empty:
                sector_table = sector_df[["sector", "tickers_in_sector", "exposure_pct"]].copy()
                sector_table.columns = ["Sector", "Stocks", "Exposure %"]
                sector_table["Exposure %"] = sector_table["Exposure %"].apply(lambda x: f"{x:.1f}%")
                st.dataframe(sector_table, use_container_width=True, hide_index=True)
            else:
                st.info("Sector breakdown unavailable for current portfolio.")

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        section_header("Risk Contribution")

        risk_contrib = calculate_risk_contribution(
            returns,
            weights,
            benchmark_ticker=benchmark_ticker,
        )
        st.plotly_chart(build_risk_contribution_chart(risk_contrib), use_container_width=True)

        if not risk_contrib.empty:
            top_contributor = risk_contrib.iloc[0]
            st.caption(
                f"{top_contributor['ticker']} is driving "
                f"{top_contributor['risk_contribution_pct']:.1f}% of your "
                f"total portfolio risk. Consider reducing this position "
                f"if you want a more balanced risk profile."
            )

        section_header("Portfolio Equity Curve")
        equity_fig = build_equity_curve(portfolio_value)
        st.plotly_chart(equity_fig, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        section_header("Charts")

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
        section_header("Stress Testing")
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
            st.caption(STRESS_PERIODS[selected]["description"])

            tickers = st.session_state.tickers
            weights = st.session_state.weights
            portfolio_totals = st.session_state.portfolio_totals

            with st.spinner("Running stress test..."):
                result = run_stress_test(
                    tickers,
                    weights,
                    selected,
                    current_portfolio_value=portfolio_totals.get("total_current_value", market_config["starting_value"]),
                    benchmark_ticker=benchmark_ticker,
                )

            if result["portfolio_return"] == result["portfolio_return"]:  # Check if not NaN
                # Metric cards
                metric_cols = st.columns(4)
                best_worst_caption = (
                    f"Best: {result['best_stock']}"
                    if result["best_stock"] != result["worst_stock"]
                    else "Best and worst are same (single/flat data for this period)"
                )
                with metric_cols[0]:
                    pnl_metric_card(
                        "Portfolio return",
                        format_float_display(result["portfolio_return"] * 100, suffix="%"),
                        positive=result["portfolio_return"] >= 0,
                    )
                with metric_cols[1]:
                    pnl_metric_card(
                        f"{benchmark_name} return",
                        format_float_display(result["benchmark_return"] * 100, suffix="%"),
                        positive=result["benchmark_return"] >= 0,
                    )
                with metric_cols[2]:
                    metric_card(
                        f"Estimated {currency_symbol} impact",
                        format_float_display(result["portfolio_loss_inr"], prefix=currency_symbol),
                        f"Based on current portfolio value of {currency_symbol}{format_float_display(portfolio_totals.get('total_current_value', 0.0))}",
                    )
                with metric_cols[3]:
                    metric_card(
                        "Worst performer",
                        result["worst_stock"],
                        best_worst_caption,
                    )

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

                stress_fig = build_stress_chart(
                    result["daily_returns"],
                    result["benchmark_returns"],
                    selected,
                )
                st.plotly_chart(stress_fig, use_container_width=True)

                st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

                # Plain English summary
                portfolio_ret = result["portfolio_return"]
                benchmark_ret = result["benchmark_return"]
                worst = result["worst_stock"]
                period_name = result["period_name"]
                worst_drop = 0.0
                if result.get("daily_returns") is not None and not result["daily_returns"].empty:
                    worst_drop = float((result["daily_returns"].iloc[-1] - 100.0))

                if portfolio_ret > benchmark_ret:
                    performance_text = "Your portfolio held up better than the broader market."
                else:
                    performance_text = "Your portfolio underperformed the broader market during this period."

                summary_text = (
                    f"During the {period_name}, your portfolio would have "
                    f"{'gained' if portfolio_ret >= 0 else 'lost'} {format_float_display(abs(portfolio_ret) * 100, suffix='%')} "
                    f"compared to the {benchmark_name}'s {format_float_display(benchmark_ret * 100, suffix='%')}. "
                    f"Your worst performer was {worst} which fell {format_float_display(abs(worst_drop), suffix='%')}. "
                    f"{performance_text}"
                )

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
    st.markdown('<h2>Portfolio Optimisation</h2>', unsafe_allow_html=True)
    st.caption(
        "Find the ideal weight allocation across your stocks "
        "to maximise returns for your level of risk, using "
        "Modern Portfolio Theory."
    )

    if not st.session_state.get("analysis_complete", False):
        st.warning("Please enter your portfolio in the sidebar and click Run Analysis first.")
        st.stop()

    if "optimise_objective" not in st.session_state:
        st.session_state.optimise_objective = None

    col1, col2 = st.columns(2)
    if col1.button("Optimise for best returns", use_container_width=True, type="primary"):
        st.session_state.optimise_objective = "max_sharpe"
    if col2.button("Optimise for lowest risk", use_container_width=True, type="secondary"):
        st.session_state.optimise_objective = "min_volatility"

    if st.session_state.optimise_objective:
        returns = st.session_state.returns_df
        weights = st.session_state.weights

        with st.spinner("Running optimisation — simulating 5,000 portfolios..."):
            frontier_df, current, max_s, min_v = calculate_efficient_frontier(
                returns,
                weights,
                market_config["risk_free_rate"],
            )
            optimised_weights = get_optimised_weights(
                returns,
                market_config["risk_free_rate"],
                st.session_state.optimise_objective,
            )
            comparison = compare_current_vs_optimised(
                returns,
                weights,
                optimised_weights,
                market_config["risk_free_rate"],
            )

        st.plotly_chart(
            build_frontier_chart(frontier_df, current, max_s, min_v),
            use_container_width=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Current portfolio**")
            metric_card("Annual return", f"{comparison['current']['return'] * 100:.1f}%")
            metric_card("Annual volatility", f"{comparison['current']['volatility'] * 100:.1f}%")
            metric_card("Sharpe ratio", f"{comparison['current']['sharpe']:.2f}")
        with col2:
            st.markdown("**Optimised portfolio**")
            metric_card("Annual return", f"{comparison['optimised']['return'] * 100:.1f}%")
            metric_card("Annual volatility", f"{comparison['optimised']['volatility'] * 100:.1f}%")
            metric_card("Sharpe ratio", f"{comparison['optimised']['sharpe']:.2f}")

        if comparison["weight_changes"]:
            weight_df = pd.DataFrame(comparison["weight_changes"])
            weight_df.columns = ["Stock", "Current weight", "Recommended weight", "Change"]
            weight_df["Current weight"] = weight_df["Current weight"].apply(lambda x: f"{x:.1f}%")
            weight_df["Recommended weight"] = weight_df["Recommended weight"].apply(lambda x: f"{x:.1f}%")
            weight_df["Change"] = weight_df["Change"].apply(lambda x: f"+{x:.1f}%" if x > 0 else f"{x:.1f}%")
            st.dataframe(weight_df, use_container_width=True, hide_index=True)

            biggest_increase = max(comparison["weight_changes"], key=lambda x: x["change_pct"])
            biggest_decrease = min(comparison["weight_changes"], key=lambda x: x["change_pct"])
            sharpe_improvement = comparison["optimised"]["sharpe"] - comparison["current"]["sharpe"]
            st.markdown(
                f"""
                <div class="metric-card">
                To {'maximise your risk-adjusted returns' if st.session_state.optimise_objective == 'max_sharpe' else 'minimise your portfolio risk'}, consider increasing
                your {biggest_increase['ticker']} allocation from
                {biggest_increase['current_pct']:.1f}% to
                {biggest_increase['optimised_pct']:.1f}% and reducing
                {biggest_decrease['ticker']} from
                {biggest_decrease['current_pct']:.1f}% to
                {biggest_decrease['optimised_pct']:.1f}%. This would
                {'improve' if sharpe_improvement > 0 else 'change'} your
                Sharpe ratio from {comparison['current']['sharpe']:.2f}
                to {comparison['optimised']['sharpe']:.2f}.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Not enough return history to generate optimisation weight recommendations.")

        st.caption(
            "Optimisation is based on historical returns and does "
            "not guarantee future performance. Past correlations "
            "may not persist. This is for educational purposes only."
        )

# ==============================================================================
# PAGE: SETTINGS
# ==============================================================================
elif st.session_state.current_page == "Settings":
    section_header("Settings")

    section_header("Market Configuration")
    st.caption("Market settings for risk calculations")
    market_options = list(MARKETS.keys())
    selected_idx = market_options.index(st.session_state.selected_market) if st.session_state.selected_market in market_options else 0
    selected_market = st.selectbox("Market", market_options, index=selected_idx)
    if selected_market != st.session_state.selected_market:
        st.session_state.selected_market = selected_market
        st.info("Market updated. Run Analysis again to refresh metrics with the new benchmark and defaults.")

    selected_market_config = MARKETS.get(selected_market, MARKETS["India (NSE)"])
    st.caption(
        f"Benchmark: {selected_market_config['benchmark_name']} ({selected_market_config['benchmark']}) | "
        f"Currency: {selected_market_config['currency_symbol']} | "
        f"Default risk-free: {selected_market_config['risk_free_rate'] * 100:.1f}%"
    )

    section_header("API Keys")
    st.caption("Third-party integrations (all optional)")
    api_key = st.text_input("Alpha Vantage API Key", type="password")
    if api_key:
        st.caption("This enables live prices during NSE market hours (9:15am-3:30pm IST)")

    claude_key = st.text_input("Claude API Key (for v3 AI features)", type="password")
    if claude_key:
        st.caption("Required for AI-powered portfolio insights and recommendations")

    section_header("Risk Parameters")
    st.caption("Customize risk calculation inputs")
    risk_free_default = float(selected_market_config["risk_free_rate"] * 100)
    risk_free_rate = st.slider("Risk-free rate (%)", 0.0, 20.0, risk_free_default, step=0.1)

    section_header("Portfolio Input Method")
    st.caption("Choose how you enter your portfolio")
    input_method = st.radio(
        "Input method",
        ["Manual entry", "CSV/Excel upload", "Plain English description"],
        horizontal=True,
    )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
    section_header("Help & Documentation")
    st.caption("Learn more about RiskLens")
    st.markdown(
        """
- **Risk Metrics**: [Understanding VaR, Beta, Sharpe Ratio](#)
- **Stress Testing**: [How historical crashes are selected](#)
- **Portfolio Optimization**: [Efficient frontier and rebalancing](#)
- **FAQ**: [Common questions and answers](#)
        """
    )
