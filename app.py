"""Streamlit entry point for RiskLens."""

from __future__ import annotations

from datetime import date, timedelta
import warnings

import pandas as pd
import streamlit as st

from charts.equity_curve import build_equity_curve
from charts.gauge_chart import build_diversification_gauge, build_risklens_gauge
from charts.heatmap import build_heatmap
from charts.price_chart import build_price_chart
from charts.volatility_bar import build_volatility_chart
from data.fetcher import get_price_data
from risk.metrics import (
    calculate_beta,
    calculate_correlation,
    calculate_diversification_score,
    calculate_max_drawdown,
    calculate_risklens_score,
    calculate_returns,
    calculate_sharpe,
    calculate_var,
    calculate_volatility,
    get_plain_english,
)
from utils.helpers import get_market_config


market = get_market_config("india")
FETCH_CACHE_VERSION = "2026-04-09-v1"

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


@st.cache_data(show_spinner=False)
def load_price_data(cache_version, tickers, start_date, end_date):
    """Cache wrapper for price downloads to avoid repeated API calls."""
    return get_price_data(list(tickers), start_date, end_date)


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

    st.markdown("### Inputs")
    default_tickers = ", ".join(market["default_tickers"])
    ticker_input = st.text_input("Stock Tickers (comma-separated)", value=default_tickers)
    mf_input = st.text_input("Mutual Fund Symbols (comma-separated)", value="")

    end_default = date.today()
    start_default = end_default - timedelta(days=365 * 3)
    selected_range = st.date_input(
        "Date range",
        value=(start_default, end_default),
        min_value=date(2000, 1, 1),
        max_value=end_default,
    )

    sidebar_stocks = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    sidebar_mfs = [m.strip().upper() for m in mf_input.split(",") if m.strip()]
    sidebar_assets = list(dict.fromkeys(sidebar_stocks + sidebar_mfs))
    position_inputs = {}
    if sidebar_assets:
        st.markdown("### Position Details")
        buy_date_default = start_default
        if isinstance(selected_range, tuple) and len(selected_range) == 2:
            buy_date_default = selected_range[0]
        for asset in sidebar_assets:
            st.markdown(f"**{asset}**")
            qty = st.number_input(
                f"Quantity - {asset}",
                min_value=0.0,
                value=1.0,
                step=1.0,
                key=f"qty_{asset}",
            )
            buy_price = st.number_input(
                f"Buy Price (₹) - {asset}",
                min_value=0.0,
                value=100.0,
                step=0.5,
                key=f"buy_price_{asset}",
            )
            buy_date = st.date_input(
                f"Buy Date - {asset}",
                value=buy_date_default,
                min_value=date(2000, 1, 1),
                max_value=end_default,
                key=f"buy_date_{asset}",
            )
            position_inputs[asset] = {
                "quantity": float(qty),
                "buy_price": float(buy_price),
                "buy_date": buy_date,
            }

st.sidebar.markdown("<br>", unsafe_allow_html=True)
run_analysis = st.sidebar.button("Run Analysis", type="primary", use_container_width=True)

if run_analysis:
    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    else:
        st.error("Please select both a start and end date.")
        st.stop()

    tickers = sidebar_assets
    if not tickers:
        st.error("Please enter at least one stock ticker or mutual fund symbol.")
        st.stop()

    active_positions = []
    for ticker in tickers:
        details = position_inputs.get(ticker, {})
        quantity = float(details.get("quantity", 0.0))
        buy_price = float(details.get("buy_price", 0.0))
        buy_date = details.get("buy_date", start_date)
        if quantity > 0:
            active_positions.append(
                {
                    "ticker": ticker,
                    "quantity": quantity,
                    "buy_price": buy_price,
                    "buy_date": buy_date,
                }
            )

    if not active_positions:
        st.error("Please set quantity greater than zero for at least one asset.")
        st.stop()

    earliest_buy_date = min(pos["buy_date"] for pos in active_positions)
    fetch_start_date = min(start_date, earliest_buy_date)

    with st.spinner("Fetching closing prices..."):
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            prices_df = load_price_data(FETCH_CACHE_VERSION, tuple(tickers), fetch_start_date, end_date)

    for caught in caught_warnings:
        st.warning(str(caught.message))

    if prices_df.empty:
        st.warning("No valid data returned. Check your tickers and date range.")
    else:
        prices_df = prices_df.loc[prices_df.index.date >= start_date]
        adjusted_prices_df = prices_df.copy()
        for pos in active_positions:
            ticker = pos["ticker"]
            if ticker in adjusted_prices_df.columns:
                adjusted_prices_df.loc[adjusted_prices_df.index.date < pos["buy_date"], ticker] = float("nan")

        returns_df = calculate_returns(adjusted_prices_df)
        volatility = calculate_volatility(returns_df)
        beta = calculate_beta(returns_df)
        sharpe = calculate_sharpe(returns_df, risk_free_rate=market["risk_free_rate"])
        max_drawdown = calculate_max_drawdown(adjusted_prices_df)
        correlation = calculate_correlation(returns_df)
        diversification_score, diversification_label = calculate_diversification_score(correlation)

        position_costs = {pos["ticker"]: pos["quantity"] * pos["buy_price"] for pos in active_positions}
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

        position_value_series = []
        for pos in active_positions:
            ticker = pos["ticker"]
            if ticker not in prices_df.columns:
                continue
            series = prices_df[ticker].copy()
            series = series.loc[series.index.date >= pos["buy_date"]]
            if series.empty:
                continue
            position_value_series.append((series * pos["quantity"]).rename(ticker))

        if position_value_series:
            portfolio_value = pd.concat(position_value_series, axis=1).sum(axis=1, min_count=1).dropna()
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

        st.markdown("<h2>RiskLens Score</h2>", unsafe_allow_html=True)
        st.caption("Your portfolio's overall risk rating")
        risklens_fig = build_risklens_gauge(risklens_score, risklens_verdict)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(risklens_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("<h2>Risk Metrics</h2>", unsafe_allow_html=True)

        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            metric_card(
                "VaR",
                f"{portfolio_var_95 * 100:.2f}%" if portfolio_var_95 == portfolio_var_95 else "N/A",
                get_plain_english("var", portfolio_var_95)
                if portfolio_var_95 == portfolio_var_95
                else "No VaR data",
            )
        with col2:
            metric_card(
                "Avg Volatility",
                f"{portfolio_volatility * 100:.2f}%" if portfolio_volatility == portfolio_volatility else "N/A",
                get_plain_english("volatility", portfolio_volatility)
                if portfolio_volatility == portfolio_volatility
                else "No volatility data",
            )
        with col3:
            metric_card(
                "Avg Beta",
                f"{portfolio_beta:.2f}" if portfolio_beta == portfolio_beta else "N/A",
                get_plain_english("beta", portfolio_beta)
                if portfolio_beta == portfolio_beta
                else "No beta data",
            )
        with col4:
            metric_card(
                "Avg Sharpe",
                f"{portfolio_sharpe:.2f}" if portfolio_sharpe == portfolio_sharpe else "N/A",
                get_plain_english("sharpe", portfolio_sharpe)
                if portfolio_sharpe == portfolio_sharpe
                else "No Sharpe data",
            )
        with col5:
            metric_card(
                "Portfolio Drawdown",
                f"{portfolio_drawdown * 100:.2f}%" if portfolio_drawdown == portfolio_drawdown else "N/A",
                get_plain_english("drawdown", portfolio_drawdown)
                if portfolio_drawdown == portfolio_drawdown
                else "No drawdown data",
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not returns_df.empty:
            avg_daily_return = returns_df.drop(columns=[market["benchmark"]], errors="ignore").mean().mean()
            if avg_daily_return == avg_daily_return:
                metric_card(
                    "Average Daily Return",
                    f"{avg_daily_return * 100:.2f}%",
                    get_plain_english("return", float(avg_daily_return)),
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not volatility.empty:
            st.markdown("<h2>Volatility by Stock</h2>", unsafe_allow_html=True)
            vol_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(volatility.dropna().items()):
                with vol_cols[idx % 4]:
                    metric_card(
                        f"{ticker}",
                        f"{value * 100:.2f}%",
                        get_plain_english("volatility", float(value)),
                    )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not beta.empty:
            st.markdown("<h2>Beta by Stock</h2>", unsafe_allow_html=True)
            beta_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(beta.dropna().items()):
                with beta_cols[idx % 4]:
                    metric_card(f"{ticker}", f"{value:.2f}", get_plain_english("beta", float(value)))

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not sharpe.empty:
            st.markdown("<h2>Sharpe by Stock</h2>", unsafe_allow_html=True)
            sharpe_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(sharpe.dropna().items()):
                with sharpe_cols[idx % 4]:
                    metric_card(f"{ticker}", f"{value:.2f}", get_plain_english("sharpe", float(value)))

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not max_drawdown.empty:
            st.markdown("<h2>Drawdown by Stock</h2>", unsafe_allow_html=True)
            dd_cols = st.columns(4)
            for idx, (ticker, value) in enumerate(max_drawdown.dropna().items()):
                with dd_cols[idx % 4]:
                    metric_card(
                        f"{ticker}",
                        f"{value * 100:.2f}%",
                        get_plain_english("drawdown", float(value)),
                    )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        if not correlation.empty:
            corr_values = correlation.where(~correlation.eq(1.0)).stack()
            if not corr_values.empty:
                avg_corr = float(corr_values.mean())
                metric_card(
                    "Average Pairwise Correlation",
                    f"{avg_corr:.2f}",
                    get_plain_english("correlation", avg_corr),
                )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("<h2>Portfolio Diversification</h2>", unsafe_allow_html=True)
        diversification_fig = build_diversification_gauge(diversification_score, diversification_label)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.plotly_chart(diversification_fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        st.markdown("<h2>Charts</h2>", unsafe_allow_html=True)

        price_fig = build_price_chart(prices_df)
        st.plotly_chart(price_fig, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        equity_fig = build_equity_curve(prices_df, starting_value=100000)
        st.plotly_chart(equity_fig, use_container_width=True)

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1])
        with col_left:
            volatility_fig = build_volatility_chart(volatility)
            st.plotly_chart(volatility_fig, use_container_width=True)
        with col_right:
            heatmap_fig = build_heatmap(correlation)
            st.pyplot(heatmap_fig, use_container_width=True)
else:
    st.info("Configure inputs in the sidebar and click 'Run Analysis'.")
