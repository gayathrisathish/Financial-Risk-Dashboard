"""Streamlit frontend for RiskLens calling FastAPI backend via HTTP."""

from __future__ import annotations

import asyncio
from datetime import date
import os

import httpx
import pandas as pd
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://api:8000")


def run_async(coro):
    """Run coroutine safely in environments that may already have an event loop."""
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


async def call_analyse(payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{API_BASE_URL}/analyse", json=payload)
        resp.raise_for_status()
        return resp.json()


async def call_upload_csv(file_bytes: bytes, file_name: str) -> dict:
    async with httpx.AsyncClient(timeout=120.0) as client:
        files = {"file": (file_name, file_bytes, "text/csv")}
        resp = await client.post(f"{API_BASE_URL}/upload-csv", files=files)
        resp.raise_for_status()
        return resp.json()


def show_report(report: dict) -> None:
    st.subheader("RiskLens Summary")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RiskLens Score", f"{report['risklens_score']:.1f}")
    c2.metric("Verdict", report["verdict"])
    c3.metric("Volatility", f"{report['volatility'] * 100:.2f}%")
    c4.metric("Historical VaR (95%)", f"{report['historical_var'] * 100:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Monte Carlo VaR", f"{report['monte_carlo_var'] * 100:.2f}%")
    c6.metric("Beta vs Nifty", f"{report['beta']:.2f}")
    c7.metric("Max Drawdown", f"{report['max_drawdown'] * 100:.2f}%")
    c8.metric("Diversification", f"{report['diversification_score']:.1f}")

    st.caption(f"Live price source: {report['data_source']}")

    if report.get("live_prices"):
        st.markdown("### Live Prices")
        live_df = pd.DataFrame(
            [{"Ticker": k, "Price": v} for k, v in report["live_prices"].items()]
        )
        st.dataframe(live_df, use_container_width=True, hide_index=True)

    if report.get("per_stock_drawdown"):
        st.markdown("### Per-Stock Drawdown")
        dd_df = pd.DataFrame(
            [
                {"Ticker": k, "Max Drawdown %": v * 100.0}
                for k, v in report["per_stock_drawdown"].items()
            ]
        )
        st.dataframe(dd_df, use_container_width=True, hide_index=True)

    if report.get("correlation_matrix"):
        st.markdown("### Correlation Matrix")
        corr_df = pd.DataFrame(report["correlation_matrix"])
        st.dataframe(corr_df, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="RiskLens Frontend", layout="wide")
    st.title("RiskLens")
    st.caption("Streamlit frontend powered by FastAPI backend")

    mode = st.radio("Input mode", ["Manual holdings", "Upload Groww CSV"], horizontal=True)

    if mode == "Manual holdings":
        count = st.number_input("Number of holdings", min_value=1, max_value=20, value=3, step=1)
        holdings = []
        cols = st.columns(5)
        cols[0].markdown("**Ticker**")
        cols[1].markdown("**Quantity**")
        cols[2].markdown("**Buy Price**")
        cols[3].markdown("**Buy Date**")
        cols[4].markdown("**Sell Date (optional)**")

        for i in range(int(count)):
            row = st.columns(5)
            ticker = row[0].text_input(f"Ticker {i+1}", value="RELIANCE.NS", key=f"t_{i}")
            quantity = row[1].number_input(f"Quantity {i+1}", min_value=0.0, value=10.0, key=f"q_{i}")
            buy_price = row[2].number_input(f"Buy Price {i+1}", min_value=0.0, value=100.0, key=f"bp_{i}")
            buy_date = row[3].date_input(f"Buy Date {i+1}", value=date.today(), key=f"bd_{i}")
            _sell_date_note = row[4].text_input(f"Sell Date {i+1}", value="", key=f"sd_{i}")

            if ticker.strip() and quantity > 0 and buy_price > 0:
                holdings.append(
                    {
                        "ticker": ticker.strip().upper(),
                        "quantity": float(quantity),
                        "buy_price": float(buy_price),
                        "buy_date": str(buy_date),
                        "sell_date": None,
                    }
                )

        if st.button("Run Analysis", type="primary", use_container_width=True):
            if not holdings:
                st.error("Please add at least one valid holding.")
                return
            with st.spinner("Running risk analysis..."):
                try:
                    report = run_async(call_analyse({"holdings": holdings}))
                    show_report(report)
                except Exception as exc:
                    st.error(f"API request failed: {exc}")
    else:
        uploaded = st.file_uploader("Upload Groww CSV", type=["csv"])
        if st.button("Analyse Uploaded CSV", type="primary", use_container_width=True):
            if uploaded is None:
                st.error("Please upload a CSV file first.")
                return
            with st.spinner("Uploading and running risk analysis..."):
                try:
                    report = run_async(call_upload_csv(uploaded.read(), uploaded.name))
                    show_report(report)
                except Exception as exc:
                    st.error(f"API request failed: {exc}")


if __name__ == "__main__":
    main()
