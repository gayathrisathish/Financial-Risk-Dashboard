"""Sentiment chart builders for RiskLens."""

from __future__ import annotations

import plotly.graph_objects as go


def _clean_ticker(text: str) -> str:
    return str(text).replace(".NS", "").replace(".BO", "")


def build_sentiment_overview_chart(sentiment_results: dict) -> go.Figure:
    """Build horizontal stacked bars for positive/neutral/negative sentiment."""
    fig = go.Figure()

    per_stock = sentiment_results.get("per_stock", {}) if isinstance(sentiment_results, dict) else {}
    if not per_stock:
        fig.update_layout(
            title="News sentiment by stock",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif"),
            height=360,
        )
        return fig

    rows = []
    for ticker, data in per_stock.items():
        rows.append(
            {
                "ticker": _clean_ticker(ticker),
                "positive": float(data.get("avg_positive", 0.0)),
                "neutral": float(data.get("avg_neutral", 0.0)),
                "negative": float(data.get("avg_negative", 0.0)),
            }
        )

    rows.sort(key=lambda item: item["negative"], reverse=True)

    tickers = [r["ticker"] for r in rows]
    positives = [r["positive"] for r in rows]
    neutrals = [r["neutral"] for r in rows]
    negatives = [r["negative"] for r in rows]

    fig.add_trace(
        go.Bar(
            y=tickers,
            x=positives,
            name="Positive",
            orientation="h",
            marker_color="#2d6a4f",
            hovertemplate="%{y}<br>Positive: %{x:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=tickers,
            x=neutrals,
            name="Neutral",
            orientation="h",
            marker_color="#8f8f8f",
            hovertemplate="%{y}<br>Neutral: %{x:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=tickers,
            x=negatives,
            name="Negative",
            orientation="h",
            marker_color="#e63946",
            hovertemplate="%{y}<br>Negative: %{x:.1%}<extra></extra>",
        )
    )

    fig.update_layout(
        title="News sentiment by stock",
        barmode="stack",
        xaxis=dict(title="Headline sentiment proportion", range=[0, 1], tickformat=".0%"),
        yaxis=dict(title="Stock", autorange="reversed"),
        legend=dict(title="", orientation="h", y=1.12, x=0.01),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        height=380,
        margin=dict(l=20, r=20, t=55, b=20),
    )

    return fig


def build_sentiment_headline_table(stock_sentiment: dict) -> go.Figure:
    """Build a table of top headlines and sentiment scores for one stock."""
    ticker = _clean_ticker(stock_sentiment.get("ticker", ""))
    scored = list(stock_sentiment.get("scored_headlines", []))[:5]

    headlines = [item.get("title", "") for item in scored]
    labels = [str(item.get("label", "neutral")).capitalize() for item in scored]
    confidences = [f"{float(item.get('confidence', 0.0)):.2f}" for item in scored]
    sources = [item.get("source", "") for item in scored]

    row_colors = []
    for item in scored:
        label = str(item.get("label", "neutral")).lower()
        if label == "positive":
            row_colors.append("rgba(45,106,79,0.14)")
        elif label == "negative":
            row_colors.append("rgba(230,57,70,0.14)")
        else:
            row_colors.append("rgba(140,140,140,0.12)")

    if not headlines:
        headlines = ["No headlines available"]
        labels = ["Neutral"]
        confidences = ["0.00"]
        sources = [""]
        row_colors = ["rgba(140,140,140,0.12)"]

    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=["Headline", "Sentiment", "Confidence", "Source"],
                    fill_color="rgba(128,128,128,0.18)",
                    align="left",
                    font=dict(size=12),
                ),
                cells=dict(
                    values=[headlines, labels, confidences, sources],
                    fill_color=[row_colors, row_colors, row_colors, row_colors],
                    align="left",
                    height=32,
                    font=dict(size=11),
                ),
                columnwidth=[550, 120, 100, 140],
            )
        ]
    )

    fig.update_layout(
        title=f"Recent headlines — {ticker}",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        height=280,
        margin=dict(l=10, r=10, t=45, b=10),
    )

    return fig