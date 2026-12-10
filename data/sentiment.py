"""News sentiment analysis utilities for RiskLens."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import numpy as np
import requests
import yfinance as yf


_finbert_model = None
_finbert_tokenizer = None


POSITIVE_WORDS = [
    "surge",
    "gain",
    "profit",
    "growth",
    "beat",
    "strong",
    "upgrade",
    "buy",
    "outperform",
    "record",
    "rise",
]

NEGATIVE_WORDS = [
    "fall",
    "drop",
    "loss",
    "decline",
    "miss",
    "weak",
    "downgrade",
    "sell",
    "underperform",
    "crash",
    "plunge",
]


def _strip_market_suffix(ticker: str) -> str:
    text = str(ticker or "").strip()
    if text.endswith(".NS") or text.endswith(".BO"):
        return text[:-3]
    return text


def _neutral_result(label: str = "neutral", model_used: str = "keyword_fallback") -> dict:
    return {
        "ticker": "",
        "overall_label": label,
        "overall_confidence": 1.0 if label == "neutral" else 0.0,
        "avg_positive": 0.0,
        "avg_negative": 0.0,
        "avg_neutral": 1.0,
        "headlines": [],
        "scored_headlines": [],
        "top_positive_headline": "",
        "top_negative_headline": "",
        "headline_count": 0,
        "model_used": model_used,
    }


def load_finbert() -> tuple[Any, Any]:
    """Load and cache FinBERT model/tokenizer, returning (None, None) on failure."""
    global _finbert_model, _finbert_tokenizer

    if _finbert_model is not None and _finbert_tokenizer is not None:
        return _finbert_model, _finbert_tokenizer

    try:
        from transformers import BertForSequenceClassification, BertTokenizer

        tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
        model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert")
        model.eval()
        _finbert_model = model
        _finbert_tokenizer = tokenizer
        return _finbert_model, _finbert_tokenizer
    except Exception:
        return None, None


def analyse_sentiment(text: str, model, tokenizer) -> dict:
    """Run FinBERT sentiment on one text and return confidence scores."""
    if not text or model is None or tokenizer is None:
        return {
            "positive": 0.0,
            "negative": 0.0,
            "neutral": 1.0,
            "label": "neutral",
            "confidence": 0.0,
        }

    try:
        import torch

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        )
        with torch.no_grad():
            outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]

        # FinBERT output order: positive, negative, neutral
        positive = float(predictions[0].item())
        negative = float(predictions[1].item())
        neutral = float(predictions[2].item())

        scores = {
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
        }
        label = max(scores, key=scores.get)

        return {
            "positive": positive,
            "negative": negative,
            "neutral": neutral,
            "label": label,
            "confidence": float(scores[label]),
        }
    except Exception:
        return {
            "positive": 0.0,
            "negative": 0.0,
            "neutral": 1.0,
            "label": "neutral",
            "confidence": 0.0,
        }


def fetch_news_headlines(ticker: str, max_headlines: int = 10) -> list[dict]:
    """Fetch latest Google News RSS headlines for a ticker/company."""
    clean_ticker = _strip_market_suffix(ticker)
    company_name = clean_ticker
    try:
        info = yf.Ticker(str(ticker)).info or {}
        company_name = info.get("longName") or clean_ticker
    except Exception:
        company_name = clean_ticker

    queries = [
        f"{company_name} stock NSE",
        f"{clean_ticker} stock NSE",
        f"{company_name} share price",
    ]

    def _parse_with_feedparser(url: str) -> list[dict]:
        try:
            import feedparser

            feed = feedparser.parse(url)
            rows = []
            for entry in getattr(feed, "entries", [])[:max_headlines]:
                source = ""
                source_obj = getattr(entry, "source", None)
                if source_obj is not None:
                    source = getattr(source_obj, "title", "") or ""
                if not source and isinstance(entry, dict):
                    source = entry.get("source", {}).get("title", "")

                rows.append(
                    {
                        "title": (getattr(entry, "title", "") or "").strip(),
                        "published": getattr(entry, "published", "") or "",
                        "source": source or "",
                        "link": getattr(entry, "link", "") or "",
                    }
                )
            return [r for r in rows if r.get("title")]
        except Exception:
            return []

    def _parse_with_requests(url: str) -> list[dict]:
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=12,
            )
            response.raise_for_status()
            root = ET.fromstring(response.content)

            rows = []
            for item in root.findall(".//item")[:max_headlines]:
                title = (item.findtext("title") or "").strip()
                if not title:
                    continue
                rows.append(
                    {
                        "title": title,
                        "published": (item.findtext("pubDate") or "").strip(),
                        "source": (item.findtext("source") or "").strip(),
                        "link": (item.findtext("link") or "").strip(),
                    }
                )
            return rows
        except Exception:
            return []

    for query in queries:
        encoded = quote_plus(query)
        url = (
            "https://news.google.com/rss/search?"
            f"q={encoded}"
            "&hl=en-IN&gl=IN&ceid=IN:en"
        )

        headlines = _parse_with_feedparser(url)
        if not headlines:
            headlines = _parse_with_requests(url)

        if headlines:
            return headlines[:max_headlines]

    return []


def _count_keywords(words: list[str], text: str) -> int:
    # Whole words plus simple endings (gain, gains, gained), so "against" or
    # "enterprise" don't count as "gain" or "rise".
    return sum(1 for word in words if re.search(rf"\b{word}(s|es|ed|d|ing)?\b", text))


def _keyword_sentiment(text: str) -> dict:
    text_l = str(text or "").lower()
    pos_count = _count_keywords(POSITIVE_WORDS, text_l)
    neg_count = _count_keywords(NEGATIVE_WORDS, text_l)

    total = pos_count + neg_count
    if total == 0:
        return {
            "positive": 0.2,
            "negative": 0.2,
            "neutral": 0.6,
            "label": "neutral",
            "confidence": 0.6,
        }

    pos = pos_count / total
    neg = neg_count / total
    neu = max(0.0, 1.0 - (pos + neg))

    scores = {"positive": pos, "negative": neg, "neutral": neu}
    label = max(scores, key=scores.get)
    return {
        "positive": float(pos),
        "negative": float(neg),
        "neutral": float(neu),
        "label": label,
        "confidence": float(scores[label]),
    }


def analyse_stock_sentiment(ticker: str, max_headlines: int = 10) -> dict:
    """Analyse sentiment for one stock ticker using FinBERT or fallback."""
    ticker = str(ticker)
    upper_ticker = ticker.upper()

    if "GROWWAMC" in upper_ticker or "AMC" in upper_ticker:
        result = _neutral_result(model_used="mutual_fund_na")
        result["ticker"] = ticker
        result["overall_label"] = "neutral"
        result["overall_confidence"] = 0.0
        return result

    headlines = fetch_news_headlines(ticker, max_headlines=max_headlines)
    if not headlines:
        result = _neutral_result(model_used="keyword_fallback")
        result["ticker"] = ticker
        return result

    model, tokenizer = load_finbert()
    use_finbert = model is not None and tokenizer is not None
    model_used = "FinBERT" if use_finbert else "keyword_fallback"

    scored_headlines = []
    for headline in headlines:
        title = headline.get("title", "")
        if use_finbert:
            sentiment = analyse_sentiment(title, model, tokenizer)
        else:
            sentiment = _keyword_sentiment(title)

        row = dict(headline)
        row.update(sentiment)
        scored_headlines.append(row)

    positives = [row["positive"] for row in scored_headlines]
    negatives = [row["negative"] for row in scored_headlines]
    neutrals = [row["neutral"] for row in scored_headlines]

    avg_positive = float(np.mean(positives)) if positives else 0.0
    avg_negative = float(np.mean(negatives)) if negatives else 0.0
    avg_neutral = float(np.mean(neutrals)) if neutrals else 1.0

    avg_scores = {
        "positive": avg_positive,
        "negative": avg_negative,
        "neutral": avg_neutral,
    }
    overall_label = max(avg_scores, key=avg_scores.get)
    overall_confidence = float(avg_scores[overall_label])

    top_positive = max(scored_headlines, key=lambda item: item.get("positive", 0.0), default={})
    top_negative = max(scored_headlines, key=lambda item: item.get("negative", 0.0), default={})

    return {
        "ticker": ticker,
        "overall_label": overall_label,
        "overall_confidence": overall_confidence,
        "avg_positive": avg_positive,
        "avg_negative": avg_negative,
        "avg_neutral": avg_neutral,
        "headlines": headlines,
        "scored_headlines": scored_headlines,
        "top_positive_headline": top_positive.get("title", ""),
        "top_negative_headline": top_negative.get("title", ""),
        "headline_count": len(scored_headlines),
        "model_used": model_used,
    }


def get_combined_signal(sentiment_results: dict, garch_results: dict | None) -> list[str]:
    """Flag stocks where negative news lines up with volatility picking up.

    A stock is flagged when its FinBERT label is "negative" AND its GARCH
    forecast is "elevated", i.e. above both its recent 1-month realised
    volatility and its long-run level (see risk.metrics.forecast_volatility).
    """
    if not sentiment_results or not garch_results:
        return []

    per_stock_sent = sentiment_results.get("per_stock", {})
    garch_per_stock = garch_results.get("per_stock", {}) if isinstance(garch_results, dict) else {}
    if not per_stock_sent or not garch_per_stock:
        return []

    alerts: list[str] = []

    garch_by_clean = {
        _strip_market_suffix(str(ticker)).upper(): data
        for ticker, data in garch_per_stock.items()
    }

    for ticker, sent in per_stock_sent.items():
        sent_label = str(sent.get("overall_label", "neutral")).lower()
        if sent_label != "negative":
            continue

        clean = _strip_market_suffix(str(ticker)).upper()
        garch_data = garch_per_stock.get(ticker)
        if garch_data is None:
            garch_data = garch_by_clean.get(clean)

        if not isinstance(garch_data, dict):
            continue

        if str(garch_data.get("vol_signal", "")).lower() != "elevated":
            continue

        forecast = garch_data.get("forecast_avg_vol")
        recent = garch_data.get("recent_realised_vol")
        if isinstance(forecast, (int, float)) and isinstance(recent, (int, float)):
            detail = (
                f"forecast volatility of {forecast * 100:.1f}% is above the last month's "
                f"{recent * 100:.1f}%"
            )
        else:
            detail = "forecast volatility is above its recent level"

        alerts.append(
            f"{ticker} — negative news sentiment and {detail}. Worth a closer look."
        )

    return alerts


def analyse_portfolio_sentiment(tickers: list[str]) -> dict:
    """Analyse sentiment across all portfolio tickers."""
    per_stock: dict[str, dict] = {}

    cleaned_tickers = [str(t).strip() for t in (tickers or []) if str(t).strip()]
    for idx, ticker in enumerate(cleaned_tickers):
        per_stock[ticker] = analyse_stock_sentiment(ticker)
        if idx < len(cleaned_tickers) - 1:
            time.sleep(2)

    positives = [v.get("avg_positive", 0.0) for v in per_stock.values()]
    negatives = [v.get("avg_negative", 0.0) for v in per_stock.values()]
    neutrals = [v.get("avg_neutral", 1.0) for v in per_stock.values()]

    portfolio_positive = float(np.mean(positives)) if positives else 0.0
    portfolio_negative = float(np.mean(negatives)) if negatives else 0.0
    portfolio_neutral = float(np.mean(neutrals)) if neutrals else 1.0

    aggregate = {
        "positive": portfolio_positive,
        "negative": portfolio_negative,
        "neutral": portfolio_neutral,
    }
    portfolio_label = max(aggregate, key=aggregate.get)

    # Only consider stocks with analysed headlines for best/worst picks.
    eligible = [
        ticker
        for ticker, values in per_stock.items()
        if int(values.get("headline_count", 0)) > 0 and values.get("model_used") != "mutual_fund_na"
    ]

    if not eligible:
        most_negative_stock = ""
        most_positive_stock = ""
    else:
        neg_scores = [float(per_stock[t].get("avg_negative", 0.0)) for t in eligible]
        pos_scores = [float(per_stock[t].get("avg_positive", 0.0)) for t in eligible]

        # If every stock has identical sentiment scores, there is no meaningful best/worst.
        if np.isclose(max(neg_scores), min(neg_scores)) and np.isclose(max(pos_scores), min(pos_scores)):
            most_negative_stock = ""
            most_positive_stock = ""
        else:
            neg_sorted = sorted(eligible, key=lambda t: per_stock[t].get("avg_negative", 0.0), reverse=True)
            pos_sorted = sorted(eligible, key=lambda t: per_stock[t].get("avg_positive", 0.0), reverse=True)

            most_negative_stock = neg_sorted[0]
            most_positive_stock = pos_sorted[0]

            # If duplicate selection occurs, pick the next distinct candidate for positive.
            if most_positive_stock == most_negative_stock:
                alt_positive = next((t for t in pos_sorted if t != most_negative_stock), "")
                most_positive_stock = alt_positive

    negative_count = sum(1 for v in per_stock.values() if v.get("overall_label") == "negative")
    positive_count = sum(1 for v in per_stock.values() if v.get("overall_label") == "positive")

    return {
        "per_stock": per_stock,
        "portfolio_label": portfolio_label,
        "portfolio_positive": portfolio_positive,
        "portfolio_negative": portfolio_negative,
        "most_negative_stock": most_negative_stock,
        "most_positive_stock": most_positive_stock,
        "negative_count": int(negative_count),
        "positive_count": int(positive_count),
        "combined_alerts": [],
    }