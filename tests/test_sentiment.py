"""
Tests for data/sentiment.py — FinBERT-based sentiment analysis.

This module tests sentiment classification with mocked models,
news headline fetching, and combined signal generation.

Note: Main FinBERT tests require torch - these are skipped if unavailable.
"""

import pytest
from unittest.mock import patch, MagicMock
from data.sentiment import get_combined_signal

# Try to import torch for sentiment tests
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_analyse_sentiment_returns_required_keys():
    """analyse_sentiment should return dict with required keys."""
    from data.sentiment import analyse_sentiment
    
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    
    mock_output = MagicMock()
    mock_output.logits = torch.tensor(
        [[2.0, 0.5, 0.3]]
    )
    mock_model.return_value = mock_output
    
    mock_inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]])
    }
    mock_tokenizer.return_value = mock_inputs
    
    result = analyse_sentiment(
        "Stock price surged 10% today",
        mock_model,
        mock_tokenizer
    )
    
    required_keys = [
        "positive", "negative", "neutral",
        "label", "confidence"
    ]
    for key in required_keys:
        assert key in result, f"Missing key: {key}"


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_analyse_sentiment_scores_sum_to_one():
    """Sentiment scores should sum to 1.0."""
    from data.sentiment import analyse_sentiment
    
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    
    mock_output = MagicMock()
    mock_output.logits = torch.tensor(
        [[1.0, 1.0, 1.0]]
    )
    mock_model.return_value = mock_output
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[1]]),
        "attention_mask": torch.tensor([[1]])
    }
    
    result = analyse_sentiment(
        "test", mock_model, mock_tokenizer
    )
    total = (result["positive"] +
             result["negative"] +
             result["neutral"])
    assert abs(total - 1.0) < 0.001


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_analyse_sentiment_label_is_valid():
    """Sentiment label should be one of three classes."""
    from data.sentiment import analyse_sentiment
    
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    
    mock_output = MagicMock()
    mock_output.logits = torch.tensor(
        [[2.0, 0.5, 0.3]]
    )
    mock_model.return_value = mock_output
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[1]]),
        "attention_mask": torch.tensor([[1]])
    }
    
    result = analyse_sentiment(
        "test", mock_model, mock_tokenizer
    )
    assert result["label"] in [
        "positive", "negative", "neutral"
    ]


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_analyse_sentiment_confidence_between_zero_one():
    """Confidence score should be between 0 and 1."""
    from data.sentiment import analyse_sentiment
    
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    
    mock_output = MagicMock()
    mock_output.logits = torch.tensor(
        [[2.0, 0.5, 0.3]]
    )
    mock_model.return_value = mock_output
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[1]]),
        "attention_mask": torch.tensor([[1]])
    }
    
    result = analyse_sentiment(
        "test", mock_model, mock_tokenizer
    )
    assert 0 <= result["confidence"] <= 1


# ============================================================================
# Combined Signal Tests
# ============================================================================

def test_get_combined_signal_empty_when_no_overlap():
    """No alerts when sentiment and GARCH don't both trigger."""
    sentiment = {
        "per_stock": {
            "RELIANCE.NS": {
                "overall_label": "positive"
            },
            "TCS.NS": {
                "overall_label": "neutral"
            }
        }
    }
    garch = {
        "per_stock": {
            "RELIANCE.NS": {
                "vol_signal": "normal"
            },
            "TCS.NS": {
                "vol_signal": "subdued"
            }
        }
    }
    alerts = get_combined_signal(sentiment, garch)
    assert len(alerts) == 0


def test_get_combined_signal_fires_when_both_negative():
    """Alert when negative sentiment + elevated forecast volatility."""
    sentiment = {
        "per_stock": {
            "INFY.NS": {
                "overall_label": "negative"
            }
        }
    }
    garch = {
        "per_stock": {
            "INFY.NS": {
                "vol_signal": "elevated",
                "forecast_avg_vol": 0.32,
                "recent_realised_vol": 0.22,
            }
        }
    }
    alerts = get_combined_signal(sentiment, garch)
    assert len(alerts) > 0
    assert any(
        "INFY" in alert for alert in alerts
    )


def test_get_combined_signal_returns_list():
    """get_combined_signal should always return a list."""
    sentiment = {"per_stock": {}}
    garch = {"per_stock": {}}
    result = get_combined_signal(sentiment, garch)
    assert isinstance(result, list)


def test_get_combined_signal_each_item_is_string():
    """Each alert in the list should be a string."""
    sentiment = {
        "per_stock": {
            "TEST.NS": {
                "overall_label": "negative"
            }
        }
    }
    garch = {
        "per_stock": {
            "TEST.NS": {
                "vol_signal": "elevated"
            }
        }
    }
    result = get_combined_signal(sentiment, garch)
    for alert in result:
        assert isinstance(alert, str)


def test_get_combined_signal_handles_missing_stock_in_garch():
    """Should handle stocks in sentiment but not GARCH."""
    sentiment = {
        "per_stock": {
            "MISSING.NS": {
                "overall_label": "negative"
            }
        }
    }
    garch = {
        "per_stock": {}
    }
    result = get_combined_signal(sentiment, garch)
    # Should not raise error, may return empty or skip
    assert isinstance(result, list)


def test_get_combined_signal_handles_missing_stock_in_sentiment():
    """Should handle stocks in GARCH but not sentiment."""
    sentiment = {
        "per_stock": {}
    }
    garch = {
        "per_stock": {
            "MISSING.NS": {
                "vol_signal": "elevated"
            }
        }
    }
    result = get_combined_signal(sentiment, garch)
    # Should not raise error, may return empty or skip
    assert isinstance(result, list)


def test_get_combined_signal_ignores_rising_path_without_elevated_level():
    """A rising forecast path alone (GARCH mean reversion after a calm spell) is not an alert."""
    sentiment = {"per_stock": {"INFY.NS": {"overall_label": "negative"}}}
    garch = {"per_stock": {"INFY.NS": {"vol_trend": "increasing", "vol_signal": "normal"}}}
    assert get_combined_signal(sentiment, garch) == []


def test_get_combined_signal_needs_negative_sentiment():
    sentiment = {"per_stock": {"INFY.NS": {"overall_label": "positive"}}}
    garch = {"per_stock": {"INFY.NS": {"vol_signal": "elevated"}}}
    assert get_combined_signal(sentiment, garch) == []


def test_get_combined_signal_message_includes_numbers():
    sentiment = {"per_stock": {"INFY.NS": {"overall_label": "negative"}}}
    garch = {"per_stock": {"INFY": {
        "vol_signal": "elevated", "forecast_avg_vol": 0.32, "recent_realised_vol": 0.22,
    }}}
    alerts = get_combined_signal(sentiment, garch)
    assert len(alerts) == 1
    assert "32.0%" in alerts[0] and "22.0%" in alerts[0]
