import pytest
from pydantic import ValidationError
from parser import AIResponse


def test_ai_response_valid():
    """Valid data conforming to AIResponse schema should instantiate properly."""
    data = {
        "summary": "Customer received a defective keyboard.",
        "sentiment": 30,
        "response": "We will dispatch a replacement keyboard today."
    }
    model = AIResponse(**data)
    assert model.summary == data["summary"]
    assert model.sentiment == 30
    assert model.response == data["response"]
    assert model.model_dump() == data


def test_ai_response_sentiment_lower_bound():
    """Sentiment below 0 should fail validation."""
    with pytest.raises(ValidationError):
        AIResponse(
            summary="Issue reported",
            sentiment=-5,
            response="Apologies"
        )


def test_ai_response_sentiment_upper_bound():
    """Sentiment above 100 should fail validation."""
    with pytest.raises(ValidationError):
        AIResponse(
            summary="Issue reported",
            sentiment=105,
            response="Apologies"
        )


def test_ai_response_missing_field():
    """Missing required fields should fail validation."""
    with pytest.raises(ValidationError):
        AIResponse(
            summary="Issue reported",
            sentiment=50
            # missing response
        )
