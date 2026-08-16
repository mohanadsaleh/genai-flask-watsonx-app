import pytest
from app import app


@pytest.fixture
def client():
    """Flask test client fixture."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_root_endpoint_returns_200(client):
    """GET / should return 200 OK and 'Hello, World!'."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.get_data(as_text=True) == "Hello, World!"


def test_generate_missing_message_returns_400(client):
    """POST /generate without 'message' field should return 400."""
    response = client.post(
        "/generate",
        json={"model": "granite"}
    )
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data
    assert data["error"] == "Missing message or model selection"


def test_generate_missing_model_returns_400(client):
    """POST /generate without 'model' field should return 400."""
    response = client.post(
        "/generate",
        json={"message": "I need help with an order."}
    )
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data
    assert data["error"] == "Missing message or model selection"


def test_generate_non_json_returns_400(client):
    """POST /generate with non-JSON payload should return 400."""
    response = client.post(
        "/generate",
        data="plain text payload",
        content_type="text/plain"
    )
    assert response.status_code == 400
    data = response.get_json()
    assert "error" in data


def test_generate_valid_request_returns_200_and_structured_json(client):
    """POST /generate with valid payload should return 200 and structured JSON."""
    response = client.post(
        "/generate",
        json={
            "model": "granite",
            "message": "I received the wrong product."
        }
    )
    assert response.status_code == 200
    data = response.get_json()
    assert isinstance(data, dict)
    assert "summary" in data
    assert "sentiment" in data
    assert "response" in data
    assert isinstance(data["summary"], str)
    assert isinstance(data["sentiment"], int)
    assert 0 <= data["sentiment"] <= 100
    assert isinstance(data["response"], str)


def test_generate_with_mixtral_alias(client):
    """POST /generate with model alias 'mixtral' should succeed."""
    response = client.post(
        "/generate",
        json={
            "model": "mixtral",
            "message": "The product quality is excellent, thank you!"
        }
    )
    assert response.status_code == 200
    data = response.get_json()
    assert 0 <= data["sentiment"] <= 100
