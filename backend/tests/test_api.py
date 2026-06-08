import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_diagnostics_endpoint():
    response = client.post(
        "/api/preprocess",
        json={"text": "Baga nagaan dhufte barattoota!"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "normalized" in data
    assert "tokens" in data
    assert "morphology" in data


def test_chat_endpoint():
    response = client.post(
        "/api/chat",
        json={
            "message": "Akkam?",
            "max_length": 128,
            "temperature": 0.7
        }
    )
    assert response.status_code == 200
    data = response.json()
    assert "response" in data
    assert "conversation_id" in data
    assert "confidence" in data
