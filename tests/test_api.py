"""
Integration Tests for FastAPI Backend Service Endpoints.
Author: Ayush Gupta
"""
import pytest
from fastapi.testclient import TestClient
from src.api import app

@pytest.fixture(scope="module")
def client():
    """Create a FastAPI test client inside lifespan context."""
    with TestClient(app) as test_client:
        yield test_client

def test_api_root_endpoint(client):
    """Verify API root metadata endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"
    assert "version" in data
    assert "available_endpoints" in data

def test_api_health_endpoint(client):
    """Verify backend health check returns status online with loaded models."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["talks_loaded"] >= 7500
    assert data["models_ready"] is True

def test_api_talks_list_and_pagination(client):
    """Verify talk catalog listing and pagination."""
    response = client.get("/api/talks?limit=10&offset=0")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 7500
    assert len(data["talks"]) == 10
    assert data["talks"][0]["talk_id"] == 1001

def test_api_talk_by_id(client):
    """Verify fetching single talk details by talk_id."""
    response = client.get("/api/talks/1001")
    assert response.status_code == 200
    talk = response.json()
    assert talk["talk_id"] == 1001
    assert "Do schools kill creativity?" in talk["title"]
    assert "Ken Robinson" in talk["main_speaker"]

def test_api_content_recommendations_by_id(client):
    """Verify POST /api/recommendations/content by talk_id."""
    payload = {"talk_id": 1001, "top_n": 5}
    response = client.post("/api/recommendations/content", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5
    # Query talk excluded
    assert 1001 not in [r["talk_id"] for r in data]

def test_api_content_recommendations_by_title(client):
    """Verify POST /api/recommendations/content by title."""
    payload = {"title": "creativity", "top_n": 5}
    response = client.post("/api/recommendations/content", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5

def test_api_collaborative_recommendations(client):
    """Verify POST /api/recommendations/collaborative endpoint."""
    payload = {"user_id": "U0001", "top_n": 5}
    response = client.post("/api/recommendations/collaborative", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5

def test_api_hybrid_recommendations(client):
    """Verify POST /api/recommendations/hybrid endpoint."""
    payload = {"user_id": "U0001", "talk_id": 1001, "top_n": 5, "alpha": 0.65}
    response = client.post("/api/recommendations/hybrid", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 5

def test_api_invalid_talk_returns_404(client):
    """Verify 404 response for non-existent talk ID."""
    response = client.get("/api/talks/999999")
    assert response.status_code == 404

def test_api_metrics_endpoint(client):
    """Verify GET /api/metrics endpoint returns performance summary."""
    response = client.get("/api/metrics")
    assert response.status_code == 200
    metrics = response.json()
    assert isinstance(metrics, dict)
