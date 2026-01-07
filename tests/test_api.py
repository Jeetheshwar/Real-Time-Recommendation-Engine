from fastapi.testclient import TestClient
from app.main import app
import pytest

client = TestClient(app)

def test_health_check():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_recommendation_flow():
    """Test the recommendation endpoint with a mocked valid user."""
    # Note: This relies on models/svd_model.pkl being present, which we trained.
    # In a pure unit test, we might mock the model loading, but for this integration test
    # we want to verify the pipeline works with the artifacts.
    
    # User 10 is within our 1000 user range
    user_id = 10
    response = client.get(f"/recommend/{user_id}")
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["user_id"] == user_id
    assert "recommendations" in data
    assert isinstance(data["recommendations"], list)
    assert len(data["recommendations"]) == 5
    assert "latency_ms" in data
    assert data["latency_ms"] < 100 # Should be well under 85ms

def test_recommendation_new_user():
    """Test behavior for a new/unknown user."""
    # User 5000 is outside our 1000 user training range
    user_id = 5000
    response = client.get(f"/recommend/{user_id}")
    
    # Depending on logic, this might fail or return default
    # Our current logic returns "new_user" status
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "new_user"
    assert len(data["recommendations"]) == 0
