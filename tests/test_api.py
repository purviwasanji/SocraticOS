import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from api.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_endpoint():
    mock_result = {
        "session_id": "abc123",
        "topic": "Photosynthesis",
        "student_response": "Plants use sunlight.",
        "conversation_history": [
            {"role": "student", "content": "Plants use sunlight."},
            {"role": "tutor", "content": "What exactly does sunlight provide to the plant?"},
        ],
        "retrieved_context": "Photosynthesis converts light energy...",
        "current_question": "What exactly does sunlight provide to the plant?",
        "misconceptions": [],
        "comprehension_score": 0.7,
        "next_agent": "end",
        "final_response": "Good start! What exactly does sunlight provide to the plant?",
        "iteration": 1,
    }
    with patch("api.routes.workflow") as mock_workflow:
        mock_workflow.invoke.return_value = mock_result
        payload = {
            "session_id": "abc123",
            "topic": "Photosynthesis",
            "student_response": "Plants use sunlight.",
            "conversation_history": [],
        }
        response = client.post("/api/v1/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["session_id"] == "abc123"
        assert data["comprehension_score"] == 0.7
        assert "question" in data


def test_ingest_endpoint():
    with patch("api.routes.vector_store") as mock_store:
        mock_store.add_documents.return_value = None
        payload = {
            "texts": ["Photosynthesis is the process by which plants make food.", "Chlorophyll absorbs light."],
            "metadata": [{"source": "biology101"}, {"source": "biology101"}],
        }
        response = client.post("/api/v1/ingest", json=payload)
        assert response.status_code == 200
        assert response.json()["documents_indexed"] == 2
