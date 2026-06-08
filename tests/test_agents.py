import pytest
from unittest.mock import patch, MagicMock
from agents.retrieval_agent import retrieval_agent
from agents.socratic_agent import socratic_agent
from agents.assessment_agent import assessment_agent
from agents.response_agent import response_agent


BASE_STATE = {
    "session_id": "test-session",
    "topic": "Newton's Laws of Motion",
    "student_response": "Force makes things move.",
    "conversation_history": [],
    "retrieved_context": "",
    "current_question": "",
    "misconceptions": [],
    "comprehension_score": 0.0,
    "next_agent": "retrieval_agent",
    "final_response": "",
    "iteration": 0,
}


def test_retrieval_agent_sets_context():
    with patch("agents.retrieval_agent.retriever") as mock_retriever:
        mock_retriever.retrieve.return_value = "Newton's first law states..."
        result = retrieval_agent(BASE_STATE)
        assert result["retrieved_context"] == "Newton's first law states..."
        assert result["next_agent"] == "socratic_agent"


def test_socratic_agent_generates_question():
    state = {**BASE_STATE, "retrieved_context": "Newton's first law states..."}
    with patch("agents.socratic_agent.call_llm", return_value="What do you think causes an object to stop?"):
        result = socratic_agent(state)
        assert result["current_question"] == "What do you think causes an object to stop?"
        assert result["next_agent"] == "assessment_agent"


def test_assessment_agent_parses_valid_json():
    state = {**BASE_STATE, "retrieved_context": "Newton's laws..."}
    mock_response = '{"comprehension_score": 0.6, "misconceptions": ["Ignores inertia"], "feedback": "Good start!"}'
    with patch("agents.assessment_agent.call_llm", return_value=mock_response):
        result = assessment_agent(state)
        assert result["comprehension_score"] == 0.6
        assert result["misconceptions"] == ["Ignores inertia"]
        assert result["final_response"] == "Good start!"


def test_assessment_agent_handles_bad_json():
    state = {**BASE_STATE, "retrieved_context": "Newton's laws..."}
    with patch("agents.assessment_agent.call_llm", return_value="This is not JSON at all."):
        result = assessment_agent(state)
        assert result["comprehension_score"] == 0.5
        assert result["misconceptions"] == []


def test_response_agent_updates_history():
    state = {
        **BASE_STATE,
        "current_question": "What causes friction?",
        "final_response": "Think more about resistance.",
        "misconceptions": ["Ignores inertia"],
    }
    with patch("agents.response_agent.call_llm", return_value="Great thinking! Consider what friction does to motion. What causes friction?"):
        result = response_agent(state)
        assert len(result["conversation_history"]) == 2
        assert result["conversation_history"][0]["role"] == "student"
        assert result["conversation_history"][1]["role"] == "tutor"
        assert result["iteration"] == 1
