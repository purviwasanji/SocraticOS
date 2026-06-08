from typing import TypedDict, List, Optional


class AgentState(TypedDict):
    session_id: str
    topic: str
    student_response: str
    conversation_history: List[dict]
    retrieved_context: str
    current_question: str
    misconceptions: List[str]
    comprehension_score: float
    next_agent: str
    final_response: str
    iteration: int
