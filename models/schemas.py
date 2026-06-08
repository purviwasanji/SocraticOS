from pydantic import BaseModel, Field
from typing import List, Optional


class ChatRequest(BaseModel):
    session_id: str
    topic: str
    student_response: str
    conversation_history: Optional[List[dict]] = []


class ChatResponse(BaseModel):
    session_id: str
    question: str
    feedback: str
    comprehension_score: float
    misconceptions: List[str]
    conversation_history: List[dict]


class IngestRequest(BaseModel):
    texts: List[str]
    metadata: Optional[List[dict]] = None


class IngestResponse(BaseModel):
    status: str
    documents_indexed: int


class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
