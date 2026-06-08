from fastapi import APIRouter, HTTPException
from models.schemas import ChatRequest, ChatResponse, IngestRequest, IngestResponse, HealthResponse
from graph.workflow import workflow
from retrieval.vector_store import vector_store
from utils.logger import get_logger
import uuid

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        initial_state = {
            "session_id": request.session_id or str(uuid.uuid4()),
            "topic": request.topic,
            "student_response": request.student_response,
            "conversation_history": request.conversation_history or [],
            "retrieved_context": "",
            "current_question": "",
            "misconceptions": [],
            "comprehension_score": 0.0,
            "next_agent": "retrieval_agent",
            "final_response": "",
            "iteration": 0,
        }
        result = workflow.invoke(initial_state)
        return ChatResponse(
            session_id=result["session_id"],
            question=result["current_question"],
            feedback=result["final_response"],
            comprehension_score=result["comprehension_score"],
            misconceptions=result["misconceptions"],
            conversation_history=result["conversation_history"],
        )
    except Exception as e:
        logger.error(f"/chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest):
    try:
        vector_store.add_documents(request.texts, request.metadata)
        return IngestResponse(status="success", documents_indexed=len(request.texts))
    except Exception as e:
        logger.error(f"/ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
