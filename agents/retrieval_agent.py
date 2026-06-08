from models.state import AgentState
from retrieval.retriever import retriever
from utils.logger import get_logger

logger = get_logger(__name__)


def retrieval_agent(state: AgentState) -> AgentState:
    query = f"{state['topic']} {state['student_response']}"
    context = retriever.retrieve(query)
    logger.info(f"[RetrievalAgent] Context retrieved for topic: {state['topic']}")
    return {**state, "retrieved_context": context, "next_agent": "socratic_agent"}
