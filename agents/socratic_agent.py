from models.state import AgentState
from agents.llm_client import call_llm
from utils.logger import get_logger

logger = get_logger(__name__)

SOCRATIC_PROMPT = """You are a Socratic tutor. Your goal is to guide the student to discover answers through questioning, never by giving direct answers.

Topic: {topic}
Context from knowledge base: {context}
Conversation so far:
{history}
Student's latest response: {student_response}

Generate one focused Socratic question that:
1. Probes the student's reasoning
2. Challenges assumptions or gaps
3. Leads toward deeper understanding

Question:"""


def socratic_agent(state: AgentState) -> AgentState:
    history_text = "\n".join(
        [f"{m['role'].capitalize()}: {m['content']}" for m in state["conversation_history"][-6:]]
    )
    prompt = SOCRATIC_PROMPT.format(
        topic=state["topic"],
        context=state["retrieved_context"] or "No additional context available.",
        history=history_text or "No prior conversation.",
        student_response=state["student_response"],
    )
    question = call_llm(prompt, max_new_tokens=150)
    logger.info(f"[SocraticAgent] Generated question for topic: {state['topic']}")
    return {**state, "current_question": question, "next_agent": "assessment_agent"}
