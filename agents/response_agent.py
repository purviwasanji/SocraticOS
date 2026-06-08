from models.state import AgentState
from agents.llm_client import call_llm
from utils.logger import get_logger

logger = get_logger(__name__)

RESPONSE_PROMPT = """You are a warm, encouraging Socratic tutor composing a response for a student.

Feedback to deliver: {feedback}
Misconceptions to address: {misconceptions}
Follow-up question to ask: {question}

Write a concise tutor message (2-3 sentences max) that:
1. Acknowledges their thinking with the feedback
2. Gently addresses any misconceptions
3. Ends with the follow-up question

Tutor:"""


def response_agent(state: AgentState) -> AgentState:
    misconceptions_text = "; ".join(state["misconceptions"]) if state["misconceptions"] else "none detected"
    prompt = RESPONSE_PROMPT.format(
        feedback=state["final_response"],
        misconceptions=misconceptions_text,
        question=state["current_question"],
    )
    final = call_llm(prompt, max_new_tokens=200)
    updated_history = state["conversation_history"] + [
        {"role": "student", "content": state["student_response"]},
        {"role": "tutor", "content": final},
    ]
    logger.info(f"[ResponseAgent] Final response composed.")
    return {
        **state,
        "final_response": final,
        "conversation_history": updated_history,
        "iteration": state.get("iteration", 0) + 1,
        "next_agent": "end",
    }
