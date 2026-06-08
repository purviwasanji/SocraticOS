import json
import re
from models.state import AgentState
from agents.llm_client import call_llm
from utils.logger import get_logger

logger = get_logger(__name__)

ASSESSMENT_PROMPT = """You are an educational assessment engine. Analyze the student's response for comprehension and misconceptions.

Topic: {topic}
Student Response: {student_response}
Context: {context}

Return ONLY a valid JSON object with these exact keys:
{{
  "comprehension_score": <float 0.0 to 1.0>,
  "misconceptions": [<list of strings describing any misconceptions>],
  "feedback": "<one sentence of constructive feedback>"
}}"""


def assessment_agent(state: AgentState) -> AgentState:
    prompt = ASSESSMENT_PROMPT.format(
        topic=state["topic"],
        student_response=state["student_response"],
        context=state["retrieved_context"] or "No context available.",
    )
    raw = call_llm(prompt, max_new_tokens=200)
    comprehension_score = 0.5
    misconceptions = []
    feedback = "Keep exploring this concept."

    try:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            comprehension_score = float(data.get("comprehension_score", 0.5))
            misconceptions = data.get("misconceptions", [])
            feedback = data.get("feedback", feedback)
    except Exception as e:
        logger.warning(f"[AssessmentAgent] JSON parse failed: {e}")

    logger.info(f"[AssessmentAgent] Score: {comprehension_score}, Misconceptions: {len(misconceptions)}")
    return {
        **state,
        "comprehension_score": comprehension_score,
        "misconceptions": misconceptions,
        "next_agent": "response_agent",
        "final_response": feedback,
    }
