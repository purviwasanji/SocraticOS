from langgraph.graph import StateGraph, END
from models.state import AgentState
from agents.retrieval_agent import retrieval_agent
from agents.socratic_agent import socratic_agent
from agents.assessment_agent import assessment_agent
from agents.response_agent import response_agent
from utils.config import config
from utils.logger import get_logger

logger = get_logger(__name__)


def route(state: AgentState) -> str:
    next_node = state.get("next_agent", "end")
    if state.get("iteration", 0) >= config.MAX_ITERATIONS:
        return END
    return next_node if next_node != "end" else END


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    graph.add_node("retrieval_agent", retrieval_agent)
    graph.add_node("socratic_agent", socratic_agent)
    graph.add_node("assessment_agent", assessment_agent)
    graph.add_node("response_agent", response_agent)

    graph.set_entry_point("retrieval_agent")

    graph.add_conditional_edges("retrieval_agent", route, {
        "socratic_agent": "socratic_agent",
        END: END,
    })
    graph.add_conditional_edges("socratic_agent", route, {
        "assessment_agent": "assessment_agent",
        END: END,
    })
    graph.add_conditional_edges("assessment_agent", route, {
        "response_agent": "response_agent",
        END: END,
    })
    graph.add_conditional_edges("response_agent", route, {
        END: END,
    })

    return graph.compile()


workflow = build_graph()
logger.info("LangGraph workflow compiled successfully.")
