"""
Edge functions for routing between nodes.
Edges decide where to go next based on state.
Keep logic simple - just read state and return the next node name.
"""

from graph.state import AgentState
from config import RELEVANCE_THRESHOLD, MAX_RETRIES


def route_after_grading(state: AgentState) -> str:
    """
    Route after relevance grading based on score and retry count.
    """
    docs_are_not_useful = state["relevance_score"] < RELEVANCE_THRESHOLD
    out_of_retries = state.get("retry_count", 0) >= MAX_RETRIES

    if docs_are_not_useful and out_of_retries:
        return "give_up"

    if docs_are_not_useful:
        return "query_rewriter"

    return "answer_generator"


def route_after_hallucination_check(state: AgentState) -> str:
    """
    Route after checking if answer is grounded.
    If not grounded, retry retrieval once more.
    """
    if state["is_grounded"]:
        return "finalize_answer"

    return "retriever"
