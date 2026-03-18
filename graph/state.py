"""
Shared state object that flows through all nodes in the graph.
Every node reads from it and writes back to it.
"""

from typing import TypedDict, List


class AgentState(TypedDict):
    question: str
    rewritten_query: str
    documents: List[str]
    relevance_score: float
    answer: str
    is_grounded: bool
    retry_count: int
    final_answer: str
