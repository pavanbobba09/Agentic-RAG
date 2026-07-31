"""
Shared state object that flows through all nodes in the graph.
Every node reads from it and writes back to it.
"""

from typing import TypedDict

from retriever.models import RetrievedSource


class AgentState(TypedDict, total=False):
    question: str
    conversation_id: str
    current_message_id: str
    recent_messages: list[dict]
    rewritten_query: str
    documents: list[str]
    candidate_sources: list[RetrievedSource]
    sources: list[RetrievedSource]
    relevance_score: float
    answer: str
    is_grounded: bool
    retry_count: int
    retrieval_retry_count: int
    retrieval_attempt_count: int
    grounding_retry_count: int
    final_answer: str
