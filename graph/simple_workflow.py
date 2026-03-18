"""
Simplified workflow for faster responses without rate limiting.
Skips query rewriting and relevance grading to reduce LLM calls.
"""

from graph.state import AgentState
from retriever.vectorstore import retrieve_documents
from agents.answer_generator import generate_answer


def simple_rag_workflow(question: str) -> str:
    """
    Simple RAG without agentic features.
    Just: retrieve → answer

    This makes only 1 LLM call instead of 6-7.
    Much faster and won't hit rate limits.

    Args:
        question: User question

    Returns:
        Answer string
    """
    documents = retrieve_documents(question)

    if not documents:
        return "I could not find relevant documents to answer your question."

    answer = generate_answer(question, documents)

    return answer
