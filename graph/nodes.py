"""
Node functions for the agent graph.
Each node is a plain function that takes state, does one thing, and returns updated fields.
"""

from agents.answer_generator import generate_answer
from agents.hallucination_checker import check_hallucination
from agents.query_rewriter import rewrite_query
from agents.relevance_grader import grade_documents
from graph.state import AgentState
from retriever.combined import grade_and_select_sources, retrieve_sources


def _default_retrieval_service():
    from retriever.service import RetrievalService

    return RetrievalService()


def query_rewriter_node(state: AgentState, rewrite_fn=None) -> dict:
    """
    Rewrite the query to be more retrieval-friendly.
    """
    question = state.get("question", state.get("rewritten_query", ""))
    rewriter = rewrite_fn or rewrite_query
    rewritten = rewriter(question, state.get("recent_messages", []))
    retrieval_retry_count = state.get(
        "retrieval_retry_count",
        state.get("retry_count", 0),
    ) + 1

    return {
        "rewritten_query": rewritten,
        "retry_count": retrieval_retry_count,
        "retrieval_retry_count": retrieval_retry_count,
    }


def retriever_node(state: AgentState, retrieval_service=None) -> dict:
    """
    Retrieve top K documents from ChromaDB.
    """
    query = state.get("rewritten_query", state["question"])
    if retrieval_service is None:
        sources = retrieve_sources(
            query,
            exclude_message_id=state.get("current_message_id", ""),
        )
    else:
        sources = retrieval_service.retrieve_candidates(
            query,
            exclude_message_id=state.get("current_message_id", ""),
        )

    return {
        "candidate_sources": sources,
        "documents": [source["content"] for source in sources],
        "retrieval_attempt_count": state.get("retrieval_attempt_count", 0) + 1,
    }


def relevance_grader_node(state: AgentState, retrieval_service=None) -> dict:
    """
    Grade the relevance of retrieved documents.
    """
    question = state["question"]
    candidate_sources = state.get("candidate_sources")
    if candidate_sources is not None:
        if retrieval_service is None:
            sources, score = grade_and_select_sources(candidate_sources, question)
        else:
            filtered = retrieval_service.canonicalize_and_filter(
                candidate_sources,
                question,
            )
            sources, score = retrieval_service.grade_and_rank(
                filtered,
                question,
            )
            sources = retrieval_service.assign_citations(sources)
        return {
            "sources": sources,
            "documents": [source["content"] for source in sources],
            "relevance_score": score,
        }

    documents = state.get("documents", [])
    return {"relevance_score": grade_documents(documents, question)}


def answer_generator_node(state: AgentState, generate_fn=None) -> dict:
    """
    Generate answer using the retrieved documents.
    """
    question = state["question"]
    sources = state.get("sources", state.get("documents", []))

    generator = generate_fn or generate_answer
    answer = generator(question, sources)

    return {"answer": answer}


def hallucination_checker_node(
    state: AgentState,
    retrieval_service=None,
    check_fn=None,
) -> dict:
    """
    Check if the answer is grounded in the documents.
    """
    answer = state["answer"]
    sources = state.get("sources", state.get("documents", []))

    service = retrieval_service or _default_retrieval_service()
    citation_validation = service.validate_citations(
        answer,
        sources,
        question=state.get("question", ""),
    )
    checker = check_fn or check_hallucination
    is_grounded = citation_validation.valid and checker(
        answer,
        sources,
        question=state.get("question", ""),
    )
    grounding_retry_count = state.get("grounding_retry_count", 0)
    if not is_grounded:
        grounding_retry_count += 1

    return {
        "is_grounded": is_grounded,
        "grounding_retry_count": grounding_retry_count,
    }


def finalize_answer_node(state: AgentState) -> dict:
    """
    Set the final answer to return to the user.
    """
    return {"final_answer": state["answer"]}


def give_up_node(state: AgentState) -> dict:
    """
    Return a message when the system cannot find relevant information.
    """
    return {"final_answer": "I could not find relevant information to answer your question."}
