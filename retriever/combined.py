"""Combined retrieval and selection across documents and message memory."""

from agents.relevance_grader import grade_document
from config import MAX_CONTEXT_SOURCES, TOP_K_DOCS, TOP_K_MESSAGES
from memory.vectorstore import retrieve_message_sources
from retriever.models import RetrievedSource
from retriever.vectorstore import retrieve_document_sources


def retrieve_sources(
    query: str,
    exclude_message_id: str = "",
) -> list[RetrievedSource]:
    document_sources = retrieve_document_sources(query, n_results=TOP_K_DOCS)
    message_sources = retrieve_message_sources(
        query,
        n_results=TOP_K_MESSAGES,
        exclude_message_id=exclude_message_id or None,
    )
    return document_sources + message_sources


def grade_and_select_sources(
    sources: list[RetrievedSource],
    question: str,
    limit: int = MAX_CONTEXT_SOURCES,
) -> tuple[list[RetrievedSource], float]:
    if not sources:
        return [], 0.0

    graded = []
    for source in sources:
        scored_source = dict(source)
        scored_source["score"] = float(grade_document(source["content"], question))
        graded.append(scored_source)

    selected = sorted(
        graded,
        key=lambda source: (-source["score"], source["distance"]),
    )[:limit]
    assign_citations(selected)
    average_score = sum(source["score"] for source in selected) / len(selected)
    return selected, average_score


def assign_citations(sources: list[RetrievedSource]) -> None:
    counters = {"document": 0, "message": 0}
    prefixes = {"document": "D", "message": "M"}
    for source in sources:
        source_type = source["source_type"]
        counters[source_type] += 1
        source["citation_id"] = f"{prefixes[source_type]}{counters[source_type]}"
