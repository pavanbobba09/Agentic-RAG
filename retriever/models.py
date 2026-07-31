"""Shared retrieval source types and formatting helpers."""

from typing import TypedDict


class RetrievedSource(TypedDict, total=False):
    citation_id: str
    source_type: str
    source_id: str
    content: str
    excerpt: str
    score: float
    distance: float
    role: str
    conversation_id: str
    timestamp: str
    filename: str


def public_source(source: RetrievedSource) -> dict:
    """Remove prompt-only content before returning a source through the API."""
    allowed_fields = {
        "citation_id",
        "source_type",
        "source_id",
        "excerpt",
        "score",
        "role",
        "conversation_id",
        "timestamp",
        "filename",
    }
    return {key: value for key, value in source.items() if key in allowed_fields}


def source_label(source: RetrievedSource) -> str:
    """Build the label shown to the generation and grounding agents."""
    citation = source.get("citation_id", "?")
    if source["source_type"] == "message":
        role = source.get("role", "unknown")
        timestamp = source.get("timestamp", "unknown time")
        return f"[{citation}] Prior {role} message ({timestamp})"

    filename = source.get("filename", "document")
    return f"[{citation}] Document ({filename})"
