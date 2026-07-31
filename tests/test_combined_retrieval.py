"""Tests for mixed-source grading and citation assignment."""

from unittest.mock import patch

from retriever.combined import grade_and_select_sources


def test_grade_and_select_assigns_type_specific_citations():
    sources = [
        {
            "citation_id": "",
            "source_type": "message",
            "source_id": "m1",
            "content": "I chose PostgreSQL.",
            "excerpt": "I chose PostgreSQL.",
            "distance": 0.2,
            "score": 0.0,
            "role": "user",
        },
        {
            "citation_id": "",
            "source_type": "document",
            "source_id": "d1",
            "content": "PostgreSQL is approved.",
            "excerpt": "PostgreSQL is approved.",
            "distance": 0.1,
            "score": 0.0,
            "filename": "adr.md",
        },
    ]

    with patch(
        "retriever.combined.grade_document",
        side_effect=[4, 5],
    ):
        selected, score = grade_and_select_sources(sources, "Which database?")

    assert [source["source_id"] for source in selected] == ["d1", "m1"]
    assert [source["citation_id"] for source in selected] == ["D1", "M1"]
    assert score == 4.5
