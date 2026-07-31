"""
Tests for graph node functions.
"""

from unittest.mock import patch


def test_query_rewriter_node_increments_retry_count(sample_state):
    """
    Test that query rewriter node increments retry count.
    """
    with patch("graph.nodes.rewrite_query", return_value="rewritten query"):
        from graph.nodes import query_rewriter_node

        result = query_rewriter_node(sample_state)

        assert "retry_count" in result
        assert result["retry_count"] == sample_state["retry_count"] + 1


def test_retriever_node_returns_documents(sample_state):
    """
    Test that retriever node returns documents.
    """
    mock_sources = [
        {
            "citation_id": "",
            "source_type": "document",
            "source_id": "doc1",
            "content": "doc1",
            "excerpt": "doc1",
            "score": 0.0,
            "distance": 0.1,
        }
    ]

    with patch("graph.nodes.retrieve_sources", return_value=mock_sources):
        from graph.nodes import retriever_node

        result = retriever_node(sample_state)

        assert "documents" in result
        assert result["documents"] == ["doc1"]
        assert result["candidate_sources"] == mock_sources


def test_relevance_grader_node_returns_score(sample_state):
    """
    Test that relevance grader node returns a score.
    """
    with patch("graph.nodes.grade_documents", return_value=4.5):
        from graph.nodes import relevance_grader_node

        result = relevance_grader_node(sample_state)

        assert "relevance_score" in result
        assert result["relevance_score"] == 4.5


def test_answer_generator_node_returns_answer(sample_state):
    """
    Test that answer generator node returns an answer.
    """
    with patch("graph.nodes.generate_answer", return_value="This is the answer"):
        from graph.nodes import answer_generator_node

        result = answer_generator_node(sample_state)

        assert "answer" in result
        assert result["answer"] == "This is the answer"


def test_hallucination_checker_node_returns_boolean(sample_state):
    """
    Test that hallucination checker node returns a boolean.
    """
    cited_state = {
        **sample_state,
        "answer": "Life has different meanings [D1].",
        "sources": [
            {
                "citation_id": "D1",
                "source_type": "document",
                "source_id": "doc-1",
                "content": "Life has different meanings.",
                "excerpt": "Life has different meanings.",
                "score": 5.0,
                "distance": 0.1,
                "filename": "life.md",
            }
        ],
    }
    with patch("graph.nodes.check_hallucination", return_value=True):
        from graph.nodes import hallucination_checker_node

        result = hallucination_checker_node(cited_state)

        assert "is_grounded" in result
        assert result["is_grounded"] is True


def test_finalize_answer_node_sets_final_answer(sample_state):
    """
    Test that finalize answer node sets the final answer.
    """
    from graph.nodes import finalize_answer_node

    result = finalize_answer_node(sample_state)

    assert "final_answer" in result
    assert result["final_answer"] == sample_state["answer"]


def test_give_up_node_returns_failure_message(sample_state):
    """
    Test that give up node returns an appropriate message.
    """
    from graph.nodes import give_up_node

    result = give_up_node(sample_state)

    assert "final_answer" in result
    assert "could not find" in result["final_answer"].lower()
