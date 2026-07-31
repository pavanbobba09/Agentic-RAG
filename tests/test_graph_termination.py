"""End-to-end termination tests for the compiled agent graph."""

from unittest.mock import Mock

from graph.builder import build_graph
from retriever.service import RetrievalService


class FakeIndex:
    def __init__(self, sources):
        self.sources = sources
        self.retrieve = Mock(side_effect=self._retrieve)

    def _retrieve(self, query, n_results, **kwargs):
        return self.sources[:n_results]


def _initial_state() -> dict:
    return {
        "question": "What is the deployment region?",
        "conversation_id": "conversation-1",
        "current_message_id": "current-message",
        "recent_messages": [],
        "rewritten_query": "",
        "documents": [],
        "candidate_sources": [],
        "sources": [],
        "relevance_score": 0.0,
        "answer": "",
        "is_grounded": False,
        "retry_count": 0,
        "retrieval_retry_count": 0,
        "retrieval_attempt_count": 0,
        "grounding_retry_count": 0,
        "final_answer": "",
    }


def _document_source() -> dict:
    return {
        "citation_id": "",
        "source_type": "document",
        "source_id": "document-1",
        "content": "The deployment region is us-central1.",
        "excerpt": "The deployment region is us-central1.",
        "score": 0.0,
        "distance": 0.1,
        "filename": "deployment.md",
    }


def test_compiled_graph_stops_after_three_irrelevant_retrievals():
    source = _document_source()
    rewrite = Mock(side_effect=lambda question, history: f"{question} rewritten")
    document_index = FakeIndex([source])
    message_index = FakeIndex([])
    service = RetrievalService(
        document_index=document_index,
        message_index=message_index,
        grader=Mock(return_value=1.0),
    )
    generate = Mock(return_value="This must not be generated.")

    result = build_graph(
        retrieval_service=service,
        rewrite_fn=rewrite,
        generate_fn=generate,
    ).invoke(_initial_state())

    assert result["retrieval_retry_count"] == 3
    assert result["retry_count"] == 3
    assert result["retrieval_attempt_count"] == 3
    assert result["final_answer"].startswith("I could not find")
    assert rewrite.call_count == 3
    assert document_index.retrieve.call_count == 3
    assert service.grader.call_count == 3
    generate.assert_not_called()


def test_compiled_graph_stops_after_two_grounding_failures():
    source = _document_source()
    rewrite = Mock(return_value="deployment region")
    document_index = FakeIndex([source])
    service = RetrievalService(
        document_index=document_index,
        message_index=FakeIndex([]),
        grader=Mock(return_value=5.0),
    )
    generate = Mock(return_value="It is us-central1 [D1].")
    grounding_check = Mock(return_value=False)

    result = build_graph(
        retrieval_service=service,
        rewrite_fn=rewrite,
        generate_fn=generate,
        check_fn=grounding_check,
    ).invoke(_initial_state())

    assert result["retrieval_retry_count"] == 1
    assert result["retrieval_attempt_count"] == 2
    assert result["grounding_retry_count"] == 2
    assert result["final_answer"].startswith("I could not find")
    assert rewrite.call_count == 1
    assert document_index.retrieve.call_count == 2
    assert service.grader.call_count == 2
    assert generate.call_count == 2
    assert grounding_check.call_count == 2
