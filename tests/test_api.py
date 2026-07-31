"""FastAPI compatibility tests for conversational requests."""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from main import create_app
from memory.store import ConversationStore


class FakeGraph:
    def invoke(self, state):
        return {
            **state,
            "final_answer": "You chose PostgreSQL [M1].",
            "is_grounded": True,
            "retry_count": 1,
            "relevance_score": 5.0,
            "sources": [
                {
                    "citation_id": "M1",
                    "source_type": "message",
                    "source_id": "source-message",
                    "content": "I chose PostgreSQL.",
                    "excerpt": "I chose PostgreSQL.",
                    "score": 5.0,
                    "distance": 0.1,
                    "role": "user",
                    "conversation_id": "older-conversation",
                    "timestamp": "2026-01-01T00:00:00+00:00",
                }
            ],
        }


def _client(tmp_path, graph=None, message_index=None):
    message_index = message_index or Mock()
    message_index.ids.return_value = set()
    store = ConversationStore(str(tmp_path / "api.db"))
    app = create_app(
        store=store,
        graph=graph,
        message_index=message_index,
        reconcile_on_startup=False,
    )
    return TestClient(app), store


def test_question_only_request_creates_conversation(tmp_path):
    client, _ = _client(tmp_path, FakeGraph())

    response = client.post("/ask", json={"question": "Which database?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["conversation_id"]
    assert payload["sources"][0]["citation_id"] == "M1"
    messages = client.get(
        f"/conversations/{payload['conversation_id']}/messages"
    ).json()
    assert [message["status"] for message in messages] == [
        "completed",
        "completed",
    ]


def test_missing_conversation_returns_404(tmp_path):
    client, _ = _client(tmp_path, FakeGraph())
    response = client.post(
        "/ask",
        json={"question": "Hello", "conversation_id": "missing"},
    )
    assert response.status_code == 404


def test_conversation_crud_and_delete_uses_outbox(tmp_path):
    message_index = Mock()
    message_index.ids.return_value = set()
    client, store = _client(tmp_path, FakeGraph(), message_index)
    conversation = client.post(
        "/conversations",
        json={"title": "Architecture"},
    ).json()

    answer = client.post(
        "/ask",
        json={
            "question": "Which database?",
            "conversation_id": conversation["id"],
        },
    )
    assert answer.status_code == 200
    assert len(client.get("/conversations").json()) == 1
    assert len(
        client.get(
            f"/conversations/{conversation['id']}/messages"
        ).json()
    ) == 2

    deletion = client.delete(f"/conversations/{conversation['id']}")

    assert deletion.status_code == 204
    assert store.get_conversation(conversation["id"]) is None
    assert message_index.delete.called


def test_index_failure_returns_pending_status_and_retriable_outbox(tmp_path):
    message_index = Mock()
    message_index.ids.return_value = set()
    message_index.index.side_effect = RuntimeError("index unavailable")
    client, store = _client(tmp_path, FakeGraph(), message_index)

    response = client.post("/ask", json={"question": "Which database?"})

    assert response.status_code == 200
    assert response.json()["memory_index_status"] == "pending"
    assert len(store.pending_outbox()) == 1
    assert store.pending_outbox()[0]["attempts"] == 1


def test_failed_automatic_request_is_sanitized_and_cleaned_up(tmp_path):
    graph = Mock()
    graph.invoke.side_effect = RuntimeError("internal-marker")
    client, store = _client(tmp_path, graph)

    response = client.post("/ask", json={"question": "Trigger failure"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Error processing question"
    assert "internal-marker" not in response.text
    assert store.list_conversations() == []


def test_ask_simple_remains_document_only_and_compatible(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "graph.simple_workflow.simple_rag_workflow",
        lambda question: "Simple document answer [D1].",
    )
    client, _ = _client(tmp_path, FakeGraph())

    response = client.post(
        "/ask-simple",
        json={"question": "Document question"},
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == ""
    assert response.json()["memory_index_status"] == "not_applicable"


def test_app_factory_runs_injected_startup_reconciliation(tmp_path):
    store = ConversationStore(str(tmp_path / "startup.db"))
    message_index = Mock()
    coordinator = Mock()
    app = create_app(
        store=store,
        graph=FakeGraph(),
        message_index=message_index,
        indexing=coordinator,
    )

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    coordinator.startup_sync.assert_called_once_with()
