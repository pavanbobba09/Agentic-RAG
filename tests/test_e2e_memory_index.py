"""End-to-end SQLite, outbox, Chroma, API, and retrieval verification."""

import chromadb
import numpy as np
from fastapi.testclient import TestClient

from main import create_app
from memory.store import ConversationStore
from memory.vectorstore import MessageIndex
from retriever.service import RetrievalService
from retriever.vectorstore import DocumentIndex


def fake_embeddings(texts):
    vectors = []
    for text in texts:
        lowered = text.lower()
        vectors.append(
            [
                float("postgresql" in lowered),
                float("database" in lowered),
                float("preferred" in lowered),
                float(len(text) % 19) / 19,
            ]
        )
    return np.array(vectors)


class EchoGraph:
    def invoke(self, state):
        return {
            **state,
            "final_answer": "Turn stored for later retrieval.",
            "is_grounded": True,
            "retry_count": 1,
            "retrieval_attempt_count": 1,
            "relevance_score": 5.0,
            "sources": [],
        }


def test_real_chroma_memory_lifecycle_and_cross_conversation_retrieval(tmp_path):
    chroma_client = chromadb.EphemeralClient()
    message_collection = chroma_client.get_or_create_collection(
        "e2e-message-index"
    )
    document_collection = chroma_client.get_or_create_collection(
        "e2e-document-index"
    )
    message_index = MessageIndex(
        collection=message_collection,
        embedder=fake_embeddings,
    )
    store = ConversationStore(str(tmp_path / "e2e.db"))
    app = create_app(
        store=store,
        graph=EchoGraph(),
        message_index=message_index,
        reconcile_on_startup=False,
    )

    with TestClient(app) as client:
        first = client.post(
            "/ask",
            json={
                "question": (
                    "My preferred database for side projects is PostgreSQL."
                )
            },
        )
        second = client.post(
            "/ask",
            json={"question": "Start a separate conversation."},
        )

        assert first.status_code == 200
        assert second.status_code == 200
        assert first.json()["memory_index_status"] == "indexed"
        assert message_collection.count() == 4

        retrieval = RetrievalService(
            document_index=DocumentIndex(
                collection=document_collection,
                embedder=fake_embeddings,
            ),
            message_index=message_index,
            store=store,
            grader=lambda content, question: 5.0,
        ).retrieve(
            "preferred database PostgreSQL",
            "Which database did I say I prefer?",
        )

        assert any(
            source["source_type"] == "message"
            and source["role"] == "user"
            and "PostgreSQL" in source["content"]
            for source in retrieval.sources
        )

        deletion = client.delete(
            f"/conversations/{first.json()['conversation_id']}"
        )

        assert deletion.status_code == 204
        assert message_collection.count() == 2
        assert store.get_conversation(first.json()["conversation_id"]) is None
