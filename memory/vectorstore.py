"""Chroma-backed semantic index for completed conversation messages."""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import chromadb

from config import CHROMA_PATH, TOP_K_MESSAGES
from retriever.embeddings import get_embeddings
from retriever.models import RetrievedSource


@lru_cache(maxsize=4)
def _persistent_message_collection(path=CHROMA_PATH):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection("messages")


def get_message_collection(chroma_client=None):
    if chroma_client is not None:
        return chroma_client.get_or_create_collection("messages")
    return _persistent_message_collection()


class MessageIndex:
    """Injectable semantic index for conversation messages."""

    def __init__(self, collection=None, embedder=get_embeddings):
        self._collection = collection
        self.embedder = embedder

    @property
    def collection(self):
        if self._collection is None:
            self._collection = get_message_collection()
        return self._collection

    def index(self, messages: list[dict]) -> None:
        index_messages(
            messages,
            collection=self.collection,
            embedder=self.embedder,
        )

    def delete(self, message_ids: list[str]) -> None:
        delete_messages(message_ids, collection=self.collection)

    def retrieve(
        self,
        query: str,
        n_results: int = TOP_K_MESSAGES,
        exclude_message_id: Optional[str] = None,
    ) -> list[RetrievedSource]:
        return retrieve_message_sources(
            query,
            n_results=n_results,
            exclude_message_id=exclude_message_id,
            collection=self.collection,
            embedder=self.embedder,
        )

    def ids(self) -> set[str]:
        return set(self.collection.get().get("ids", []))


def index_messages(
    messages: list[dict],
    collection=None,
    embedder=get_embeddings,
) -> None:
    completed = [
        message for message in messages if message.get("status") == "completed"
    ]
    if not completed:
        return

    target = collection or get_message_collection()
    contents = [message["content"] for message in completed]
    embeddings = embedder(contents)
    metadatas = [
        {
            "conversation_id": message["conversation_id"],
            "role": message["role"],
            "timestamp": message["created_at"],
            "status": message["status"],
        }
        for message in completed
    ]
    target.upsert(
        ids=[message["id"] for message in completed],
        documents=contents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )


def delete_messages(message_ids: list[str], collection=None) -> None:
    if not message_ids:
        return
    target = collection or get_message_collection()
    target.delete(ids=message_ids)


def retrieve_message_sources(
    query: str,
    n_results: int = TOP_K_MESSAGES,
    exclude_message_id: Optional[str] = None,
    collection=None,
    embedder=get_embeddings,
) -> list[RetrievedSource]:
    target = collection or get_message_collection()
    extra_result = 1 if exclude_message_id else 0
    result_count = min(n_results + extra_result, target.count())
    if result_count == 0:
        return []

    query_args = {
        "query_embeddings": [embedder([query])[0].tolist()],
        "n_results": result_count,
        "include": ["documents", "metadatas", "distances"],
    }
    results = target.query(**query_args)
    documents = results.get("documents", [[]])[0]
    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    sources = []
    for source_id, content, metadata, distance in zip(
        ids, documents, metadatas, distances
    ):
        if source_id == exclude_message_id:
            continue
        sources.append(
            {
                "citation_id": "",
                "source_type": "message",
                "source_id": source_id,
                "content": content,
                "excerpt": content[:240],
                "score": 0.0,
                "distance": float(distance),
                "role": metadata["role"],
                "conversation_id": metadata["conversation_id"],
                "timestamp": metadata["timestamp"],
            }
        )
    return sources[:n_results]


def rebuild_message_index(store, collection=None) -> None:
    target = collection or get_message_collection()
    existing = target.get().get("ids", [])
    if existing:
        target.delete(ids=existing)
    index_messages(store.completed_messages(), collection=target)


if __name__ == "__main__":
    from memory.store import ConversationStore

    rebuild_message_index(ConversationStore())
    print("Rebuilt the message vector index from completed SQLite messages")
