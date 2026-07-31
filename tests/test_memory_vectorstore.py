"""Tests for message index metadata and deletion behavior."""

from unittest.mock import Mock

import numpy as np

from memory.vectorstore import delete_messages, index_messages


def test_index_messages_only_indexes_completed_messages():
    collection = Mock()
    messages = [
        {
            "id": "done",
            "conversation_id": "conversation",
            "role": "user",
            "content": "PostgreSQL is my choice.",
            "status": "completed",
            "created_at": "2026-01-01T00:00:00+00:00",
        },
        {
            "id": "pending",
            "conversation_id": "conversation",
            "role": "user",
            "content": "Do not index yet.",
            "status": "pending",
            "created_at": "2026-01-01T00:01:00+00:00",
        },
    ]

    index_messages(
        messages,
        collection=collection,
        embedder=lambda texts: np.array([[0.1, 0.2]]),
    )

    call = collection.upsert.call_args.kwargs
    assert call["ids"] == ["done"]
    assert call["metadatas"][0]["role"] == "user"
    assert call["metadatas"][0]["conversation_id"] == "conversation"


def test_delete_messages_is_noop_for_empty_list():
    collection = Mock()
    delete_messages([], collection=collection)
    collection.delete.assert_not_called()
