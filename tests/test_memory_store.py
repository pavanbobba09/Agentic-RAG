"""Tests for canonical SQLite conversation storage."""

import pytest

from memory.store import ConversationStore


def test_conversation_and_message_lifecycle(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    conversation = store.create_conversation("Test chat")
    pending = store.add_message(
        conversation["id"],
        "user",
        "Remember that my database is PostgreSQL.",
        status="pending",
    )

    assert store.recent_messages(conversation["id"], 10) == []

    completed = store.set_message_status(pending["id"], "completed")
    assistant = store.add_message(
        conversation["id"],
        "assistant",
        "I will remember that.",
    )

    assert [item["id"] for item in store.recent_messages(conversation["id"], 10)] == [
        completed["id"],
        assistant["id"],
    ]
    assert store.list_conversations()[0]["message_count"] == 2

    deleted_ids = store.delete_conversation(conversation["id"])
    assert set(deleted_ids) == {completed["id"], assistant["id"]}
    assert store.get_conversation(conversation["id"]) is None


def test_message_validation_and_missing_conversation(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    conversation = store.create_conversation()

    with pytest.raises(ValueError):
        store.add_message(conversation["id"], "system", "invalid role")
    with pytest.raises(ValueError):
        store.add_message(conversation["id"], "user", " ")
    with pytest.raises(KeyError):
        store.add_message("missing", "user", "hello")
