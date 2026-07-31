"""Tests for durable message indexing and SQLite/Chroma reconciliation."""

from memory.indexing import IndexingCoordinator
from memory.store import ConversationStore


class FakeMessageIndex:
    def __init__(self, messages=None, fail_upserts=0, fail_deletes=0):
        self.messages = {
            message["id"]: dict(message)
            for message in (messages or [])
        }
        self.fail_upserts = fail_upserts
        self.fail_deletes = fail_deletes
        self.upsert_calls = []
        self.delete_calls = []

    def index(self, messages):
        self.upsert_calls.append([dict(message) for message in messages])
        if self.fail_upserts:
            self.fail_upserts -= 1
            raise RuntimeError("temporary embedding failure")
        self.messages.update({message["id"]: dict(message) for message in messages})

    def delete(self, message_ids):
        self.delete_calls.append(list(message_ids))
        if self.fail_deletes:
            self.fail_deletes -= 1
            raise RuntimeError("temporary Chroma failure")
        for message_id in message_ids:
            self.messages.pop(message_id, None)

    def ids(self):
        return set(self.messages)


def _completed_turn(store):
    conversation = store.create_conversation("Outbox test")
    user = store.add_message(
        conversation["id"],
        "user",
        "Remember PostgreSQL.",
        status="pending",
    )
    completed_user, assistant = store.complete_turn(
        user["id"],
        "I will remember that.",
    )
    return conversation, completed_user, assistant


def test_processes_upsert_and_delete_events(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    index = FakeMessageIndex()
    coordinator = IndexingCoordinator(store, index)
    conversation, user, assistant = _completed_turn(store)

    upsert = coordinator.process_outbox()

    assert upsert.to_dict() == {
        "operation": "outbox",
        "status": "ok",
        "examined": 1,
        "completed": 1,
        "failed": 0,
        "upserted": 2,
        "deleted": 0,
        "pending": 0,
        "errors": [],
    }
    assert index.ids() == {user["id"], assistant["id"]}

    store.delete_conversation(conversation["id"])
    deletion = coordinator.process_outbox()

    assert deletion.status == "ok"
    assert deletion.deleted == 2
    assert index.ids() == set()


def test_failed_event_remains_pending_and_retries(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    index = FakeMessageIndex(fail_upserts=1)
    coordinator = IndexingCoordinator(store, index)
    _completed_turn(store)
    event_id = store.pending_outbox()[0]["id"]

    first = coordinator.process_outbox()
    failed_event = store.outbox_event(event_id)

    assert first.status == "error"
    assert first.failed == 1
    assert first.pending == 1
    assert failed_event["status"] == "pending"
    assert failed_event["attempts"] == 1
    assert failed_event["last_error"] == "temporary embedding failure"

    second = coordinator.process_outbox()
    completed_event = store.outbox_event(event_id)

    assert second.status == "ok"
    assert second.completed == 1
    assert second.pending == 0
    assert completed_event["status"] == "completed"
    assert completed_event["attempts"] == 1
    assert completed_event["last_error"] is None


def test_reconcile_upserts_missing_and_deletes_orphans(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    conversation = store.create_conversation("Reconciliation test")
    canonical = store.add_message(
        conversation["id"],
        "user",
        "My preferred database is PostgreSQL.",
    )
    orphan = {
        "id": "orphan-message",
        "conversation_id": "deleted-conversation",
        "role": "assistant",
        "content": "Stale data.",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    index = FakeMessageIndex([orphan])

    summary = IndexingCoordinator(store, index).reconcile()

    assert summary.status == "ok"
    assert summary.upserted == 1
    assert summary.deleted == 1
    assert index.ids() == {canonical["id"]}
    assert index.delete_calls == [["orphan-message"]]


def test_reconcile_reports_partial_success(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    conversation = store.create_conversation("Partial reconciliation")
    store.add_message(conversation["id"], "user", "Canonical message.")
    orphan = {
        "id": "orphan-message",
        "conversation_id": "deleted-conversation",
        "role": "assistant",
        "content": "Stale data.",
        "status": "completed",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    index = FakeMessageIndex([orphan], fail_upserts=1)

    summary = IndexingCoordinator(store, index).reconcile()

    assert summary.status == "partial"
    assert summary.failed == 1
    assert summary.upserted == 0
    assert summary.deleted == 1
    assert index.ids() == set()


def test_startup_sync_returns_combined_structured_status(tmp_path):
    store = ConversationStore(str(tmp_path / "memory.db"))
    index = FakeMessageIndex()
    _completed_turn(store)

    result = IndexingCoordinator(store, index).startup_sync()

    assert result["status"] == "ok"
    assert result["outbox"]["completed"] == 1
    assert result["reconciliation"]["status"] == "ok"
