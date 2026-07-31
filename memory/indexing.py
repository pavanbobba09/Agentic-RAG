"""Reliable delivery and reconciliation for the conversation message index."""

from dataclasses import asdict, dataclass, field
from typing import Literal

IndexingStatus = Literal["ok", "partial", "error"]


@dataclass
class IndexingSummary:
    """Machine-readable result from an outbox or reconciliation pass."""

    operation: str
    status: IndexingStatus = "ok"
    examined: int = 0
    completed: int = 0
    failed: int = 0
    upserted: int = 0
    deleted: int = 0
    pending: int = 0
    errors: list[str] = field(default_factory=list)

    def record_error(self, context: str, error: Exception) -> None:
        self.failed += 1
        self.errors.append(f"{context}: {type(error).__name__}: {error}")
        self._refresh_status()

    def _refresh_status(self) -> None:
        if not self.errors:
            self.status = "ok"
        elif self.completed or self.upserted or self.deleted:
            self.status = "partial"
        else:
            self.status = "error"

    def to_dict(self) -> dict:
        return asdict(self)


class IndexingCoordinator:
    """Processes durable index work and repairs drift using injected dependencies."""

    def __init__(self, store, message_index):
        self.store = store
        self.message_index = message_index

    def process_outbox(self, limit: int = 100) -> IndexingSummary:
        """Deliver pending events, retaining failures so a later call can retry."""
        if limit < 1:
            raise ValueError("limit must be at least 1")

        events = self.store.pending_outbox(limit=limit)
        summary = IndexingSummary(operation="outbox", examined=len(events))

        for event in events:
            try:
                operation = event["operation"]
                payload = event["payload"]
                if operation == "upsert":
                    messages = payload["messages"]
                    self.message_index.index(messages)
                    summary.upserted += len(messages)
                elif operation == "delete":
                    message_ids = payload["message_ids"]
                    self.message_index.delete(message_ids)
                    summary.deleted += len(message_ids)
                else:
                    raise ValueError(f"Unsupported index operation: {operation}")

                self.store.mark_outbox_completed(event["id"])
                summary.completed += 1
            except Exception as error:  # noqa: BLE001 - injected index boundary
                # Marking the event failed leaves it pending for the next pass.
                self.store.mark_outbox_failed(event["id"], str(error))
                summary.record_error(f"event {event['id']}", error)

        summary.pending = len(self.store.pending_outbox(limit=limit))
        summary._refresh_status()
        return summary

    def reconcile(self) -> IndexingSummary:
        """Make the derived message index match completed SQLite messages."""
        summary = IndexingSummary(operation="reconcile")

        try:
            completed_messages = self.store.completed_messages()
            indexed_ids = self.message_index.ids()
        except Exception as error:  # noqa: BLE001 - injected persistence boundary
            summary.record_error("read canonical/index state", error)
            return summary

        canonical_by_id = {
            message["id"]: message
            for message in completed_messages
        }
        canonical_ids = set(canonical_by_id)
        missing_ids = canonical_ids - indexed_ids
        orphan_ids = indexed_ids - canonical_ids
        summary.examined = len(canonical_ids | indexed_ids)

        if missing_ids:
            # Preserve canonical creation order for deterministic batching/tests.
            missing_messages = [
                message
                for message in completed_messages
                if message["id"] in missing_ids
            ]
            try:
                self.message_index.index(missing_messages)
                summary.upserted = len(missing_messages)
                summary.completed += 1
            except Exception as error:  # noqa: BLE001 - injected index boundary
                summary.record_error("upsert missing messages", error)

        if orphan_ids:
            try:
                ordered_orphans = sorted(orphan_ids)
                self.message_index.delete(ordered_orphans)
                summary.deleted = len(ordered_orphans)
                summary.completed += 1
            except Exception as error:  # noqa: BLE001 - injected index boundary
                summary.record_error("delete orphan messages", error)

        summary.pending = len(self.store.pending_outbox(limit=100))
        summary._refresh_status()
        return summary

    def startup_sync(self, limit: int = 100) -> dict[str, dict]:
        """Replay durable work, then verify and repair the complete index."""
        outbox = self.process_outbox(limit=limit)
        reconciliation = self.reconcile()
        return {
            "status": self._combined_status(outbox, reconciliation),
            "outbox": outbox.to_dict(),
            "reconciliation": reconciliation.to_dict(),
        }

    @staticmethod
    def _combined_status(
        outbox: IndexingSummary,
        reconciliation: IndexingSummary,
    ) -> IndexingStatus:
        statuses = {outbox.status, reconciliation.status}
        if statuses == {"ok"}:
            return "ok"
        if statuses == {"error"}:
            return "error"
        return "partial"
