"""SQLite-backed canonical storage for conversations and messages."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from config import MESSAGE_DB_PATH

VALID_ROLES = {"user", "assistant"}
VALID_STATUSES = {"pending", "completed", "failed"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, db_path: str = MESSAGE_DB_PATH):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
                ON messages(conversation_id, created_at);

                CREATE INDEX IF NOT EXISTS idx_messages_status
                ON messages(status);

                CREATE TABLE IF NOT EXISTS index_outbox (
                    id TEXT PRIMARY KEY,
                    operation TEXT NOT NULL CHECK (operation IN ('upsert', 'delete')),
                    payload TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_index_outbox_status_created
                ON index_outbox(status, created_at);
                """
            )

    def create_conversation(self, title: Optional[str] = None) -> dict:
        conversation_id = str(uuid4())
        timestamp = utc_now()
        safe_title = (title or "New conversation").strip() or "New conversation"
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO conversations(id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (conversation_id, safe_title, timestamp, timestamp),
            )
        return self.get_conversation(conversation_id)

    def get_conversation(self, conversation_id: str) -> Optional[dict]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m
                  ON m.conversation_id = c.id AND m.status = 'completed'
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_conversation(
        self,
        conversation_id: str,
        enqueue_index: bool = True,
    ) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchall()
            message_ids = [row["id"] for row in rows]
            if enqueue_index and message_ids:
                self._enqueue_outbox(
                    connection,
                    "delete",
                    {"message_ids": message_ids},
                )
            connection.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
        return message_ids

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        status: str = "completed",
    ) -> dict:
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported message role: {role}")
        if status not in VALID_STATUSES:
            raise ValueError(f"Unsupported message status: {status}")
        if not content.strip():
            raise ValueError("Message content cannot be empty")
        if not self.get_conversation(conversation_id):
            raise KeyError(f"Conversation not found: {conversation_id}")

        message_id = str(uuid4())
        timestamp = utc_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages(id, conversation_id, role, content, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content.strip(), status, timestamp),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, conversation_id),
            )
        return self.get_message(message_id)

    def get_message(self, message_id: str) -> Optional[dict]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_message_status(self, message_id: str, status: str) -> dict:
        if status not in VALID_STATUSES:
            raise ValueError(f"Unsupported message status: {status}")
        with self._connect() as connection:
            connection.execute(
                "UPDATE messages SET status = ? WHERE id = ?",
                (status, message_id),
            )
        message = self.get_message(message_id)
        if not message:
            raise KeyError(f"Message not found: {message_id}")
        return message

    def complete_turn(
        self,
        user_message_id: str,
        assistant_content: str,
    ) -> tuple[dict, dict]:
        """Atomically complete a user turn and enqueue both index operations."""
        if not assistant_content.strip():
            raise ValueError("Assistant content cannot be empty")

        with self._connect() as connection:
            user_row = connection.execute(
                "SELECT * FROM messages WHERE id = ?",
                (user_message_id,),
            ).fetchone()
            if not user_row:
                raise KeyError(f"Message not found: {user_message_id}")
            if user_row["role"] != "user" or user_row["status"] != "pending":
                raise ValueError("Only a pending user message can complete a turn")

            timestamp = utc_now()
            assistant_id = str(uuid4())
            connection.execute(
                "UPDATE messages SET status = 'completed' WHERE id = ?",
                (user_message_id,),
            )
            connection.execute(
                """
                INSERT INTO messages(id, conversation_id, role, content, status, created_at)
                VALUES (?, ?, 'assistant', ?, 'completed', ?)
                """,
                (
                    assistant_id,
                    user_row["conversation_id"],
                    assistant_content.strip(),
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, user_row["conversation_id"]),
            )

            completed_user = dict(user_row)
            completed_user["status"] = "completed"
            assistant = {
                "id": assistant_id,
                "conversation_id": user_row["conversation_id"],
                "role": "assistant",
                "content": assistant_content.strip(),
                "status": "completed",
                "created_at": timestamp,
            }
            self._enqueue_outbox(
                connection,
                "upsert",
                {"messages": [completed_user, assistant]},
            )
        return completed_user, assistant

    def list_messages(
        self,
        conversation_id: str,
        completed_only: bool = False,
    ) -> list[dict]:
        query = "SELECT * FROM messages WHERE conversation_id = ?"
        params: list[str] = [conversation_id]
        if completed_only:
            query += " AND status = ?"
            params.append("completed")
        query += " ORDER BY created_at ASC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def recent_messages(self, conversation_id: str, limit: int) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM messages
                WHERE conversation_id = ? AND status = 'completed'
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def completed_messages(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM messages
                WHERE status = 'completed'
                ORDER BY created_at ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def pending_outbox(self, limit: int = 100) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM index_outbox
                WHERE status = 'pending'
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        events = []
        for row in rows:
            event = dict(row)
            event["payload"] = json.loads(event["payload"])
            events.append(event)
        return events

    def mark_outbox_completed(self, event_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE index_outbox
                SET status = 'completed', updated_at = ?, last_error = NULL
                WHERE id = ?
                """,
                (utc_now(), event_id),
            )

    def mark_outbox_failed(self, event_id: str, error: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE index_outbox
                SET attempts = attempts + 1, updated_at = ?, last_error = ?
                WHERE id = ?
                """,
                (utc_now(), error[:1000], event_id),
            )

    def outbox_event(self, event_id: str) -> Optional[dict]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM index_outbox WHERE id = ?",
                (event_id,),
            ).fetchone()
        if not row:
            return None
        event = dict(row)
        event["payload"] = json.loads(event["payload"])
        return event

    @staticmethod
    def _enqueue_outbox(connection, operation: str, payload: dict) -> str:
        event_id = str(uuid4())
        timestamp = utc_now()
        connection.execute(
            """
            INSERT INTO index_outbox(
                id, operation, payload, status, attempts, created_at, updated_at
            )
            VALUES (?, ?, ?, 'pending', 0, ?, ?)
            """,
            (event_id, operation, json.dumps(payload), timestamp, timestamp),
        )
        return event_id
