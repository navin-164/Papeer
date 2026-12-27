"""Persistent SQLite store for multi-session histories and per-session PDFs."""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Stores sessions, messages, attachments, and PDF manifests until explicitly deleted."""

    def __init__(self, db_path: Path, data_dir: Path) -> None:
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'chat',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session_documents (
                    doc_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    source_type TEXT NOT NULL,
                    source_ref TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    stored_path TEXT,
                    summary TEXT,
                    added_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS message_attachments (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    message_index INTEGER NOT NULL,
                    attachments_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, message_index)
                );
                """
            )

    def create_session(self, title: str | None = None) -> dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        now = _utc_now()
        label = (title or f"Session {now[:10]}").strip()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, label, now, now),
            )
        (self.session_dir(sid) / "pdfs").mkdir(parents=True, exist_ok=True)
        return self.get_session(sid)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, title, created_at, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            raise KeyError(f"Unknown session_id: {session_id}")
        return dict(row)

    def rename_session(self, session_id: str, title: str) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                (title.strip(), now, session_id),
            )

    def delete_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        shutil.rmtree(self.session_dir(session_id), ignore_errors=True)

    def session_dir(self, session_id: str) -> Path:
        return self.data_dir / session_id

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        mode: str = "chat",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, mode, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, mode, json.dumps(metadata or {}), now),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, mode, metadata_json, created_at
                FROM messages WHERE session_id = ? ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            out.append(item)
        return out

    def register_document(
        self,
        session_id: str,
        source_type: str,
        source_ref: str,
        filename: str,
        stored_path: str | None = None,
    ) -> str:
        doc_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO session_documents
                    (doc_id, session_id, source_type, source_ref, filename, stored_path, added_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, session_id, source_type, source_ref, filename, stored_path, now),
            )
            conn.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))
        return doc_id

    def set_document_summary(self, doc_id: str, summary: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE session_documents SET summary = ? WHERE doc_id = ?", (summary, doc_id))

    def list_documents(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT doc_id, source_type, source_ref, filename, stored_path, summary, added_at
                FROM session_documents WHERE session_id = ? ORDER BY added_at DESC
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_message_attachments(
        self,
        session_id: str,
        message_index: int,
        attachments: list[dict[str, Any]],
    ) -> None:
        now = _utc_now()
        payload = json.dumps(attachments or [], ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO message_attachments (session_id, message_index, attachments_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id, message_index) DO UPDATE SET
                    attachments_json = excluded.attachments_json,
                    updated_at = excluded.updated_at
                """,
                (session_id, int(message_index), payload, now),
            )

    def get_session_attachments(self, session_id: str) -> dict[int, list[dict[str, Any]]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT message_index, attachments_json
                FROM message_attachments
                WHERE session_id = ?
                ORDER BY message_index ASC
                """,
                (session_id,),
            ).fetchall()

        out: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            msg_idx = int(row["message_index"])
            raw_json = row["attachments_json"]
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, list):
                    out[msg_idx] = parsed
            except Exception:
                continue
        return out