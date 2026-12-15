# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Persistent SQLite storage for synthetic bookings, FTS5 travel knowledge, and memory.

All SQL statements strictly use parameterized bindings (`?`) to prevent SQL injection.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.data.catalog import CHINA_TRAVEL_KNOWLEDGE_SEED


class TravelDataStore:
    """Thread-safe SQLite repository with FTS5 full-text search for China travel data."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        resolved = (
            Path(db_path) if db_path is not None else get_settings().sqlite_store_path
        )
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = resolved
        self._lock = threading.Lock()
        self._initialize_schema()
        self._seed_knowledge_base()

    @property
    def db_path(self) -> Path:
        """Return the resolved path to the SQLite database file."""
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _initialize_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS travel_bookings (
                    confirmation_code TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    booking_type TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    total_usd REAL NOT NULL,
                    traveler_name TEXT NOT NULL,
                    booking_date TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_bookings_user_status
                    ON travel_bookings (user_id, status);

                CREATE TABLE IF NOT EXISTS travel_knowledge (
                    article_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    tips_json TEXT NOT NULL,
                    last_verified TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS travel_knowledge_fts USING fts5(
                    article_id UNINDEXED,
                    topic,
                    title,
                    summary,
                    tips_text
                );

                CREATE TABLE IF NOT EXISTS traveler_memories (
                    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    summary_text TEXT NOT NULL,
                    extracted_preferences_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_user
                    ON traveler_memories (user_id, created_at DESC);
                """
            )

    def _seed_knowledge_base(self) -> None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM travel_knowledge"
            ).fetchone()
            if row and row["cnt"] > 0:
                return

            for article in CHINA_TRAVEL_KNOWLEDGE_SEED:
                tips_json = json.dumps(article["actionable_tips"], ensure_ascii=False)
                tips_text = " ".join(article["actionable_tips"])
                conn.execute(
                    """
                    INSERT OR REPLACE INTO travel_knowledge
                        (article_id, topic, title, summary, tips_json, last_verified)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        article["article_id"],
                        article["topic"],
                        article["title"],
                        article["summary"],
                        tips_json,
                        article["last_verified"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO travel_knowledge_fts
                        (article_id, topic, title, summary, tips_text)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        article["article_id"],
                        article["topic"],
                        article["title"],
                        article["summary"],
                        tips_text,
                    ),
                )

    def save_booking(
        self,
        *,
        confirmation_code: str,
        user_id: str,
        session_id: str,
        booking_type: str,
        item_id: str,
        summary: str,
        total_usd: float,
        traveler_name: str,
        booking_date: str,
        details: dict[str, Any],
    ) -> dict[str, Any]:
        """Persist a synthetic travel reservation using parameterized SQL."""
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO travel_bookings (
                    confirmation_code, user_id, session_id, booking_type,
                    item_id, summary, total_usd, traveler_name, booking_date,
                    status, details_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'confirmed', ?, ?, ?)
                """,
                (
                    confirmation_code,
                    user_id,
                    session_id,
                    booking_type,
                    item_id,
                    summary,
                    total_usd,
                    traveler_name,
                    booking_date,
                    json.dumps(details, ensure_ascii=False),
                    now,
                    now,
                ),
            )
        return {
            "confirmation_code": confirmation_code,
            "booking_type": booking_type,
            "summary": summary,
            "total_usd": total_usd,
            "status": "confirmed",
            "created_at": now,
        }

    def list_bookings(
        self, *, user_id: str, include_cancelled: bool = False
    ) -> list[dict[str, Any]]:
        """List reservations belonging strictly to the specified user_id."""
        with self._lock, self._connect() as conn:
            if include_cancelled:
                rows = conn.execute(
                    """
                    SELECT confirmation_code, booking_type, item_id, summary,
                           total_usd, traveler_name, booking_date, status,
                           details_json, created_at
                    FROM travel_bookings
                    WHERE user_id = ?
                    ORDER BY created_at ASC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT confirmation_code, booking_type, item_id, summary,
                           total_usd, traveler_name, booking_date, status,
                           details_json, created_at
                    FROM travel_bookings
                    WHERE user_id = ? AND status = 'confirmed'
                    ORDER BY created_at ASC
                    """,
                    (user_id,),
                ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "confirmation_code": row["confirmation_code"],
                    "booking_type": row["booking_type"],
                    "item_id": row["item_id"],
                    "summary": row["summary"],
                    "total_usd": row["total_usd"],
                    "traveler_name": row["traveler_name"],
                    "booking_date": row["booking_date"],
                    "status": row["status"],
                    "details": json.loads(row["details_json"]),
                    "created_at": row["created_at"],
                }
            )
        return results

    def cancel_booking(
        self, *, user_id: str, confirmation_code: str, reason: str
    ) -> dict[str, Any] | None:
        """Cancel a booking only if owned by user_id (enforces resource ownership)."""
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT confirmation_code, booking_type, total_usd, status, details_json
                FROM travel_bookings
                WHERE confirmation_code = ? AND user_id = ?
                """,
                (confirmation_code, user_id),
            ).fetchone()
            if row is None:
                return None

            if row["status"] == "cancelled":
                return {
                    "already_cancelled": True,
                    "confirmation_code": row["confirmation_code"],
                    "booking_type": row["booking_type"],
                    "total_usd": row["total_usd"],
                }

            details = json.loads(row["details_json"])
            details["cancellation_reason"] = reason
            conn.execute(
                """
                UPDATE travel_bookings
                SET status = 'cancelled', details_json = ?, updated_at = ?
                WHERE confirmation_code = ? AND user_id = ?
                """,
                (
                    json.dumps(details, ensure_ascii=False),
                    now,
                    confirmation_code,
                    user_id,
                ),
            )
            return {
                "already_cancelled": False,
                "confirmation_code": row["confirmation_code"],
                "booking_type": row["booking_type"],
                "total_usd": row["total_usd"],
            }

    def search_knowledge(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Query the persistent SQLite FTS5 China travel knowledge base."""
        sanitized_terms = [
            "".join(ch for ch in token if ch.isalnum())
            for token in query.strip().split()
        ]
        terms = [t for t in sanitized_terms if t]
        if not terms:
            return []

        fts_expr = " OR ".join(f'"{term}"*' for term in terms[:10])
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT k.article_id, k.topic, k.title, k.summary,
                       k.tips_json, k.last_verified
                FROM travel_knowledge_fts f
                JOIN travel_knowledge k ON k.article_id = f.article_id
                WHERE travel_knowledge_fts MATCH ?
                ORDER BY bm25(travel_knowledge_fts)
                LIMIT ?
                """,
                (fts_expr, max(1, min(limit, 10))),
            ).fetchall()

        return [
            {
                "article_id": row["article_id"],
                "topic": row["topic"],
                "title": row["title"],
                "summary": row["summary"],
                "actionable_tips": json.loads(row["tips_json"]),
                "last_verified": row["last_verified"],
            }
            for row in rows
        ]

    def save_memory_snapshot(
        self,
        *,
        user_id: str,
        session_id: str,
        summary_text: str,
        extracted_preferences: dict[str, Any],
    ) -> int:
        """Persist a PII-redacted long-term memory snapshot for cross-session recall."""
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO traveler_memories
                    (user_id, session_id, summary_text, extracted_preferences_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    session_id,
                    summary_text,
                    json.dumps(extracted_preferences, ensure_ascii=False),
                    now,
                ),
            )
            return int(cursor.lastrowid or 0)

    def get_recent_memories(
        self, *, user_id: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Fetch recent persisted memory snapshots for a specific traveler."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id, session_id, summary_text,
                       extracted_preferences_json, created_at
                FROM traveler_memories
                WHERE user_id = ?
                ORDER BY created_at DESC, memory_id DESC
                LIMIT ?
                """,
                (user_id, max(1, min(limit, 20))),
            ).fetchall()

        return [
            {
                "memory_id": row["memory_id"],
                "session_id": row["session_id"],
                "summary_text": row["summary_text"],
                "extracted_preferences": json.loads(row["extracted_preferences_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]


_default_store: TravelDataStore | None = None
_store_lock = threading.Lock()


def get_travel_store() -> TravelDataStore:
    """Return process-wide singleton TravelDataStore."""
    global _default_store
    with _store_lock:
        if _default_store is None:
            _default_store = TravelDataStore()
        return _default_store


def set_travel_store_for_tests(store: TravelDataStore | None) -> None:
    """Override the process-wide TravelDataStore in unit/integration tests."""
    global _default_store
    with _store_lock:
        _default_store = store
