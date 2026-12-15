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

"""Non-blocking asynchronous memory consolidation with PII scrubbing.

Memory extraction and persistence to ADK MemoryService / Vertex AI Memory Bank
and the persistent SQLite preference store run inside background asyncio tasks
so end-user response latency is never blocked.
"""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.genai import types as genai_types

from app.observability.logging_config import get_structured_logger
from app.observability.pii_redaction import PiiRedactionService, get_pii_redactor
from app.observability.tracing import traced_span
from app.persistence.store import TravelDataStore, get_travel_store

logger = get_structured_logger("memory.async_consolidator")

_PREFERENCE_STATE_KEYS: tuple[str, ...] = (
    "user:preferred_cabin",
    "user:preferred_cities",
    "user:dietary_restrictions",
    "user:budget_tier",
    "user:preferred_rail_class",
    "last_searched_cities",
    "active_trip_summary",
)


class AsyncMemoryConsolidator:
    """Schedules non-blocking background memory generation after agent turns."""

    def __init__(
        self,
        *,
        redactor: PiiRedactionService | None = None,
        store: TravelDataStore | None = None,
    ) -> None:
        self._redactor = redactor or get_pii_redactor()
        self._store = store
        self._pending_tasks: set[asyncio.Task[None]] = set()

    @property
    def pending_task_count(self) -> int:
        """Number of background memory tasks currently in flight."""
        return len(self._pending_tasks)

    def _get_store(self) -> TravelDataStore:
        return self._store or get_travel_store()

    def _extract_sanitized_preferences(
        self, state: dict[str, Any]
    ) -> tuple[str, dict[str, Any]]:
        """Extract traveler preferences from session state with strict PII redaction."""
        extracted: dict[str, Any] = {}
        for key in _PREFERENCE_STATE_KEYS:
            if key in state and state[key] not in (None, "", [], {}):
                extracted[key] = self._redactor.redact_value(state[key], key_hint=key)

        summary_parts = [f"{k}={v}" for k, v in extracted.items() if v is not None]
        summary_text = (
            "Traveler preferences snapshot: " + "; ".join(summary_parts)
            if summary_parts
            else "Traveler completed an active China travel planning turn."
        )
        return self._redactor.redact_text(summary_text), extracted

    async def _consolidate_worker(
        self,
        *,
        user_id: str,
        session_id: str,
        state_snapshot: dict[str, Any],
        add_session_fn: Any | None,
    ) -> None:
        """Background coroutine persisting PII-redacted memory snapshots."""
        with traced_span(
            "memory.async_consolidate",
            attributes={"user.id": user_id, "session.id": session_id},
        ):
            summary_text, preferences = self._extract_sanitized_preferences(
                state_snapshot
            )
            logger.info(
                "memory_consolidation_intent",
                message="Starting asynchronous background memory consolidation.",
                user_id=user_id,
                session_id=session_id,
                preference_keys=list(preferences.keys()),
            )
            try:
                memory_id = await asyncio.to_thread(
                    self._get_store().save_memory_snapshot,
                    user_id=user_id,
                    session_id=session_id,
                    summary_text=summary_text,
                    extracted_preferences=preferences,
                )

                adk_memory_synced = False
                if add_session_fn is not None:
                    try:
                        await add_session_fn()
                        adk_memory_synced = True
                    except ValueError:
                        # Runner may run without an attached MemoryService in minimal tests.
                        adk_memory_synced = False

                logger.info(
                    "memory_consolidation_outcome",
                    message="Completed asynchronous background memory consolidation.",
                    user_id=user_id,
                    session_id=session_id,
                    memory_id=memory_id,
                    adk_memory_synced=adk_memory_synced,
                    intent_outcome_match=True,
                )
            except Exception as exc:
                logger.error(
                    "memory_consolidation_error",
                    message="Asynchronous memory consolidation failed.",
                    user_id=user_id,
                    session_id=session_id,
                    error_type=type(exc).__name__,
                    intent_outcome_match=False,
                )

    def schedule_consolidation(
        self,
        *,
        user_id: str,
        session_id: str,
        state_snapshot: dict[str, Any],
        add_session_fn: Any | None = None,
    ) -> asyncio.Task[None]:
        """Spawn a non-blocking background task to consolidate session memories."""
        task = asyncio.create_task(
            self._consolidate_worker(
                user_id=user_id,
                session_id=session_id,
                state_snapshot=dict(state_snapshot),
                add_session_fn=add_session_fn,
            ),
            name=f"memory-consolidate-{session_id}",
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def after_agent_callback(
        self, callback_context: CallbackContext
    ) -> genai_types.Content | None:
        """ADK after_agent_callback scheduling background memory consolidation."""
        session = callback_context.session
        user_id = getattr(session, "user_id", "anonymous_traveler")
        session_id = getattr(session, "id", "default_session")
        raw_state: Any = callback_context.state
        state_dict: dict[str, Any] = (
            raw_state.to_dict() if hasattr(raw_state, "to_dict") else dict(raw_state)
        )

        self.schedule_consolidation(
            user_id=user_id,
            session_id=session_id,
            state_snapshot=state_dict,
            add_session_fn=callback_context.add_session_to_memory,
        )
        return None

    async def drain(self, timeout_seconds: float = 5.0) -> None:
        """Await all in-flight background memory tasks (for graceful shutdown/tests)."""
        if not self._pending_tasks:
            return
        await asyncio.wait_for(
            asyncio.gather(*list(self._pending_tasks), return_exceptions=True),
            timeout=timeout_seconds,
        )


async_memory_consolidator = AsyncMemoryConsolidator()
