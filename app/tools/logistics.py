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

"""China travel knowledge retrieval, booking summary, and cancellation tools."""

from __future__ import annotations

from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.observability.tracing import traced_span
from app.persistence.store import get_travel_store
from app.schemas.travel import (
    BookingSummaryResult,
    CancellationResult,
    CancelReservationInput,
    KnowledgeArticle,
    KnowledgeSearchResult,
    ToolErrorResponse,
)

_KNOWLEDGE_TOPICS: list[str] = [
    "visa transit 240 hour",
    "alipay wechat pay cashless payments",
    "high speed rail passport boarding",
    "esim roaming maps translation connectivity",
    "hotel foreign guest psb registration",
    "dining etiquette tipping allergy phrases",
    "emergency numbers safety health",
]


def _resolve_user_id(tool_context: ToolContext | None) -> str:
    if tool_context is None:
        return "local_traveler"
    session = getattr(tool_context, "session", None)
    user_id = getattr(session, "user_id", None) or tool_context.state.get(
        "user_id", "local_traveler"
    )
    return str(user_id)


def lookup_china_travel_knowledge(
    query: str,
    max_articles: int,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Query the persistent SQLite FTS5 China Travel Knowledge Base for logistics guidance.

    Retrieves verified synthetic travel reference articles covering visa-free
    transit, Alipay/WeChat Pay setup, high-speed rail station procedures, eSIMs
    and maps, PSB hotel registration, food allergy cards, and emergency numbers.

    Args:
        query: Natural-language search terms (e.g., 'Alipay WeChat Pay foreign card'
            or '240 hour visa free transit').
        max_articles: Maximum number of relevant articles to return (1 to 5).

    Returns:
        Dictionary matching KnowledgeSearchResult on success, or ToolErrorResponse
        listing indexed topics if no articles matched.
    """
    with traced_span(
        "tool.lookup_china_travel_knowledge",
        attributes={"knowledge.query": query[:120], "knowledge.limit": max_articles},
    ):
        cleaned_query = query.strip()
        if not cleaned_query:
            return ToolErrorResponse(
                error_code="EMPTY_KNOWLEDGE_QUERY",
                message="Search query cannot be empty.",
                recovery_suggestion="Provide a topic keyword such as 'visa', 'Alipay', 'rail', or 'eSIM'.",
                valid_options=_KNOWLEDGE_TOPICS,
            ).model_dump()

        bounded_limit = max(1, min(int(max_articles), 5))
        rows = get_travel_store().search_knowledge(cleaned_query, limit=bounded_limit)
        if not rows:
            return ToolErrorResponse(
                error_code="NO_KNOWLEDGE_ARTICLES_FOUND",
                message=f"No China travel knowledge articles matched query '{cleaned_query}'.",
                recovery_suggestion="Retry using broader keywords from the indexed topic list.",
                valid_options=_KNOWLEDGE_TOPICS,
            ).model_dump()

        articles = [KnowledgeArticle(**row) for row in rows]
        if tool_context is not None:
            tool_context.state["last_knowledge_topics"] = [a.topic for a in articles]

        return KnowledgeSearchResult(
            query=cleaned_query,
            total_matches=len(articles),
            articles=articles,
        ).model_dump()


def get_traveler_booking_summary(
    include_cancelled: bool,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Retrieve all persisted synthetic travel bookings belonging to the active traveler.

    Reads directly from the persistent SQLite booking store scoped to the current
    traveler's user_id so users can review their consolidated China trip across turns.

    Args:
        include_cancelled: Set True to include previously cancelled reservations,
            or False to show only active confirmed bookings.

    Returns:
        Dictionary matching BookingSummaryResult with count, total estimated USD,
        and itemized booking records.
    """
    user_id = _resolve_user_id(tool_context)
    with traced_span(
        "tool.get_traveler_booking_summary",
        attributes={"user.id": user_id, "include_cancelled": include_cancelled},
    ):
        bookings = get_travel_store().list_bookings(
            user_id=user_id, include_cancelled=include_cancelled
        )
        active_total = round(
            sum(
                float(b["total_usd"])
                for b in bookings
                if b.get("status") == "confirmed"
            ),
            2,
        )
        return BookingSummaryResult(
            booking_count=len(bookings),
            total_estimated_usd=active_total,
            bookings=bookings,
        ).model_dump()


def cancel_travel_reservation(
    confirmation_code: str,
    reason: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Cancel an existing synthetic travel reservation after explicit human confirmation.

    Enforces resource ownership (a traveler may only cancel their own bookings)
    and is gated by ADK Human-in-the-Loop confirmation (`require_confirmation=True`).

    Args:
        confirmation_code: Reservation confirmation code (e.g., 'CNFLT-A1B2C3').
        reason: Brief cancellation reason (e.g., 'schedule_change', 'traveler_requested').

    Returns:
        Dictionary matching CancellationResult on success, or ToolErrorResponse
        with recovery steps if the booking does not exist or is already cancelled.
    """
    user_id = _resolve_user_id(tool_context)
    with traced_span(
        "tool.cancel_travel_reservation",
        attributes={"travel.confirmation_code": confirmation_code},
    ):
        try:
            validated = CancelReservationInput(
                confirmation_code=confirmation_code.strip().upper(),
                reason=reason or "traveler_requested",
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_CANCELLATION_PARAMS",
                message=f"Cancellation parameters failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Call get_traveler_booking_summary first to retrieve the exact confirmation_code."
                ),
                valid_options=[],
            ).model_dump()

        outcome = get_travel_store().cancel_booking(
            user_id=user_id,
            confirmation_code=validated.confirmation_code,
            reason=validated.reason,
        )
        if outcome is None:
            existing = get_travel_store().list_bookings(user_id=user_id)
            return ToolErrorResponse(
                error_code="RESERVATION_NOT_FOUND",
                message=(
                    f"No reservation with confirmation code '{validated.confirmation_code}' "
                    "was found for the current traveler."
                ),
                recovery_suggestion=(
                    "Verify the confirmation code using get_traveler_booking_summary."
                ),
                valid_options=[str(b["confirmation_code"]) for b in existing],
            ).model_dump()

        if outcome["already_cancelled"]:
            return ToolErrorResponse(
                error_code="RESERVATION_ALREADY_CANCELLED",
                message=f"Reservation '{validated.confirmation_code}' is already cancelled.",
                recovery_suggestion="Inform the traveler that no further action is needed.",
                valid_options=[],
            ).model_dump()

        return CancellationResult(
            confirmation_code=str(outcome["confirmation_code"]),
            booking_type=str(outcome["booking_type"]),
            refund_amount_usd=float(outcome["total_usd"]),
            message=(
                f"Synthetic {outcome['booking_type']} reservation "
                f"{outcome['confirmation_code']} has been cancelled."
            ),
        ).model_dump()


lookup_china_travel_knowledge_tool = FunctionTool(func=lookup_china_travel_knowledge)
get_traveler_booking_summary_tool = FunctionTool(func=get_traveler_booking_summary)
cancel_travel_reservation_tool = FunctionTool(
    func=cancel_travel_reservation,
    require_confirmation=True,
)
