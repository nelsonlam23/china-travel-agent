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

"""Regional Chinese dining search and table reservation tools."""

from __future__ import annotations

import secrets
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.data.catalog import SYNTHETIC_RESTAURANTS
from app.observability.tracing import traced_span
from app.persistence.store import get_travel_store
from app.schemas.travel import (
    SUPPORTED_CHINA_CITIES,
    BookingConfirmation,
    BookRestaurantInput,
    RestaurantOption,
    RestaurantSearchInput,
    RestaurantSearchResult,
    ToolErrorResponse,
)


def _resolve_context_ids(tool_context: ToolContext | None) -> tuple[str, str]:
    if tool_context is None:
        return ("local_traveler", "local_session")
    session = getattr(tool_context, "session", None)
    user_id = getattr(session, "user_id", None) or str(
        tool_context.state.get("user_id", "local_traveler")
    )
    session_id = getattr(session, "id", None) or "local_session"
    return (str(user_id), str(session_id))


def search_china_restaurants(
    city: str,
    cuisine_style: str,
    dietary_requirement: str,
    max_price_per_person_usd: float,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic regional Chinese restaurants by city, cuisine, and dietary needs.

    Supports filtering for vegetarian, vegan, halal, nut_free, and gluten_free_friendly
    accommodations along with English menu availability and signature dishes.

    Args:
        city: Target Chinese city (e.g., 'Beijing', 'Chengdu', 'Shanghai', 'Xi'an').
        cuisine_style: Optional cuisine keyword (e.g., 'Sichuan', 'Roast Duck', 'Dim Sum';
            pass empty string '' to match all cuisines).
        dietary_requirement: Optional dietary filter (e.g., 'nut_free', 'vegetarian', 'halal';
            pass empty string '' if no restriction).
        max_price_per_person_usd: Maximum average spend per diner in USD (e.g., 60.0).

    Returns:
        Dictionary matching RestaurantSearchResult on success, or ToolErrorResponse
        with available options and recovery steps on failure.
    """
    with traced_span(
        "tool.search_china_restaurants",
        attributes={
            "travel.city": city,
            "travel.dietary_requirement": dietary_requirement,
        },
    ):
        try:
            validated = RestaurantSearchInput(
                city=city,
                cuisine_style=cuisine_style,
                dietary_requirement=dietary_requirement,
                max_price_per_person_usd=max_price_per_person_usd,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_RESTAURANT_SEARCH_PARAMS",
                message=f"Restaurant search failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Provide a valid Chinese city and positive max_price_per_person_usd."
                ),
                valid_options=list(SUPPORTED_CHINA_CITIES),
            ).model_dump()

        city_norm = validated.city.strip().lower()
        city_matches = [
            r for r in SYNTHETIC_RESTAURANTS if r["city"].lower() == city_norm
        ]
        if not city_matches:
            return ToolErrorResponse(
                error_code="UNSUPPORTED_DINING_CITY",
                message=f"No synthetic restaurants catalogued for city '{validated.city}'.",
                recovery_suggestion="Ask the traveler to pick one of the supported dining cities.",
                valid_options=sorted({r["city"] for r in SYNTHETIC_RESTAURANTS}),
            ).model_dump()

        cuisine_kw = validated.cuisine_style.strip().lower()
        dietary_kw = (
            validated.dietary_requirement.strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

        results: list[RestaurantOption] = []
        for rest in city_matches:
            if rest["avg_price_per_person_usd"] > validated.max_price_per_person_usd:
                continue
            if cuisine_kw and cuisine_kw not in rest["cuisine_style"].lower():
                continue
            if dietary_kw and not any(
                dietary_kw in tag.lower() for tag in rest["dietary_options"]
            ):
                continue
            results.append(
                RestaurantOption(
                    restaurant_id=rest["restaurant_id"],
                    name=rest["name"],
                    chinese_name=rest["chinese_name"],
                    city=rest["city"],
                    district=rest["district"],
                    cuisine_style=rest["cuisine_style"],
                    spice_level=rest["spice_level"],
                    avg_price_per_person_usd=float(rest["avg_price_per_person_usd"]),
                    dietary_options=list(rest["dietary_options"]),
                    signature_dishes=list(rest["signature_dishes"]),
                    english_menu_available=rest["english_menu_available"],
                )
            )

        if not results:
            return ToolErrorResponse(
                error_code="NO_MATCHING_RESTAURANTS",
                message=(
                    f"No restaurants in {city_matches[0]['city']} matched cuisine='{validated.cuisine_style}', "
                    f"dietary='{validated.dietary_requirement}', budget<=${validated.max_price_per_person_usd:.2f}."
                ),
                recovery_suggestion=(
                    "Relax cuisine_style (pass '') or raise max_price_per_person_usd, "
                    "and share the available options in that city."
                ),
                valid_options=[
                    f"{r['restaurant_id']}: {r['name']} ({r['cuisine_style']}, dietary={r['dietary_options']})"
                    for r in city_matches
                ],
            ).model_dump()

        if tool_context is not None and dietary_kw:
            tool_context.state["user:dietary_restrictions"] = dietary_kw

        return RestaurantSearchResult(
            city=results[0].city,
            total_matches=len(results),
            restaurants=results,
        ).model_dump()


def book_china_restaurant_table(
    restaurant_id: str,
    reservation_date: str,
    reservation_time: str,
    party_size: int,
    guest_full_name: str,
    dietary_notes: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Reserve a table at a synthetic Chinese restaurant after human confirmation.

    High-stakes booking action gated by ADK Human-in-the-Loop confirmation
    (`require_confirmation=True`). Stores estimated meal spend and allergy notes
    in the persistent SQLite booking table.

    Args:
        restaurant_id: Exact restaurant_id from search_china_restaurants (e.g., 'RST-CD-001').
        reservation_date: Dining date in YYYY-MM-DD format.
        reservation_time: 24-hour local time in HH:MM format (e.g., '19:00').
        party_size: Number of diners (1 to 12).
        guest_full_name: Name under which to hold the reservation.
        dietary_notes: Allergy or spice-level notes (e.g., 'strict nut allergy, mild spice'; pass '' if none).

    Returns:
        Dictionary matching BookingConfirmation on success, or ToolErrorResponse
        with recovery suggestions on validation or lookup failure.
    """
    with traced_span(
        "tool.book_china_restaurant_table",
        attributes={
            "travel.restaurant_id": restaurant_id,
            "travel.party_size": party_size,
        },
    ):
        try:
            validated = BookRestaurantInput(
                restaurant_id=restaurant_id,
                reservation_date=reservation_date,
                reservation_time=reservation_time,
                party_size=party_size,
                guest_full_name=guest_full_name,
                dietary_notes=dietary_notes,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_RESTAURANT_BOOKING_PARAMS",
                message=f"Restaurant booking input failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Ensure restaurant_id is valid, reservation_date is YYYY-MM-DD, "
                    "reservation_time is 24-hour HH:MM (e.g., '19:00'), and party_size is 1-12."
                ),
                valid_options=[r["restaurant_id"] for r in SYNTHETIC_RESTAURANTS],
            ).model_dump()

        rest = next(
            (
                r
                for r in SYNTHETIC_RESTAURANTS
                if r["restaurant_id"] == validated.restaurant_id
            ),
            None,
        )
        if rest is None:
            return ToolErrorResponse(
                error_code="UNKNOWN_RESTAURANT_ID",
                message=f"Restaurant ID '{validated.restaurant_id}' does not exist.",
                recovery_suggestion="Call search_china_restaurants first and select a returned restaurant_id.",
                valid_options=[r["restaurant_id"] for r in SYNTHETIC_RESTAURANTS],
            ).model_dump()

        estimated_total_usd = round(
            float(rest["avg_price_per_person_usd"]) * validated.party_size, 2
        )
        confirmation_code = f"CNDINE-{secrets.token_hex(3).upper()}"
        summary = (
            f"{rest['name']} ({rest['chinese_name']}, {rest['city']}) — "
            f"Table for {validated.party_size} on {validated.reservation_date} at "
            f"{validated.reservation_time}"
        )

        user_id, session_id = _resolve_context_ids(tool_context)
        get_travel_store().save_booking(
            confirmation_code=confirmation_code,
            user_id=user_id,
            session_id=session_id,
            booking_type="restaurant",
            item_id=validated.restaurant_id,
            summary=summary,
            total_usd=estimated_total_usd,
            traveler_name=validated.guest_full_name,
            booking_date=validated.reservation_date,
            details={
                "restaurant_name": rest["name"],
                "chinese_name": rest["chinese_name"],
                "city": rest["city"],
                "reservation_time": validated.reservation_time,
                "party_size": validated.party_size,
                "dietary_notes": validated.dietary_notes,
            },
        )

        confirmation = BookingConfirmation(
            confirmation_code=confirmation_code,
            booking_type="restaurant",
            item_id=validated.restaurant_id,
            summary=summary,
            total_usd=estimated_total_usd,
            traveler_name=validated.guest_full_name,
            booking_date=validated.reservation_date,
            cancellation_policy="Free cancellation up to 2 hours before seating time.",
        )
        if tool_context is not None:
            tool_context.state["last_confirmation_code"] = confirmation_code
        return confirmation.model_dump()


search_china_restaurants_tool = FunctionTool(func=search_china_restaurants)
book_china_restaurant_table_tool = FunctionTool(
    func=book_china_restaurant_table,
    require_confirmation=True,
)
