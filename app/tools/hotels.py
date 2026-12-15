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

"""Hotel discovery and foreign-guest-verified booking tools for China travel."""

from __future__ import annotations

import secrets
from datetime import date
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.data.catalog import SYNTHETIC_HOTELS
from app.observability.tracing import traced_span
from app.persistence.store import get_travel_store
from app.schemas.travel import (
    SUPPORTED_CHINA_CITIES,
    BookingConfirmation,
    HotelOption,
    HotelSearchInput,
    HotelSearchResult,
    ReserveHotelInput,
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


def search_china_hotels(
    city: str,
    check_in_date: str,
    check_out_date: str,
    max_nightly_rate_usd: float,
    min_star_rating: int,
    require_foreign_guest_registration: bool,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic hotels in China with foreign-guest PSB registration filtering.

    Validates city, check-in/check-out date ordering, nightly budget, and star
    rating using Pydantic schemas. Computes total stay pricing across nights.

    Args:
        city: Target Chinese city (e.g., 'Beijing', 'Shanghai', 'Hangzhou', 'Chengdu').
        check_in_date: Check-in date in YYYY-MM-DD format.
        check_out_date: Check-out date in YYYY-MM-DD format (must be after check_in_date).
        max_nightly_rate_usd: Maximum nightly room rate in USD (e.g., 250.0).
        min_star_rating: Minimum star rating from 1 to 5 (e.g., 4).
        require_foreign_guest_registration: True to require hotels verified to register
            foreign passport holders with local PSB authorities.

    Returns:
        Dictionary matching HotelSearchResult on success, or ToolErrorResponse
        with actionable recovery instructions on invalid input or no matches.
    """
    with traced_span(
        "tool.search_china_hotels",
        attributes={"travel.city": city, "travel.min_stars": min_star_rating},
    ):
        try:
            validated = HotelSearchInput(
                city=city,
                check_in_date=check_in_date,
                check_out_date=check_out_date,
                max_nightly_rate_usd=max_nightly_rate_usd,
                min_star_rating=min_star_rating,
                require_foreign_guest_registration=require_foreign_guest_registration,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_HOTEL_SEARCH_PARAMS",
                message=f"Hotel search parameters failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Provide a supported Chinese city, valid YYYY-MM-DD check-in/out dates, "
                    "positive max_nightly_rate_usd, and min_star_rating between 1 and 5."
                ),
                valid_options=list(SUPPORTED_CHINA_CITIES),
            ).model_dump()

        nights = (
            date.fromisoformat(validated.check_out_date)
            - date.fromisoformat(validated.check_in_date)
        ).days
        if nights <= 0:
            return ToolErrorResponse(
                error_code="INVALID_STAY_DATE_RANGE",
                message=(
                    f"check_out_date ({validated.check_out_date}) must be strictly after "
                    f"check_in_date ({validated.check_in_date})."
                ),
                recovery_suggestion="Ask the traveler to confirm valid check-in and check-out dates.",
                valid_options=[
                    "Example: check_in_date='2026-10-18', check_out_date='2026-10-21'"
                ],
            ).model_dump()

        city_norm = validated.city.strip().lower()
        city_hotels = [h for h in SYNTHETIC_HOTELS if h["city"].lower() == city_norm]
        if not city_hotels:
            return ToolErrorResponse(
                error_code="UNSUPPORTED_HOTEL_CITY",
                message=f"City '{validated.city}' is not available in the synthetic China hotel catalog.",
                recovery_suggestion="Present the supported Chinese cities to the traveler.",
                valid_options=list(SUPPORTED_CHINA_CITIES),
            ).model_dump()

        matches: list[HotelOption] = []
        for hotel in city_hotels:
            if hotel["nightly_rate_usd"] > validated.max_nightly_rate_usd:
                continue
            if hotel["star_rating"] < validated.min_star_rating:
                continue
            if (
                validated.require_foreign_guest_registration
                and not hotel["foreign_guest_registration_supported"]
            ):
                continue
            matches.append(
                HotelOption(
                    hotel_id=hotel["hotel_id"],
                    name=hotel["name"],
                    city=hotel["city"],
                    district=hotel["district"],
                    star_rating=hotel["star_rating"],
                    nightly_rate_usd=float(hotel["nightly_rate_usd"]),
                    total_stay_usd=round(float(hotel["nightly_rate_usd"]) * nights, 2),
                    nights=nights,
                    foreign_guest_registration_supported=hotel[
                        "foreign_guest_registration_supported"
                    ],
                    nearest_metro_station=hotel["nearest_metro_station"],
                    english_front_desk=hotel["english_front_desk"],
                    amenities=list(hotel["amenities"]),
                    cancellation_policy=hotel["cancellation_policy"],
                )
            )

        if not matches:
            min_available = min(h["nightly_rate_usd"] for h in city_hotels)
            return ToolErrorResponse(
                error_code="NO_MATCHING_HOTELS",
                message=(
                    f"No hotels in {city_hotels[0]['city']} matched star_rating>={validated.min_star_rating} "
                    f"and nightly_rate<=${validated.max_nightly_rate_usd:.2f}."
                ),
                recovery_suggestion=(
                    f"Suggest increasing max_nightly_rate_usd to at least ${min_available:.2f} "
                    "or lowering min_star_rating."
                ),
                valid_options=[
                    f"{h['hotel_id']}: {h['name']} ({h['star_rating']}*, ${h['nightly_rate_usd']}/night)"
                    for h in city_hotels
                ],
            ).model_dump()

        if tool_context is not None:
            cities = list(tool_context.state.get("last_searched_cities", []))
            if matches[0].city not in cities:
                cities.append(matches[0].city)
            tool_context.state["last_searched_cities"] = cities

        return HotelSearchResult(
            city=matches[0].city,
            check_in_date=validated.check_in_date,
            check_out_date=validated.check_out_date,
            nights=nights,
            total_matches=len(matches),
            hotels=matches,
        ).model_dump()


def reserve_china_hotel_stay(
    hotel_id: str,
    check_in_date: str,
    check_out_date: str,
    guest_full_name: str,
    rooms: int,
    guests: int,
    special_requests: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Reserve a synthetic hotel stay in China after explicit human confirmation.

    High-stakes booking action gated by ADK Human-in-the-Loop confirmation
    (`require_confirmation=True`). Records the synthetic confirmation in the
    persistent SQLite travel database.

    Args:
        hotel_id: Exact hotel_id returned by search_china_hotels (e.g., 'HTL-HZ-001').
        check_in_date: Check-in date in YYYY-MM-DD format.
        check_out_date: Check-out date in YYYY-MM-DD format (after check_in_date).
        guest_full_name: Primary guest name for the reservation.
        rooms: Number of rooms to reserve (1 to 4).
        guests: Total number of guests (1 to 8).
        special_requests: Optional special requests (e.g., 'high floor, late check-in'; pass '' if none).

    Returns:
        Dictionary matching BookingConfirmation on success, or ToolErrorResponse
        with guided recovery steps on failure.
    """
    with traced_span(
        "tool.reserve_china_hotel_stay",
        attributes={"travel.hotel_id": hotel_id, "travel.rooms": rooms},
    ):
        try:
            validated = ReserveHotelInput(
                hotel_id=hotel_id,
                check_in_date=check_in_date,
                check_out_date=check_out_date,
                guest_full_name=guest_full_name,
                rooms=rooms,
                guests=guests,
                special_requests=special_requests,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_HOTEL_RESERVATION_PARAMS",
                message=f"Hotel reservation input failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Verify hotel_id, YYYY-MM-DD check-in/out dates, rooms (1-4), and guests (1-8)."
                ),
                valid_options=[h["hotel_id"] for h in SYNTHETIC_HOTELS],
            ).model_dump()

        nights = (
            date.fromisoformat(validated.check_out_date)
            - date.fromisoformat(validated.check_in_date)
        ).days
        if nights <= 0:
            return ToolErrorResponse(
                error_code="INVALID_STAY_DATE_RANGE",
                message="check_out_date must be strictly after check_in_date.",
                recovery_suggestion="Ask the traveler to adjust their check-out date.",
                valid_options=[],
            ).model_dump()

        hotel = next(
            (h for h in SYNTHETIC_HOTELS if h["hotel_id"] == validated.hotel_id),
            None,
        )
        if hotel is None:
            return ToolErrorResponse(
                error_code="UNKNOWN_HOTEL_ID",
                message=f"Hotel ID '{validated.hotel_id}' was not found.",
                recovery_suggestion="Run search_china_hotels first and choose a valid hotel_id.",
                valid_options=[h["hotel_id"] for h in SYNTHETIC_HOTELS],
            ).model_dump()

        total_usd = round(
            float(hotel["nightly_rate_usd"]) * nights * validated.rooms, 2
        )
        confirmation_code = f"CNHTL-{secrets.token_hex(3).upper()}"
        summary = (
            f"{hotel['name']} ({hotel['city']}, {hotel['district']}) — "
            f"{validated.check_in_date} to {validated.check_out_date} "
            f"({nights} nights, {validated.rooms} room(s), {validated.guests} guest(s))"
        )

        user_id, session_id = _resolve_context_ids(tool_context)
        get_travel_store().save_booking(
            confirmation_code=confirmation_code,
            user_id=user_id,
            session_id=session_id,
            booking_type="hotel",
            item_id=validated.hotel_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.guest_full_name,
            booking_date=validated.check_in_date,
            details={
                "hotel_name": hotel["name"],
                "city": hotel["city"],
                "check_in_date": validated.check_in_date,
                "check_out_date": validated.check_out_date,
                "nights": nights,
                "rooms": validated.rooms,
                "guests": validated.guests,
                "special_requests": validated.special_requests,
            },
        )

        confirmation = BookingConfirmation(
            confirmation_code=confirmation_code,
            booking_type="hotel",
            item_id=validated.hotel_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.guest_full_name,
            booking_date=validated.check_in_date,
            cancellation_policy=hotel["cancellation_policy"],
        )
        if tool_context is not None:
            tool_context.state["last_confirmation_code"] = confirmation_code
        return confirmation.model_dump()


search_china_hotels_tool = FunctionTool(func=search_china_hotels)
reserve_china_hotel_stay_tool = FunctionTool(
    func=reserve_china_hotel_stay,
    require_confirmation=True,
)
