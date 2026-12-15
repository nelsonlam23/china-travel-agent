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

"""Flight and China Railway High-Speed (CRH / 高铁) search and booking tools."""

from __future__ import annotations

import secrets
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.data.catalog import SYNTHETIC_FLIGHTS, SYNTHETIC_RAIL_ROUTES
from app.observability.tracing import traced_span
from app.persistence.store import get_travel_store
from app.schemas.travel import (
    SUPPORTED_AIRPORTS,
    SUPPORTED_CHINA_CITIES,
    BookFlightInput,
    BookingConfirmation,
    BookRailInput,
    FlightOption,
    FlightSearchInput,
    FlightSearchResult,
    RailOption,
    RailSearchInput,
    RailSearchResult,
    ToolErrorResponse,
)
from app.security.secrets import resolve_travel_partner_api_key


def _resolve_context_ids(tool_context: ToolContext | None) -> tuple[str, str]:
    """Extract user_id and session_id from ADK ToolContext with safe defaults."""
    if tool_context is None:
        return ("local_traveler", "local_session")
    session = getattr(tool_context, "session", None)
    user_id = getattr(session, "user_id", None) or str(
        tool_context.state.get("user_id", "local_traveler")
    )
    session_id = getattr(session, "id", None) or "local_session"
    return (str(user_id), str(session_id))


def search_china_flights(
    origin_iata: str,
    destination_iata: str,
    departure_date: str,
    cabin_class: str,
    max_price_usd: float,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic international or domestic flights to and within China.

    Validates airport IATA codes, ISO departure dates, cabin class, and budget
    using strict Pydantic schemas. Returns structured recovery guidance instead
    of raising errors when parameters are invalid or no direct routes match.

    Args:
        origin_iata: 3-letter departure airport IATA code (e.g., 'SFO', 'PEK', 'PVG').
        destination_iata: 3-letter arrival airport IATA code (e.g., 'PEK', 'SHA', 'XIY').
        departure_date: Departure date in strict YYYY-MM-DD format (e.g., '2026-10-12').
        cabin_class: Cabin tier — must be 'economy', 'premium_economy', or 'business'.
        max_price_usd: Maximum acceptable per-passenger price in USD (e.g., 1500.0).

    Returns:
        Dictionary matching FlightSearchResult on success, or ToolErrorResponse
        with error_code, recovery_suggestion, and valid_options on failure.
    """
    with traced_span(
        "tool.search_china_flights",
        attributes={
            "travel.origin_iata": origin_iata,
            "travel.destination_iata": destination_iata,
            "travel.cabin_class": cabin_class,
        },
    ):
        try:
            validated = FlightSearchInput(
                origin_iata=origin_iata,
                destination_iata=destination_iata,
                departure_date=departure_date,
                cabin_class=cabin_class,  # type: ignore[arg-type]
                max_price_usd=max_price_usd,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_FLIGHT_SEARCH_PARAMS",
                message=f"Flight search parameters failed schema validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Verify 3-letter IATA airport codes, YYYY-MM-DD departure_date, "
                    "cabin_class in ['economy', 'premium_economy', 'business'], and positive max_price_usd."
                ),
                valid_options=sorted(SUPPORTED_AIRPORTS.keys()),
            ).model_dump()

        if validated.origin_iata not in SUPPORTED_AIRPORTS:
            return ToolErrorResponse(
                error_code="UNSUPPORTED_ORIGIN_AIRPORT",
                message=f"Airport code '{validated.origin_iata}' is not in the synthetic China travel network.",
                recovery_suggestion="Ask the traveler to pick one of the supported origin IATA codes.",
                valid_options=[
                    f"{k} ({v})" for k, v in sorted(SUPPORTED_AIRPORTS.items())
                ],
            ).model_dump()

        if validated.destination_iata not in SUPPORTED_AIRPORTS:
            return ToolErrorResponse(
                error_code="UNSUPPORTED_DESTINATION_AIRPORT",
                message=f"Airport code '{validated.destination_iata}' is not in the synthetic China travel network.",
                recovery_suggestion="Ask the traveler to pick one of the supported destination IATA codes.",
                valid_options=[
                    f"{k} ({v})" for k, v in sorted(SUPPORTED_AIRPORTS.items())
                ],
            ).model_dump()

        if validated.origin_iata == validated.destination_iata:
            return ToolErrorResponse(
                error_code="SAME_ORIGIN_AND_DESTINATION",
                message="Origin and destination airport codes cannot be identical.",
                recovery_suggestion="Clarify the traveler's intended destination airport.",
                valid_options=sorted(SUPPORTED_AIRPORTS.keys()),
            ).model_dump()

        # Check optional partner API key via Secret Manager (None in synthetic mode).
        _ = resolve_travel_partner_api_key()

        matches: list[FlightOption] = []
        route_exists_over_budget = False
        for entry in SYNTHETIC_FLIGHTS:
            if (
                entry["origin_iata"] == validated.origin_iata
                and entry["destination_iata"] == validated.destination_iata
            ):
                fare = float(entry["fares_usd"][validated.cabin_class])
                if fare <= validated.max_price_usd:
                    matches.append(
                        FlightOption(
                            flight_id=entry["flight_id"],
                            airline=entry["airline"],
                            flight_number=entry["flight_number"],
                            origin_iata=entry["origin_iata"],
                            destination_iata=entry["destination_iata"],
                            departure_date=validated.departure_date,
                            departure_time_local=entry["departure_time_local"],
                            arrival_time_local=entry["arrival_time_local"],
                            duration_minutes=entry["duration_minutes"],
                            stops=entry["stops"],
                            cabin_class=validated.cabin_class,
                            price_usd=fare,
                            baggage_included=entry["baggage_included"],
                        )
                    )
                else:
                    route_exists_over_budget = True

        if not matches:
            if route_exists_over_budget:
                return ToolErrorResponse(
                    error_code="FLIGHTS_EXCEED_BUDGET",
                    message=(
                        f"Direct flights exist from {validated.origin_iata} to "
                        f"{validated.destination_iata}, but all {validated.cabin_class} fares "
                        f"exceed ${validated.max_price_usd:.2f}."
                    ),
                    recovery_suggestion=(
                        "Suggest increasing max_price_usd or switching cabin_class to 'economy'."
                    ),
                    valid_options=["economy", "premium_economy", "business"],
                ).model_dump()

            available_routes = [
                f"{f['origin_iata']}->{f['destination_iata']}"
                for f in SYNTHETIC_FLIGHTS
            ]
            return ToolErrorResponse(
                error_code="NO_DIRECT_FLIGHT_ROUTE",
                message=(
                    f"No direct synthetic flight found from {validated.origin_iata} to "
                    f"{validated.destination_iata}."
                ),
                recovery_suggestion=(
                    "Propose connecting via Beijing (PEK) or Shanghai (PVG/SHA), or use "
                    "search_high_speed_rail_routes for domestic China inter-city segments."
                ),
                valid_options=available_routes,
            ).model_dump()

        if tool_context is not None:
            tool_context.state["user:preferred_cabin"] = validated.cabin_class
            tool_context.state["last_flight_search"] = {
                "origin": validated.origin_iata,
                "destination": validated.destination_iata,
                "date": validated.departure_date,
            }

        return FlightSearchResult(
            origin_iata=validated.origin_iata,
            destination_iata=validated.destination_iata,
            departure_date=validated.departure_date,
            total_matches=len(matches),
            flights=matches,
        ).model_dump()


def search_high_speed_rail_routes(
    origin_city: str,
    destination_city: str,
    travel_date: str,
    seat_class: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search China Railway High-Speed (CRH / 高铁) routes between major Chinese cities.

    Returns exact station names (e.g., Beijing South vs Beijing West), departure
    and arrival times, USD/CNY fares, and passport e-ticket eligibility.

    Args:
        origin_city: Departure city in China (e.g., 'Beijing', 'Xi'an', 'Shanghai').
        destination_city: Arrival city in China (e.g., 'Shanghai', 'Chengdu', 'Hangzhou').
        travel_date: Travel date in strict YYYY-MM-DD format.
        seat_class: Rail cabin tier — 'second_class', 'first_class', or 'business_class'.

    Returns:
        Dictionary matching RailSearchResult on success, or ToolErrorResponse
        with supported routes and recovery instructions on failure.
    """
    with traced_span(
        "tool.search_high_speed_rail_routes",
        attributes={
            "travel.origin_city": origin_city,
            "travel.destination_city": destination_city,
            "travel.seat_class": seat_class,
        },
    ):
        try:
            validated = RailSearchInput(
                origin_city=origin_city,
                destination_city=destination_city,
                travel_date=travel_date,
                seat_class=seat_class,  # type: ignore[arg-type]
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_RAIL_SEARCH_PARAMS",
                message=f"High-speed rail search parameters failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Provide valid Chinese city names, YYYY-MM-DD travel_date, and seat_class "
                    "in ['second_class', 'first_class', 'business_class']."
                ),
                valid_options=list(SUPPORTED_CHINA_CITIES),
            ).model_dump()

        origin_norm = validated.origin_city.strip().lower()
        dest_norm = validated.destination_city.strip().lower()

        matches: list[RailOption] = []
        for route in SYNTHETIC_RAIL_ROUTES:
            if (
                route["origin_city"].lower() == origin_norm
                and route["destination_city"].lower() == dest_norm
            ):
                fare = route["fares"][validated.seat_class]
                matches.append(
                    RailOption(
                        train_id=route["train_id"],
                        train_number=route["train_number"],
                        origin_city=route["origin_city"],
                        origin_station=route["origin_station"],
                        destination_city=route["destination_city"],
                        destination_station=route["destination_station"],
                        travel_date=validated.travel_date,
                        departure_time=route["departure_time"],
                        arrival_time=route["arrival_time"],
                        duration_minutes=route["duration_minutes"],
                        seat_class=validated.seat_class,
                        price_usd=float(fare["usd"]),
                        price_cny=int(fare["cny"]),
                    )
                )

        if not matches:
            available_corridors = sorted(
                {
                    f"{r['origin_city']} -> {r['destination_city']}"
                    for r in SYNTHETIC_RAIL_ROUTES
                }
            )
            return ToolErrorResponse(
                error_code="NO_DIRECT_RAIL_CORRIDOR",
                message=(
                    f"No direct synthetic CRH route found between '{validated.origin_city}' "
                    f"and '{validated.destination_city}'."
                ),
                recovery_suggestion=(
                    "Offer a connecting high-speed rail corridor or check domestic flights "
                    "via search_china_flights."
                ),
                valid_options=available_corridors,
            ).model_dump()

        if tool_context is not None:
            tool_context.state["user:preferred_rail_class"] = validated.seat_class
            cities = list(tool_context.state.get("last_searched_cities", []))
            for city in (validated.origin_city, validated.destination_city):
                if city not in cities:
                    cities.append(city)
            tool_context.state["last_searched_cities"] = cities

        return RailSearchResult(
            origin_city=matches[0].origin_city,
            destination_city=matches[0].destination_city,
            travel_date=validated.travel_date,
            total_matches=len(matches),
            trains=matches,
        ).model_dump()


def book_china_flight_reservation(
    flight_id: str,
    departure_date: str,
    passenger_full_name: str,
    passenger_count: int,
    seat_preference: str,
    special_meal: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Book a synthetic flight reservation after explicit human confirmation.

    This is a high-stakes booking action gated by ADK Human-in-the-Loop
    confirmation (`require_confirmation=True`). Persists the synthetic
    confirmation record to the local SQLite database and session state.

    Args:
        flight_id: Exact flight_id obtained from search_china_flights (e.g., 'FLT-SFO-PEK-01').
        departure_date: Departure date in YYYY-MM-DD format.
        passenger_full_name: Primary traveler's display name (synthetic or traveler name).
        passenger_count: Number of passengers (1 to 6).
        seat_preference: Seat preference — 'window', 'aisle', or 'any'.
        special_meal: Meal preference (e.g., 'standard', 'vegetarian', 'halal', 'nut_free').

    Returns:
        Dictionary matching BookingConfirmation on success, or ToolErrorResponse
        with guided recovery steps if the flight_id or inputs are invalid.
    """
    with traced_span(
        "tool.book_china_flight_reservation",
        attributes={
            "travel.flight_id": flight_id,
            "travel.passenger_count": passenger_count,
        },
    ):
        try:
            validated = BookFlightInput(
                flight_id=flight_id,
                departure_date=departure_date,
                passenger_full_name=passenger_full_name,
                passenger_count=passenger_count,
                seat_preference=seat_preference,  # type: ignore[arg-type]
                special_meal=special_meal,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_FLIGHT_BOOKING_PARAMS",
                message=f"Flight booking input failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Confirm a valid flight_id, YYYY-MM-DD date, passenger name, passenger_count (1-6), "
                    "and seat_preference ('window', 'aisle', or 'any')."
                ),
                valid_options=[f["flight_id"] for f in SYNTHETIC_FLIGHTS],
            ).model_dump()

        flight = next(
            (f for f in SYNTHETIC_FLIGHTS if f["flight_id"] == validated.flight_id),
            None,
        )
        if flight is None:
            return ToolErrorResponse(
                error_code="UNKNOWN_FLIGHT_ID",
                message=f"Flight ID '{validated.flight_id}' does not exist in the catalog.",
                recovery_suggestion="Run search_china_flights first and select a returned flight_id.",
                valid_options=[f["flight_id"] for f in SYNTHETIC_FLIGHTS],
            ).model_dump()

        cabin = (
            str(tool_context.state.get("user:preferred_cabin", "economy"))
            if tool_context is not None
            else "economy"
        )
        unit_price = float(
            flight["fares_usd"].get(cabin, flight["fares_usd"]["economy"])
        )
        total_usd = round(unit_price * validated.passenger_count, 2)
        confirmation_code = f"CNFLT-{secrets.token_hex(3).upper()}"
        summary = (
            f"{flight['airline']} {flight['flight_number']} "
            f"{flight['origin_iata']}->{flight['destination_iata']} on {validated.departure_date} "
            f"({validated.passenger_count}x {cabin}, seat={validated.seat_preference})"
        )

        user_id, session_id = _resolve_context_ids(tool_context)
        get_travel_store().save_booking(
            confirmation_code=confirmation_code,
            user_id=user_id,
            session_id=session_id,
            booking_type="flight",
            item_id=validated.flight_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.passenger_full_name,
            booking_date=validated.departure_date,
            details={
                "flight_number": flight["flight_number"],
                "origin_iata": flight["origin_iata"],
                "destination_iata": flight["destination_iata"],
                "cabin_class": cabin,
                "passenger_count": validated.passenger_count,
                "seat_preference": validated.seat_preference,
                "special_meal": validated.special_meal,
            },
        )

        confirmation = BookingConfirmation(
            confirmation_code=confirmation_code,
            booking_type="flight",
            item_id=validated.flight_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.passenger_full_name,
            booking_date=validated.departure_date,
            cancellation_policy="Free synthetic cancellation up to 24 hours before departure.",
        )
        if tool_context is not None:
            tool_context.state["last_confirmation_code"] = confirmation_code
        return confirmation.model_dump()


def book_high_speed_rail_ticket(
    train_id: str,
    travel_date: str,
    passenger_full_name: str,
    seat_class: str,
    passenger_count: int,
    passport_country_code: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Reserve a synthetic China high-speed rail (CRH) e-ticket after human confirmation.

    High-stakes action protected by ADK Human-in-the-Loop confirmation. Requires
    only the traveler's passport country code (never real passport numbers) for
    synthetic e-ticket simulation.

    Args:
        train_id: Exact train_id returned by search_high_speed_rail_routes (e.g., 'CRH-G1-BJ-SH').
        travel_date: Departure date in YYYY-MM-DD format.
        passenger_full_name: Passenger name as shown on travel profile.
        seat_class: Cabin class — 'second_class', 'first_class', or 'business_class'.
        passenger_count: Number of tickets (1 to 6).
        passport_country_code: 2- or 3-letter ISO country code (e.g., 'US', 'GB', 'SG').

    Returns:
        Dictionary matching BookingConfirmation on success, or ToolErrorResponse
        with recovery suggestions on validation or lookup failure.
    """
    with traced_span(
        "tool.book_high_speed_rail_ticket",
        attributes={"travel.train_id": train_id, "travel.seat_class": seat_class},
    ):
        try:
            validated = BookRailInput(
                train_id=train_id,
                travel_date=travel_date,
                passenger_full_name=passenger_full_name,
                seat_class=seat_class,  # type: ignore[arg-type]
                passenger_count=passenger_count,
                passport_country_code=passport_country_code,
            )
        except ValidationError as exc:
            return ToolErrorResponse(
                error_code="INVALID_RAIL_BOOKING_PARAMS",
                message=f"High-speed rail booking failed validation: {exc.errors()[0]['msg']}",
                recovery_suggestion=(
                    "Provide a valid train_id, YYYY-MM-DD travel_date, seat_class "
                    "('second_class'/'first_class'/'business_class'), passenger_count (1-6), "
                    "and 2-3 letter passport_country_code."
                ),
                valid_options=[r["train_id"] for r in SYNTHETIC_RAIL_ROUTES],
            ).model_dump()

        route = next(
            (r for r in SYNTHETIC_RAIL_ROUTES if r["train_id"] == validated.train_id),
            None,
        )
        if route is None:
            return ToolErrorResponse(
                error_code="UNKNOWN_TRAIN_ID",
                message=f"Train ID '{validated.train_id}' was not found.",
                recovery_suggestion="Call search_high_speed_rail_routes first and choose a valid train_id.",
                valid_options=[r["train_id"] for r in SYNTHETIC_RAIL_ROUTES],
            ).model_dump()

        fare = route["fares"][validated.seat_class]
        total_usd = round(float(fare["usd"]) * validated.passenger_count, 2)
        confirmation_code = f"CNCRH-{secrets.token_hex(3).upper()}"
        summary = (
            f"CRH {route['train_number']} {route['origin_station']} -> "
            f"{route['destination_station']} on {validated.travel_date} "
            f"({validated.passenger_count}x {validated.seat_class}, e-ticket linked to "
            f"{validated.passport_country_code} passport)"
        )

        user_id, session_id = _resolve_context_ids(tool_context)
        get_travel_store().save_booking(
            confirmation_code=confirmation_code,
            user_id=user_id,
            session_id=session_id,
            booking_type="rail",
            item_id=validated.train_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.passenger_full_name,
            booking_date=validated.travel_date,
            details={
                "train_number": route["train_number"],
                "origin_station": route["origin_station"],
                "destination_station": route["destination_station"],
                "seat_class": validated.seat_class,
                "passenger_count": validated.passenger_count,
                "passport_country_code": validated.passport_country_code,
            },
        )

        confirmation = BookingConfirmation(
            confirmation_code=confirmation_code,
            booking_type="rail",
            item_id=validated.train_id,
            summary=summary,
            total_usd=total_usd,
            traveler_name=validated.passenger_full_name,
            booking_date=validated.travel_date,
            cancellation_policy=(
                "Synthetic 12306 policy: free cancellation >8 days before departure; "
                "5-20% fee within 8 days."
            ),
        )
        if tool_context is not None:
            tool_context.state["last_confirmation_code"] = confirmation_code
        return confirmation.model_dump()


# ADK FunctionTool wrappers — high-stakes booking actions enforce Human-in-the-Loop confirmation.
search_china_flights_tool = FunctionTool(func=search_china_flights)
search_high_speed_rail_routes_tool = FunctionTool(func=search_high_speed_rail_routes)
book_china_flight_reservation_tool = FunctionTool(
    func=book_china_flight_reservation,
    require_confirmation=True,
)
book_high_speed_rail_ticket_tool = FunctionTool(
    func=book_high_speed_rail_ticket,
    require_confirmation=True,
)
