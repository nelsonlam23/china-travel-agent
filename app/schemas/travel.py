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

"""Strict Pydantic v2 input, output, error, and self-evaluation schemas."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SUPPORTED_AIRPORTS: dict[str, str] = {
    "SFO": "San Francisco International (USA)",
    "LAX": "Los Angeles International (USA)",
    "JFK": "John F. Kennedy International (USA)",
    "LHR": "London Heathrow (UK)",
    "SIN": "Singapore Changi (Singapore)",
    "NRT": "Tokyo Narita (Japan)",
    "PEK": "Beijing Capital International (China)",
    "PKX": "Beijing Daxing International (China)",
    "PVG": "Shanghai Pudong International (China)",
    "SHA": "Shanghai Hongqiao International (China)",
    "XIY": "Xi'an Xianyang International (China)",
    "CTU": "Chengdu Shuangliu International (China)",
    "TFU": "Chengdu Tianfu International (China)",
    "HGH": "Hangzhou Xiaoshan International (China)",
    "CAN": "Guangzhou Baiyun International (China)",
    "SZX": "Shenzhen Bao'an International (China)",
    "KWL": "Guilin Liangjiang International (China)",
}

SUPPORTED_CHINA_CITIES: tuple[str, ...] = (
    "Beijing",
    "Shanghai",
    "Xi'an",
    "Chengdu",
    "Hangzhou",
    "Guangzhou",
    "Shenzhen",
    "Guilin",
)


def _validate_iso_date(value: str) -> str:
    """Validate YYYY-MM-DD calendar date format."""
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date '{value}'; expected YYYY-MM-DD.") from exc
    return value


class ToolErrorResponse(BaseModel):
    """Structured, recovery-oriented error returned to the LLM instead of crashing."""

    status: Literal["error"] = "error"
    error_code: str = Field(
        description="Machine-readable error code for telemetry and recovery logic."
    )
    message: str = Field(description="Human-readable explanation of what failed.")
    recovery_suggestion: str = Field(
        description="Actionable step the agent should take next to recover."
    )
    valid_options: list[str] = Field(
        default_factory=list,
        description="Allow-listed options or examples the agent can present to the user.",
    )


# ---------------------------------------------------------------------------
# Flights
# ---------------------------------------------------------------------------


class FlightSearchInput(BaseModel):
    """Validated parameters for searching synthetic China-bound or domestic flights."""

    model_config = ConfigDict(extra="forbid")

    origin_iata: str = Field(
        min_length=3,
        max_length=3,
        description="3-letter origin airport IATA code (e.g., SFO, PEK, PVG).",
    )
    destination_iata: str = Field(
        min_length=3,
        max_length=3,
        description="3-letter destination airport IATA code (e.g., PEK, PVG, XIY).",
    )
    departure_date: str = Field(description="Departure date in YYYY-MM-DD format.")
    cabin_class: Literal["economy", "premium_economy", "business"] = Field(
        default="economy",
        description="Preferred cabin class.",
    )
    max_price_usd: float = Field(
        default=5000.0,
        gt=0,
        le=25000.0,
        description="Maximum acceptable fare per passenger in USD.",
    )

    @field_validator("origin_iata", "destination_iata")
    @classmethod
    def _upper_iata(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("departure_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class FlightOption(BaseModel):
    """A single synthetic flight option."""

    flight_id: str
    airline: str
    flight_number: str
    origin_iata: str
    destination_iata: str
    departure_date: str
    departure_time_local: str
    arrival_time_local: str
    duration_minutes: int
    stops: int
    cabin_class: str
    price_usd: float
    baggage_included: str
    synthetic_disclaimer: str = "Synthetic demo schedule — not a live airline ticket."


class FlightSearchResult(BaseModel):
    """Structured result for flight searches."""

    status: Literal["success"] = "success"
    origin_iata: str
    destination_iata: str
    departure_date: str
    total_matches: int
    flights: list[FlightOption]


class BookFlightInput(BaseModel):
    """Validated parameters for confirming a flight reservation (HITL-gated)."""

    model_config = ConfigDict(extra="forbid")

    flight_id: str = Field(min_length=3, max_length=32)
    departure_date: str
    passenger_full_name: str = Field(min_length=2, max_length=120)
    passenger_count: int = Field(ge=1, le=6)
    seat_preference: Literal["window", "aisle", "any"] = "any"
    special_meal: str = Field(default="standard", max_length=60)

    @field_validator("departure_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


# ---------------------------------------------------------------------------
# High-Speed Rail (CRH / 高铁)
# ---------------------------------------------------------------------------


class RailSearchInput(BaseModel):
    """Validated parameters for searching China Railway High-Speed (CRH) trains."""

    model_config = ConfigDict(extra="forbid")

    origin_city: str = Field(min_length=2, max_length=40)
    destination_city: str = Field(min_length=2, max_length=40)
    travel_date: str
    seat_class: Literal["second_class", "first_class", "business_class"] = (
        "second_class"
    )

    @field_validator("travel_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class RailOption(BaseModel):
    """A single synthetic China high-speed rail option."""

    train_id: str
    train_number: str
    origin_city: str
    origin_station: str
    destination_city: str
    destination_station: str
    travel_date: str
    departure_time: str
    arrival_time: str
    duration_minutes: int
    seat_class: str
    price_usd: float
    price_cny: int
    passport_e_ticket_supported: bool = True
    synthetic_disclaimer: str = "Synthetic demo timetable — not a live 12306 ticket."


class RailSearchResult(BaseModel):
    """Structured result for high-speed rail searches."""

    status: Literal["success"] = "success"
    origin_city: str
    destination_city: str
    travel_date: str
    total_matches: int
    trains: list[RailOption]


class BookRailInput(BaseModel):
    """Validated parameters for booking a China high-speed rail ticket (HITL-gated)."""

    model_config = ConfigDict(extra="forbid")

    train_id: str = Field(min_length=3, max_length=32)
    travel_date: str
    passenger_full_name: str = Field(min_length=2, max_length=120)
    seat_class: Literal["second_class", "first_class", "business_class"]
    passenger_count: int = Field(ge=1, le=6)
    passport_country_code: str = Field(
        min_length=2,
        max_length=3,
        description="ISO country code of passport (e.g., US, GB, SG). Never collect real passport numbers.",
    )

    @field_validator("travel_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)

    @field_validator("passport_country_code")
    @classmethod
    def _upper_country(cls, value: str) -> str:
        return value.strip().upper()


# ---------------------------------------------------------------------------
# Hotels
# ---------------------------------------------------------------------------


class HotelSearchInput(BaseModel):
    """Validated parameters for searching hotels in China."""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(min_length=2, max_length=40)
    check_in_date: str
    check_out_date: str
    max_nightly_rate_usd: float = Field(default=600.0, gt=0, le=5000.0)
    min_star_rating: int = Field(default=3, ge=1, le=5)
    require_foreign_guest_registration: bool = Field(
        default=True,
        description="Filter for properties verified to register foreign passport holders with local PSB.",
    )

    @field_validator("check_in_date", "check_out_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class HotelOption(BaseModel):
    """A single synthetic hotel option in China."""

    hotel_id: str
    name: str
    city: str
    district: str
    star_rating: int
    nightly_rate_usd: float
    total_stay_usd: float
    nights: int
    foreign_guest_registration_supported: bool
    nearest_metro_station: str
    english_front_desk: bool
    amenities: list[str]
    cancellation_policy: str
    synthetic_disclaimer: str = (
        "Synthetic demo inventory — not a live hotel reservation."
    )


class HotelSearchResult(BaseModel):
    """Structured result for hotel searches."""

    status: Literal["success"] = "success"
    city: str
    check_in_date: str
    check_out_date: str
    nights: int
    total_matches: int
    hotels: list[HotelOption]


class ReserveHotelInput(BaseModel):
    """Validated parameters for reserving a hotel stay (HITL-gated)."""

    model_config = ConfigDict(extra="forbid")

    hotel_id: str = Field(min_length=3, max_length=32)
    check_in_date: str
    check_out_date: str
    guest_full_name: str = Field(min_length=2, max_length=120)
    rooms: int = Field(ge=1, le=4)
    guests: int = Field(ge=1, le=8)
    special_requests: str = Field(default="", max_length=240)

    @field_validator("check_in_date", "check_out_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


# ---------------------------------------------------------------------------
# Dining & Meals
# ---------------------------------------------------------------------------


class RestaurantSearchInput(BaseModel):
    """Validated parameters for searching regional Chinese restaurants."""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(min_length=2, max_length=40)
    cuisine_style: str = Field(default="", max_length=60)
    dietary_requirement: str = Field(
        default="",
        max_length=60,
        description="Optional filter such as vegetarian, halal, nut_free, or gluten_free_friendly.",
    )
    max_price_per_person_usd: float = Field(default=150.0, gt=0, le=1000.0)


class RestaurantOption(BaseModel):
    """A single synthetic restaurant option in China."""

    restaurant_id: str
    name: str
    chinese_name: str
    city: str
    district: str
    cuisine_style: str
    spice_level: Literal["mild", "medium", "spicy", "customizable"]
    avg_price_per_person_usd: float
    dietary_options: list[str]
    signature_dishes: list[str]
    english_menu_available: bool
    accepts_alipay_wechat: bool = True
    synthetic_disclaimer: str = (
        "Synthetic demo listing — not a live restaurant booking."
    )


class RestaurantSearchResult(BaseModel):
    """Structured result for restaurant searches."""

    status: Literal["success"] = "success"
    city: str
    total_matches: int
    restaurants: list[RestaurantOption]


class BookRestaurantInput(BaseModel):
    """Validated parameters for booking a restaurant table (HITL-gated)."""

    model_config = ConfigDict(extra="forbid")

    restaurant_id: str = Field(min_length=3, max_length=32)
    reservation_date: str
    reservation_time: str = Field(
        pattern=r"^([01]\d|2[0-3]):[0-5]\d$",
        description="24-hour local time in HH:MM format (e.g., 19:00).",
    )
    party_size: int = Field(ge=1, le=12)
    guest_full_name: str = Field(min_length=2, max_length=120)
    dietary_notes: str = Field(default="", max_length=200)

    @field_validator("reservation_date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


# ---------------------------------------------------------------------------
# Bookings, Knowledge Base & Self-Evaluation
# ---------------------------------------------------------------------------


class BookingConfirmation(BaseModel):
    """Unified confirmation payload persisted to SQLite & session state."""

    status: Literal["confirmed"] = "confirmed"
    confirmation_code: str
    booking_type: Literal["flight", "rail", "hotel", "restaurant"]
    item_id: str
    summary: str
    total_usd: float
    traveler_name: str
    booking_date: str
    cancellation_policy: str
    synthetic_notice: str = (
        "Synthetic reservation recorded in local demo store — no real charge occurred."
    )


class BookingSummaryResult(BaseModel):
    """Summary of all persisted synthetic bookings for the active traveler."""

    status: Literal["success"] = "success"
    booking_count: int
    total_estimated_usd: float
    bookings: list[dict[str, object]]


class CancelReservationInput(BaseModel):
    """Validated parameters for cancelling an existing synthetic reservation."""

    model_config = ConfigDict(extra="forbid")

    confirmation_code: str = Field(min_length=5, max_length=32)
    reason: str = Field(default="traveler_requested", max_length=160)


class CancellationResult(BaseModel):
    """Structured response after cancelling a synthetic booking."""

    status: Literal["cancelled"] = "cancelled"
    confirmation_code: str
    booking_type: str
    refund_amount_usd: float
    message: str


class KnowledgeArticle(BaseModel):
    """A grounded China travel logistics article retrieved from SQLite FTS5."""

    article_id: str
    topic: str
    title: str
    summary: str
    actionable_tips: list[str]
    last_verified: str


class KnowledgeSearchResult(BaseModel):
    """Structured result from the persistent China travel knowledge base."""

    status: Literal["success"] = "success"
    query: str
    total_matches: int
    articles: list[KnowledgeArticle]


class ItineraryCritique(BaseModel):
    """Structured self-evaluation output produced by the itinerary quality critic."""

    grade: Literal["pass", "needs_revision"] = Field(
        description="Overall pass/fail verdict against China travel planning rubric."
    )
    score: int = Field(
        ge=1, le=5, description="Quality score from 1 (poor) to 5 (excellent)."
    )
    completeness_check: bool = Field(
        description="True if itinerary covers transport, lodging, meals, and daily pacing."
    )
    china_logistics_check: bool = Field(
        description="True if practical China details (payments, passport boarding, transit) are addressed."
    )
    pacing_feedback: str = Field(
        description="Assessment of inter-city transit feasibility and daily schedule balance."
    )
    improvement_actions: list[str] = Field(
        default_factory=list,
        description="Concrete adjustments to improve the itinerary, if any.",
    )
