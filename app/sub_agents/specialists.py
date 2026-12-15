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

"""Specialist sub-agents and SequentialAgent itinerary pipeline (factory pattern)."""

from __future__ import annotations

from google.adk.agents import Agent, SequentialAgent
from google.adk.models import Gemini
from google.genai import types as genai_types

from app.config import get_settings
from app.prompts import (
    DINING_AND_FOOD_INSTRUCTION,
    FLIGHT_AND_RAIL_INSTRUCTION,
    HOTEL_BOOKING_INSTRUCTION,
    ITINERARY_ARCHITECT_INSTRUCTION,
    ITINERARY_CRITIC_INSTRUCTION,
    ITINERARY_FINALIZER_INSTRUCTION,
    LOGISTICS_RESEARCHER_INSTRUCTION,
)
from app.schemas.travel import ItineraryCritique
from app.tools import (
    book_china_flight_reservation_tool,
    book_china_restaurant_table_tool,
    book_high_speed_rail_ticket_tool,
    lookup_china_travel_knowledge_tool,
    reserve_china_hotel_stay_tool,
    search_china_flights_tool,
    search_china_hotels_tool,
    search_china_restaurants_tool,
    search_high_speed_rail_routes_tool,
)


def _gemini_model(model_name: str) -> Gemini:
    """Create a Gemini model wrapper with bounded HTTP retry policy."""
    return Gemini(
        model=model_name,
        retry_options=genai_types.HttpRetryOptions(attempts=3),
    )


def create_flight_and_rail_agent() -> Agent:
    """Factory creating the Flash-tier flight & high-speed rail specialist agent."""
    settings = get_settings()
    return Agent(
        name="flight_and_rail_agent",
        model=_gemini_model(settings.fast_model),
        description=(
            "Searches and books international/domestic China flights and China "
            "Railway High-Speed (CRH / 高铁) train tickets with human confirmation."
        ),
        instruction=FLIGHT_AND_RAIL_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.2),
        tools=[
            search_china_flights_tool,
            search_high_speed_rail_routes_tool,
            book_china_flight_reservation_tool,
            book_high_speed_rail_ticket_tool,
        ],
    )


def create_hotel_booking_agent() -> Agent:
    """Factory creating the Flash-tier China hotel discovery & reservation agent."""
    settings = get_settings()
    return Agent(
        name="hotel_booking_agent",
        model=_gemini_model(settings.fast_model),
        description=(
            "Searches and reserves foreign-guest-registered hotels across major "
            "Chinese cities with metro proximity and PSB registration verification."
        ),
        instruction=HOTEL_BOOKING_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.2),
        tools=[
            search_china_hotels_tool,
            reserve_china_hotel_stay_tool,
        ],
    )


def create_dining_and_food_agent() -> Agent:
    """Factory creating the Flash-tier regional dining & allergy-aware booking agent."""
    settings = get_settings()
    return Agent(
        name="dining_and_food_agent",
        model=_gemini_model(settings.fast_model),
        description=(
            "Finds authentic regional Chinese restaurants with dietary/allergy "
            "filtering and books restaurant tables with human confirmation."
        ),
        instruction=DINING_AND_FOOD_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.3),
        tools=[
            search_china_restaurants_tool,
            book_china_restaurant_table_tool,
        ],
    )


def create_itinerary_planner_pipeline() -> SequentialAgent:
    """Factory creating a 4-stage SequentialAgent with strategic Flash/Pro routing.

    Pipeline stages:
    1. `china_logistics_researcher` (Flash): Queries persistent SQLite FTS5 knowledge base.
    2. `itinerary_architect_agent` (Pro): Deep multi-city route & pacing synthesis.
    3. `itinerary_quality_critic` (Flash + Pydantic output_schema): Self-evaluation rubric.
    4. `itinerary_finalizer_agent` (Flash): Integrates critique into final traveler plan.
    """
    settings = get_settings()

    logistics_researcher = Agent(
        name="china_logistics_researcher",
        model=_gemini_model(settings.fast_model),
        description="Retrieves practical China travel logistics from persistent FTS5 knowledge store.",
        instruction=LOGISTICS_RESEARCHER_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.1),
        tools=[lookup_china_travel_knowledge_tool],
        output_key="logistics_brief",
    )

    itinerary_architect = Agent(
        name="itinerary_architect_agent",
        model=_gemini_model(settings.planning_model),
        description="High-reasoning Pro agent that crafts multi-city China itineraries.",
        instruction=ITINERARY_ARCHITECT_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.4),
        output_key="draft_itinerary",
    )

    itinerary_critic = Agent(
        name="itinerary_quality_critic",
        model=_gemini_model(settings.fast_model),
        description="Structured self-evaluation critic auditing itinerary completeness and China logistics.",
        instruction=ITINERARY_CRITIC_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.0),
        output_schema=ItineraryCritique,
        output_key="itinerary_critique",
    )

    itinerary_finalizer = Agent(
        name="itinerary_finalizer_agent",
        model=_gemini_model(settings.fast_model),
        description="Refines the draft itinerary using the self-evaluation critique.",
        instruction=ITINERARY_FINALIZER_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.2),
        output_key="final_itinerary",
    )

    return SequentialAgent(
        name="itinerary_planner_pipeline",
        description=(
            "Plans complete multi-city China itineraries and answers China travel "
            "logistics questions (visas, 240-hour transit, Alipay/WeChat Pay, eSIMs, "
            "train boarding) with automated self-evaluation quality review."
        ),
        sub_agents=[
            logistics_researcher,
            itinerary_architect,
            itinerary_critic,
            itinerary_finalizer,
        ],
    )
