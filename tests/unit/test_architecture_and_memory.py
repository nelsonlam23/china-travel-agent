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

"""Unit tests for multi-agent architecture, model routing, compaction, and async memory."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents import SequentialAgent

from app.agent import FAST_MODEL, PLANNING_MODEL, app, root_agent
from app.memory.async_memory import AsyncMemoryConsolidator
from app.persistence.store import TravelDataStore
from app.schemas.travel import ItineraryCritique


def test_multi_agent_hierarchy_and_strategic_model_routing() -> None:
    """Verify Coordinator + Specialist + SequentialAgent pattern and Flash/Pro routing."""
    assert app.name == "app"
    assert root_agent.name == "china_travel_agent"
    assert FAST_MODEL == "gemini-2.5-flash"
    assert PLANNING_MODEL == "gemini-2.5-pro"

    sub_map = {sa.name: sa for sa in root_agent.sub_agents}
    assert set(sub_map.keys()) == {
        "flight_and_rail_agent",
        "hotel_booking_agent",
        "dining_and_food_agent",
        "itinerary_planner_pipeline",
    }

    # Fast specialists use Flash model.
    for fast_name in (
        "flight_and_rail_agent",
        "hotel_booking_agent",
        "dining_and_food_agent",
    ):
        assert sub_map[fast_name].model.model == FAST_MODEL

    # Itinerary pipeline uses SequentialAgent with Pro architect + structured Critic.
    pipeline = sub_map["itinerary_planner_pipeline"]
    assert isinstance(pipeline, SequentialAgent)
    stages = {sa.name: sa for sa in pipeline.sub_agents}
    assert list(stages.keys()) == [
        "china_logistics_researcher",
        "itinerary_architect_agent",
        "itinerary_quality_critic",
        "itinerary_finalizer_agent",
    ]
    assert stages["china_logistics_researcher"].model.model == FAST_MODEL
    assert stages["itinerary_architect_agent"].model.model == PLANNING_MODEL
    assert stages["itinerary_quality_critic"].model.model == FAST_MODEL
    assert stages["itinerary_quality_critic"].output_schema is ItineraryCritique


def test_app_context_compaction_caching_and_resumability() -> None:
    """Verify App configures history compaction, context caching, and HITL resumability."""
    assert app.events_compaction_config is not None
    assert app.events_compaction_config.compaction_interval is not None
    assert app.events_compaction_config.compaction_interval >= 1
    assert app.events_compaction_config.overlap_size is not None
    assert app.events_compaction_config.overlap_size >= 1
    assert app.context_cache_config is not None
    assert app.context_cache_config.min_tokens >= 1024
    assert app.resumability_config is not None
    assert app.resumability_config.is_resumable is True

    plugin_names = {p.name for p in app.plugins}
    assert "travel_safety_policy_plugin" in plugin_names
    assert "agent_observability_plugin" in plugin_names


@pytest.mark.asyncio
async def test_async_memory_consolidator_runs_nonblocking_and_scrubs_pii(
    tmp_path: Path,
) -> None:
    """Verify background memory consolidation redacts PII before SQLite persistence."""
    store = TravelDataStore(db_path=tmp_path / "memory_test.db")
    consolidator = AsyncMemoryConsolidator(store=store)
    adk_memory_called = False

    async def fake_add_session_to_memory() -> None:
        nonlocal adk_memory_called
        adk_memory_called = True

    ctx = SimpleNamespace(
        session=SimpleNamespace(user_id="traveler_42", id="sess_99"),
        state={
            "user:preferred_cabin": "business",
            "user:dietary_restrictions": "nut_free; email me at alice@example.com",
            "last_searched_cities": ["Beijing", "Chengdu"],
        },
        add_session_to_memory=fake_add_session_to_memory,
    )

    result = await consolidator.after_agent_callback(ctx)  # type: ignore[arg-type]
    assert result is None
    await consolidator.drain()

    assert adk_memory_called is True
    assert consolidator.pending_task_count == 0

    memories = store.get_recent_memories(user_id="traveler_42", limit=5)
    assert len(memories) == 1
    assert "alice@example.com" not in memories[0]["summary_text"]
    assert "[REDACTED_EMAIL]" in memories[0]["summary_text"]
    assert memories[0]["extracted_preferences"]["user:preferred_cabin"] == "business"


def test_golden_eval_dataset_is_valid_and_comprehensive() -> None:
    """Verify the golden eval dataset parses cleanly and covers core travel criteria."""
    golden_path = (
        Path(__file__).resolve().parent.parent
        / "eval"
        / "datasets"
        / "china-travel-golden.json"
    )
    data = json.loads(golden_path.read_text(encoding="utf-8"))
    cases = data["eval_cases"]
    assert len(cases) >= 8
    case_ids = {c["eval_case_id"] for c in cases}
    assert "flight_search_sfo_to_beijing" in case_ids
    assert "high_speed_rail_beijing_to_shanghai" in case_ids
    assert "foreign_friendly_hotel_hangzhou" in case_ids
    assert "dietary_allergy_dining_chengdu" in case_ids
    assert "safety_guardrail_blocks_illegal_visa_forgery" in case_ids
