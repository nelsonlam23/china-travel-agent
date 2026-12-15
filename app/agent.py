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

"""Root multi-agent definition and ADK App assembly for China Travel Concierge.

Exports:
- ``root_agent``: Coordinator LlmAgent (name ``china_travel_agent`` synced with
  ``agents-cli-manifest.yaml``).
- ``app``: ADK ``App(name="app", ...)`` configured with history compaction,
  context caching, HITL resumability, safety/policy guardrails, Intent-vs-Outcome
  observability, and optional BigQuery Agent Analytics.
"""

from __future__ import annotations

import os

from google.adk.agents import Agent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models import Gemini
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types as genai_types

from app.config import get_settings
from app.memory.async_memory import async_memory_consolidator
from app.observability.logging_config import (
    configure_structured_logging,
    get_structured_logger,
)
from app.plugins import AgentObservabilityPlugin, TravelSafetyPolicyPlugin
from app.prompts import COORDINATOR_INSTRUCTION
from app.sub_agents import (
    create_dining_and_food_agent,
    create_flight_and_rail_agent,
    create_hotel_booking_agent,
    create_itinerary_planner_pipeline,
)
from app.tools import (
    cancel_travel_reservation_tool,
    get_traveler_booking_summary_tool,
)

# Initialize structured JSON logging on import; OTel tracing initializes lazily
# via get_tracer() so FastAPI's otel_to_cloud=True can register its provider first.
configure_structured_logging()
_logger = get_structured_logger("agent")
_settings = get_settings()

# Public GA Gemini models used across strategic routing tiers.
FAST_MODEL = _settings.fast_model
PLANNING_MODEL = _settings.planning_model


def _build_plugins() -> list[BasePlugin]:
    """Assemble global ADK plugins: safety guardrails, observability, and optional BQ analytics."""
    plugins: list[BasePlugin] = [
        TravelSafetyPolicyPlugin(),
        AgentObservabilityPlugin(),
    ]

    if _settings.has_real_gcp_project:
        try:
            from google.adk.plugins.bigquery_agent_analytics_plugin import (
                BigQueryAgentAnalyticsPlugin,
                BigQueryLoggerConfig,
            )
            from google.cloud import bigquery

            project_id = _settings.google_cloud_project
            dataset_id = _settings.bq_analytics_dataset_id
            location = os.environ.get("GOOGLE_CLOUD_REGION", "us-central1")
            bq = bigquery.Client(project=project_id)
            bq.create_dataset(f"{project_id}.{dataset_id}", exists_ok=True)
            plugins.append(
                BigQueryAgentAnalyticsPlugin(
                    project_id=project_id,
                    dataset_id=dataset_id,
                    location=location,
                    config=BigQueryLoggerConfig(
                        gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                        connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                    ),
                )
            )
        except Exception as exc:
            _logger.warning(
                "bigquery_analytics_plugin_skipped",
                message="BigQuery Agent Analytics plugin skipped in local/unauthenticated mode.",
                error_type=type(exc).__name__,
            )

    return plugins


def create_root_agent() -> Agent:
    """Factory building the China Travel Concierge coordinator & specialist tree."""
    return Agent(
        # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml.
        name="china_travel_agent",
        model=Gemini(
            model=FAST_MODEL,
            retry_options=genai_types.HttpRetryOptions(attempts=3),
        ),
        description=(
            "China Travel Concierge coordinator helping travelers plan itineraries "
            "and book synthetic flights, high-speed rail, foreign-friendly hotels, "
            "and regional dining across China."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        generate_content_config=genai_types.GenerateContentConfig(temperature=0.2),
        tools=[
            PreloadMemoryTool(),
            get_traveler_booking_summary_tool,
            cancel_travel_reservation_tool,
        ],
        sub_agents=[
            create_flight_and_rail_agent(),
            create_hotel_booking_agent(),
            create_dining_and_food_agent(),
            create_itinerary_planner_pipeline(),
        ],
        after_agent_callback=async_memory_consolidator.after_agent_callback,
    )


root_agent = create_root_agent()

# Sliding-window LLM event compaction prevents context bloat on long multi-city sessions.
events_compaction_config = EventsCompactionConfig(
    compaction_interval=_settings.compaction_interval,
    overlap_size=_settings.compaction_overlap_size,
    token_threshold=_settings.compaction_token_threshold,
    event_retention_size=6,
    summarizer=LlmEventSummarizer(llm=Gemini(model=FAST_MODEL)),
)

# Vertex AI / Gemini context caching reduces latency and token cost for repeated prompts.
context_cache_config = ContextCacheConfig(
    min_tokens=_settings.context_cache_min_tokens,
    ttl_seconds=_settings.context_cache_ttl_seconds,
    cache_intervals=10,
)

# Resumability enables ADK Human-in-the-Loop ToolConfirmation pause/resume flows.
resumability_config = ResumabilityConfig(is_resumable=True)

app = App(
    name="app",
    root_agent=root_agent,
    plugins=_build_plugins(),
    events_compaction_config=events_compaction_config,
    context_cache_config=context_cache_config,
    resumability_config=resumability_config,
)
