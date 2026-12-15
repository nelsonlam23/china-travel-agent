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

"""Centralized runtime configuration for the China Travel Concierge agent."""

from __future__ import annotations

import functools
import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PLACEHOLDER_PROJECT_IDS = frozenset({"", "your-gcp-project-id", "placeholder"})


class AgentSettings(BaseSettings):
    """Application settings loaded from environment variables (no hardcoded secrets)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Strategic model routing: Flash for low-latency routing/tools/critic,
    # Pro for multi-city itinerary reasoning and trade-off synthesis.
    fast_model: str = Field(
        default="gemini-2.5-flash",
        alias="FAST_MODEL",
        description="Low-latency Gemini model for routing, tool calling, and critic tasks.",
    )
    planning_model: str = Field(
        default="gemini-2.5-pro",
        alias="PLANNING_MODEL",
        description="High-reasoning Gemini model for complex multi-city itinerary planning.",
    )

    # Google Cloud project & region configuration
    google_cloud_project: str = Field(default="", alias="GOOGLE_CLOUD_PROJECT")
    google_cloud_location: str = Field(default="global", alias="GOOGLE_CLOUD_LOCATION")

    # Context management & compaction settings
    compaction_interval: int = Field(default=12, alias="COMPACTION_INTERVAL")
    compaction_overlap_size: int = Field(default=3, alias="COMPACTION_OVERLAP_SIZE")
    compaction_token_threshold: int = Field(
        default=8000, alias="COMPACTION_TOKEN_THRESHOLD"
    )
    context_cache_min_tokens: int = Field(
        default=2048, alias="CONTEXT_CACHE_MIN_TOKENS"
    )
    context_cache_ttl_seconds: int = Field(
        default=1800, alias="CONTEXT_CACHE_TTL_SECONDS"
    )

    # Persistence & memory backends
    data_dir: str = Field(default=".data", alias="TRAVEL_DATA_DIR")
    session_backend: str = Field(
        default="sqlite",
        alias="SESSION_BACKEND",
        description="Session persistence backend: 'cloud_sql', 'sqlite', or 'memory'.",
    )
    memory_bank_agent_engine_id: str = Field(
        default="", alias="MEMORY_BANK_AGENT_ENGINE_ID"
    )

    # Safety, guardrails & PII redaction
    max_single_booking_usd: float = Field(
        default=25000.0, alias="MAX_SINGLE_BOOKING_USD"
    )
    enable_cloud_dlp: bool = Field(default=False, alias="ENABLE_CLOUD_DLP")
    model_armor_template_id: str = Field(default="", alias="MODEL_ARMOR_TEMPLATE_ID")

    # Observability
    service_name: str = Field(default="china-travel-agent", alias="OTEL_SERVICE_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    bq_analytics_dataset_id: str = Field(
        default="china_travel_agent_telemetry", alias="BQ_ANALYTICS_DATASET_ID"
    )

    @property
    def has_real_gcp_project(self) -> bool:
        """Return True only when a non-placeholder GCP project ID is configured."""
        return self.google_cloud_project.strip().lower() not in _PLACEHOLDER_PROJECT_IDS

    @property
    def resolved_data_dir(self) -> Path:
        """Return and ensure the local persistence directory exists."""
        base = Path(self.data_dir)
        if not base.is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            base = project_root / base
        base.mkdir(parents=True, exist_ok=True)
        return base

    @property
    def sqlite_store_path(self) -> Path:
        """Path to the persistent SQLite booking & knowledge database."""
        return self.resolved_data_dir / "china_travel_store.db"

    @property
    def sqlite_session_db_path(self) -> Path:
        """Path to the persistent SQLite ADK session database."""
        return self.resolved_data_dir / "adk_sessions.db"

    @property
    def is_cloud_run(self) -> bool:
        """Detect whether the process is executing inside Google Cloud Run."""
        return bool(os.environ.get("K_SERVICE"))


@functools.lru_cache(maxsize=1)
def get_settings() -> AgentSettings:
    """Return cached runtime settings."""
    return AgentSettings()
