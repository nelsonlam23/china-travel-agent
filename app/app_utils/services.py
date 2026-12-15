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

"""Process-wide ADK session, memory, and artifact services shared across surfaces.

Registered under ``shared://`` so ADK web routes, A2A JSON-RPC endpoints, and
in-process runners all share the same persistent state.
"""

from __future__ import annotations

import functools
import os
from urllib.parse import quote

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.cli.utils.service_factory import create_session_service_from_options
from google.adk.memory import InMemoryMemoryService, VertexAiMemoryBankService
from google.adk.sessions import DatabaseSessionService, InMemorySessionService

from app.config import get_settings
from app.observability.logging_config import get_structured_logger
from app.security.secrets import resolve_database_password

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"

_AGENT_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
_logger = get_structured_logger("app_utils.services")


@functools.cache
def get_session_service():
    """Return process-wide persistent session service.

    Resolution priority:
    1. Cloud SQL PostgreSQL (`INSTANCE_CONNECTION_NAME` + Secret Manager `DB_PASS`).
    2. Explicit `SESSION_BACKEND=memory` -> `InMemorySessionService` (ephemeral tests).
    3. Default local persistence -> SQLite `DatabaseSessionService` (`sqlite+aiosqlite`).
    """
    settings = get_settings()
    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME")
    db_pass = resolve_database_password(required=bool(instance_connection_name))

    if instance_connection_name and db_pass:
        encoded_user = quote(db_user, safe="")
        encoded_pass = quote(db_pass, safe="")
        encoded_instance = instance_connection_name.replace(":", "%3A")
        session_service_uri = (
            f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
            f"/{db_name}?host=/cloudsql/{encoded_instance}"
        )
        _logger.info(
            "session_service_initialized",
            message="Using Cloud SQL PostgreSQL persistent session backend.",
            backend="cloud_sql_postgres",
        )
        return create_session_service_from_options(
            base_dir=_AGENT_DIR, session_service_uri=session_service_uri
        )

    if settings.session_backend.lower() == "memory":
        return InMemorySessionService()

    sqlite_path = settings.sqlite_session_db_path
    sqlite_uri = f"sqlite+aiosqlite:///{sqlite_path}"
    _logger.info(
        "session_service_initialized",
        message="Using persistent SQLite DatabaseSessionService backend.",
        backend="sqlite_database",
        db_file=sqlite_path.name,
    )
    return DatabaseSessionService(db_url=sqlite_uri)


@functools.cache
def get_memory_service():
    """Return Vertex AI Memory Bank when configured, else InMemoryMemoryService."""
    settings = get_settings()
    if settings.has_real_gcp_project and settings.memory_bank_agent_engine_id:
        _logger.info(
            "memory_service_initialized",
            message="Using VertexAiMemoryBankService for cross-session memory.",
            backend="vertex_ai_memory_bank",
        )
        return VertexAiMemoryBankService(
            project=settings.google_cloud_project,
            location=os.environ.get("GOOGLE_CLOUD_REGION", "us-central1"),
            agent_engine_id=settings.memory_bank_agent_engine_id,
        )
    return InMemoryMemoryService()


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
