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

"""Secure secret resolution backed by Google Cloud Secret Manager.

Secrets are never hardcoded or assigned literal fallback strings. Resolution order:
1. Runtime environment variable (e.g., Cloud Run secret_key_ref injection or local dev).
2. Google Cloud Secret Manager (`projects/{project}/secrets/{secret_id}/versions/{version}`).
3. Explicit failure (`SecretResolutionError`) if `required=True` and unresolved.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)


class SecretResolutionError(RuntimeError):
    """Raised when a required secret cannot be resolved from env or Secret Manager."""


class SecretManagerClient:
    """Thread-safe wrapper around Google Cloud Secret Manager with TTL caching."""

    def __init__(
        self,
        project_id: str | None = None,
        cache_ttl_seconds: int = 300,
        client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self._project_id = (
            project_id if project_id is not None else settings.google_cloud_project
        )
        self._cache_ttl_seconds = cache_ttl_seconds
        self._client = client
        self._cache: dict[tuple[str, str], tuple[str, float]] = {}
        self._lock = threading.Lock()

    def _get_gcp_client(self) -> Any:
        if self._client is None:
            from google.cloud import secretmanager_v1

            self._client = secretmanager_v1.SecretManagerServiceClient()
        return self._client

    def get_secret(
        self,
        *,
        secret_id: str,
        env_var: str | None = None,
        version: str = "latest",
        required: bool = False,
    ) -> str | None:
        """Resolve a secret without ever logging its plaintext value.

        Args:
            secret_id: The Google Cloud Secret Manager secret identifier.
            env_var: Optional environment variable name checked first (e.g., injected
                via Cloud Run `secret_key_ref` or set locally for development).
            version: Secret Manager version selector (default ``latest``).
            required: If True, raises ``SecretResolutionError`` when unavailable.

        Returns:
            The resolved secret string, or ``None`` if optional and unavailable.
        """
        if env_var:
            env_value = os.environ.get(env_var)
            if env_value:
                return env_value

        cache_key = (secret_id, version)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached and now < cached[1]:
                return cached[0]

        project_id = self._project_id.strip()
        if project_id and project_id.lower() not in {
            "your-gcp-project-id",
            "placeholder",
        }:
            resource_name = (
                f"projects/{project_id}/secrets/{secret_id}/versions/{version}"
            )
            try:
                client = self._get_gcp_client()
                response = client.access_secret_version(name=resource_name)
                secret_value = response.payload.data.decode("utf-8")
                with self._lock:
                    self._cache[cache_key] = (
                        secret_value,
                        now + self._cache_ttl_seconds,
                    )
                return secret_value
            except Exception as exc:
                logger.warning(
                    "Unable to retrieve secret '%s' from Secret Manager: %s",
                    secret_id,
                    type(exc).__name__,
                )
                if required:
                    raise SecretResolutionError(
                        f"Required secret '{secret_id}' could not be retrieved from "
                        f"Secret Manager or environment variable '{env_var}'."
                    ) from exc

        if required:
            raise SecretResolutionError(
                f"Required secret '{secret_id}' is missing. Configure Secret Manager "
                f"or set environment variable '{env_var}'."
            )
        return None


def resolve_database_password(
    secret_client: SecretManagerClient | None = None,
    *,
    required: bool = False,
) -> str | None:
    """Resolve the Cloud SQL session database password from Secret Manager or env."""
    client = secret_client or SecretManagerClient()
    project_name = os.environ.get("PROJECT_NAME", "china-travel-agent")
    return client.get_secret(
        secret_id=f"{project_name}-db-password",
        env_var="DB_PASS",
        required=required,
    )


def resolve_travel_partner_api_key(
    secret_client: SecretManagerClient | None = None,
) -> str | None:
    """Resolve optional external travel partner API key via Secret Manager.

    Returns ``None`` in strictly synthetic demo mode when no partner key is configured.
    """
    client = secret_client or SecretManagerClient()
    project_name = os.environ.get("PROJECT_NAME", "china-travel-agent")
    return client.get_secret(
        secret_id=f"{project_name}-travel-partner-api-key",
        env_var="TRAVEL_PARTNER_API_KEY",
        required=False,
    )
