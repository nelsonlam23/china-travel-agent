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

"""Unit tests verifying FastAPI health endpoint and HTTP security headers."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.fast_api_app import app


def test_healthz_endpoint_and_security_headers() -> None:
    """Verify /healthz returns non-sensitive metadata with strict HTTP security headers."""
    client = TestClient(app)
    response = client.get("/healthz")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "china-travel-agent"
    assert body["fast_model"] == "gemini-2.5-flash"
    assert body["planning_model"] == "gemini-2.5-pro"

    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "no-referrer"
    assert response.headers.get("Cache-Control") == "no-store"
    assert "frame-ancestors 'none'" in (
        response.headers.get("Content-Security-Policy") or ""
    )
