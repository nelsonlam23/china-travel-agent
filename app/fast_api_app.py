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

"""FastAPI serving entrypoint with A2A routes, Cloud Trace, and security headers."""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator

from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Response
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner
from starlette.middleware.base import BaseHTTPMiddleware

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.config import get_settings
from app.memory.async_memory import async_memory_consolidator
from app.observability.logging_config import configure_structured_logging
from app.observability.tracing import configure_tracing

load_dotenv()
configure_structured_logging()

# Strict CORS allow-list: never default to wildcard '*'.
_raw_origins = os.getenv("ALLOW_ORIGINS", "")
allow_origins = [
    origin.strip()
    for origin in _raw_origins.split(",")
    if origin.strip() and origin.strip() != "*"
] or None

otel_to_cloud = True
# Record full traces per request on Cloud Run instead of default 1-per-10s sampling.
os.environ.setdefault("OTEL_TRACES_SAMPLER", "always_on")

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach defensive HTTP security headers to every API response.

    TODO(security): Production Cloud Run deployments enforce IAM authentication
    (or Identity-Aware Proxy) at the ingress layer; add per-route JWT/OIDC
    validation and distributed rate limiting (e.g., Cloud Armor) before exposing
    this demo service to unauthenticated public internet traffic.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'",
        )
        return response


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        memory_service=services.get_memory_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    try:
        yield
    finally:
        await async_memory_consolidator.drain()


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=otel_to_cloud,
    lifespan=lifespan,
)
configure_tracing()
app.add_middleware(SecurityHeadersMiddleware)
app.title = "china-travel-agent"
app.description = (
    "Multi-agent China Travel Concierge API supporting ADK SSE streaming and A2A."
)


@app.get("/healthz", tags=["health"])
async def healthz() -> dict[str, str]:
    """Liveness endpoint returning non-sensitive service metadata."""
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.service_name,
        "fast_model": settings.fast_model,
        "planning_model": settings.planning_model,
    }


if __name__ == "__main__":
    import uvicorn

    # Bind loopback by default for safe local testing; Cloud Run sets --host 0.0.0.0 in Dockerfile.
    uvicorn.run(app, host="127.0.0.1", port=8000)
