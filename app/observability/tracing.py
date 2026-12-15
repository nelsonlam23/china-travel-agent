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

"""OpenTelemetry distributed tracing setup with Google Cloud Trace / OTLP export."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode, Tracer

from app.config import get_settings

logger = logging.getLogger(__name__)
_TRACING_CONFIGURED = False


def configure_tracing(
    *,
    service_name: str | None = None,
    extra_span_processor: SpanProcessor | None = None,
) -> TracerProvider:
    """Initialize an OpenTelemetry TracerProvider with Cloud Trace or OTLP export.

    Args:
        service_name: Logical service name attached to every exported span.
        extra_span_processor: Optional processor (e.g., ``SimpleSpanProcessor`` with
            ``InMemorySpanExporter`` in unit tests).

    Returns:
        The active OpenTelemetry ``TracerProvider``.
    """
    global _TRACING_CONFIGURED
    settings = get_settings()
    resolved_service = service_name or settings.service_name

    current_provider = trace.get_tracer_provider()
    if isinstance(current_provider, TracerProvider):
        if extra_span_processor is not None:
            current_provider.add_span_processor(extra_span_processor)
        _TRACING_CONFIGURED = True
        return current_provider

    resource = Resource.create(
        {
            "service.name": resolved_service,
            "service.version": os.environ.get("AGENT_VERSION", "0.1.0"),
        }
    )
    provider = TracerProvider(resource=resource)

    if extra_span_processor is not None:
        provider.add_span_processor(extra_span_processor)

    # Export to Google Cloud Trace when running against a real GCP project.
    if (
        settings.has_real_gcp_project
        and os.environ.get("OTEL_SDK_DISABLED", "false").lower() != "true"
        and os.environ.get("ENABLE_CLOUD_TRACE_EXPORTER", "true").lower() == "true"
    ):
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            exporter = CloudTraceSpanExporter(project_id=settings.google_cloud_project)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception as exc:
            logger.debug(
                "CloudTraceSpanExporter not attached (%s); continuing with local spans.",
                type(exc).__name__,
            )
    elif os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter()))
        except Exception as exc:
            logger.debug("OTLPSpanExporter not attached (%s).", type(exc).__name__)

    trace.set_tracer_provider(provider)
    _TRACING_CONFIGURED = True
    return provider


def get_tracer(name: str = "china_travel_agent") -> Tracer:
    """Return an OpenTelemetry Tracer, ensuring a TracerProvider is configured."""
    if not _TRACING_CONFIGURED:
        configure_tracing()
    return trace.get_tracer(name)


def get_current_trace_context() -> dict[str, str]:
    """Extract hex trace_id and span_id from the active OpenTelemetry span, if any."""
    span = trace.get_current_span()
    span_ctx = span.get_span_context() if span is not None else None
    if span_ctx is not None and span_ctx.is_valid:
        return {
            "trace_id": format(span_ctx.trace_id, "032x"),
            "span_id": format(span_ctx.span_id, "016x"),
        }
    return {}


@contextlib.contextmanager
def traced_span(
    span_name: str,
    *,
    attributes: dict[str, Any] | None = None,
    tracer_name: str = "china_travel_agent",
) -> Iterator[Span]:
    """Context manager creating a linked OpenTelemetry span with safe attributes."""
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, value in attributes.items():
                if isinstance(value, (str, int, float, bool)):
                    span.set_attribute(key, value)
                elif value is not None:
                    span.set_attribute(key, str(value))
        try:
            yield span
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
