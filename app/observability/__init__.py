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

"""Observability package: structured JSON logging, OpenTelemetry tracing, PII redaction."""

from app.observability.logging_config import (
    StructuredJsonFormatter,
    StructuredLogger,
    configure_structured_logging,
    get_structured_logger,
)
from app.observability.pii_redaction import PiiRedactionService, get_pii_redactor
from app.observability.tracing import (
    configure_tracing,
    get_current_trace_context,
    get_tracer,
    traced_span,
)

__all__ = [
    "PiiRedactionService",
    "StructuredJsonFormatter",
    "StructuredLogger",
    "configure_structured_logging",
    "configure_tracing",
    "get_current_trace_context",
    "get_pii_redactor",
    "get_structured_logger",
    "get_tracer",
    "traced_span",
]
