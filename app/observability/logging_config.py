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

"""Structured JSON logging with Cloud Logging trace correlation and PII redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from app.config import get_settings
from app.observability.pii_redaction import PiiRedactionService, get_pii_redactor
from app.observability.tracing import get_current_trace_context


class StructuredJsonFormatter(logging.Formatter):
    """Formats every log record as a single-line Cloud Logging-compatible JSON object."""

    def __init__(self, redactor: PiiRedactionService | None = None) -> None:
        super().__init__()
        self._redactor = redactor or get_pii_redactor()
        self._settings = get_settings()

    def format(self, record: logging.LogRecord) -> str:
        raw_message = record.getMessage()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "service": self._settings.service_name,
            "message": self._redactor.redact_text(raw_message),
        }

        structured_fields = getattr(record, "structured_fields", None)
        if isinstance(structured_fields, dict):
            redacted_fields = self._redactor.redact_value(structured_fields)
            payload.update(redacted_fields)

        trace_ctx = get_current_trace_context()
        if trace_ctx:
            payload["trace_id"] = trace_ctx["trace_id"]
            payload["span_id"] = trace_ctx["span_id"]
            if self._settings.has_real_gcp_project:
                payload["logging.googleapis.com/trace"] = (
                    f"projects/{self._settings.google_cloud_project}"
                    f"/traces/{trace_ctx['trace_id']}"
                )
                payload["logging.googleapis.com/spanId"] = trace_ctx["span_id"]

        if record.exc_info:
            payload["exception"] = self._redactor.redact_text(
                self.formatException(record.exc_info)
            )

        return json.dumps(payload, default=str, ensure_ascii=False)


class StructuredLogger:
    """Ergonomic wrapper emitting rich JSON metadata records with PII redaction."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def log_event(
        self,
        event_type: str,
        *,
        level: int = logging.INFO,
        message: str | None = None,
        **fields: Any,
    ) -> None:
        """Emit a structured JSON log entry with an explicit event_type."""
        extra_fields = {"event_type": event_type, **fields}
        self._logger.log(
            level,
            message or event_type,
            extra={"structured_fields": extra_fields},
        )

    def info(self, event_type: str, message: str | None = None, **fields: Any) -> None:
        self.log_event(event_type, level=logging.INFO, message=message, **fields)

    def warning(
        self, event_type: str, message: str | None = None, **fields: Any
    ) -> None:
        self.log_event(event_type, level=logging.WARNING, message=message, **fields)

    def error(self, event_type: str, message: str | None = None, **fields: Any) -> None:
        self.log_event(event_type, level=logging.ERROR, message=message, **fields)


def configure_structured_logging(level: str | None = None) -> logging.Logger:
    """Configure the ``china_travel_agent`` root logger with JSON formatting."""
    settings = get_settings()
    resolved_level = getattr(
        logging, (level or settings.log_level).upper(), logging.INFO
    )
    root = logging.getLogger("china_travel_agent")
    root.setLevel(resolved_level)
    if not any(
        isinstance(getattr(h, "formatter", None), StructuredJsonFormatter)
        for h in root.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        root.addHandler(handler)
    root.propagate = False
    return root


def get_structured_logger(name: str = "china_travel_agent") -> StructuredLogger:
    """Return a structured JSON logger under the ``china_travel_agent`` namespace."""
    configure_structured_logging()
    full_name = (
        name if name.startswith("china_travel_agent") else f"china_travel_agent.{name}"
    )
    return StructuredLogger(logging.getLogger(full_name))
