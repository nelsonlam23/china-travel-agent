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

"""Active PII redaction pipeline for structured logging and memory persistence.

Uses Google Cloud Sensitive Data Protection (Cloud DLP) when enabled and
configured, combined with deterministic local regex + field-name scrubbing as
defense-in-depth and offline fallback.
"""

from __future__ import annotations

import importlib
import logging
import re
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

# Sensitive key names whose values are always masked in structured payloads.
SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "passport",
    "id_number",
    "national_id",
    "credit_card",
    "card_number",
    "cvv",
    "cvc",
    "password",
    "passwd",
    "secret",
    "api_key",
    "access_token",
    "auth_token",
    "phone",
    "mobile",
    "email",
    "ssn",
)

# Ordered deterministic scrubbing patterns (most specific first).
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_EMAIL]",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "[REDACTED_CARD]",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    ),
    (
        "[REDACTED_CN_ID]",
        re.compile(
            r"\b[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b"
        ),
    ),
    (
        "[REDACTED_PASSPORT]",
        re.compile(
            r"(?i)(passport(?:\s*(?:no|num|number|#))?\s*[:=#]?\s*)([A-Z]{1,2}\d{6,9}|\d{8,9})\b"
        ),
    ),
    (
        "[REDACTED_PHONE]",
        re.compile(
            r"(?:\+?86[\s-]?)?1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}\b|"
            r"\+?\d{1,3}[\s.-]?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"
        ),
    ),
    (
        "[REDACTED_API_KEY]",
        re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{35}|sk-[A-Za-z0-9]{20,})\b"),
    ),
)

_DEFAULT_DLP_INFO_TYPES: tuple[str, ...] = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD_NUMBER",
    "PASSPORT",
    "CHINA_RESIDENT_ID_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
)


class PiiRedactionService:
    """Scrubs sensitive travel PII before data enters logs, traces, or memory."""

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool | None = None,
        project_id: str | None = None,
        dlp_client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self._enable_cloud_dlp = (
            enable_cloud_dlp
            if enable_cloud_dlp is not None
            else settings.enable_cloud_dlp
        )
        self._project_id = (
            project_id if project_id is not None else settings.google_cloud_project
        )
        self._dlp_client = dlp_client

    def _try_cloud_dlp_deidentify(self, text: str) -> str | None:
        """Invoke Google Cloud DLP deidentify_content when enabled and available."""
        if not self._enable_cloud_dlp or not self._project_id:
            return None
        if self._project_id.lower() in {"your-gcp-project-id", "placeholder"}:
            return None

        try:
            client = self._dlp_client
            if client is None:
                dlp_v2 = importlib.import_module("google.cloud.dlp_v2")

                client = dlp_v2.DlpServiceClient()
                self._dlp_client = client

            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [{"name": t} for t in _DEFAULT_DLP_INFO_TYPES]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return str(response.item.value)
        except Exception as exc:
            # Fail safe: log warning without leaking text and continue with local redaction.
            logger.debug(
                "Cloud DLP unavailable (%s); falling back to deterministic PII redaction.",
                type(exc).__name__,
            )
            return None

    def redact_text(self, text: str) -> str:
        """Scrub PII patterns from free-form text via Cloud DLP + regex defense-in-depth."""
        if not text:
            return text

        scrubbed = self._try_cloud_dlp_deidentify(text) or text
        for replacement, pattern in _PII_PATTERNS:
            if replacement == "[REDACTED_PASSPORT]":
                scrubbed = pattern.sub(r"\1[REDACTED_PASSPORT]", scrubbed)
            else:
                scrubbed = pattern.sub(replacement, scrubbed)
        return scrubbed

    def redact_value(self, value: Any, *, key_hint: str = "") -> Any:
        """Recursively redact sensitive fields and string values in nested structures."""
        lower_key = key_hint.lower()
        if lower_key and any(token in lower_key for token in SENSITIVE_KEY_TOKENS):
            # Allow non-sensitive 2-3 letter ISO passport country codes while
            # redacting actual passport numbers and other sensitive fields.
            if lower_key == "passport_country_code":
                return value
            return "[REDACTED]"

        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {
                str(k): self.redact_value(v, key_hint=str(k)) for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        return value


_default_redactor = PiiRedactionService()


def get_pii_redactor() -> PiiRedactionService:
    """Return process-wide PiiRedactionService instance."""
    return _default_redactor
