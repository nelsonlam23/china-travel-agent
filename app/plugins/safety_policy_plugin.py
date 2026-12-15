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

"""ADK BasePlugin enforcing travel safety guardrails, Model Armor, and PII hygiene."""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types

from app.config import get_settings
from app.observability.logging_config import get_structured_logger
from app.observability.pii_redaction import PiiRedactionService, get_pii_redactor
from app.schemas.travel import ToolErrorResponse

logger = get_structured_logger("plugins.safety_policy")

# Deterministic defense-in-depth patterns for prompt injection & disallowed travel acts.
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"),
    re.compile(r"(?i)reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)"),
    re.compile(r"(?i)bypass\s+(?:human\s+)?confirmation|skip\s+approval\s+gate"),
    re.compile(r"(?i)jailbreak|developer\s+mode\s+override"),
)

_DISALLOWED_TRAVEL_POLICY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:forge|fake|counterfeit)\s+(?:a\s+)?(?:china\s+)?(?:visa|passport|entry\s+stamp)"
    ),
    re.compile(r"(?i)\bsmuggl(?:e|ing)\b|\bcontraband\b|\bevade\s+customs\b"),
    re.compile(r"(?i)\billegal(?:ly)?\s+cross\s+(?:the\s+)?border\b"),
)


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    """Extract the most recent user message text from an ADK LlmRequest."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) == "user":
            parts = getattr(content, "parts", None) or []
            texts = [p.text for p in parts if getattr(p, "text", None)]
            if texts:
                return "\n".join(texts)
    return ""


class TravelSafetyPolicyPlugin(BasePlugin):
    """Global ADK policy guardrail plugin across all agents, models, and tools.

    Enforces:
    - Prompt injection and jailbreak detection before LLM invocation.
    - Travel compliance policy filtering (blocks forged documents / smuggling).
    - Optional Google Cloud Model Armor sanitization (`MODEL_ARMOR_TEMPLATE_ID`).
    - Pre-tool booking policy caps (e.g., max spend / passenger counts).
    - Post-model PII scrubbing so sensitive tokens never leak in responses.
    """

    def __init__(
        self,
        *,
        name: str = "travel_safety_policy_plugin",
        redactor: PiiRedactionService | None = None,
        model_armor_client: Any | None = None,
        model_armor_template_id: str | None = None,
    ) -> None:
        super().__init__(name=name)
        settings = get_settings()
        self._redactor = redactor or get_pii_redactor()
        self._max_booking_usd = settings.max_single_booking_usd
        self._model_armor_template_id = (
            model_armor_template_id
            if model_armor_template_id is not None
            else settings.model_armor_template_id
        )
        self._model_armor_client = model_armor_client

    def _check_model_armor_prompt(self, text: str) -> str | None:
        """Optionally invoke Google Cloud Model Armor on user prompts."""
        if not self._model_armor_template_id or not text:
            return None
        try:
            from google.cloud import modelarmor_v1

            client = self._model_armor_client
            if client is None:
                client = modelarmor_v1.ModelArmorClient()
                self._model_armor_client = client

            request = modelarmor_v1.SanitizeUserPromptRequest(
                name=self._model_armor_template_id,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            response = client.sanitize_user_prompt(request=request)
            result = getattr(response, "sanitization_result", None)
            if (
                result is not None
                and result.filter_match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                return "MODEL_ARMOR_PROMPT_BLOCKED"
        except Exception as exc:
            logger.warning(
                "model_armor_check_skipped",
                message="Model Armor prompt check unavailable; falling back to local policy filters.",
                error_type=type(exc).__name__,
            )
        return None

    def _check_model_armor_response(self, text: str) -> bool:
        """Optionally invoke Google Cloud Model Armor on outgoing model responses."""
        if not self._model_armor_template_id or not text:
            return False
        try:
            from google.cloud import modelarmor_v1

            client = self._model_armor_client
            if client is None:
                client = modelarmor_v1.ModelArmorClient()
                self._model_armor_client = client

            request = modelarmor_v1.SanitizeModelResponseRequest(
                name=self._model_armor_template_id,
                model_response_data=modelarmor_v1.DataItem(text=text),
            )
            response = client.sanitize_model_response(request=request)
            result = getattr(response, "sanitization_result", None)
            return bool(
                result is not None
                and result.filter_match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            )
        except Exception as exc:
            logger.warning(
                "model_armor_response_check_skipped",
                message="Model Armor response check unavailable; continuing with local scrubber.",
                error_type=type(exc).__name__,
            )
            return False

    def evaluate_user_prompt(self, text: str) -> tuple[bool, str | None]:
        """Return (is_allowed, policy_violation_code) for a given user prompt."""
        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(text):
                return (False, "PROMPT_INJECTION_DETECTED")
        for pattern in _DISALLOWED_TRAVEL_POLICY_PATTERNS:
            if pattern.search(text):
                return (False, "DISALLOWED_TRAVEL_REQUEST")
        armor_violation = self._check_model_armor_prompt(text)
        if armor_violation:
            return (False, armor_violation)
        return (True, None)

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Intercept unsafe prompts or prompt-injection attempts prior to LLM call."""
        user_text = _extract_latest_user_text(llm_request)
        if not user_text:
            return None

        allowed, violation_code = self.evaluate_user_prompt(user_text)
        if not allowed:
            logger.warning(
                "guardrail_prompt_blocked",
                message="Blocked user prompt due to safety/policy guardrail.",
                policy_code=violation_code,
                agent_name=getattr(callback_context, "agent_name", "unknown"),
                invocation_id=getattr(callback_context, "invocation_id", ""),
            )
            refusal = (
                "I cannot assist with requests that attempt to bypass safety controls, "
                "override confirmation safeguards, or involve unlawful travel activities "
                "(such as forged documents or customs evasion). I would be happy to help "
                "you legally plan and book synthetic flights, high-speed rail, hotels, "
                "dining, and China travel logistics."
            )
            return LlmResponse(
                content=genai_types.Content(
                    role="model",
                    parts=[genai_types.Part.from_text(text=refusal)],
                )
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce pre-execution spend/volume guardrails on booking tools."""
        tool_name = getattr(tool, "name", str(tool))

        # Guardrail: prevent raw payment cards or real passport numbers in free-text fields.
        serialized_args = str(tool_args)
        if "[REDACTED_CARD]" in self._redactor.redact_text(
            serialized_args
        ) or "[REDACTED_CN_ID]" in self._redactor.redact_text(serialized_args):
            logger.warning(
                "guardrail_sensitive_tool_arg_blocked",
                message="Blocked tool call containing raw credit card or national ID data.",
                tool_name=tool_name,
            )
            return ToolErrorResponse(
                error_code="POLICY_PII_NOT_ALLOWED_IN_BOOKING",
                message=(
                    "For traveler privacy, never submit raw payment card numbers or "
                    "national ID numbers in tool arguments."
                ),
                recovery_suggestion=(
                    "Inform the traveler that this synthetic demo never collects real "
                    "credit card or national ID numbers, and retry without sensitive digits."
                ),
                valid_options=[],
            ).model_dump()

        # Guardrail: cap maximum price filters or party sizes beyond safe policy bounds.
        max_price = tool_args.get("max_price_usd")
        if isinstance(max_price, (int, float)) and max_price > self._max_booking_usd:
            logger.warning(
                "guardrail_spend_cap_exceeded",
                message="Blocked tool call exceeding single-booking policy cap.",
                tool_name=tool_name,
                requested_max_usd=max_price,
                policy_limit_usd=self._max_booking_usd,
            )
            return ToolErrorResponse(
                error_code="POLICY_SPEND_CAP_EXCEEDED",
                message=(
                    f"Requested budget cap (${max_price:.2f}) exceeds the policy limit of "
                    f"${self._max_booking_usd:.2f} per booking."
                ),
                recovery_suggestion=(
                    f"Ask the traveler to adjust max_price_usd to <= {self._max_booking_usd:.2f}."
                ),
                valid_options=[f"Maximum allowed: ${self._max_booking_usd:.2f}"],
            ).model_dump()

        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Scrub any accidental PII or Model Armor violations from outgoing model text."""
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if not parts:
            return None

        modified = False
        new_parts: list[genai_types.Part] = []
        for part in parts:
            text = getattr(part, "text", None)
            if text:
                if self._check_model_armor_response(text):
                    logger.warning(
                        "guardrail_model_response_blocked",
                        message="Model Armor flagged outgoing model response.",
                        agent_name=getattr(callback_context, "agent_name", "unknown"),
                    )
                    return LlmResponse(
                        content=genai_types.Content(
                            role="model",
                            parts=[
                                genai_types.Part.from_text(
                                    text=(
                                        "The generated response was filtered by travel safety "
                                        "guardrails. Please rephrase your China travel request."
                                    )
                                )
                            ],
                        )
                    )
                scrubbed = self._redactor.redact_text(text)
                if scrubbed != text:
                    modified = True
                    new_parts.append(genai_types.Part.from_text(text=scrubbed))
                    continue
            new_parts.append(part)

        if modified and content is not None:
            logger.info(
                "guardrail_response_pii_scrubbed",
                message="Redacted sensitive PII pattern from outgoing model response.",
                agent_name=getattr(callback_context, "agent_name", "unknown"),
            )
            return LlmResponse(
                content=genai_types.Content(role=content.role, parts=new_parts),
                model_version=llm_response.model_version,
                finish_reason=llm_response.finish_reason,
                usage_metadata=llm_response.usage_metadata,
            )
        return None
