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

"""ADK observability plugin capturing structured Intent vs. Outcome telemetry & OTel spans."""

from __future__ import annotations

import time
from typing import Any

from google.adk.agents import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types
from opentelemetry.trace import Status, StatusCode

from app.observability.logging_config import StructuredLogger, get_structured_logger
from app.observability.pii_redaction import PiiRedactionService, get_pii_redactor
from app.observability.tracing import get_tracer


class AgentObservabilityPlugin(BasePlugin):
    """Cross-cutting ADK plugin recording distributed spans and Intent vs. Outcome logs.

    For every agent execution and tool invocation, this plugin:
    1. Logs the *intended* action (`agent_intent` / `tool_intent`) with PII-redacted
       arguments prior to execution.
    2. Opens a linked OpenTelemetry span (`agent.execute.<name>` / `tool.execute.<name>`).
    3. Logs the *actual* outcome (`agent_outcome` / `tool_outcome`) with latency,
       result status, error codes, and an explicit ``intent_outcome_match`` signal.
    """

    def __init__(
        self,
        *,
        name: str = "agent_observability_plugin",
        logger: StructuredLogger | None = None,
        redactor: PiiRedactionService | None = None,
    ) -> None:
        super().__init__(name=name)
        self._logger = logger or get_structured_logger("plugins.observability")
        self._redactor = redactor or get_pii_redactor()
        self._tracer = get_tracer("china_travel_agent.observability")
        self._inflight_agents: dict[str, tuple[float, Any]] = {}
        self._inflight_tools: dict[str, tuple[float, Any, dict[str, Any]]] = {}

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> genai_types.Content | None:
        """Record agent intent and start a linked OpenTelemetry span."""
        invocation_id = getattr(callback_context, "invocation_id", "unknown")
        key = f"{invocation_id}:{agent.name}"
        model_attr = getattr(agent, "model", "workflow")
        model_name = getattr(model_attr, "model", str(model_attr))
        session = getattr(callback_context, "session", None)
        session_id = getattr(session, "id", "")

        span = self._tracer.start_span(
            f"agent.execute.{agent.name}",
            attributes={
                "gen_ai.agent.name": agent.name,
                "gen_ai.request.model": model_name,
                "session.id": session_id,
                "invocation.id": invocation_id,
            },
        )
        self._inflight_agents[key] = (time.perf_counter(), span)

        self._logger.info(
            "agent_intent",
            message=f"Agent '{agent.name}' beginning execution.",
            agent_name=agent.name,
            model=model_name,
            session_id=session_id,
            invocation_id=invocation_id,
            intended_action=f"execute_agent:{agent.name}",
        )
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> genai_types.Content | None:
        """Record actual agent outcome, latency, and close OTel span."""
        invocation_id = getattr(callback_context, "invocation_id", "unknown")
        key = f"{invocation_id}:{agent.name}"
        started = self._inflight_agents.pop(key, None)
        latency_ms = 0.0
        if started is not None:
            start_ts, span = started
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            span.set_attribute("agent.latency_ms", latency_ms)
            span.set_status(Status(StatusCode.OK))
            span.end()

        self._logger.info(
            "agent_outcome",
            message=f"Agent '{agent.name}' completed execution.",
            agent_name=agent.name,
            invocation_id=invocation_id,
            actual_outcome="completed",
            latency_ms=latency_ms,
            intent_outcome_match=True,
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Record tool execution intent with PII-redacted planned arguments."""
        tool_name = getattr(tool, "name", str(tool))
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        key = f"{invocation_id}:{tool_name}"
        redacted_args = self._redactor.redact_value(tool_args)

        span = self._tracer.start_span(
            f"tool.execute.{tool_name}",
            attributes={
                "tool.name": tool_name,
                "invocation.id": invocation_id,
            },
        )
        self._inflight_tools[key] = (time.perf_counter(), span, redacted_args)

        self._logger.info(
            "tool_intent",
            message=f"Intended tool call '{tool_name}'.",
            tool_name=tool_name,
            invocation_id=invocation_id,
            intended_action=f"invoke_tool:{tool_name}",
            planned_args=redacted_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record actual tool outcome and compare against recorded intent."""
        tool_name = getattr(tool, "name", str(tool))
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        key = f"{invocation_id}:{tool_name}"
        started = self._inflight_tools.pop(key, None)

        latency_ms = 0.0
        planned_args: dict[str, Any] = {}
        span = None
        if started is not None:
            start_ts, span, planned_args = started
            latency_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)

        actual_status = (
            str(result.get("status", "unknown"))
            if isinstance(result, dict)
            else "completed"
        )
        error_code = (
            str(result.get("error_code", "")) if isinstance(result, dict) else ""
        )
        intent_outcome_match = actual_status in {
            "success",
            "confirmed",
            "cancelled",
            "completed",
        }

        if span is not None:
            span.set_attribute("tool.latency_ms", latency_ms)
            span.set_attribute("tool.outcome.status", actual_status)
            span.set_attribute("tool.intent_outcome_match", intent_outcome_match)
            if error_code:
                span.set_attribute("tool.error_code", error_code)
                span.set_status(Status(StatusCode.ERROR, error_code))
            else:
                span.set_status(Status(StatusCode.OK))
            span.end()

        self._logger.info(
            "tool_outcome",
            message=f"Completed tool call '{tool_name}' with status '{actual_status}'.",
            tool_name=tool_name,
            invocation_id=invocation_id,
            intended_action=f"invoke_tool:{tool_name}",
            planned_args=planned_args,
            actual_status=actual_status,
            error_code=error_code or None,
            latency_ms=latency_ms,
            intent_outcome_match=intent_outcome_match,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Capture unhandled tool exceptions in structured logs and OTel spans."""
        tool_name = getattr(tool, "name", str(tool))
        invocation_id = getattr(tool_context, "invocation_id", "unknown")
        key = f"{invocation_id}:{tool_name}"
        started = self._inflight_tools.pop(key, None)

        if started is not None:
            _, span, _ = started
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
            span.end()

        self._logger.error(
            "tool_execution_exception",
            message=f"Unhandled exception while executing tool '{tool_name}'.",
            tool_name=tool_name,
            invocation_id=invocation_id,
            error_type=type(error).__name__,
            intent_outcome_match=False,
        )
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        """Log structured telemetry when an upstream LLM error occurs."""
        self._logger.error(
            "model_execution_exception",
            message="Upstream LLM call raised an exception.",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            invocation_id=getattr(callback_context, "invocation_id", "unknown"),
            error_type=type(error).__name__,
            intent_outcome_match=False,
        )
        return None
