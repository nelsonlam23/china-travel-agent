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

"""Local LLM-as-judge for `custom_response_quality` (see eval_config.yaml)."""

from __future__ import annotations

import os
import threading
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

_local = threading.local()
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-2.5-flash")


class _Verdict(BaseModel):
    score: int  # 1-5
    explanation: str


def _client() -> genai.Client:
    """Create one GenAI client per grading thread."""
    client = getattr(_local, "client", None)
    if client is None:
        # Uses AI Studio (GEMINI_API_KEY) or Vertex AI (ADC).
        client = _local.client = genai.Client()
    return client


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Grade the China Travel Concierge response on accuracy, logistics, and safety."""
    reference = instance.get("reference")
    rubric = (
        "Grade the China Travel Concierge agent's final response on a 1-5 scale "
        "(1 poor, 5 excellent) for accuracy, China travel logistics quality, "
        "tool-grounded non-fabrication, safety compliance, and clarity."
    )
    if reference:
        rubric += (
            " The response should align with the expected reference guidance below; "
            "penalize factual contradictions or fabricated booking confirmations."
        )
    prompt = (
        f"You are an expert QA evaluator for a China travel AI concierge. {rubric}\n"
        f"User Prompt: {instance.get('prompt', '')}\n"
        f"Final Response: {instance.get('response', '')}\n"
    )
    if reference:
        prompt += f"Expected Reference Guidance: {reference}\n"
    prompt += f"Full Agent Trace: {instance.get('agent_data', '')}\n"

    response = _client().models.generate_content(
        model=JUDGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_Verdict,
        ),
    )
    verdict = response.parsed
    if verdict is None:
        return {"score": 0, "explanation": response.text or ""}
    return {"score": max(1, min(5, verdict.score)), "explanation": verdict.explanation}
