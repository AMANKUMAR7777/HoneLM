"""Lightweight deterministic task router for selecting verification strategies."""

from __future__ import annotations

import re
from enum import Enum


class TaskType(str, Enum):
    MATH_LOGIC = "math_logic"
    GROUNDED_QA = "grounded_qa"
    FACTUAL_HALLUCINATION = "factual_hallucination"
    STRUCTURED_JSON = "structured_json"
    GENERAL = "general"


_JSON_HINTS = re.compile(
    r"\b(json|valid json|json object|json array|schema|fields?:|keys?:)\b",
    re.IGNORECASE,
)

_GROUNDED_HINTS = re.compile(
    r"(context:|passage:|excerpt:|document:|article:|based only on|according to the text|from the passage)",
    re.IGNORECASE,
)

_MATH_HINTS = re.compile(
    r"(\d+\s*[\+\-\*\/\%]\s*\d+|how many|how much|calculate|compute|total|average|percent|percentage|"
    r"ratio|probability|remainder|sum of|difference between|twice|half|per hour|mph|km/h|cost|profit|"
    r"discount|equation|solve for|minutes|hours|apples|marbles|dollars)",
    re.IGNORECASE,
)

_FACTUAL_HINTS = re.compile(
    r"^(who|when|where|what|which|why|did|does|is|was|were|can|how)\b",
    re.IGNORECASE,
)


def classify_task(
    prompt: str,
    *,
    context: str | None = None,
    schema: dict | None = None,
    task_hint: TaskType | str | None = None,
) -> TaskType:
    """Classify a prompt into a HoneLM verification route."""
    if task_hint is not None:
        return TaskType(task_hint)

    if schema is not None or _JSON_HINTS.search(prompt):
        return TaskType.STRUCTURED_JSON

    if context and context.strip():
        return TaskType.GROUNDED_QA

    if _GROUNDED_HINTS.search(prompt):
        return TaskType.GROUNDED_QA

    # Require either math keywords or >=2 numbers to route to math_logic
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", prompt)
    if _MATH_HINTS.search(prompt) and (len(nums) >= 1 or re.search(r"[+\-*/=]", prompt)):
        return TaskType.MATH_LOGIC

    if _FACTUAL_HINTS.search(prompt.strip()):
        return TaskType.FACTUAL_HALLUCINATION

    return TaskType.GENERAL
