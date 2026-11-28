"""Unit tests for HoneLM sandbox, router, validators, and engine routing."""

from __future__ import annotations

import json
from dataclasses import dataclass

from honelm.calibrator import HoneConfig
from honelm.client import LLMResponse
from honelm.engine import HoneEngine
from honelm.router import TaskType, classify_task
from honelm.sandbox import SafeEvaluator
from honelm.validators import extract_final_number, extract_json, quote_in_context, validate_json_schema


def test_sandbox_arithmetic_and_assignments() -> None:
    ev = SafeEvaluator()
    res = ev.eval_program("price = 12 * 3\ndiscount = price * 0.25\nresult = price - discount")
    assert res.ok
    assert res.value == 27.0


def test_sandbox_blocks_unsafe_code() -> None:
    ev = SafeEvaluator()
    for bad in [
        "__import__('os').system('echo hi')",
        "open('x.txt', 'w')",
        "2 ** 5000",
    ]:
        res = ev.eval_program(bad)
        assert not res.ok


def test_router_classifications() -> None:
    assert classify_task("A train travels 65 mph for 3 hours. How many miles does it go?") == TaskType.MATH_LOGIC
    assert classify_task("What is the capital?", context="France's capital is Paris.") == TaskType.GROUNDED_QA
    assert classify_task("Return a valid JSON object with keys name and age.") == TaskType.STRUCTURED_JSON
    assert classify_task("When did Abraham Lincoln send his first email?") == TaskType.FACTUAL_HALLUCINATION


def test_validators() -> None:
    assert extract_final_number("Blah blah\nFinal Answer: 1,250.00") == "1250"
    parsed, err = extract_json("```json\n{\"ok\": true, \"count\": 3}\n```")
    assert err is None
    report = validate_json_schema(
        parsed,
        {
            "type": "object",
            "required": ["ok", "count"],
            "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer", "minimum": 1}},
            "additionalProperties": False,
        },
    )
    assert report.valid
    assert quote_in_context("Revenue grew 14% in Q3.", "In 2024, revenue grew 14% in Q3 across Europe.") == 1.0


@dataclass
class _StubClient:
    responses: list[str]
    model: str = "stub-1b"

    def __post_init__(self) -> None:
        self.idx = 0

    def generate(self, prompt: str, **kwargs) -> LLMResponse:  # noqa: ANN003
        text = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return LLMResponse(text=text, prompt_tokens=10, completion_tokens=10, latency_ms=1.0)


def test_engine_json_repair_flow() -> None:
    client = _StubClient(
        responses=[
            '{"name": "alpha"}',  # missing count
            json.dumps({"name": "alpha", "count": 4}),
        ]
    )
    engine = HoneEngine(client, HoneConfig(max_json_repairs=2))
    schema = {
        "type": "object",
        "required": ["name", "count"],
        "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
        "additionalProperties": False,
    }
    res = engine.generate("Return JSON with name and count.", schema=schema)
    assert res.verification_passed
    assert json.loads(res.answer) == {"name": "alpha", "count": 4}
    assert res.llm_calls == 2
