"""Unit tests for HoneLM sandbox, router, validators, and engine routing."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from unittest.mock import patch

from honelm.calibrator import HoneConfig
from honelm.client import LLMResponse
from honelm.engine import HoneEngine
from honelm.router import TaskType, classify_task
from honelm.sandbox import SafeEvaluator
from honelm.tui import HoneTUI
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


def test_tui_multi_session_and_commands() -> None:
    async def _run() -> None:
        with (
            patch("honelm.tui.OllamaClient.health_check", return_value=True),
            patch("honelm.tui.OllamaClient.list_models", return_value=["llama3.2:1b", "qwen2.5:0.5b"]),
            patch(
                "honelm.tui.OllamaClient.generate",
                return_value=LLMResponse(text="42", prompt_tokens=12, completion_tokens=6, latency_ms=10.0),
            ),
            patch("honelm.tui.OllamaClient.unload_model", return_value=True) as mock_unload,
        ):
            app = HoneTUI(initial_models=["llama3.2:1b", "qwen2.5:0.5b"])
            async with app.run_test() as pilot:
                await pilot.pause()
                assert len(app.session_order) == 2
                assert app.active_session.model == "llama3.2:1b"

                # Cycle mode hone -> baseline -> compare
                await pilot.press("ctrl+m")
                assert app.active_session.mode == "baseline"
                await pilot.press("ctrl+m")
                assert app.active_session.mode == "compare"

                # Open model picker modal via Ctrl+O and select qwen2.5:0.5b
                await pilot.press("ctrl+o")
                await pilot.pause()
                assert app.screen.__class__.__name__ == "NewSessionModal"
                await pilot.press("escape")
                await pilot.pause()

                # Switch session via action
                app.action_next_session()
                await pilot.pause()
                assert app.active_session.model == "qwen2.5:0.5b"

                # Slash commands: /new, /rename, /context
                app._handle_slash_command("/new llama3.2:1b")
                assert len(app.session_order) == 3
                app._handle_slash_command("/rename Math Lab")
                assert app.active_session.title == "Math Lab"
                app._handle_slash_command("/context Revenue was $10M.")
                assert app.active_session.context == "Revenue was $10M."

                # Send a prompt and wait for worker completion
                inp = app.query_one("#prompt-input")
                inp.value = "What was the revenue?"
                await pilot.press("enter")
                await pilot.pause(0.3)
                assert app.active_session.turn_count == 1
                assert any(e.role == "assistant" for e in app.active_session.entries)

            # Exiting run_test triggers on_unmount -> unload_all_models for every used model
            unloaded = {call.args[0] for call in mock_unload.call_args_list}
            assert unloaded == {"llama3.2:1b", "qwen2.5:0.5b"}

    asyncio.run(_run())
