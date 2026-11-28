"""Confidence calibration and configuration dataclasses for HoneLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class HoneConfig:
    """Configuration controlling HoneLM inference-time verification budgets."""

    math_paths: int = 3
    factual_paths: int = 3
    grounded_paths: int = 2
    general_paths: int = 3
    max_json_repairs: int = 3
    sample_temperature: float = 0.45
    abstention_threshold: float = 0.45
    early_exit: bool = True
    max_tokens: int = 448


@dataclass
class HoneResult:
    """Structured result returned by HoneEngine."""

    answer: str
    task_type: str
    confidence: float
    abstained: bool
    verification_passed: bool
    paths_sampled: int
    llm_calls: int
    total_tokens: int
    latency_ms: float
    checks: list[str] = field(default_factory=list)
    trace: dict[str, Any] = field(default_factory=dict)


def compute_hone_score(
    *,
    agreement: float,
    critic_pass: float,
    grounding_score: float = 1.0,
    symbolic_bonus: float = 0.0,
) -> float:
    """Combine verification signals into a bounded confidence score in [0, 1]."""
    raw = (
        0.42 * agreement
        + 0.33 * critic_pass
        + 0.25 * grounding_score
        + symbolic_bonus
    )
    return round(max(0.0, min(1.0, raw)), 4)
