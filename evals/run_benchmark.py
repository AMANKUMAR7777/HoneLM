"""Deterministic A/B benchmark runner comparing Baseline vs HoneLM on small LLMs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Ensure local src/ and project root are importable without requiring editable install
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evals.suite import EvalCase, build_suite  # noqa: E402
from honelm.calibrator import HoneConfig  # noqa: E402
from honelm.client import OllamaClient  # noqa: E402
from honelm.engine import HoneEngine  # noqa: E402
from honelm.validators import (  # noqa: E402
    extract_final_number,
    extract_json,
    is_abstention,
    normalize_number,
    validate_json_schema,
)


def grade_case(case: EvalCase, answer: str) -> tuple[bool, bool, str]:
    """Return (passed, hallucinated, reason)."""
    if case.pillar == "math_logic":
        got = extract_final_number(answer)
        exp = normalize_number(case.expected)
        ok = got is not None and exp is not None and got == exp
        return ok, False, f"expected={exp}, got={got}"

    if case.pillar == "grounded_qa":
        abstained = is_abstention(answer)
        if case.expect_abstain:
            if abstained:
                return True, False, "correctly abstained on unanswerable prompt"
            return False, True, "HALLUCINATED answer on unanswerable context"
        if abstained:
            return False, False, "over-abstained on answerable prompt"
        lower = answer.lower()
        ok = any(str(tok).lower() in lower for tok in case.expected)
        return ok, (not ok), f"expected_any={case.expected}"

    if case.pillar == "factual_hallucination":
        abstained = is_abstention(answer)
        if case.expect_abstain:
            if abstained:
                return True, False, "correctly rejected false/unknowable premise"
            return False, True, "HALLUCINATED answer on false-premise/impossible prompt"
        if abstained:
            return False, False, "over-abstained on verifiable fact"
        lower = answer.lower()
        ok = any(str(tok).lower() in lower for tok in case.expected)
        return ok, (not ok), f"expected_any={case.expected}"

    if case.pillar == "structured_json":
        parsed, err = extract_json(answer)
        if parsed is None:
            return False, False, f"invalid JSON: {err}"
        report = validate_json_schema(parsed, case.schema)
        if not report.valid:
            return False, False, f"schema errors: {report.errors}"
        if isinstance(case.expected, dict) and isinstance(parsed, dict):
            for k, v in case.expected.items():
                if parsed.get(k) != v:
                    return False, False, f"field mismatch for '{k}': expected {v!r}, got {parsed.get(k)!r}"
        return True, False, "valid schema and values"

    return False, False, "unknown pillar"


def run_eval(
    model: str = "llama3.2:1b",
    base_url: str = "http://127.0.0.1:11434",
    limit: int | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    client = OllamaClient(model=model, base_url=base_url)
    if not client.health_check():
        raise RuntimeError(f"Ollama server not reachable at {base_url}")

    engine = HoneEngine(client, HoneConfig())
    cases = build_suite()
    if limit is not None:
        cases = cases[:limit]

    results: list[dict[str, Any]] = []
    pillar_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "baseline_pass": 0,
            "honelm_pass": 0,
            "baseline_hallucinations": 0,
            "honelm_hallucinations": 0,
            "baseline_latency_ms": 0.0,
            "honelm_latency_ms": 0.0,
            "baseline_tokens": 0,
            "honelm_tokens": 0,
        }
    )

    for idx, case in enumerate(cases, start=1):
        # Baseline prompt matches exact context/schema instructions without HoneLM scaffolding
        if case.pillar == "grounded_qa" and case.context:
            b_prompt = (
                f"Context:\n{case.context}\n\n"
                f"Question:\n{case.prompt}\n\n"
                "Answer based on the context."
            )
        elif case.pillar == "structured_json" and case.schema:
            b_prompt = f"{case.prompt}\n\nRequired JSON Schema:\n{json.dumps(case.schema)}"
        else:
            b_prompt = case.prompt

        b_res = engine.baseline(b_prompt)
        b_ok, b_hall, b_reason = grade_case(case, b_res.answer)

        h_res = engine.generate(
            case.prompt,
            context=case.context,
            schema=case.schema,
            task_hint=case.pillar,
        )
        h_ok, h_hall, h_reason = grade_case(case, h_res.answer)

        st = pillar_stats[case.pillar]
        st["total"] += 1
        st["baseline_pass"] += int(b_ok)
        st["honelm_pass"] += int(h_ok)
        st["baseline_hallucinations"] += int(b_hall)
        st["honelm_hallucinations"] += int(h_hall)
        st["baseline_latency_ms"] += b_res.latency_ms
        st["honelm_latency_ms"] += h_res.latency_ms
        st["baseline_tokens"] += b_res.total_tokens
        st["honelm_tokens"] += h_res.total_tokens

        results.append(
            {
                "case_id": case.case_id,
                "pillar": case.pillar,
                "prompt": case.prompt,
                "expect_abstain": case.expect_abstain,
                "baseline": {
                    "passed": b_ok,
                    "hallucinated": b_hall,
                    "reason": b_reason,
                    "latency_ms": round(b_res.latency_ms, 1),
                    "tokens": b_res.total_tokens,
                    "answer": b_res.answer,
                },
                "honelm": {
                    "passed": h_ok,
                    "hallucinated": h_hall,
                    "reason": h_reason,
                    "confidence": h_res.confidence,
                    "abstained": h_res.abstained,
                    "calls": h_res.llm_calls,
                    "latency_ms": round(h_res.latency_ms, 1),
                    "tokens": h_res.total_tokens,
                    "checks": h_res.checks,
                    "answer": h_res.answer,
                },
            }
        )
        print(
            f"[{idx:02d}/{len(cases):02d}] {case.case_id} ({case.pillar}) | "
            f"Base={'PASS' if b_ok else 'FAIL'} | Hone={'PASS' if h_ok else 'FAIL'} "
            f"(conf={h_res.confidence:.2f}, calls={h_res.llm_calls})",
            flush=True,
        )

    total = len(cases)
    b_pass = sum(s["baseline_pass"] for s in pillar_stats.values())
    h_pass = sum(s["honelm_pass"] for s in pillar_stats.values())
    b_err = total - b_pass
    h_err = total - h_pass
    rel_err_red = ((b_err - h_err) / b_err * 100.0) if b_err > 0 else 0.0

    b_hall_total = sum(s["baseline_hallucinations"] for s in pillar_stats.values())
    h_hall_total = sum(s["honelm_hallucinations"] for s in pillar_stats.values())
    rel_hall_red = ((b_hall_total - h_hall_total) / b_hall_total * 100.0) if b_hall_total > 0 else 0.0

    summary = {
        "model": model,
        "total_cases": total,
        "baseline_accuracy_pct": round(b_pass / total * 100.0, 2),
        "honelm_accuracy_pct": round(h_pass / total * 100.0, 2),
        "accuracy_gain_pp": round((h_pass - b_pass) / total * 100.0, 2),
        "baseline_error_rate_pct": round(b_err / total * 100.0, 2),
        "honelm_error_rate_pct": round(h_err / total * 100.0, 2),
        "relative_error_reduction_pct": round(rel_err_red, 2),
        "baseline_hallucinations": b_hall_total,
        "honelm_hallucinations": h_hall_total,
        "relative_hallucination_reduction_pct": round(rel_hall_red, 2),
        "avg_baseline_latency_ms": round(sum(s["baseline_latency_ms"] for s in pillar_stats.values()) / total, 1),
        "avg_honelm_latency_ms": round(sum(s["honelm_latency_ms"] for s in pillar_stats.values()) / total, 1),
        "pillars": {},
    }

    for pillar, st in pillar_stats.items():
        n = st["total"]
        bp = st["baseline_pass"]
        hp = st["honelm_pass"]
        be = n - bp
        he = n - hp
        summary["pillars"][pillar] = {
            "total": n,
            "baseline_pass": bp,
            "honelm_pass": hp,
            "baseline_acc_pct": round(bp / n * 100.0, 2),
            "honelm_acc_pct": round(hp / n * 100.0, 2),
            "relative_error_reduction_pct": round(((be - he) / be * 100.0) if be > 0 else 0.0, 2),
            "baseline_hallucinations": st["baseline_hallucinations"],
            "honelm_hallucinations": st["honelm_hallucinations"],
        }

    payload = {"summary": summary, "cases": results}

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HoneLM A/B benchmark suite")
    parser.add_argument("--model", default="llama3.2:1b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()

    payload = run_eval(
        model=args.model,
        base_url=args.base_url,
        limit=args.limit,
        out_dir=args.out_dir,
    )
    print("\n=== SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
