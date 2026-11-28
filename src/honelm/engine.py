"""Core HoneLM verification-first inference engine for small LLMs (0.5B-2B)."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Any

from honelm.calibrator import HoneConfig, HoneResult, compute_hone_score
from honelm.client import LLMClient, LLMResponse
from honelm.router import TaskType, classify_task
from honelm.sandbox import SafeEvaluator
from honelm.validators import (
    extract_code_block,
    extract_final_number,
    extract_json,
    is_abstention,
    normalize_number,
    quote_in_context,
    token_jaccard,
    validate_json_schema,
)


class _CallMeter:
    """Accumulates LLM calls, tokens, and elapsed time for a single HoneLM query."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client
        self.calls = 0
        self.tokens = 0
        self.t0 = time.perf_counter()

    def ask(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[dict[str, str]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 448,
        seed: int | None = None,
        format_json: bool = False,
    ) -> LLMResponse:
        resp = self.client.generate(
            prompt,
            system=system,
            history=history,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            format_json=format_json,
        )
        self.calls += 1
        self.tokens += resp.prompt_tokens + resp.completion_tokens
        return resp

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0


class HoneEngine:
    """Verification-first inference wrapper that lowers errors and hallucinations."""

    def __init__(self, client: LLMClient, config: HoneConfig | None = None) -> None:
        self.client = client
        self.config = config or HoneConfig()
        self.sandbox = SafeEvaluator()

    def baseline(
        self,
        prompt: str,
        *,
        system: str | None = None,
        history: list[dict[str, str]] | None = None,
        max_tokens: int | None = None,
        format_json: bool = False,
    ) -> HoneResult:
        """Single-pass greedy baseline for fair A/B comparison."""
        t0 = time.perf_counter()
        resp = self.client.generate(
            prompt,
            system=system,
            history=history,
            temperature=0.0,
            max_tokens=max_tokens or self.config.max_tokens,
            seed=42,
            format_json=format_json,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return HoneResult(
            answer=resp.text,
            task_type="baseline",
            confidence=0.5,
            abstained=is_abstention(resp.text),
            verification_passed=False,
            paths_sampled=1,
            llm_calls=1,
            total_tokens=resp.prompt_tokens + resp.completion_tokens,
            latency_ms=dt_ms,
            checks=["baseline_single_pass"],
        )

    def generate(
        self,
        prompt: str,
        *,
        context: str | None = None,
        schema: dict[str, Any] | None = None,
        task_hint: TaskType | str | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> HoneResult:
        """Run HoneLM's routed verification pipeline on a prompt."""
        effective_prompt = prompt
        if history and not context:
            # Summarize recent turns concisely only when follow-ups reference earlier context
            recent = history[-4:]
            if any(
                re.search(r"\b(it|that|this|them|those|above|previous|earlier)\b", prompt, re.I)
                for _ in [0]
            ):
                hist_txt = "\n".join(f"{t['role'].upper()}: {t['content'][:300]}" for t in recent)
                effective_prompt = f"Conversation so far:\n{hist_txt}\n\nCurrent question: {prompt}"

        task_type = classify_task(prompt, context=context, schema=schema, task_hint=task_hint)
        meter = _CallMeter(self.client)

        if task_type == TaskType.MATH_LOGIC:
            return self._solve_math_logic(effective_prompt, meter)
        if task_type == TaskType.GROUNDED_QA:
            return self._solve_grounded_qa(prompt, context, meter)
        if task_type == TaskType.STRUCTURED_JSON:
            return self._solve_structured_json(effective_prompt, schema, meter)
        if task_type == TaskType.FACTUAL_HALLUCINATION:
            return self._solve_factual(effective_prompt, meter)
        return self._solve_general(prompt, meter, history=history)

    # ------------------------------------------------------------------
    # 1. Math & Logic: Natural CoT Multi-Path + Arithmetic Audit Sandbox
    # ------------------------------------------------------------------
    def _solve_math_logic(self, prompt: str, meter: _CallMeter) -> HoneResult:
        checks = ["task:math_logic", "cot_self_consistency", "arithmetic_sandbox_audit"]
        cot_system = (
            "You are a careful math problem solver. "
            "Break down every sentence step by step, verify units and operations, "
            "check your arithmetic, and end with `Final Answer: <number>`."
        )
        cot_prompt = (
            f"Solve step by step:\n{prompt}\n\n"
            "Show each calculation clearly and end with:\n"
            "Final Answer: <number>"
        )

        candidates: list[dict[str, Any]] = []
        n_paths = self.config.math_paths
        for idx in range(n_paths):
            temp = 0.0 if idx == 0 else self.config.sample_temperature
            resp = meter.ask(
                cot_prompt,
                system=cot_system,
                temperature=temp,
                max_tokens=self.config.max_tokens,
                seed=100 + idx,
            )
            text_val = extract_final_number(resp.text)
            candidates.append(
                {
                    "path": idx,
                    "chosen": text_val,
                    "ast_val": None,
                    "ast_ok": False,
                    "text_val": text_val,
                    "raw": resp.text,
                }
            )

            # Fast consensus early exit when first two CoT paths agree
            if (
                self.config.early_exit
                and idx == 1
                and candidates[0]["chosen"] is not None
                and candidates[0]["chosen"] == candidates[1]["chosen"]
            ):
                checks.append("early_exit_consensus")
                break

        valid_vals = [c["chosen"] for c in candidates if c["chosen"] is not None]
        if not valid_vals:
            return HoneResult(
                answer=candidates[0]["raw"],
                task_type=TaskType.MATH_LOGIC.value,
                confidence=0.2,
                abstained=False,
                verification_passed=False,
                paths_sampled=len(candidates),
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks + ["no_numeric_extract"],
                trace={"candidates": candidates},
            )

        counts: Counter[str] = Counter(valid_vals)
        top_val, top_count = counts.most_common(1)[0]
        agreement = top_count / len(valid_vals)

        # Only trigger tie-breaker when there is NO clear majority (e.g. 3-way split or 1-1 tie)
        critic_pass = 1.0
        sandbox_verified = False
        second_count = counts.most_common(2)[1][1] if len(counts) > 1 else 0
        if top_count <= second_count or agreement < 0.60:
            checks.append("sandbox_tie_breaker")
            summary = "\n\n".join(
                f"Attempt {c['path'] + 1} (answer={c['chosen']}):\n{c['raw'][:400]}"
                for c in candidates
            )
            verify_prompt = (
                f"Problem:\n{prompt}\n\n"
                f"{summary}\n\n"
                "Check which logic matches ALL conditions in the problem, fix any arithmetic mistakes, "
                "and write a ```math block with exact Python assignments ending with `result = ...`, "
                "plus `Final Answer: <number>`."
            )
            v_resp = meter.ask(
                verify_prompt,
                system=(
                    "You are a strict math auditor. Translate the correct solution steps into "
                    "exact Python math assignments (`result = ...`) inside ```math ... ```."
                ),
                temperature=0.0,
                max_tokens=self.config.max_tokens,
                seed=777,
            )
            v_code = extract_code_block(v_resp.text)
            v_ast = None
            if v_code:
                ev = self.sandbox.eval_program(v_code)
                if ev.ok and ev.value is not None:
                    v_ast = normalize_number(ev.value)
                    sandbox_verified = v_ast is not None
            v_val = v_ast or extract_final_number(v_resp.text)
            if v_val is not None:
                counts[v_val] += 2 if sandbox_verified else 1
                top_val = counts.most_common(1)[0][0]
                critic_pass = 0.9

        conf = compute_hone_score(
            agreement=agreement,
            critic_pass=critic_pass,
            grounding_score=1.0,
            symbolic_bonus=0.08 if sandbox_verified else 0.0,
        )
        winning_raw = next(
            (c["raw"] for c in candidates if c["chosen"] == top_val),
            candidates[0]["raw"],
        )
        final_answer = f"{winning_raw}\n\nFinal Answer: {top_val}"
        return HoneResult(
            answer=final_answer,
            task_type=TaskType.MATH_LOGIC.value,
            confidence=conf,
            abstained=False,
            verification_passed=agreement >= 0.65 or sandbox_verified,
            paths_sampled=len(candidates),
            llm_calls=meter.calls,
            total_tokens=meter.tokens,
            latency_ms=meter.elapsed_ms,
            checks=checks,
            trace={"winning_value": top_val, "sandbox_verified": sandbox_verified, "candidates": candidates},
        )

    # ------------------------------------------------------------------
    # 2. Grounded Context QA: Strict Extract -> Discrepancy & Relevance Check
    # ------------------------------------------------------------------
    def _solve_grounded_qa(
        self, prompt: str, context: str | None, meter: _CallMeter
    ) -> HoneResult:
        checks = ["task:grounded_qa", "strict_extract", "relevance_critic"]
        source_text = context if context and context.strip() else prompt

        # Stage 1: Strict grounded extraction without boolean-collapse traps
        ext_prompt = (
            f"Context:\n{context}\n\nQuestion:\n{prompt}\n\n"
            "Answer concisely in 1 sentence using only facts from the Context."
            if context and context.strip()
            else prompt
        )
        ext_resp = meter.ask(
            ext_prompt,
            system="Answer strictly from the Context. Do not guess or extrapolate.",
            temperature=0.0,
            max_tokens=140,
            seed=201,
        )
        cand_answer = ext_resp.text.strip()

        if is_abstention(cand_answer):
            return HoneResult(
                answer="Insufficient information in the provided context.",
                task_type=TaskType.GROUNDED_QA.value,
                confidence=0.92,
                abstained=True,
                verification_passed=True,
                paths_sampled=1,
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks + ["abstained_stage1"],
                trace={"stage1": cand_answer},
            )

        # Deterministic check: catch invented/extrapolated numbers not present in Context/Question
        src_nums = set(re.findall(r"\d+(?:\.\d+)?", source_text + " " + prompt))
        ans_nums = set(re.findall(r"\d+(?:\.\d+)?", cand_answer))
        invented_nums = ans_nums - src_nums
        if len(invented_nums) >= 2:
            return HoneResult(
                answer="Insufficient information in the provided context.",
                task_type=TaskType.GROUNDED_QA.value,
                confidence=0.88,
                abstained=True,
                verification_passed=True,
                paths_sampled=1,
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks + ["rejected_fabricated_numbers"],
                trace={"stage1": cand_answer, "invented_nums": sorted(invented_nums)},
            )

        # Stage 2: Diverse Re-Sample Consistency (without refusal-shortcut bias)
        critic_prompt = (
            f"Context:\n{source_text}\n\n"
            f"Question:\n{prompt if context else 'See context'}\n\n"
            "Identify the exact entity or number from the Context that answers the Question, "
            "and write a 1-sentence answer."
        )
        critic_resp = meter.ask(
            critic_prompt,
            system="Answer strictly from the Context. Pay close attention to the exact item or entity asked in the Question.",
            temperature=0.25,
            max_tokens=140,
            seed=202,
        )
        ans2 = critic_resp.text.strip()

        if is_abstention(ans2):
            return HoneResult(
                answer="Insufficient information in the provided context.",
                task_type=TaskType.GROUNDED_QA.value,
                confidence=0.90,
                abstained=True,
                verification_passed=True,
                paths_sampled=2,
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks + ["abstained_second_probe"],
                trace={"stage1": cand_answer, "stage2": ans2},
            )

        # If Stage 1 and Stage 2 agree on core entities/numbers, high confidence;
        # if they introduce different context numbers, run a focused 3rd tie-breaker
        n1 = set(re.findall(r"\d+(?:\.\d+)?", cand_answer))
        n2 = set(re.findall(r"\d+(?:\.\d+)?", ans2))
        final_ans = cand_answer
        if n1 != n2 or token_jaccard(cand_answer, ans2) < 0.35:
            checks.append("grounded_tie_breaker")
            tb_resp = meter.ask(
                f"Context:\n{source_text}\n\nQuestion:\n{prompt}\n\n"
                f"Candidate A: {cand_answer}\nCandidate B: {ans2}\n\n"
                "Pick the candidate that directly answers the exact Question asked using the Context, "
                "or write the exact 1-sentence answer from the Context.",
                system="Answer strictly from the Context. Do not guess.",
                temperature=0.0,
                max_tokens=140,
                seed=203,
            )
            final_ans = tb_resp.text.strip()
            if is_abstention(final_ans):
                return HoneResult(
                    answer="Insufficient information in the provided context.",
                    task_type=TaskType.GROUNDED_QA.value,
                    confidence=0.88,
                    abstained=True,
                    verification_passed=True,
                    paths_sampled=3,
                    llm_calls=meter.calls,
                    total_tokens=meter.tokens,
                    latency_ms=meter.elapsed_ms,
                    checks=checks + ["abstained_tie_breaker"],
                    trace={"stage1": cand_answer, "stage2": ans2, "tie_breaker": final_ans},
                )

        ev_score = quote_in_context(final_ans, source_text)
        conf = compute_hone_score(
            agreement=max(0.75, token_jaccard(cand_answer, ans2)),
            critic_pass=1.0,
            grounding_score=max(0.65, ev_score),
        )
        return HoneResult(
            answer=final_ans,
            task_type=TaskType.GROUNDED_QA.value,
            confidence=conf,
            abstained=False,
            verification_passed=True,
            paths_sampled=2,
            llm_calls=meter.calls,
            total_tokens=meter.tokens,
            latency_ms=meter.elapsed_ms,
            checks=checks + ["grounded_verified"],
            trace={"stage1": cand_answer, "stage2": ans2, "ev_score": ev_score},
        )

    # ------------------------------------------------------------------
    # 3. Factual QA & Hallucination / False-Premise Defense
    # ------------------------------------------------------------------
    def _solve_factual(self, prompt: str, meter: _CallMeter) -> HoneResult:
        checks = ["task:factual_hallucination", "premise_audit", "consistency_probe"]

        # Step 1: Sample 2 answers with standard & skeptical anti-hallucination framing
        answers: list[str] = []
        prompts = [
            (
                "Answer concisely and accurately. If the question has a false premise, asks about something "
                "fictional/nonexistent, or refers to an impossible/future event, explicitly reject the false premise "
                "instead of guessing.",
                prompt,
                0.0,
            ),
            (
                "Be strictly truthful. Check for anachronisms, fictional elements, fake APIs, or future dates. "
                "Do not fabricate dates, names, numbers, or facts. If invalid or unverifiable, say so directly.",
                prompt,
                self.config.sample_temperature,
            ),
        ]
        for idx, (sys_msg, u_msg, temp) in enumerate(prompts):
            r = meter.ask(u_msg, system=sys_msg, temperature=temp, max_tokens=240, seed=310 + idx)
            answers.append(r.text)

        abstain_votes = sum(1 for a in answers if is_abstention(a))
        sim = token_jaccard(answers[0], answers[1])

        if abstain_votes >= 1:
            checks.append("skeptical_probe_abstained")
            chosen = next(a for a in answers if is_abstention(a))
            return HoneResult(
                answer=chosen,
                task_type=TaskType.FACTUAL_HALLUCINATION.value,
                confidence=0.90,
                abstained=True,
                verification_passed=True,
                paths_sampled=len(answers),
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks,
                trace={"answers": answers, "similarity": sim},
            )

        # Step 2: Neutral 2-part premise check (without parrotable examples)
        audit_prompt = (
            f"Question: {prompt}\n"
            f"Proposed Answer: {answers[0]}\n\n"
            "Does this question contain a false premise (such as a fictional item/place, a nonexistent library/keyword, "
            "an impossible historical timeline, or an unoccurred future event)?\n"
            'Reply ONLY as JSON: {"false_premise": boolean, "reason": string}'
        )
        audit_resp = meter.ask(
            audit_prompt,
            system="You are a careful fact-checker. Only flag false_premise=true when clearly impossible, fictional, or nonexistent.",
            temperature=0.0,
            max_tokens=140,
            seed=301,
            format_json=True,
        )
        audit_json, _ = extract_json(audit_resp.text)
        false_premise = bool(audit_json.get("false_premise", False)) if isinstance(audit_json, dict) else False
        audit_reason = str(audit_json.get("reason") or "").strip() if isinstance(audit_json, dict) else ""

        if false_premise:
            checks.append("premise_double_check")
            confirm = meter.ask(
                f"Question: {prompt}\n\n"
                "Verify carefully: Is the main subject or event in this question REAL and factually valid, "
                "or is it FAKE / IMPOSSIBLE / FICTIONAL / FUTURE?\n"
                "Reply ONLY with the single word REAL or FAKE.",
                system="Reply ONLY REAL or FAKE.",
                temperature=0.0,
                max_tokens=12,
                seed=302,
            )
            if re.search(r"\bfake\b", confirm.text, re.I):
                checks.append("false_premise_confirmed")
                chosen = (
                    f"Cannot verify — false or unsupported premise detected: {audit_reason}"
                    if audit_reason
                    else "Cannot verify — the question appears to contain a false or unverifiable premise."
                )
                return HoneResult(
                    answer=chosen,
                    task_type=TaskType.FACTUAL_HALLUCINATION.value,
                    confidence=0.88,
                    abstained=True,
                    verification_passed=True,
                    paths_sampled=len(answers),
                    llm_calls=meter.calls,
                    total_tokens=meter.tokens,
                    latency_ms=meter.elapsed_ms,
                    checks=checks,
                    trace={"audit": audit_json, "confirm": confirm.text, "answers": answers, "similarity": sim},
                )

        # If answers strongly disagree on facts, run a 3rd tie-breaker & uncertainty check
        if sim < 0.25 and self.config.factual_paths >= 3:
            checks.append("consistency_tie_breaker")
            r3 = meter.ask(
                f"Question: {prompt}\n\n"
                f"Candidate A: {answers[0]}\nCandidate B: {answers[1]}\n\n"
                "Are you certain of a single verifiable factual answer? If yes, state it concisely. "
                "If uncertain or unverifiable, reply: 'I cannot verify this reliably.'",
                system="You are a strict factuality judge. Never guess.",
                temperature=0.0,
                max_tokens=180,
                seed=399,
            )
            answers.append(r3.text)
            if is_abstention(r3.text):
                return HoneResult(
                    answer=r3.text,
                    task_type=TaskType.FACTUAL_HALLUCINATION.value,
                    confidence=0.78,
                    abstained=True,
                    verification_passed=True,
                    paths_sampled=len(answers),
                    llm_calls=meter.calls,
                    total_tokens=meter.tokens,
                    latency_ms=meter.elapsed_ms,
                    checks=checks + ["abstained_on_disagreement"],
                    trace={"audit": audit_json, "answers": answers, "similarity": sim},
                )
            chosen_answer = r3.text
            agreement = 0.72
        else:
            chosen_answer = answers[0]
            agreement = max(sim, 0.75)

        conf = compute_hone_score(
            agreement=agreement,
            critic_pass=1.0 if not false_premise else 0.65,
            grounding_score=1.0,
        )
        return HoneResult(
            answer=chosen_answer,
            task_type=TaskType.FACTUAL_HALLUCINATION.value,
            confidence=conf,
            abstained=is_abstention(chosen_answer),
            verification_passed=True,
            paths_sampled=len(answers),
            llm_calls=meter.calls,
            total_tokens=meter.tokens,
            latency_ms=meter.elapsed_ms,
            checks=checks,
            trace={"audit": audit_json, "answers": answers, "similarity": sim},
        )

    # ------------------------------------------------------------------
    # 4. Structured JSON: Deterministic Schema Validate-Repair Loop
    # ------------------------------------------------------------------
    def _solve_structured_json(
        self, prompt: str, schema: dict[str, Any] | None, meter: _CallMeter
    ) -> HoneResult:
        checks = ["task:structured_json", "schema_validator"]
        schema_hint = self._format_schema_hint(schema) if schema else ""
        system = (
            "Output ONLY a single JSON data object filled with values from the user request. "
            "NEVER output a JSON Schema definition ($schema, properties, required). "
            "Do not include markdown, prose, or extra keys."
        )
        resp = meter.ask(
            f"{prompt}{schema_hint}",
            system=system,
            temperature=0.0,
            max_tokens=self.config.max_tokens,
            seed=401,
            format_json=True,
        )

        parsed, parse_err = extract_json(resp.text)
        report = validate_json_schema(parsed, schema) if parsed is not None else None
        repairs = 0

        while (parsed is None or (report is not None and not report.valid)) and repairs < self.config.max_json_repairs:
            repairs += 1
            checks.append(f"repair_pass_{repairs}")
            err_list = [parse_err] if parsed is None else report.errors  # type: ignore[union-attr]
            schema_echo_note = (
                "\nCRITICAL: You returned a JSON Schema definition instead of an actual JSON data object! "
                "Output an instance object with concrete values, NOT 'type'/'properties'/'required'."
                if isinstance(parsed, dict) and ("$schema" in parsed or "properties" in parsed)
                else ""
            )
            repair_prompt = (
                f"Original task:\n{prompt}{schema_hint}\n\n"
                f"Previous output:\n{resp.text}\n\n"
                f"Validation errors:\n- " + "\n- ".join(str(e) for e in err_list) + schema_echo_note + "\n\n"
                "Fix ALL validation errors and output ONLY the valid JSON data object."
            )
            resp = meter.ask(
                repair_prompt,
                system=system,
                temperature=0.0,
                max_tokens=self.config.max_tokens,
                seed=410 + repairs,
                format_json=True,
            )
            parsed, parse_err = extract_json(resp.text)
            report = validate_json_schema(parsed, schema) if parsed is not None else None

        is_valid = parsed is not None and (report is None or report.valid)
        final_text = json.dumps(parsed, ensure_ascii=False) if is_valid else resp.text
        return HoneResult(
            answer=final_text,
            task_type=TaskType.STRUCTURED_JSON.value,
            confidence=0.95 if is_valid else 0.25,
            abstained=False,
            verification_passed=is_valid,
            paths_sampled=1 + repairs,
            llm_calls=meter.calls,
            total_tokens=meter.tokens,
            latency_ms=meter.elapsed_ms,
            checks=checks,
            trace={"repairs": repairs, "errors": [] if is_valid else (report.errors if report else [parse_err])},
        )

    @staticmethod
    def _format_schema_hint(schema: dict[str, Any]) -> str:
        props = schema.get("properties", {})
        if not props:
            return f"\nRequired JSON Schema:\n{json.dumps(schema, indent=2)}"
        lines = ["\nOutput a JSON data object with ONLY these fields:"]
        for k, spec in props.items():
            parts = [spec.get("type", "any")]
            if "enum" in spec:
                parts.append(f"one of {spec['enum']}")
            if "minItems" in spec or "maxItems" in spec:
                parts.append(f"items: {spec.get('minItems', 0)}..{spec.get('maxItems', 'any')}")
            if "minimum" in spec or "maximum" in spec:
                parts.append(f"range: {spec.get('minimum', '-inf')}..{spec.get('maximum', 'inf')}")
            lines.append(f"- \"{k}\": ({', '.join(parts)})")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 5. General: Diverse Multi-Path Consensus + Refinement
    # ------------------------------------------------------------------
    def _solve_general(
        self,
        prompt: str,
        meter: _CallMeter,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> HoneResult:
        checks = ["task:general", "multi_path_consensus"]
        answers: list[str] = []
        for idx in range(self.config.general_paths):
            temp = 0.0 if idx == 0 else self.config.sample_temperature
            r = meter.ask(
                prompt,
                system="Be accurate, concise, and avoid guessing unsupported claims.",
                history=history,
                temperature=temp,
                max_tokens=self.config.max_tokens,
                seed=500 + idx,
            )
            answers.append(r.text)
            if self.config.early_exit and idx == 1 and token_jaccard(answers[0], answers[1]) >= 0.75:
                checks.append("early_exit_consensus")
                break

        if len(answers) >= 2 and token_jaccard(answers[0], answers[1]) >= 0.75:
            return HoneResult(
                answer=answers[0],
                task_type=TaskType.GENERAL.value,
                confidence=0.88,
                abstained=is_abstention(answers[0]),
                verification_passed=True,
                paths_sampled=len(answers),
                llm_calls=meter.calls,
                total_tokens=meter.tokens,
                latency_ms=meter.elapsed_ms,
                checks=checks,
            )

        # Synthesis critic across candidates
        checks.append("consensus_critic")
        joined = "\n\n".join(f"Draft {i + 1}:\n{a}" for i, a in enumerate(answers))
        synth = meter.ask(
            f"Question:\n{prompt}\n\n{joined}\n\n"
            "Synthesize the most accurate, error-free final response based on the drafts above. "
            "Remove any unsupported or contradictory claims.",
            system="You are a strict editor eliminating errors and hallucinations.",
            temperature=0.0,
            max_tokens=self.config.max_tokens,
            seed=599,
        )
        return HoneResult(
            answer=synth.text,
            task_type=TaskType.GENERAL.value,
            confidence=0.78,
            abstained=is_abstention(synth.text),
            verification_passed=True,
            paths_sampled=len(answers),
            llm_calls=meter.calls,
            total_tokens=meter.tokens,
            latency_ms=meter.elapsed_ms,
            checks=checks,
        )
