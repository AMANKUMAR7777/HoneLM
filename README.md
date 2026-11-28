# HoneLM

> Verification-first inference & calibration engine that slashes errors and hallucinations in small language models (`0.5B`–`2B` parameters) while boosting benchmark accuracy — no GPU fine-tuning required.

## Benchmark Results (`llama3.2:1b`, 80 Deterministic Cases)

Tested locally on **Llama 3.2 1B** (`llama3.2:1b` via Ollama) comparing single-pass greedy decoding (**Baseline**) against **HoneLM** across 4 failure pillars (20 cases each):

| Metric | Baseline (1-Pass) | HoneLM | Improvement |
|---|---:|---:|---:|
| **Overall Accuracy** | 70.0% (56/80) | **92.5% (74/80)** | **+22.5 pp** |
| **Overall Error Rate** | 30.0% (24 errors) | **7.5% (6 errors)** | **-75.0% relative error reduction** |
| **Hallucinations** | 5 | **1** | **-80.0% hallucination reduction** |
| **Avg Latency / Query** | 1,859 ms | 3,169 ms | ~1.7× inference verification budget |

### Per-Pillar Breakdown

| Pillar | Cases | Baseline | HoneLM | Relative Error Reduction |
|---|---:|---:|---:|---:|
| **Math & Multi-Step Reasoning** | 20 | 60.0% (12/20) | **75.0% (15/20)** | **-37.5%** |
| **Grounded QA & Abstention** | 20 | 85.0% (17/20) | **95.0% (19/20)** | **-66.7%** |
| **Factuality & False-Premise Traps** | 20 | 90.0% (18/20) | **100.0% (20/20)** | **-100.0%** |
| **Structured JSON & Constraints** | 20 | 45.0% (9/20) | **100.0% (20/20)** | **-100.0%** |

![HoneLM vs Baseline Comparison](reports/benchmark_comparison.png)

Full per-case breakdown and flipped examples: [reports/BENCHMARK_REPORT.md](reports/BENCHMARK_REPORT.md)

## How HoneLM Works

Small models (0.5B–2B) fail differently than frontier models: they collapse when forced into rigid boolean JSON judges or unnatural code-only prompts, drift mid-chain in arithmetic, fabricate answers when context lacks information, and echo schemas instead of filling JSON objects.

HoneLM routes every query (`src/honelm/router.py`) into a tailored verification pipeline (`src/honelm/engine.py`):

1. **Math & Logic (`_solve_math_logic`)** — Natural Chain-of-Thought self-consistency with early-exit consensus (`K=2..3`), escalating to a **Sandboxed AST Math Auditor** (`src/honelm/sandbox.py`) on disagreements.
2. **Grounded QA (`_solve_grounded_qa`)** — Strict context extraction paired with deterministic fabricated-number detection and **Diverse Re-Sample Consistency + Tie-Breaker Verification** (avoiding 1B boolean-refusal collapse).
3. **Factuality & False-Premise Defense (`_solve_factual`)** — Dual-framing skeptical probes + two-stage premise reality check to catch impossible timelines, fictional entities, future events, and nonexistent APIs without over-rejecting real trivia.
4. **Structured JSON (`_solve_structured_json`)** — Concise field-spec translation + deterministic schema validation (`src/honelm/validators.py`) + targeted diagnostic repair loop.
5. **Confidence Calibration (`src/honelm/calibrator.py`)** — Combines cross-path agreement, critic verification, and grounding overlap into a bounded confidence score (`HoneScore`).

## Quickstart

```bash
# 1. Start Ollama locally with any small model (e.g., llama3.2:1b, qwen2.5:0.5b, qwen2.5:1.5b)
ollama pull llama3.2:1b

# 2. Install HoneLM (includes the Textual TUI)
pip install -e .

# 3. Launch the multi-session TUI (single model or multiple concurrent models!)
honelm run llama3.2:1b
honelm run llama3.2:1b qwen3:4b-instruct   # opens two live chat sessions at once
# or: python -m honelm tui

# 4. Single-shot CLI query
honelm ask "A warehouse has 148 boxes..." --model llama3.2:1b

# 5. Run unit & TUI tests
python -c "import tests.test_core as t; t.test_sandbox_arithmetic_and_assignments(); t.test_sandbox_blocks_unsafe_code(); t.test_router_classifications(); t.test_validators(); t.test_engine_json_repair_flow(); t.test_tui_multi_session_and_commands(); print('OK')"

# 6. Reproduce the 80-case A/B benchmark & chart
python evals/run_benchmark.py --model llama3.2:1b
python evals/make_report.py
```

## Multi-Session TUI

Built with **Textual** + **Rich**, `honelm run <model...>` gives you an interactive terminal workspace with:

- **Concurrent Chat Sessions** (`Ctrl+N`, `Ctrl+Tab`, `Ctrl+W`): run multiple chats across different models or modes in one launch.
- **Per-Session Mode Switching** (`Ctrl+M`): toggle between **HoneLM Verified**, **Baseline 1-Pass**, and side-by-side **A/B Compare**.
- **Grounding Context Drawer** (`Ctrl+G`): attach a passage/doc for Grounded QA & hallucination detection.
- **Live Verification Inspector** (`Ctrl+I`): view `HoneScore` confidence bar, task router classification, checks run, tokens, and latency.
- **Slash Commands**: `/new [model]`, `/model <name>`, `/models`, `/mode hone|baseline|compare`, `/compare <prompt>`, `/context <text|clear>`, `/rename <title>`, `/export`, `/clear`, `/help`.

## Project Layout

```text
HoneLM/
├── src/honelm/
│   ├── client.py       # Ollama HTTP client with token & latency metering
│   ├── router.py       # Deterministic task classifier
│   ├── sandbox.py      # Strictly sandboxed AST math & assignment evaluator
│   ├── validators.py   # JSON schema validator, abstention & grounding checks
│   ├── calibrator.py   # HoneConfig, HoneResult, and HoneScore calibration
│   ├── engine.py       # Core verification-first inference pipelines
│   └── cli.py          # CLI entry point
├── evals/
│   ├── suite.py        # 80-case multi-pillar benchmark dataset
│   ├── run_benchmark.py# Deterministic A/B evaluation runner
│   └── make_report.py  # Chart (matplotlib) and Markdown report generator
├── tests/
│   └── test_core.py    # Unit tests for sandbox, router, validators, repair loop
└── reports/
    ├── BENCHMARK_REPORT.md
    ├── benchmark_comparison.png
    └── latest_results.json
```
