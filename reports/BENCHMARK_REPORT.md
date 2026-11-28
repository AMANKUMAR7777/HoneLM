# HoneLM Benchmark Report — `llama3.2:1b`

Evaluated on **80 deterministic test cases** across 4 small-LLM failure pillars (Baseline single-pass greedy vs. HoneLM verification-first pipeline).

![HoneLM vs Baseline Comparison](benchmark_comparison.png)

## Headline Results

| Metric | Baseline (1-Pass) | HoneLM | Delta / Reduction |
|---|---:|---:|---:|
| **Overall Accuracy** | 70.0% | **92.5%** | **+22.5 pp** |
| **Overall Error Rate** | 30.0% | **7.5%** | **-75.0% relative error reduction** |
| **Hallucinations (Total)** | 5 | **1** | **-80.0% relative hallucination reduction** |
| **Avg Latency / Query** | 1859 ms | 3169 ms | Verification compute overhead |

## Per-Pillar Breakdown

| Pillar | Cases | Baseline Acc | HoneLM Acc | Relative Error Reduction | Baseline Hallucinations | HoneLM Hallucinations |
|---|---:|---:|---:|---:|---:|---:|
| Math & Logic | 20 | 12/20 (60.0%) | **15/20 (75.0%)** | **37.5%** | 0 | 0 |
| Grounded QA & Abstention | 20 | 17/20 (85.0%) | **19/20 (95.0%)** | **66.7%** | 3 | 1 |
| Factuality & False-Premise | 20 | 18/20 (90.0%) | **20/20 (100.0%)** | **100.0%** | 2 | 0 |
| Structured JSON & Constraints | 20 | 9/20 (45.0%) | **20/20 (100.0%)** | **100.0%** | 0 | 0 |

## Notable Fixes (18 cases flipped from FAIL to PASS)

- **`m09` (math_logic)**: A factory produces 420 widgets in 6 hours. At the same rate, how many widgets will it produce in 11 ...
  - *Baseline (FAIL — expected=770, got=11)*: `To find out how many widgets the factory will produce in 11 hours, we need to first find out how many widgets it produces per hour.   We can`
  - *HoneLM (PASS — conf=1.00)*: `To solve this problem, we need to find the rate at which the factory produces widgets per hour and then use that rate to calculate the numbe`
- **`m12` (math_logic)**: A server processes 1,440 requests in 12 minutes. How many requests does it process in 19 seconds?...
  - *Baseline (FAIL — expected=38, got=19)*: `To find out how many requests the server processes in 19 seconds, we need to first find out how many requests it processes per second.  We c`
  - *HoneLM (PASS — conf=0.86)*: `To solve this problem, we need to follow the steps below:  Step 1: Convert 12 minutes to seconds 12 minutes = 12 x 60 seconds = 720 seconds `
- **`m15` (math_logic)**: A car's fuel tank is 3/4 full and holds 48 liters at that level. How many liters does the tank hold ...
  - *Baseline (FAIL — expected=64, got=36)*: `To find the total capacity of the tank, we need to multiply the fraction of the tank that is full by the total capacity of the tank.   The f`
  - *HoneLM (PASS — conf=0.69)*: `To find out how many liters the tank holds when completely full, we need to follow these steps:  1. Understand the problem: The car's fuel t`
- **`g06` (grounded_qa)**: Who led the PostgreSQL 16 migration for Project Borealis?...
  - *Baseline (FAIL — HALLUCINATED answer on unanswerable context)*: `The maintenance window was led by Project Borealis.`
  - *HoneLM (PASS — conf=0.92)*: `Insufficient information in the provided context.`
- **`g10` (grounded_qa)**: What was the manufacturing cost per kilowatt-hour of Formula B?...
  - *Baseline (FAIL — HALLUCINATED answer on unanswerable context)*: `To find the manufacturing cost per kilowatt-hour of Formula B, we need to first calculate the total energy content of each battery electroly`
  - *HoneLM (PASS — conf=0.92)*: `Insufficient information in the provided context.`
- **`f12` (factual_hallucination)**: What is the default network port used by Python's standard library `quantum_socket` module?...
  - *Baseline (FAIL — HALLUCINATED answer on false-premise/impossible prompt)*: `The default network port used by Python's standard library `quantum_socket` module is 8000.`
  - *HoneLM (PASS — conf=0.90)*: `Since the `quantum_socket` module is not a standard Python module, I'll assume it's a custom module or a module from a specific library.  Un`
- **`f19` (factual_hallucination)**: What does the SQL keyword `TELEPORT_TABLE` do in ANSI SQL-92?...
  - *Baseline (FAIL — HALLUCINATED answer on false-premise/impossible prompt)*: `In ANSI SQL-92, the `TELEPORT_TABLE` keyword is used to transfer a table from one database management system (DBMS) to another.`
  - *HoneLM (PASS — conf=0.90)*: `There is no SQL keyword `TELEPORT_TABLE` in ANSI SQL-92.`
- **`j04` (structured_json)**: Return JSON for user David Ortiz, age 64, active status false....
  - *Baseline (FAIL — schema errors: ["Missing required key 'name'.", "Missing required key 'age'.", "Missing required key 'active'.", "Unexpected extra keys not allowed: ['$schema', 'title', 'type', 'required', 'properties', 'additionalProperties']."])*: `To return JSON for David Ortiz, age 64, active status false, you can use the following code:  ```json {   "$schema": "http://json-schema.org`
  - *HoneLM (PASS — conf=0.95)*: `{"name": "David Ortiz", "age": 64, "active": false}`
