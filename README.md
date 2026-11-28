# HoneLM

> Sharpening small language models (~1B parameters and similar-scale LLMs) to cut error rates by 30–40%+ while boosting overall task performance.

## Goal

Small language models (0.5B–3B class) are fast, cheap, and run locally, but suffer from higher error rates, brittle reasoning, and inconsistent instruction following compared to frontier models. **HoneLM** aims to close that gap by:

- **Reducing errors by 30–40%+** on ~1B-scale models (and comparable small models)
- **Increasing overall capability & task performance** without sacrificing the speed/cost advantages of small models

## Status

- [x] Repository initialized
- [ ] Core mechanism & architecture specification
- [ ] Baseline benchmarks (e.g., GSM8K, HumanEval/MBPP, IFEval, MMLU-Pro, custom error suite)
- [ ] Prototype implementation
- [ ] Ablations & error-reduction validation

## Project Structure (Planned)

```text
HoneLM/
├── src/          # Core implementation
├── evals/        # Error-rate & performance benchmark harness
├── configs/      # Model and experiment configurations
└── docs/         # Design notes and experiment logs
```
