# User Simulator Fidelity & Cross-Model Calibration Experiments (`src/experiments/user_fidelity`)

Self-contained experimental harness accompanying `tau2 user-fidelity` (`src/tau2/metrics/user_fidelity.py`).

## Quick Start (Two Commands)

```bash
# 1. Score any saved tau2 simulation JSON against the 3 human baselines
UV_FROZEN=1 uv run tau2 user-fidelity \
  data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json \
  --embedding-model BAAI/bge-small-en-v1.5

# 2. Run the full Day 1 baseline audit across all shipped results + multi-embedding + multi-LLM sweep
UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_day1_audit --run-live-sweep
```

## License & Evaluation Hygiene
- **`cmu-lti/tau-usi`** (`CC-BY-NC-4.0`, no LLM training): **Strictly held-out evaluation only.** Never used for prompt construction, anchor sets, profile banks, or fine-tuning.
- **`ABCD v1.1`** (`MIT`): `train` split used for delexicalized anchor projection (`K=128`); `test` split (`1,004` dialogues) used for evaluation.
- **`Salesforce/RealUserSim`** (`ODC-BY`): `evaluation/test_sets/*.jsonl` (`600` conversations) strictly held out from anchor/profile construction.
