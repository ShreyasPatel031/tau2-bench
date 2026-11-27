# Handoff: Calibrated & Model-Invariant User Simulation (`tau2-bench`)

**Branch:** `feature/calibrated-user-simulator`  
**GCS Archive:** `gs://usersim-trace-store-347838016394/tau2_calibrated_user/`  
**Verification:** `UV_FROZEN=1 make check-all` + `pytest tests/test_cli_output.py tests/test_user_fidelity.py` (`12/12` passed)

## Completed Work
1. **`tau2 user-fidelity` Library & CLI (`D1–D6` + `K=128` Multi-Embedding Geometry):**
   - `src/tau2/metrics/user_fidelity.py`, `user_fidelity_reference.json`, `src/tau2/scripts/user_fidelity_cli.py`, `tests/test_user_fidelity.py`.
2. **External Human Datasets (GCS + `data/external_human/`, git-excluded):**
   - `ABCD v1.1` (`10,042` chats), `RealUserSim` (`600` test + `7,273` profiles), `cmu-lti/tau-usi` (`495` Prolific runs, strictly eval-only).
3. **Exhaustive Paired & Un-Subsampled Empirical Suite (`$115.20` total):**
   - `6,000` context-matched counterfactual turns (`1,000` contexts x `(Human + 5 LLMs)`), `1,000` Option B rollouts, and `1,387 / 1,390` clean full `278`-task `tau2-bench` runs across `gemini-2.5-flash`, `gemini-2.5-pro`, `claude-haiku-4-5`, `claude-sonnet-4-5`, and `openai/gpt-oss-120b-maas`.
   - 7-embedder zero-regex discovery (`OpenAI 3-large/small`, `Gemini 001/004`, `Snowflake Arctic`, `BGE`, `Qwen3-0.6B`) + exact `164`-task bijective `TAU-USI` join.

## Key Results
- `54.7%` (`152/278`) of `tau2-bench` tasks flip PASS/FAIL across the 5 user models (`σ_LLM(Pass^1) = 8.42 pp`).
- `65–69%` of Human-vs-Sim embedding divergence is state-conditional (floor-granting, terminal checklist hunting, static-card update hallucination, minimal-prompt role inversion).
- Pure delexicalized turn embeddings predict within-task `Pass^1` across the `152` discordant tasks at `OOF AUROC = 0.772` (`r = 0.523`, Gemini `004`) / `0.763` (`r = 0.516`, OpenAI `3-small`); `cos(w_human_to_sim, w_pass) = -0.099`.
- `TAU-USI` unweighted `USI` correlates *positively* with `Pass^1` on `retail` (`ρ = +0.90`) and inverts on `telecom` (`r = -0.20`).
- `52.2%` of `TAU-USI` DB failures were rated `"Yes - Task completed"` by human participants.

## Next Steps (Days 2–4)
1. Implement `CalibratedUserSimulator` (Dialogue-State Controller + Scenario-Blind Realizer + Best-of-`k` Anchor Reranker) and run Candidate A/B/C ablation + `UserOnlyReviewer` check.
2. Register `calibrated_user_simulator` in `src/tau2/registry.py` and validate on the full `278`-task `tau2-bench` matrix (`σ_LLM(Pass^1)` target `< 3.0 pp`).
3. Add `tests/test_calibrated_user.py`, `docs/user-fidelity.md`, clean `PROJECT_PLAN.md` from repo root, and open upstream PR.
