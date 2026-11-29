# Handoff: Calibrated & Model-Invariant User Simulation (`tau2-bench`)

> **Latest status & publication roadmap (2026-11-29):**
> - **[PUBLICATION_ROADMAP_AND_AUDIT.md](PUBLICATION_ROADMAP_AND_AUDIT.md)** — Full code/results audit of `21dc516`, `tau2-bench`-first architectural plan (Phases 0–4 across `airline`, `retail`, and dual-control `telecom`), anti-Goodhart human-floor criteria, and Checkpoint 1 instructions.
> - **[STATUS_AND_OPEN_PROBLEMS.md](STATUS_AND_OPEN_PROBLEMS.md)** — Indistinguishability experiment log (closed and open models), what was tried, and where it got stuck.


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

## Day 2 Update (session 2): `CalibratedUserSimulator` + ablation + paired analysis

**Code (branch `feature/calibrated-user-simulator`):**
- `src/tau2/user/user_simulator_calibrated.py`: `CalibratedUserSimulator`, registered as `calibrated_user_simulator`. It has three optional layers: a dialogue-state controller, a scenario-blind realizer, and a best-of-k anchor reranker. Presets `A`/`B`/`C`/`controller_only`/`off` are selected through `--user-llm-args '{"calibration": {"preset": "C"}}'` or `TAU2_CALIBRATED_USER_CONFIG`. Each user message records a trace in `raw_data["calibrated_user"]`.
- `tests/test_calibrated_user.py`: 19 offline tests. `docs/user-fidelity.md`. `PROJECT_PLAN.md` moved here.
- `tests/test_user_fidelity.py`: the sklearn/scipy tests now skip when those packages are absent. Upstream CI installs only `dev,live,knowledge`, so they would otherwise fail there.

**Ablation (`run_calibrated_ablation.py`; results in `results/calibrated_ablation/ablation_summary_all.json`; transcripts in `gs://usersim-trace-store-347838016394/tau2_calibrated_user/calibrated_ablation/runs/`):**
- Setup: 30 tasks whose PASS/FAIL flipped across user LLMs (10 per domain). User LLMs: Gemini 2.5 Flash, Claude Haiku 4.5, gpt-oss-120b. Agent: Gemini 2.5 Flash at T=0. About $22 of Vertex spend.
- **The stored baseline cannot serve as the control.** On these tasks, model disagreement fell from 83% in the stored runs to 38% on a fresh rerun. That drop is regression to the mean from how the tasks were selected. The `off` preset (same behavior as the stock simulator), re-run fresh, is the control.

| Preset | Mean Pass^1 | σ_LLM(Pass^1) | Task disagreement | Haiku USI vs TAU-USI (D1–D4) | Gemini USI | gpt-oss USI |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| off (control) | 41.4 | 10.2 | 37.9% | 65.3 | 64.1 | 59.6 |
| controller_only | 37.9 | 5.6 | 48.3% | 71.7 | 65.5 | 59.0 |
| A | 39.3 | 10.5 | 57.1% | 70.8 | 74.4 | 60.0 |
| C | 35.6 | 1.6 | 48.3% | 72.6 | 68.8 | 62.2 |
| B | 47.1 | 7.1 | 48.3% | 65.4 | 66.1 | 57.6 |

- Bootstrap over the 26 tasks clean in every preset: **no outcome difference vs `off` is significant.** The 95% CIs for the change in mean Pass^1, σ and disagreement all include 0. C's σ of 1.6 pp comes from pass rates converging (partly downward), and per-task disagreement *rose* in every preset.
- Style does improve. A and C raise D1 style vs TAU-USI from about 28–40 to about 56–64, and words/turn fall to about 13 (TAU-USI humans: 13.4). The realizer overshoots on lowercase for Haiku: 96% lowercase starts vs 38% for humans.
- Not done yet: `UserOnlyReviewer` validity audit, larger slice / more trials for statistical power, a fix for lowercase overshoot.

**Paired same-context analysis (`run_paired_differences.py`; results in `results/paired_differences/`):**
- The context explains 84–88% of raw reply variance, so the unpaired MMD/Fréchet metrics in `tau2 user-fidelity` are nearly uninformative.
- Paired differences show a consistent universal human→sim direction. Its effect size on held-out contexts is 0.69–1.30 (null p99 at most 0.14), and simulators move along it in 80–88% of contexts across 5 embedders. It carries only 1–2% of the paired variance.
- 65–69% of the paired variance depends on context but is shared across families: the same-context cosine between families is 0.50–0.64, vs 0.01 shuffled. The family main effect is under 1%. Opening turns show a 1.4–1.7× larger gap.
- Embedders agree on which contexts have the biggest gaps (mean Spearman 0.79).
- Caveat: much of the opening-turn gap is content (the simulator doesn't know the human's exact issue), not behavior.

## Next Steps
1. Meaning discovery steps 2–6: find directions that hold across embedders, describe each one and test the description, condition on agent turn type, profile each family, and link behaviors to Pass^1. Separate content divergence from behavior.
2. Make the reranker compare against human replies to similar agent turns. Fix the realizer's lowercase overshoot. Run the `UserOnlyReviewer` audit.
3. Rerun the ablation with more tasks and trials for statistical power before any claim about stabilizing σ_LLM.
4. Open the upstream issue and PR only after (3) shows a real effect.
