# Checkpoint 1 Audit Findings & Phase 3 Execution Specification

**Date:** 2026-11-30  
**Audited Commit:** `0a17808` (`PROGRESS_REPORT_FOR_AUDIT.md`, `RESULTS_DRAFT.md`, `GATE1_SCORECARD.md`)  
**Scope of This Phase:** Fix the `run_outcome_alignment.py` / `run_disc_trajectory.py` task-ID join bug (`$0`), upgrade `run_usi_paper_layout.py` (`NRC` lexicon + bijective `ECE`), train and evaluate **Single-Pass `Qwen3.8-27B` `LoRA SFT + 2-Round Adversarial DPO`**, and **STOP at Checkpoint 2** before launching the multi-trial `278`-task $\times$ `6`-agent Phase 4 matrix.

---

## 1. Checkpoint 1 Audit Summary (What Changed After Verification)

1. **Audit Integrity:** `PROGRESS_REPORT_FOR_AUDIT.md` and `RESULTS_DRAFT.md` are verified against committed JSONs; `TAU-USI` zero-training, split separation, and secret hygiene are intact.
2. **Correction of External-Review Claims Accepted:**
   - `arXiv:2603.11245` (`TAU-USI`) computes `D1–D4` deterministically with `LIWC2015` + `NRC` lexicons + regexes (not an LLM judge).
   - Splitting `full (v6)` into realized (`0.836`) vs. fallback (`0.845`) turns proves **prompt-based rewriting itself is `~0.84` detectable on `TAU-USI`** (`0.851` on `RoBERTa-6k` trained on `full`), confirming prompt rewriting has hit a structural ceiling and **Phase 3 (`LoRA SFT + DPO`) is mandatory**.
3. **CRITICAL BUG FOUND IN `run_outcome_alignment.py` & `run_disc_trajectory.py` (Reverses Headline Negative Result #1):**
   - `run_outcome_alignment.py` (line 36) and `run_disc_trajectory.py` (lines 109, 131) match `TAU-USI` to `tau2-bench` using raw numeric `f"{dom}:{tid}"`.
   - **`TAU-USI` (`tau-bench v1`) renumbered tasks relative to `tau2-bench`: only `1/50` (`2%`) of `airline` tasks and `94/114` (`82.5%`) of `retail` tasks share the same numeric ID!** (`69/164 = 42.1%` of tasks in Table 4 were paired with unrelated tasks; e.g., `TAU-USI airline-0` books NYC->Seattle for `mia_li_3668` while `tau2 airline:0` cancels an uninsured flight.)
   - Re-scoring the **exact same committed 5-agent rollout JSONs** using the true bijective scenario join (`build_bijective_task_map` in `src/experiments/user_fidelity/run_tau_usi_exact_join.py`) flips the result:
     - **`airline` (`50` tasks): `5 / 5` agents improve Pearson $r$ with real human pass rates under `full` vs. `stock`** (`Gemini 2.5 Pro`: `+0.304 -> +0.446` near the `0.479` human LOO ceiling; `Haiku 4.5`: `+0.218 -> +0.390`; `Sonnet 4.6`: `+0.229 -> +0.329`; `DeepSeek V4.1`: `+0.351 -> +0.391`; `Gemini 2.5 Flash`: `+0.286 -> +0.305`, `+0.424` in `v5`).
     - **All `164` tasks combined: `4 / 5` agents improve Pearson $r$** (`Sonnet 4.6`: `+0.233 -> +0.249` while cutting pass-rate inflation from `82.3%` to `71.3%` vs. `63.4%` human; `Haiku 4.5`: `+0.162 -> +0.231`; `DeepSeek`: `+0.252 -> +0.261`; `Gemini Flash`: `+0.168 -> +0.230`), and `Haiku 4.5` (`-3.7 pp`) overtakes `DeepSeek V4.1 Flash` (`-14.1 pp`).
4. **Key Architectural Lesson from Gate 2 (`Qwen3.8-27B`):**
   - Stock `Qwen3.8-27B` is **already inside the `TAU-USI` human behavioral floor** (`cond. TV = 0.088 <= 0.112`, `13.5` words/turn, `6.9%` over-answer vs. `24%` on stock `Gemini`), and wrapping `Qwen` in the 5-call `SlotLedger` loop degraded `cond. TV` (`0.088 -> 0.145`) at `1.4 turns/min/GPU` while leaving wording detectable (`pair_text = 0.795–0.853`).
   - **Implication:** Closed over-helpful RLHF models (`Gemini`) need `SlotLedger` (`0.217 -> 0.091`, same-extractor `USI`: `55.7 -> 79.0`), whereas **`Qwen3.8-27B` should run SINGLE-PASS (1 forward pass/turn, 0 auxiliary LLM calls) via LoRA SFT + Adversarial DPO.**

---

## 2. Step 3.0 — Zero-Cost Evaluation & Join Fixes (Execute & Commit First)

1. **Fix Task-ID Joining in `run_outcome_alignment.py` and `run_disc_trajectory.py`:**
   - Import `build_bijective_task_map` from `experiments.user_fidelity.run_tau_usi_exact_join` so every `TAU-USI` `airline-k` / `retail-k` record is mapped to its true `tau2` `f"{dom}:{tau2_id}"` before computing `agree_with_human_majority`, `pearson_r`, `spearman_rho`, `mae`, `ece5`, or `GroupKFold` clusters.
   - Add a sanity assertion checking `same_id == 1` on `airline` and `min_jaccard >= 0.25` so raw-ID joins can never silently recur.
   - Regenerate `results/outcomes/outcome_alignment_*.json` for all 5 agents **plus** the `2x2` arms (`stock`, `style`, `ledger`, `full`) on `Gemini 2.5 Flash`, and regenerate `results/disc_trajectory/disc_trajectory_164.json`.
2. **Upgrade `run_usi_paper_layout.py` (`NRC` Emotion Lexicon + Bijective `(1 - ECE)*100`):**
   - Load the public **NRC Word-Emotion Association Lexicon** (Mohammad & Turney, 2013; free research lexicon) for `Emot%` and expand `Pivot%` lexical phrases (matching conversational strategy shifts like `"actually"`, `"how about"`, `"what if"`, `"or maybe"`, `"let's just"`, `"instead"`, `"on second thought"`, `"never mind"`) while keeping `LIWC2015` explicitly documented as proprietary.
   - Compute both the **4-dimension behavioral mean (`D1–D4`)** and the **5-component `USI_5 = (D1 + D2 + D3 + D4 + (1 - ECE)*100) / 5`** using the fixed bijective `ECE`, always reporting the `human batch-vs-batch` (`ann1/ann2/ann3`) ceiling row at the top of the table.

---

## 3. Step 3.1 — Single-Pass `Qwen3.8-27B` `LoRA SFT + 2-Round Adversarial DPO`

### 3.1 Runtime Architecture (`preset="lora"` in `CalibratedUserSimulator`)
- **1 LLM call per user turn (`5–6x` faster than Gate 2; zero controller/verifier/realizer LLM calls).**
- **Deterministic Turn-0 Lookup-ID Gate (Pure Python, 0 LLM calls):**
  - On `turn == 0` (opening user turn), deterministically mask raw lookup identifiers (`email`, `user_id`, `#order_id`, `6-char reservation code`, `phone`) from `Known info` in `<scenario>` with probability `1 - opening_over_answer_rate` (`0.91`), revealing the complete `<scenario>` verbatim on all subsequent turns (`turn >= 1`).
  - Leave `tools=self.tools` (`telecom` dual-control) and control tokens (`###STOP###`, `###TRANSFER###`, `###OUT-OF-SCOPE###`) 100% native.

### 3.2 License-Clean, Medium-Clean Training Data (`0%` `TAU-USI`, `0%` `MultiWOZ`, `0%` `Taskmaster` ASR)
Do **not** train on `MultiWOZ` (formal British Wizard-of-Oz prose) or `Taskmaster` (transcribed spoken audio) — both introduce non-web-chat lexical tells caught by `pair_text` and `RoBERTa-6k`.
1. **Primary Human Chat Corpus (`~13,500` turns from `ABCD train`, MIT):**
   - Synthesize structured `<scenario>` cards (`Reason for call` + `Known info` from facts actually present in that `ABCD train` conversation) paired with the flipped dialogue prefix (`UserState.flip_roles()` format) $\to$ real `ABCD train` human customer turn.
   - Stratify across `opening`, `ask_info`, `inform`, `confirm`, `offer_options`, `problem`, and `wrap_up`, upsampling `partial_or_unknown`, `pushback`, and `question_back` to match natural customer-support dialogue-act proportions.
2. **Control-Token & `telecom` Dual-Control Preservation Mix (`~1,500` examples, `10%` of SFT):**
   - So SFT never forgets `tau2` protocol mechanics, include:
     - `~800` `wrap_up` turns ending with `###STOP###` / `###TRANSFER###` (paired with casual human closing text from `ABCD train` + control token),
     - `~700` synthetic `telecom` dual-control turns (`tool_calls` invocations + short casual human `ToolMessage` observation reports constructed from `RealUserSim` `ODC-BY` typed tech chats, `0%` `TAU-USI`).

### 3.3 Two-Stage Training & Anti-Goodhart Protocol (1–2 A100 GPUs)
1. **Stage A — LoRA SFT (`Qwen3.8-27B`, 4-bit QLoRA or bf16 LoRA across 2 GPUs, `r=16, alpha=32`, all linear projections, 1 epoch, `lr=1e-4`):**
   - Compute cross-entropy loss **strictly on the generated user turn** (mask prompt tokens; disable Qwen thinking mode in chat template).
   - Sanity gate after Stage A on `200` `ABCD dev` turns + `9` `tau2` smoke tasks (`3` per domain): verify `empty_pct == 0%`, `###STOP###` fires cleanly at conversation end, `telecom` `tool_calls` execute cleanly, and slot retention `>= 97%`.
2. **Stage B — 2-Round Adversarial LoRA DPO (`beta = 0.15`, `lr = 2e-5`):**
   - **Round 1 (`5,000` `ABCD train` contexts):** Sample `k=3` candidate replies (`T=0.8`) from Stage-A SFT. Filter to candidates that preserve any entities/numbers present in the human turn (`no fact-dropping shortcut!`). Score valid candidates with a **train-only** detector (`pair_text` + `RoBERTa` fit **exclusively on `ABCD train`**, never touching `ABCD heldout` or `TAU-USI`). Form preference pairs $(x,\, y^+ = \text{real ABCD train human},\, y^- = \arg\max P_{\text{train}}(\text{sim}))$ and run 1 epoch of DPO.
   - **Round 2 (`4,000` fresh `ABCD train` contexts):** Sample `k=3` from DPO-R1, re-fit the **train-only** detector on `(ABCD train human vs. DPO-R1)` so DPO-R2 suppresses any residual tells introduced in Round 1, and run 1 epoch of DPO.

---

## 4. Step 3.2 — Gate 3 Fair Evaluation (Locked Rulers)

Evaluate **`Qwen3.8-27B + LoRA-DPO` (`preset="lora"`)** (and compare against `Qwen stock`, `Gemini stock`, `Gemini style`, `Gemini ledger`, `Gemini full`) on:
1. **`TAU-USI` locked `eval` half (`1,050` contexts, `0%` seen in training — true zero-shot out-of-domain transfer!):**
   - `pair_text` [95% CI] vs. `0.567` human floor,
   - `pair_emb` [95% CI] vs. `0.614` human floor,
   - `cond. TV` behavior distance vs. `0.112` human floor,
   - **Fair `RoBERTa-6k`:** Train a fresh `RoBERTa-base` detector specifically on **`5,000` `(ABCD train human vs. Qwen LoRA-DPO)` pairs** (exact fair test per `PROGRESS_REPORT_FOR_AUDIT.md` §3.4!) and evaluate zero-shot on `TAU-USI eval` and `ABCD heldout`.
2. **`ABCD` typed-chat held-out (`600` contexts):** `pair_text`, `pair_emb`, fair `RoBERTa-6k` vs. `0.53` human floor.
3. **Multi-Turn `tau2-bench` (`45`-task 3-domain gate + `164`-task `airline+retail` rollout against `Gemini 2.5 Flash` agent):**
   - `Pass^1` per domain (`airline`, `retail`, `telecom` tool-call health),
   - Same-extractor `USI` (`D1–D4` + `(1 - ECE)*100` with fixed bijective join) vs. `human batch-vs-batch`,
   - Bijective `outcome_alignment` (`agree`, `pearson_r`, `mae`, `ece5`) and bijective `disc_trajectory`.
4. **Independent Blind Check (`hidden_eval/` Submission #1):** Submit `Qwen LoRA-DPO` (and `Gemini full`) to `hidden_eval/` once Step 3.2 completes.
5. *(Optional fast closed+open hybrid check on `TAU-USI` ruler):* Test `Gemini SlotLedger` draft rewritten in 1 call by `Qwen LoRA-DPO` to see if `Gemini` also inherits human-floor surface wording while keeping `Gemini`'s `0.091` `SlotLedger` behavior.

---

## 5. STOP AT CHECKPOINT 2 (Before Full `278 x 6 x 3-Trial` Matrix)

Commit `CHECKPOINT2_REPORT.md` + updated `RESULTS_DRAFT.md` (with fixed bijective Table 4 + Phase 3 `Qwen LoRA-DPO` scores + `hidden_eval` #1) and **pause** so we can verify floor passage before spending on:
- Multi-trial (`num_trials = 3`) `278`-task $\times$ `6`-agent leaderboard runs (resolving `Haiku` vs. `DeepSeek` CIs + user-LLM invariance $\sigma_{\text{LLM}}(\text{Pass}^1)$ across `Gemini` vs. `Qwen LoRA-DPO`),
- Matched OpenAI `GPT` agent run on the `164` `TAU-USI` tasks, and
- The final `200`-pair / `60`-conversation blind human Turing test.
