# `tau2-bench` Human-Floor User Simulator: Publication Strategy, Audit & Execution Roadmap

> **Context for Claude / Next Implementing Agent (2026-11-29):**  
> This document synthesizes a full code + results audit across `STATUS_AND_OPEN_PROBLEMS.md` (`21dc516`), `src/tau2/user/user_simulator_calibrated.py`, `run_indistinguishability.py`, `run_v7_behavior.py`, `gpu/steer_qwen.py`, and the 278-task / `TAU-USI` baselines, aligned with the owner's explicit publication goal and architectural decisions.  
> **Stop at Checkpoint 1 (after Phase 0 -> Phase 1 -> Phase 2)** and report the Gate 1/2 scorecards back before launching Phase 3 or the full 278-task matrix so assumptions can be re-questioned against the new data.

**Primary Target System:** `CalibratedUserSimulator` (`src/tau2/user/user_simulator_calibrated.py`, invoked via `tau2 run --user calibrated_user_simulator`) across **all three `tau2-bench` domains** — `airline` (`50` tasks), `retail` (`114` tasks), and dual-control `telecom` (`114` tasks).

---

## 1. Strategic Decisions & Non-Negotiable Constraints

### 1.1 The Publishable Core Thesis
> Making a `tau2-bench` user simulator **genuinely indistinguishable from real humans** — hitting the **human-vs-human noise floor** on real `tau-bench` interactions (`TAU-USI`) across both a closed model (`Gemini 2.5 Flash`) and an open model (`Qwen3.8-27B`) — does not merely change surface chat style; **it changes multi-turn user behavior, alters what `tau2-bench` concludes about agent capabilities and leaderboard rankings, and moves benchmark outcomes monotonically toward what real humans produce.**

### 1.2 Positioning Beyond `Zhou et al. (COLM 2026)` (`TAU-USI`, `arXiv:2603.11245`)
`Mind the Sim2Real Gap in User Simulation for Agentic Tasks` already published the diagnostic finding that 31 off-the-shelf LLM simulators exhibit an "easy-mode" Sim2Real gap and introduced the heuristic `USI` score. To clear the NeurIPS / ICLR / ACL bar, this work delivers three things `Zhou et al.` did not:
1. **Prove heuristic metrics (`USI`, embedding distance, LLM judges) are fooled by "human-adjacent" style masks:** `v5/v6` hits the floor on embeddings (`0.56`) and 40-shot Claude judges (`0.49`), and `Preset C` inflates `TAU-USI` `USI` (`64.1 -> 72.6`), yet **both `pair_text` (`0.65–0.76`) and blind humans (`65%`) still catch the simulator** — and `Preset C` degrades task validity (`airline` `80% -> 40%`).
2. **Actually close the Sim2Real gap to the Human-vs-Human Floor (`~0.56` on `TAU-USI`, `~0.53` on multi-domain)** on both closed and open models — including **multi-turn trajectory indistinguishability** and **`tau2-bench`'s dual-control `telecom` domain** (which `tau-bench v1` and `TAU-USI` lack completely).
3. **Prove Causal Benchmark Impact via a $2 \times 2$ (`Style` $\times$ `Behavior`) Experiment:** Demonstrate that **human-adjacent style (`v6`, `65–73%`) does NOT move `tau2-bench` outcomes toward real humans**, whereas **reaching the human floor via behavioral calibration DOES** — improving per-task human alignment ($r$, Spearman $\rho$, `ECE`) on the `164` matched `TAU-USI` tasks, **flipping multi-agent leaderboard rankings** across `278` `tau2` tasks, and collapsing cross-user-LLM variance ($\sigma_{\text{LLM}}(\text{Pass}^1)$ from `8.42 pp` to `<3.0 pp`).

### 1.3 Do NOT "Tolerate the 65% / 73% Ceiling"
Do **not** treat `65%` (`ABCD`) / `73%` (`TAU-USI`) as "good enough to just run benchmark experiments":
- `92% -> 65%` (`ABCD`) and `90% -> 73%` (`TAU-USI`) closed **100% of surface style**.
- The remaining gap to the **`53% / 56%` human floor** is **100% behavioral** (omniscient slot-giving, `98%` vs. `63%` multi-question compliance, missing epistemic uncertainty `partial_or_unknown`, and checklist-hunting).
- Stopping at `65% / 73%` means testing an over-cooperative LLM in casual lowercase clothing ("human-adjacent"), which invalidates causal attribution on `tau2-bench`. Instead, retain `v6` strictly as **Control Arm 2 ("Human-Adjacent Style-Only")** in the $2 \times 2$ benchmark study, and push the main simulator all the way into the **human-vs-human floor 95% CI**.

### 1.4 `tau2-bench`-First (Stop Being `ABCD`-Centric) & License/Circularity Guardrails
1. **`tau2-bench`-First Codepath:** Stop building standalone single-turn `ABCD` generators. From Phase 0 onward, **all generation runs through `CalibratedUserSimulator`** (`src/tau2/user/user_simulator_calibrated.py`), using `get_init_state(message_history=...)` for teacher-forced turn scoring on `TAU-USI` and full rollouts for multi-turn `tau2-bench` gates.
2. **3-Domain Permissive Calibration Bank (Not `ABCD`-Only):** `ABCD` is retail-only (`0` flights, `0` phone troubleshooting). Calibrate donors, steering vectors, and (if needed) LoRA SFT/DPO across **all 3 `tau2` domains** using permissive corpora:
   - `airline`: `Taskmaster-1 & Taskmaster-2` Flights (`CC-BY-4.0`, ~2,400 human flight dialogues) + `MultiWOZ 2.2` travel (`MIT`).
   - `retail`: `ABCD train` (`MIT`, `8,034` chats).
   - `telecom`: `SGD` device/messaging/services (`CC-BY-SA-4.0`) + `RealUserSim` (`ODC-BY`) troubleshooting turns.
3. **Keep `TAU-USI` 100% Out of LLM Training / Prompts / Vectors (Even in Dev):**
   - **Use `TAU-USI` as the #1 Primary Evaluation Ruler from Day 1** (`calib` half = `82` tasks / `920` turns for dev scoring, aggregate behavioral diagnostics, and fitting *evaluation-only* detectors; `eval` half = `83` tasks / `1,050` turns locked for phase gates).
   - **Never** put `TAU-USI` text/rewards into SFT, DPO, steering vectors, or donor banks: (a) Clause 1 of `TAU-USI`'s Terms of Use prohibits training/improving any LLM regardless of weight release, and (b) training on `TAU-USI` creates fatal train-on-test circularity when claiming our simulator moves `tau2-bench` outcomes toward `TAU-USI` humans.

---

## 2. Four Concrete Root Causes Uncovered in the Code & Results Audit

1. **`v7` + `REWRITE_V6` Self-Sabotage (`run_v7_behavior.py` + `run_indistinguishability.py`):**
   - `gen_v7` appends `<turn_guidance>` onto the stock prompt, which still says *"Strictly follow the scenario instructions"* and exposes **every `<scenario>` slot** (`v7draft` alone stays `0.86` on `ABCD` and `0.90` on `TAU-USI`; realized behavior compliance was never checked).
   - Worse, `gen_v7` pipes `v7draft` into `REWRITE_V6` where `Retriever` fetches `ABCD` donors by `prev_agent_text` **alone, ignoring sampled `beh`**. Because `terse_ack` dominates `ABCD` (`198/324` on `inform`, `49/66` on `offer_options`), `REWRITE_V6` + `length_gate=True` crushes `question_back` (`has_q` drops `0.14 -> 0.06` in `v7`), `pushback`, and `partial_or_unknown` into `"ok"`/`"yes"`. Switching random donors per turn also destroys within-user persona consistency.
2. **`Qwen3.8-27B` Steering Had an Apples-to-Oranges Baseline & Prefill KV-Cache Corruption (`gpu/steer_qwen.py`):**
   - Raw steered `Qwen` (`0.80` `ABCD`, `0.81` `TAU-USI`) had **zero style/persona realizer**; `Gemini` *without* a realizer (`v7draft = 0.86 / 0.90`) is actually *worse* than steered `Qwen`.
   - `Steerer` adds `alpha * hs.norm(dim=-1, keepdim=True) * unit` to **all token positions**, perturbing `1,000–3,000` prompt/history tokens at Layer 16 during prefill (`13%` empty outputs at `alpha=0.3`), and averages one static vector across all `1,495` `ABCD` states (washing out the `65–69%` state-conditional signal). Tuning 19 configs on `n=150` pairs caused `0.61 -> 0.80` selection optimism.
3. **Production `CalibratedUserSimulator` Bugs (`src/tau2/user/user_simulator_calibrated.py` + `ablation_summary_all.json`):**
   - On the 30-task ablation, `Preset C` cut `σ_LLM` (`1.63 pp`) **only by crashing `airline` `Pass^1` from `80%` (`off`) to `40%`** and `telecom` to **`11.1%`**, while `claude-haiku-4-5` hit **`96.1%` lowercase starts**.
   - Causes: (a) `check_candidate` only guards numeric/email regexes (`_ENTITY_RE`), so `"under 15 words"` + `local/char-ngram-256` silently strips non-numeric constraints (`"travel insurance"`, `"window seat"`, `"economy"`); (b) appending a trailing `SystemMessage` *after* `flip_roles()` breaks tool calling on `telecom`; (c) `user_simulator_calibrated.py` still runs `v1`.
4. **6.3$\times$ Epistemic Regime Gap (`v7_results.json`):**
   - On `ask_info`, `ABCD` shoppers reply with `partial_or_unknown` **`5.4%`** (`42/780`) vs. **`33.8%`** (`98/290`) in `TAU-USI` (because `tau2` scenarios omit IDs to force agent lookup tools and bundle 4–6 constraints where human `multi_q_compliance = 62.9%` vs. LLM `~98%`).

---

## 3. Sequenced Execution Plan (Phases 0–4)

### Phase 0: `tau2`-Native Anti-Goodhart Ruler & Clean `CalibratedUserSimulator` Plumbing (`~$6`)
1. **Build `data/calibration_3domain/` (`~15,000` Permissive Human Turns, `0%` `TAU-USI`):**
   - Auto-label `5k` `Taskmaster/MultiWOZ` (`airline`), `6k` `ABCD train` (`retail`), and `4k` `SGD/RealUserSim` (`telecom` troubleshooting) turns by `(domain, agent_act, user_behavior, word_count_bin)`.
2. **Upgrade the Evaluation Harness (Clustered 1,000x Bootstrap 95% CIs on All Metrics):**
   - **Primary Ruler:** `TAU-USI` (`calib` = `82` tasks / `920` turns; `eval` = `83` tasks / `1,050` turns locked for phase gates; `floor = 0.56 ± 0.03`), generated directly through `CalibratedUserSimulator`.
   - **Secondary Ruler:** Held-out `3-Domain` slice (`200 airline + 200 retail + 200 telecom = 600` turns; `floor ~ 0.53 ± 0.04`).
   - **5 Orthogonal Floor Checks (Anti-Goodhart — Never Optimize Against Test Detectors):**
     1. `pair_text` (TF-IDF char/word + surface features),
     2. `RoBERTa-6k` (trained on `6,000` context-matched pairs on the `3-Domain` train bank — fixing the `n=304` collapse),
     3. **`disc_trajectory` (Multi-Turn Trajectory Classifier):** Scores full `6–12` turn user sequences from `tau2` rollouts vs. the `495` real `TAU-USI` trajectories (turn-length curve, slot-reveal turn index, question/pushback transitions, total turns),
     4. `hidden_eval/` independent classifier (reserve strictly for $\le 4$ end-of-Phase gate checks),
     5. Blind human Turing test (`200` turn pairs + `60` full multi-turn `tau2` conversations with embedded `(Human A vs. Human B)` floor controls, run at Phase 3/4 lock).
3. **Fix `CalibratedUserSimulator` Baseline Bugs & Lock a 45-Task Multi-Turn `tau2` Gate (`15 airline + 15 retail + 15 telecom`):**
   - Remove the trailing `SystemMessage` after `flip_roles()` (inject per-turn state cleanly into the system prompt so `telecom` user tool calls never degrade).
   - Replace `_ENTITY_RE` in `check_candidate` with **slot-ledger semantic constraint retention (`>=97%`)**.
   - Verify `Preset off` matches stock `UserSimulator` `Pass^1` (`temperature=0.0` matched) across all 45 tasks before enabling Phase 1 layers.

---

### Phase 1: Closed-Model Human-Floor Architecture Inside `CalibratedUserSimulator` (`Gemini 2.5 Flash`)
**Goal:** Push `TAU-USI` (`0.73 -> <= 0.59`, inside `0.56` floor CI) and `disc_trajectory` to the floor via **hard cognitive gating + persistent persona + `telecom` tool verbalization**.

1. **Stateful `ScenarioSlotLedger` in `UserState` (Replace Prompt Pleading with Information Gating):**
   - Parse `UserScenario` once in `get_init_state()` into `{opening_problem, known_slots, unknown_slots, conditional_rules, revealed_slots}`.
   - **Per-Turn Visibility Rules:**
     - **Turn 0 (`opening`):** Expose *only* `opening_problem` with its concrete domain noun (`"change my flight from BOS to SFO"`, `"return torn hiking boots"`, `"MMS photos failing to send"`) — eliminating vague `"question about my order"` tells while **hiding** account IDs/emails/secondary constraints unless `over_answer` is sampled at the empirical human rate.
     - **Multi-Question Pacing (`63%` compliance):** When the agent asks $k \ge 2$ questions at once, expose all $k$ requested slots `63%` of the time and expose `1` to `k-1` slots `37%` of the time (holding the rest in `SlotLedger` until re-asked).
     - **Authentic `partial_or_unknown`:** When the agent asks for an unprovided slot (`unknown_slots`, e.g., omitted `reservation_id`), deterministically schedule `partial_or_unknown` and expose *at most one* natural fallback (`email` or `name`), plus small (`~8%`) 1-turn lookup friction on long alphanumeric codes.
     - **Post-Resolution Satisficing (`floor_grant`):** Expose zero extra slots once `SlotLedger` goals are resolved (or refused after 1 natural `pushback`), preventing LLM checklist-hunting.
   - **Gate 1a:** Require scheduled-vs-realized draft behavior compliance **$\ge 85\%$** on `TAU-USI calib` before turning on realization.
2. **Domain-Matched Conversation-Persistent Persona (`ConversationPersona` in `UserState`):**
   - Sample **one** real customer persona per conversation from the matching domain of `calibration_3domain` (`airline` / `retail` / `telecom`), locking capitalization, terminal punctuation, `'I'`/`'i'`, and warmth across all turns of the conversation (`Jones & Bergen, PNAS 2025`).
   - Retrieve phrasing exemplars conditioned on **`(domain, agent_act, scheduled_behavior)`** with behavior-specific quantile length bounds so `question_back`, `pushback`, and `partial_or_unknown` are never crushed into `"ok"`.
3. **`telecom` Dual-Control Human Verbalizer:**
   - Bypass rewriting whenever `planned.tool_calls` is present; after a user `ToolMessage` executes, realize the follow-up via a `tool_observation` behavior (short casual first-person status report rather than raw tool string copy-paste).

---

### Phase 2: Open-Model Parity Inside `CalibratedUserSimulator` (`Qwen3.8-27B`)
1. **Fair Architecture Parity (`alpha = 0`):** Run `Qwen3.8-27B` inside Phase 1's exact `CalibratedUserSimulator` (`SlotLedger + ConversationPersona + Dual-Control Verbalizer`, 100% open-weight).
2. **Decode-Only (`seq_len == 1`) Behavior-Conditional Steering (`CAST`):**
   - Fix `gpu/steer_qwen.py` so `Steerer` modifies `hs` **only during token generation (`hs.shape[1] == 1`)**, leaving the `1,000–3,000` prompt KV cache untouched.
   - Build **5 behavior-conditioned contrastive vectors** `v_beh` on `calibration_3domain` (`pos = -1`) and apply **only `v_{scheduled_beh}`** per turn, tuned across `500` `3-Domain` dev contexts (`empty_rate == 0%`, `wrong_fact_pct <= stock`).

---

### Phase 3: Mandatory Floor-Closing Step If Phase 1/2 Stalls >3 pp Above `TAU-USI` Floor (`3-Domain LoRA SFT + Adversarial DPO`)
- **Trigger:** If Gate 1 or Gate 2 stays outside `humanfloor + 3 pp` on `TAU-USI` (`> 0.59`), `RoBERTa-6k`, or `disc_trajectory`, **Phase 3 is mandatory** (do not settle for human-adjacent).
- **Recipe (`100%` `calibration_3domain`, `0%` `TAU-USI`):**
  1. **1-Epoch LoRA SFT (`Qwen3.8-27B`, `r=16`, `15k` turns):** Single-pass generation `(SlotLedger_view, ConversationPersona, history) -> human_turn` across flights, retail, and troubleshooting (eliminating 2-call rewrite latency in `tau2-bench`).
  2. **2-Round Adversarial LoRA DPO (`8k` hard-negative pairs):** Real `3-Domain` human turn $y^+$ vs. Phase 1/2 simulator turn $y^-$ flagged by the `3-Domain` train discriminator.
  3. Verify **zero-shot** floor passage on `TAU-USI eval` (`1,050` turns) + `disc_trajectory` + `hidden_eval/` + 45-task `tau2` gate.

---

### Phase 4: Definitive `tau2-bench` Benchmark Experiments (Main Paper Tables)
1. **Experiment A — $2 \times 2$ (`Style` $\times$ `Behavior`) Against Real Humans (`164` Bijectively Matched `TAU-USI` Tasks, 3 Seeds):**
   - Compare **Stock (`v0`)** vs. **Human-Adjacent Style-Only (`v6`, `~0.73` `TAU-USI`)** vs. **Behavior-Only (`SlotLedger` unstyled)** vs. **Human-Floor `CalibratedUserSimulator` (`~0.56` `TAU-USI`)** using the exact `agent-origin` setup + `tau2` default agent against the **`495` real Prolific human runs** (`tau_usi_exact_join_results.json` baseline: `r = 0.11–0.20`, `ECE = 25–28 pp`).
   - Show Style-Only fails to align outcomes, whereas Human-Floor jumps task-level $r / \rho$, slashes `ECE`, matches human turn/lookup-tool trajectories, and reproduces the `52.2%` human *"Illusion of Success"*.
2. **Experiment B — `6`-Agent Leaderboard Re-Ranking on All `278` `tau2-bench` Tasks (`airline` + `retail` + `telecom`):**
   - Evaluate `GPT-4.1`, `Claude Sonnet 4.5`, `Gemini 2.5 Pro`, `Gemini 2.5 Flash`, `Claude Haiku 4.5`, and `Qwen3 / Llama` under Stock vs. Human-Floor (Closed & Open) users: report pairwise agent ranking flips, failure-mode shifts on `telecom` dual-control, user-LLM invariance ($\sigma_{\text{LLM}}(\text{Pass}^1) < 3.0\text{ pp}$ vs. `8.42 pp` stock), and `UserOnlyReviewer` error reduction ($\ge 50\%$).

---

## 4. Immediate Execution Checklist & Mandatory Checkpoint

| Step | Concrete Task | Est. Spend | Deliverable |
| :--- | :--- | :--- | :--- |
| **0.1** | Build `calibration_3domain` (`15k` labeled turns: `Taskmaster/MultiWOZ` + `ABCD` + `SGD/RealUserSim`) + train `RoBERTa-6k` & `disc_trajectory` + add bootstrap 95% CIs | `~$4` | `3-Domain` bank + calibrated `TAU-USI` & trajectory rulers |
| **0.2** | Fix `CalibratedUserSimulator` (`SystemMessage` placement + semantic slot `check_candidate`) & verify `Preset off` == stock `Pass^1` on 45-task `tau2` gate | `~$3` | Clean `airline` / `retail` / `telecom` multi-turn baseline |
| **1.1** | Implement `ScenarioSlotLedger` + `ConversationPersona` + `telecom` `ToolMessage` verbalizer in `CalibratedUserSimulator` (`Gemini 2.5 Flash`) | `~$7` | **Gate 1 Scorecard** (`TAU-USI`, `3-Domain`, `disc_trajectory`, 45-task `tau2`, `hidden_eval` #1) |
| **2.1** | Run `Qwen3.8-27B` in `CalibratedUserSimulator` (`alpha=0`) + decode-only (`seq_len==1`) 3-domain conditional steering | `~$5` | **Gate 2 Scorecard** (`Qwen` vs `Gemini` parity + `hidden_eval` #2) |
| **STOP** | **Checkpoint 1 — Pause & Review Before Phase 3 / Full 278-Task Matrix** | `$0` | Commit results & pause so owner + review session can inspect Gate 1/2 floor gaps, `telecom` / satisficing `UserOnlyReviewer` traces, and greenlight Phase 3 (`3-Domain LoRA DPO`) vs. Phase 4 |
