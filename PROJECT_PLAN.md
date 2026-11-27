# Project Plan: Calibrated & Model-Invariant User Simulation for `tau2-bench`

> **Purpose:** Self-contained handoff blueprint designed to be picked up cold on a fresh VM (by a human or coding agent) with zero missing context.
> **Timeline:** **Phase 1 Sprint:** 4 days (Thu Nov 26 – Sun Nov 29, 2026 -> **Launch & Upstream PR on Mon Nov 30, 2026**). **Phase 2:** Live human study on `tau2-bench` dual-control/RAG/entity domains + full paper.

---

## 1. Mission, North Star & Two-Command UX

### The Problem We Are Solving
In `tau-bench` and `tau2-bench` (`sierra-research/tau2-bench` v2.0), the `UserSimulator` is a single-pass, `T=0` instruction-following LLM agent. Recent 2026 studies and our baseline audit of 9,117 official `tau2` user turns expose two critical failures:
1. **Severe Sim-to-Real Gap:** On real human `tau-bench` trajectories (`TAU-USI`), humans score **`92.7` USI** while the best of 31 LLM simulators hits **`76.0`** (`GPT-4o` scores `31.5` on communication style; shipped `tau2` `gpt-4.1` runs average ~31 words/turn with `0.00%` lowercase starts and ~25–30% `"thank you"` rates). Naive persona prompting *degrades* USI (`70.9 -> 64.6`) and spikes task hallucinations because persona rules fight scenario instructions inside a single prompt.
2. **Cross-Model Benchmark Instability:** Swapping `--user-llm` shifts agent `pass^1` by **9–15 percentage points** (*Lost in Simulation*, ACL 2026), making evaluations non-comparable across labs using different model providers or embeddings.

### North-Star Success Criteria for Monday (Nov 30)
1. **Human Alignment:** Measurably close the gap toward real humans across all **6 canonical literature dimensions (`D1–D6`)** and **multi-embedding distributional distances** across **3 widely cited real-human datasets**, with **zero increase** in `tau2` `UserOnlyReviewer` critical/hallucination errors.
2. **Cross-Model & Cross-Embedding Invariance:** Any researcher plugging in *their* `--user-llm` and *their* embedding model gets **consistent, human-calibrated user behavior** (shrinking inter-LLM behavioral spread and agent `pass^1` variance).
3. **Official `sierra-research/tau2-bench` Acceptance Readiness:** 100% additive, zero changes to frozen `text-v1`/`voice-v2` SHA-256 manifests, `make test` + `make check-all` green, runnable by external validators in **two commands**:

```bash
# Command 1: Score any saved tau2 simulation JSON against the 3 human baselines
uv run tau2 user-fidelity data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json \
  --embedding-model text-embedding-3-small

# Command 2: Run tau2 with consistent, human-calibrated behavior on ANY user LLM & embedding
uv run tau2 run --domain telecom --benchmark none \
  --user calibrated_user_simulator \
  --user-llm gemini/gemini-2.5-flash \
  --agent-llm openai/gpt-4.1 --num-tasks 20
```

---

## 2. Fresh VM Bootstrap & Environment Setup

Run these exact steps on the VM to recreate the workspace cleanly:

```bash
# 1. Install uv (if not present) and clone official repo
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/sierra-research/tau2-bench.git
cd tau2-bench

# 2. Sync Python 3.12 environment (pinned by .python-version)
uv sync --extra dev --extra experiments
UV_FROZEN=1 uv run tau2 check-data
UV_FROZEN=1 uv run make test

# 3. Create working branch (per CONTRIBUTING.md naming convention)
git checkout -b feature/calibrated-user-simulator

# 4. Configure API keys (.env is gitignored; NEVER commit .env)
cp .env.example .env
# Populate OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, HF_TOKEN in .env
```

**Critical Repo Hygiene Rules (Enforced by Sierra CI):**
- Always prefix `uv run` with `UV_FROZEN=1` so `uv.lock` is never rewritten.
- Ruff formatting (`line-length = 88`, rules `E4, E7, E9, F, I`) is enforced by pre-commit. Run `UV_FROZEN=1 uv run make check-all` before every commit.
- **Never** edit `data/tau2/benchmarks/*.json`, `data/tau2/multilingual/*`, or `GUIDELINE_TEMPLATE_VERSION` in `src/tau2/user/guidelines.py`—released benchmarks pin SHA-256 digests of those files.

---

## 3. Three Widely Cited Real-Human Datasets & Strict License Boundaries

Store external datasets in an untracked directory (e.g., `data/external_human/`, gitignored) and ship only tiny, license-clean derived summary statistics / delexicalized anchors if needed.

| # | Dataset & Citation | Scale & Domains | Download on VM | Allowed Role & License Rule |
| :- | :--- | :--- | :--- | :--- |
| **1** | **`TAU-USI`** (`cmu-lti/tau-usi`)<br>*Zhou, Sun, Neubig, Wu, Sap et al., CMU LTI, COLM 2026 (arXiv:2603.11245)* | **495 real human-agent trajectories** across 165 exact `tau-bench` tasks (`50 airline` + `115 retail`, 3 humans/task) + 8-dim human quality surveys. | Accept auto-gate once at `https://huggingface.co/datasets/cmu-lti/tau-usi`, then:<br>`hf download cmu-lti/tau-usi --repo-type dataset --local-dir data/external_human/tau_usi` | **`CC-BY-NC-4.0` + NO LLM TRAINING.**<br>**STRICTLY HELD-OUT EVAL ONLY.** Never fine-tune, RL, distill, or extract prompts/anchors from `tau-usi`! |
| **2** | **`ABCD v1.1`** (`asappresearch/abcd`)<br>*Chen et al., ASAPP, NAACL 2021 (400+ citations)* | **10,042 pre-LLM human-human live chats** across 55 retail/account SOP workflows & 30 backend action types. | `mkdir -p data/external_human/abcd && curl -L https://github.com/asappresearch/abcd/raw/master/data/abcd_v1.1.json.gz \| gunzip > data/external_human/abcd/abcd_v1.1.json` | **Permissive (MIT).** Safe for behavioral anchor bank, C2ST discriminator training, calibration priors, and SOP workflow eval. |
| **3** | **`WildChat` / `RealUserSim`** (`Salesforce/RealUserSim`)<br>*Zhao et al., ICLR 2024 (1,000+ cit.); Zhu et al., Salesforce, COLM 2026 (arXiv:2605.20204)* | **600 curated organic human-LLM chats** (E-commerce, Travel, Tech/IT, Finance, Medical, Mixed) + **7,273 real human profiles**. | `hf download Salesforce/RealUserSim --repo-type dataset --local-dir data/external_human/realusersim` | **Permissive (`ODC-BY`, ungated).** Safe for calibration/profiles (keep the 600 `evaluation/test_sets/*.jsonl` conversations held out from any anchor/profile construction). |

**Zero-Cost Baseline Simulator Runs Already in Repo:**
`data/tau2/results/final/*.json` contains 24 official Sierra simulation files (`gpt-4.1`, `gpt-4.1-mini`, `claude-3-7-sonnet`, `o4-mini` across `airline`, `retail`, `telecom`, `telecom-workflow`). Use these immediately on Day 1 without spending a cent on API calls.

---

## 4. Exact `tau2-bench` Codebase Map (Where Everything Plugs In)

* `src/tau2/user/user_simulator_base.py` — Defines `HalfDuplexUser` (`generate_next_message(message, state) -> (UserMessage, state)`, `get_init_state`), `UserState`, and control tokens (`###STOP###`, `###TRANSFER###`, `###OUT-OF-SCOPE###`).
* `src/tau2/user/user_simulator.py` — Current `UserSimulator(LLMConfigMixin, HalfDuplexUser)`.
* `src/tau2/data_model/persona.py` — `PersonaConfig` (currently only implements `verbosity: STANDARD | MINIMAL`; extend non-breakingly with optional fields defaulted to `None` so existing behavior is 100% unchanged).
* `src/tau2/registry.py` (lines 288–295) — Register new user simulator via `registry.register_user(CalibratedUserSimulator, "calibrated_user_simulator")`.
* `src/tau2/runner/build.py` (lines 180–235) — `build_user(...)` resolves `user_name` from `registry.get_user_constructor(user_name)` and passes `tools`, `instructions=str(task.user_scenario)`, `llm`, `llm_args`, and `persona_config` (if subclass of `UserSimulator`).
* `src/tau2/evaluator/review_llm_judge_user_only.py` — `UserOnlyReviewer.review(...)` checks user trajectories for `hallucination`, `revealed_info_early`, `premature_termination`, `missed_required_action`, `critical_helped`, and `critical_hindered`. **Use this as our hard task-validity guardrail.**
* `src/tau2/metrics/` & `src/tau2/cli.py` — Add `src/tau2/metrics/user_fidelity.py` and wire `tau2 user-fidelity` CLI subcommand (following the exact pattern of `voice_interaction_metrics.py`).
* `src/experiments/user_fidelity/` — Self-contained research scripts, multi-model/multi-embedding sweep runners, plots, and reproducible README.

---

## 5. Canonical 6-Dimension + Multi-Embedding Evaluation Specification

Compute **both** the exact literature behavioral/calibration panel **and** pluggable multi-embedding geometry.

### 5.1 Six Canonical Literature Dimensions (`D1–D6`)
Strip control markers (`###STOP###`, `###TRANSFER###`, `###OUT-OF-SCOPE###`) before scoring user text turns. Compare simulator metric `M_m` against human reference `H_m` via Sorensen-Dice:
`Dice_m = (2 * min(M_m, H_m)) / (M_m + H_m) * 100`

1. **D1 — Communication Style & Mechanics** *(Giles 2007; `TAU-USI` D1; `RealUserSim` Style)*:
   * `wds_per_turn`, `short_turn_pct` (`<= 3` words), `ack_only_pct`, `verbosity_cv` (`std/mean` words across turns within a call), `polite_pct` (`please`/`thank`/`sorry`), `dash_pct` (`—`/`–`), `lowercase_start_pct`, `no_terminal_punct_pct`, `trigram_repeat_pct`, `identity_confusion_pct` (assistant phrases like `"how may I help"`).
2. **D2 — Information Disclosure & Pacing** *(Grice 1975; `TAU-USI` D2; `RealUserSim` Flow/Pacing)*:
   * `frontload_pct` (share of total user words spoken in first 2 user turns), `ids_per_turn` (high-entropy IDs/emails/codes/numbers per turn), `opener_words` (Turn 1 word count), `total_turns`.
3. **D3 — Clarification & Epistemic Stance** *(Clark 1991; `TAU-USI` D3; `RealUserSim` Competency)*:
   * Mutually exclusive question priority (`pushback -> clarification -> info_seeking`): `uncertainty_pct`, `certainty_pct`, `clarify_q_pct`, `info_q_pct`, plus **multi-question compliance ratio** (fraction of agent questions answered when agent asks `>= 2` questions in one turn).
4. **D4 — Error Reaction, Affect & Pushback** *(Skantze 2005; `TAU-USI` D4; `RealUserSim` Affect)*:
   * `emotion_pct`, `accusation_pct`, `pushback_pct`, `pivot_pct`—measured **both** globally (for exact `TAU-USI` parity) **and** causally conditioned on turns immediately following an agent tool error, failed lookup, or policy refusal.
5. **D5 — Dual-Control Action & Tool Coordination** *(Barres et al., `tau2-bench` 2025 — active on `telecom` / `intake`)*:
   * `user_tool_calls_per_task`, `multi_step_refusal_rate` (robotic *"one action at a time"* template rate), `tool_error_retry_rate`, and `observation_verbatim_overlap` (whether the user pastes raw tool return strings vs. natural human reporting).
6. **D6 — Outcome Calibration & Cross-Model Stability** *(Seshadri et al., ACL 2026; `TAU-USI` ECE)*:
   * **Expected Calibration Error (`ECE` down):** Group paired tasks into `B=5` difficulty bins (`[0, 0.2, 0.4, 0.6, 0.8, 1.0]`): `ECE = sum(|S_b|/N * |p_sim(b) - p_human(b)|)`.
   * **Cross-Model Behavioral Spread (`sigma_LLM` down):** StdDev of `D1–D5` vectors and agent `pass^1` across `M` distinct `--user-llm` models on the same tasks.

### 5.2 Pluggable Multi-Embedding Geometry (Model- & Embedding-Agnostic)
1. **Unified Embedding Backend (`EmbeddingProvider`):**
   * Supports any LiteLLM embedding string (`openai/text-embedding-3-small`, `openai/text-embedding-3-large`, `gemini/text-embedding-004`, `cohere/embed-english-v3.0`) **plus** local `sentence-transformers` fallback (e.g., `BAAI/bge-small-en-v1.5`, `Qwen/Qwen3-Embedding-0.6B`) so offline users and CI need zero paid API keys.
2. **Entity Delexicalization:**
   * Before embedding `(prev_agent_turn -> user_turn)` pairs and trajectory summaries, replace emails, phone numbers, alphanumeric IDs (`#W9502127`, `UM3OG5`), ZIP codes, dates, and dollar amounts with canonical tags (`<EMAIL>`, `<ID>`, `<ZIP>`, `<DATE>`, `<AMOUNT>`) so embeddings measure **conversational behavior**, never domain nouns.
3. **Relative Anchor Projection (Cross-Embedding Invariance):**
   * Construct a frozen, license-clean **Anchor Set** `A = {a_1, ..., a_K}` (`K = 128`: 64 real human turns + 64 default LLM-simulator turns sampled from `ABCD` + `RealUserSim` train split—**zero `tau-usi` data**).
   * For *any* user-chosen embedding model `E`, project each turn `x` to normalized cosine similarities `r_E(x) = [cos(E(x), E(a_1)), ..., cos(E(x), E(a_K))]`. This makes coordinates directly comparable across completely different embedding families!
4. **Distributional Metrics Reported in Embedding Space:**
   * **RBF-MMD & Frechet Distance** between simulated trajectories and each of the 3 human datasets (`TAU-USI`, `ABCD`, `RealUserSim`).
   * **5-Fold C2ST AUROC (`-> 0.50` = indistinguishable from human)** with feature/dimension attribution.
   * **Manifold Precision & Recall (`k`-NN, `k=5`):** *Precision* = realism of individual turns; *Recall* = coverage of human behavioral diversity (detecting LLM mode collapse).

---

## 6. Four-Day Sprint Plan (Thu Nov 26 -> Mon Nov 30 Launch)

### **Day 1 (Thursday, Nov 26): Unified Ruler & Baseline Cross-Model/Embedding Audit**
* **Tasks:**
  1. Bootstrap VM, verify `make test`, download `ABCD v1.1`, `Salesforce/RealUserSim`, and `cmu-lti/tau-usi`.
  2. Implement `src/tau2/metrics/user_fidelity.py` (`D1–D6` + delexicalizer + pluggable `EmbeddingProvider` + relative anchor projection + MMD / C2ST / Precision-Recall) and wire `tau2 user-fidelity` CLI.
  3. Run zero-cost baseline audit across all 24 shipped files in `data/tau2/results/final/*.json` (`gpt-4.1`, `gpt-4.1-mini`, `claude-3-7-sonnet`, `o4-mini`) + run default `user_simulator` across **3–4 distinct `--user-llm` models** on a 25-task stratified slice (`airline`, `retail`, `telecom`) scored with **3 distinct embedding models** (e.g., OpenAI, Gemini, local BGE/Qwen).
* **Day 1 Exit Gate:** Generated baseline table & plot ranking exact Sim-to-Human gaps (`D1–D6` + embedding MMD/C2ST) against `TAU-USI`, `ABCD`, and `RealUserSim`, plus measured baseline variance across `--user-llm` and `--embedding-model`.

### **Day 2 (Friday, Nov 27): Empirical Shootout of Model/Embedding-Agnostic Simulator Mechanisms**
* **Tasks:**
  1. Build candidate `HalfDuplexUser` implementations (all strictly calibrated on `ABCD` + `RealUserSim` profiles/anchors, **never touching `TAU-USI`**) and pit them head-to-head on a 30-task dev slice across 3 diverse `--user-llm` backbones:
     * **Candidate A — Stateful Behavioral Controller + Information-Isolated Realizer:** Separates turn-level state gating (progressive slot budget, bounded multi-question/tool-step load, causal post-error reaction, natural tool-output reporting) from surface realization so style/persona priors cannot leak unrevealed `UserScenario` slots or corrupt tool calls.
     * **Candidate B — Anchor-Embedded Best-of-`k` Selection:** Samples `k` diverse candidate responses/actions from `--user-llm`, filters out unprompted slot leaks, and selects the candidate maximizing human-anchor density (and matching target trajectory pacing) in whatever `--embedding-model` the user configured.
     * **Candidate C — Hybrid (State Gate + Anchor-Embedded Selection).**
  2. Audit every candidate with `UserOnlyReviewer` (`src/tau2/evaluator/review_llm_judge_user_only.py`) to verify **zero increase in hallucinations or `critical_helped` / `critical_hindered` errors**.
  3. **Open Pre-PR GitHub Issue on `sierra-research/tau2-bench`** (per `CONTRIBUTING.md` "Before You Start: Open an Issue") sharing the Day 1 diagnostic on Sierra's own `data/tau2/results/final` runs and proposing the non-breaking `calibrated_user_simulator` + `tau2 user-fidelity` interface.
* **Day 2 Exit Gate:** Winning `CalibratedUserSimulator` architecture selected strictly by paired data (**highest Human Alignment + lowest Cross-LLM/Cross-Embedding Variance + clean `UserOnlyReviewer` pass rate**).

### **Day 3 (Saturday, Nov 28): Full Multi-Dataset x Multi-Domain x Multi-Model x Multi-Embedding Matrix**
* **Tasks:**
  1. Register `calibrated_user_simulator` in `src/tau2/registry.py` and verify seamless `--user calibrated_user_simulator --benchmark none` execution across single-control and dual-control (`user_tools`) tasks.
  2. Execute the full validation matrix:
     * **Domains:** `airline` (50 tasks), `retail` (50–115 tasks), and `telecom` dual-control (50 tasks) + context-paired replay on `ABCD` & `RealUserSim` test splits.
     * **User LLMs (4 families):** e.g., `gpt-4.1-mini` / `gpt-4.1`, `claude-sonnet`, `gemini-2.5-flash`, and 1 open-weight model (e.g., `qwen3` / `llama` via OpenRouter/vLLM).
     * **Embeddings (3 families):** OpenAI, Gemini, and local HuggingFace (`bge-small-en-v1.5` / `Qwen3-Embedding`).
  3. Compute the three headline deliverables:
     * **Table 1 (Sim-to-Real Alignment):** `D1–D6`, `USI` (vs. `TAU-USI` 495 humans), `C2ST AUROC`, `MMD`, and `Precision/Recall` against `TAU-USI`, `ABCD`, and `RealUserSim`.
     * **Table 2 (Invariance):** Reduction in cross-LLM behavioral variance and agent `pass^1` spread across the 4 user LLMs, plus Spearman rank correlation across the 3 embedding models.
     * **Table 3 (Downstream Benchmark Signal & Grounding):** `UserOnlyReviewer` validity check + agent rank-order comparison showing how over-verbose checklist agents vs. interactive agents shift under human-calibrated users.
* **Day 3 Exit Gate:** All JSON results, reproducible summary tables, and figures saved and verified.

### **Day 4 (Sunday, Nov 29 -> Ship Monday Morning, Nov 30): Packaging, CI & Validator Outreach**
* **Tasks:**
  1. Write comprehensive offline unit tests (`tests/test_user_fidelity.py`, `tests/test_calibrated_user.py` using mocked LLM/embedding calls so `UV_FROZEN=1 uv run make test` passes in seconds with zero API keys).
  2. Run `UV_FROZEN=1 uv run make check-all` and verify `git status` leaves all frozen manifests, `uv.lock`, and legacy user guidelines untouched (remember to remove `PROJECT_PLAN.md` or move to `src/experiments/user_fidelity/` before opening upstream PR).
  3. Write concise docs (`docs/user-fidelity.md` + `src/experiments/user_fidelity/README.md`) featuring the **2-command quickstart**.
  4. **Monday Morning:** Open the clean Pull Request on `sierra-research/tau2-bench` (referencing our Issue and following the exact PR template in `CONTRIBUTING.md` lines 221–245) and send personalized 2-command test invites to our external validators.

---

## 7. Validator & Maintainer Outreach List (Monday Launch)

Send each contact a 4-sentence note with **(1)** one concrete finding directly tied to their work, **(2)** the PR link, and **(3)** the exact 2 commands to test with their own model/embedding in <3 minutes:

| Group | Contacts | Angle / Why They Care Immediately |
| :--- | :--- | :--- |
| **1. Sierra `tau2-bench` Maintainers** | **Soham Ray** (`soham@sierra.ai` — active PR merger on `tau2-bench` 2.0) & **Victor Barres** (co-lead, `tau2-bench` / `tau-Voice` / `tau-Entity`) | Non-breaking, zero-manifest-drift `--user` plugin + offline/embedding `tau2 user-fidelity` command (modeled directly on `tau2 submit interaction-metrics`) that stabilizes `--user-llm` variance across text & dual-control `telecom`. |
| **2. CMU LTI (`TAU-USI` Authors)** | **Xuhui Zhou** (`xuhuiz@andrew.cmu.edu`) & **Weiwei Sun** (`weiweis@andrew.cmu.edu`) | Brings native `TAU-USI` evaluation + multi-embedding calibration directly into `tau2-bench` 2.0, breaking past the `76.0` USI ceiling on held-out `tau-usi` and extending to dual-control user tools. |
| **3. UCI & Salesforce (`Lost in Simulation` / `RealUserSim`)** | **Preethi Seshadri** (UCI, ACL 2026) & **Ming Zhu / Juntao Tan** (Salesforce AI Research) | Directly resolves Seshadri et al.'s 9pp cross-simulator variance finding and Zhu et al.'s persona-vs-task-logic interference finding across multiple LLMs & embeddings. |
| **4. Merged External `tau2` Contributor** | **Alejandro Cuadron** (UCSB — *SABER*, merged & cited in `tau2-bench` `README.md`) | Fast peer sanity-check on PR structure, maintainer review expectations, and action/mutating-step interaction under calibrated users. |

---

## 8. Phase 2 Roadmap (Post-Monday Iteration -> Full Paper)

Once Monday's PR is live and gathering feedback from the validators above:
1. **Incorporate Maintainer & Validator Feedback:** Fold edge cases across additional model families, open-weight engines, and `banking_knowledge` / `intake` / `tau-i18n` multilingual packs.
2. **Phase 2 Live Human Study on `tau2-bench`:** Collect the **first-ever real human trajectories on `tau2-bench`'s dual-control (`telecom`), RAG (`banking_knowledge`), and entity-capture (`intake`) domains** (where `TAU-USI` has zero coverage).
3. **Out-of-Domain Sim-to-Real Validation & Paper Submission:** Prove without retuning that the calibrated simulator built in Phase 1 predicts real human behavior, difficulty calibration (`ECE`), and agent rankings on the brand-new Phase 2 human dual-control dataset.
