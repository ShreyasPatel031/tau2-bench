# Human-indistinguishable user simulation: status, what was tried, where it's stuck

> **Next-phase execution plan & code audit (2026-11-29): see [PUBLICATION_ROADMAP_AND_AUDIT.md](PUBLICATION_ROADMAP_AND_AUDIT.md)** for the root-cause diagnosis of `v7`/`REWRITE_V6`, `Steerer`, and `CalibratedUserSimulator`, plus the `tau2-bench`-first Phases 0–4 roadmap and Checkpoint 1 gate.

Written 2026-11-29 for whoever picks this up next. The repo is
`ShreyasPatel031/tau2-bench`, branch `feature/calibrated-user-simulator`.
Everything referenced below is committed there or in
`gs://usersim-trace-store-347838016394/tau2_calibrated_user/` (GCP project
`project-amer-scs-sandbox`, number 347838016394).

## 1. Goal (north star)

A classifier should not be able to tell a simulated tau-bench customer from a
real one. The target is the **human-vs-human floor** (two real replies to
similar moments), not just 50%. It has to hold for **one closed model**
(Gemini 2.5 Flash) and **one open model** (Qwen3.8-27B). The order is fixed:
non-invasive (prompt and code) first, closed model first, replicate on open,
fine-tune last. The aim is something a tau-bench user can adopt easily.

## 2. Bottom line

| Where we are, pairwise text classifier (strongest detector) | Floor | Stock simulator | Best so far |
|---|---|---|---|
| Gemini, ABCD held-out | 53% | 86–92% | **65%** (v7q) |
| Gemini, TAU-USI eval half | 56% | 90% | **73%** (v7) |
| Qwen3.8-27B, ABCD held-out | 53% | 88% | **80%** (activation steering) |
| Qwen3.8-27B, TAU-USI eval half (5-fold CV) | 56% | 84% | **81%** (steering) |

- The **embedding classifier** and the **few-shot Claude judge** are at or near
  their floors for the best Gemini versions. They are no longer
  discriminative; the text classifier and blind humans are.
- The project owner's **blind test** on Gemini v6: 13/20 (65%), close to the
  text classifier. On v1/v2, 1/10 with labels flipped (they could see the
  difference but assumed "terse = AI").
- The **fine-tuned RoBERTa** detector fell to chance on v5/v6, but only because
  it had about 480 training pairs. That's not evidence of indistinguishability.

**Where it's stuck:** on both models the remaining gap is **what the
simulated user chooses to say** (cooperativeness, specificity, knowledge),
not how it types. Prompt-level style and behavior fixes have plateaued at
about 65–75% on the text classifier. Each new prompt rule trades one tell for
another (see 5.3). Steering the open model helped modestly and transferred
to TAU-USI, but held-out gains were much smaller than the tuning sweep
suggested.

## 3. Data and evaluation protocol (keep this fixed)

- **ABCD v1.1** (MIT): 596 contexts (agent turn → real customer reply) from
  test/dev, split by `md5(context_id) % 2` into `tune` (304) and `heldout`
  (292). ABCD `train` (52k turns) is the only text bank the pipelines use, as
  style donors and to build steering vectors.
- **TAU-USI** (`cmu-lti/tau-usi`; CC-BY-NC, **no LLM training**, research
  only): 495 real people on 165 tau-bench airline/retail tasks. 1,970 contexts,
  split **by task index** (all 3 people per task in one half): `calib` 920 /
  `eval` 1,050. Used only for evaluation, plus **aggregate** calibration on
  the calib half (histograms and behavior counts). No TAU-USI text is in any
  prompt, bank, vector or commit; TAU-USI-derived text files are gitignored.
- **RealUserSim** (open-ended assistant chats): out of scope; every version
  is still very detectable there (text classifier about 0.88).
- **Detectors** (all pairwise: both replies to the same agent turn):
  1. TF-IDF char 1–4 + word 1–2 + 13 style features, logistic regression
     (`run_detectors_v2.py`). Strongest.
  2. Embedding difference (gemini text-embedding-004), logistic regression.
  3. Claude Sonnet 4.5 judge with 40 labeled examples first (fixed by
     prefilling its answer; zero-shot it was fooled by its own prior).
  4. RoBERTa-base fine-tuned, 5-fold (`gpu/train_detectors.py`).
  5. Hidden third classifier, being built independently. Interface: a GCS
     drop box returning aggregates only (`HIDDEN_CLASSIFIER_HANDOFF.md`). Not
     yet called.
- **Always report the floor.** Pairwise detectors are trained on tune/calib
  and tested on heldout/eval, except the Qwen TAU-USI numbers (5-fold CV
  inside the eval half, because Qwen wasn't run on calib).
- **Meaning check:** a Claude/Gemini judge confirms the humanized reply still
  does the same job as the draft and changes no facts (v5: 88% clean). For
  Qwen, a wrong- or invented-fact rate against the scenario.

## 4. What was tried, with results

### 4.1 Understanding the gap (before optimizing)
- **Hand-built features (113):** many differ, but they explain none of the
  embedding gap (R² < 0). Dropped as the main tool.
- **Paired embedding analysis** (`run_paired_differences.py`): the context
  explains 84–88% of raw variance, so dataset-level MMD/Fréchet metrics are
  close to useless. In paired form there is a consistent direction (effect
  size 0.7–1.3, 80–88% of contexts), but 65–69% of the gap depends on context
  and is shared by every LLM family. Family-specific differences are under 1%.
- **Propose, merge, verify** (`run_difference_interpretation.py`, after
  Zhong et al. 2022): 12 of 20 LLM-proposed differences survived blind
  testing. Simulators are wordier, polished, polite, more specific, invent
  details, push the conversation on and narrate. Humans are terse, messy,
  vague and stop.
- **KS leaderboard + tree classifier** (`diagnostics/ks_leaderboard.py`): the
  stock simulator differs on 12+ style metrics (largest KS D = 0.61). v6 has
  none significant after Bonferroni (largest D 0.14). The style distribution
  is matched; the detector is reading content.

### 4.2 Closed model (Gemini 2.5 Flash), prompt and code only
Harness: `run_indistinguishability.py`. Each version builds on the last.

| Ver. | What it adds | ABCD held-out: text / emb / judge | Notes |
|---|---|---|---|
| v0 | stock tau2 user prompt | 0.86 / 0.80 / 0.79 (zero-shot) | |
| v1 | scenario-blind rewrite with style rules | 0.81 / 0.65 / 0.37 | overshoots; everyone gets terse |
| v2 | rewrite in the style of one retrieved real ABCD customer ("donor") | 0.68 / 0.62 | the biggest single win |
| v3 | deterministic copy of donor capitalization and punctuation | 0.66 / 0.60 | meaning kept only 71% |
| v4 | edit the donor's own message minimally | 0.58 / 0.59 | meaning kept 63%; dropped |
| v5 | v3 + meaning check with retries, fallback to the safe rewrite | 0.65 / 0.56 / 0.51 | meaning kept 88% |
| v6 | v5 + length gate + opener/question rules | 0.64–0.69 / 0.57 / 0.48–0.54 | current production candidate |
| v7 | sample a **behavior** per turn from human counts (by agent turn type), then v6 | 0.68 / 0.55 / 0.49 | small gain |
| v7q | v7 + a draft question must stay a question | **0.65** / 0.59 / 0.49 | over-asks on TAU-USI (19% vs 11%) |

TAU-USI eval half (text / emb / judge): floor 0.56/0.59/0.54; v0
0.90/0.81/0.75; v6 0.76/0.66/0.52; v6 + aggregate calibration (donors
reweighted to the TAU-USI histogram) 0.75/0.65/0.52, no gain; v7
0.73/0.66/0.55; v7q 0.75/0.63/0.58.

What the text classifier keys on for the best versions
(`diagnostics/explain_pair_text.py`):
- **ABCD:** curt bare "no/ok/yes" where a person softens; too few capitals
  overall; too few questions; generic phrasing ("question about my order")
  where people are specific or warm.
- **TAU-USI:** **excessive cooperation and knowledge.** The simulator gives
  IDs, payment methods and items in one go; people say "I do not recall",
  "Hello???", answer partly, and write longer comma-separated sentences. This
  matches the TAU-USI paper's own main finding.

Human behavior counts (aggregate, `results/v7_behavior/behavior_counts.json`):
TAU-USI users give partial or unknown answers in 12% of replies (ABCD 2%) and
push back in 9% (ABCD 4%).

### 4.3 Open model (Qwen3.8-27B, 4-bit, one A100 40 GB)
Contrastive activation addition (`gpu/steer_qwen.py`): per-layer mean residual
activation over reply tokens for (prompt + human reply) minus (prompt + Qwen's
own reply), on 1,495 ABCD train contexts. At generation, add
alpha × residual norm × unit vector at one layer.

- **Sweep on ABCD tune** (150 contexts, 19 settings): best was layer 16
  (of 64), alpha 0.2, text 0.82 → 0.61, emb 0.68 → 0.55, wrong facts 3.5% →
  5–7%. Alpha 0.3 breaks generation everywhere (up to 13% empty). Steering two
  layers was worse.
- **Held-out, the same setting:**

  | | Text | Emb | Judge | Wrong facts |
  |---|---|---|---|---|
  | ABCD held-out, stock | 0.88 | 0.82 | 0.69 | 3.9% |
  | ABCD held-out, steered | **0.80** | **0.76** | **0.49** | 3.0% |
  | TAU-USI eval (CV), stock | 0.84 | 0.75 | — | 10.0% |
  | TAU-USI eval (CV), steered | **0.81** | **0.68** | — | 7.4% |

  It transfers to TAU-USI with no TAU-USI data in the vector, but the 0.61
  from the sweep was selection optimism (best of 19 settings on 150 noisy
  pairs).

## 5. Where it's stuck, and why

1. **Remaining tells are content and behavior, not style.** Style matching
   (length, caps, punctuation, politeness) is essentially done; KS shows no
   significant style metric left. What gives v6/v7 away is that the simulator
   is still an over-competent, over-cooperative customer.
2. **The behavior sampler (v7) only moved the needle slightly.** Likely
   causes:
   - The draft LLM complies with the sampled behavior only loosely. Compliance
     wasn't measured; it should be (relabel the drafts with the same labeler).
   - The style rewrite runs afterwards and partly undoes the behavior: it
     compresses, drops questions, and its meaning check is relative to the
     draft.
   - The labels are coarse (8 behaviors × 8 turn types).
3. **Prompt rules trade one tell for another.** Forcing questions to stay
   questions (v7q) fixed under-asking on ABCD and caused over-asking on
   TAU-USI. A non-learned pipeline can't hit several conditional rates at
   once.
4. **Small test sets.** About 275 ABCD held-out pairs gives roughly ±5 points
   (95% CI) on accuracy, so many version differences above are within noise.
   Selecting among many settings on 150 tune pairs overfits (see 4.3).
5. **The detectors are cheap and lexical.** The strongest discriminator is
   TF-IDF. RoBERTa needs more data (3–5k pairs) to be a real test. The hidden
   classifier hasn't been called yet.
6. **Generation is single-turn.** Every number above comes from single-turn
   counterfactuals: the real conversation history plus one simulated reply.
   Nothing has been run as a full multi-turn tau2 conversation with the new
   pipelines, and pass rates and task validity (`UserOnlyReviewer`) haven't
   been re-checked. Behaviors like "don't know" can change task outcomes.

## 6. Suggested next experiments (most promising first)

1. **Behavior-conditioned steering on Qwen.** Build one vector per behavior
   (e.g. partial_or_unknown vs answer_exact, terse_ack vs answer_exact) from
   ABCD train labels, and pick the vector per turn with v7's sampler. This
   attacks the cooperativeness gap inside the model instead of with rules.
   Pick layer and alpha on all 307 tune contexts with 2–3 samples each.
2. **Steering + style rewrite** on Qwen, with Qwen as the rewriter (fully
   open). On Gemini the rewrite alone took text 0.86 → 0.65.
3. **Measure and fix behavior compliance** in v7: relabel drafts, report
   sampled-vs-realized confusion, and make the meaning check behavior-aware.
4. **Learned approaches, if prompt and steering plateau** (the planned last
   step):
   - Fine-tune or DPO an open model on ABCD human replies (MIT).
   - Or best-of-k with the pairwise detector as a reranker. Careful: that
     optimizes against our own detector, so the hidden classifier must be the
     judge.
5. **Stronger and bigger evaluation:**
   - RoBERTa or DeBERTa on 3–5k pairs.
   - Submit v6, v7q and steered Qwen to the hidden classifier.
   - A bigger blind human test (the click-through page below).
   - Bootstrap confidence intervals on every comparison.
6. **Wire the best pipeline into tau2** (`calibrated_user_simulator` still
   uses the old v1-style realizer). Use one style donor per conversation, not
   per turn. Run multi-turn on a tau2 slice and check pass rate and
   `UserOnlyReviewer` validity.

## 7. How to run things

Setup: `cd tau2-bench && UV_FROZEN=1 uv sync --extra dev --extra experiments`.

Credentials: the container's service account
`usersim-cloud-agent@project-amer-scs-sandbox` (Vertex Gemini, Claude on
Vertex, Llama MaaS, GCS). Inside this cloud environment, decode
`GOOGLE_APPLICATION_CREDENTIALS_B64` to a file and `gcloud auth
activate-service-account`.

Data: `gsutil -m cp -r
gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/{abcd,realusersim,tau_usi}
<dir>/` and `.../exhaustive_dataset_v1/` for the 1,000 paired contexts.

| Script (in `src/experiments/user_fidelity/`) | What it does |
|---|---|
| `run_indistinguishability.py --variants v0 v1 v2 v3 v5 v6 humanfloor` | Gemini generation for ABCD/RUS + text/emb/judge scores |
| `run_detectors_v2.py --data-dir detdata --variants ...` | pairwise text/emb + few-shot judge on exported pairs |
| `run_tau_usi_eval.py --human-dir ...` | TAU-USI v0/v6/v6cal + floor |
| `run_v7_behavior.py --human-dir ...` | behavior counts, v7, v7q on ABCD and TAU-USI |
| `diagnostics/explain_pair_text.py <dir> <variant>` | what the text detector keys on |
| `diagnostics/ks_leaderboard.py`, `classifier_features.py`, `faithfulness_claude.py` | distribution / feature / meaning checks |
| `gpu/train_detectors.py` | RoBERTa detector (GPU) |
| `gpu/build_steer_inputs.py`, `gpu/steer_qwen.py`, `gpu/steer_runner.sh`, `gpu/steer_jobs.json` | Qwen steering. The runner is a VM startup script that polls `gs://.../steer/jobs.json`, because there is no SSH from the cloud container |
| `score_steering.py`, `score_qwen_final.py` | score steering sweeps / final held-out |
| `run_paired_differences.py`, `run_difference_interpretation.py` | gap analysis (section 4.1) |

GPU VMs (both **stopped**; disks kept, billed lightly):
- `usersim-steer-a100`: A100 40 GB, us-central1-b; has Qwen3.8-27B cached in
  `/opt/hf`.
- `usersim-detector-gpu`: T4, us-central1-a.

L4s were stocked out across us-central1. Model Garden deploys fail because the
**Cloud Quotas API is disabled** on the project.

Gotchas learned the hard way:
- The Deep Learning VM image's torchaudio breaks transformers: delete it.
- jinja2 3.0 on the image breaks chat templates: upgrade, then re-exec the
  process.
- DeBERTa-v3 gave NaN even in fp32; RoBERTa worked.
- TAU-USI prompts are long: batch size 8 on the A100.
- Gemini via the OpenAI-compatible endpoint needs
  `extra_body.google.thinking_config.thinking_budget=0`, or replies come back
  empty.
- Claude judges need a prefilled answer, or they reason past `max_tokens`.

## 8. Artifacts

- Blind click-through test (owner's guesses saved in its database):
  https://claude.ai/artifact/Cec5m6pDKcRmoim3ZdWZkS
- Hidden-classifier protocol: `HIDDEN_CLASSIFIER_HANDOFF.md`, GCS
  `hidden_eval/`.
- Older context: `HANDOFF.md` (tau2 user-fidelity CLI, the 278-task sweep,
  the earlier embedding discovery) and `PROJECT_PLAN.md`.

Spend in this phase: roughly $110 of Vertex calls plus about 6 GPU-hours.
