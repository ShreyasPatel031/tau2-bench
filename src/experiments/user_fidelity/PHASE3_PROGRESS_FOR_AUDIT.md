# Phase 3 progress for audit (interim, before Checkpoint 2)

Written 1 Dec 2026, 05:55 UTC. Branch `feature/calibrated-user-simulator`.
Spec being executed: `CHECKPOINT1_AUDIT_AND_PHASE3_SPEC.md`, Steps 3.0, 3.1,
3.2. This is an interim note; `CHECKPOINT2_REPORT.md` will replace it when the
evaluation finishes. Nothing here is a final Gate 3 number.

## 0. Update, 1 Dec 2026, 08:10 UTC (supersedes sections 1, 5 and 8 where they differ)

### Results now in hand

Locked rulers, Qwen3.8-27B as the user. Detector numbers are accuracy at
telling the simulator's reply from the human's; lower is better, floor is
human vs human.

| Ruler | Measure | Human floor | Base Qwen | SFT-only (3,188 rows) | SFT + 2 DPO rounds |
|---|---|---|---|---|---|
| TAU-USI eval (1,050 contexts, zero-shot) | text detector | 0.567 | 0.853 | 0.764 [0.735, 0.791] | 0.933 [0.916, 0.948] |
| | embedding detector | 0.614 | 0.765 | 0.654 [0.621, 0.684] | 0.766 |
| | behavior distance (cond. TV) | 0.112 | 0.088 | 0.199 | 0.273 |
| | fair RoBERTa (trained on 4,288 ABCD-train pairs of this arm) | 0.432 | | 0.665 [0.633, 0.694] | running |
| ABCD held-out (600 contexts) | text detector | 0.541 | 0.905 | 0.771 [0.718, 0.820] | running |
| | embedding detector | 0.503 | 0.866 | 0.624 [0.568, 0.684] | running |
| | behavior distance | 0.147 | 0.277 | 0.149 | running |
| | fair RoBERTa | 0.476 | | 0.805 [0.756, 0.850] | running |

Rollouts, Gemini 2.5 Flash agent:

| Measure | Base Qwen | SFT-only (3,188 rows) |
|---|---|---|
| 164 airline + retail tasks, Pass^1 | 0.591 [0.512, 0.665] | 0.335 [0.262, 0.409] (airline 0.44, retail 0.289) |
| 45-task gate, Pass^1 | 0.533 (0.733 / 0.667 / 0.200) | running |

Reading:

- **SFT-only improves wording** on both rulers (TAU-USI text detector 0.853 to
  0.764; embedding detector 0.654 against a floor of 0.614) but no detector is
  at the floor, and the fair RoBERTa still separates it (0.665 TAU-USI, 0.805
  ABCD).
- **SFT-only makes TAU-USI behavior worse** (0.088 to 0.199) and ABCD behavior
  right (0.277 to 0.149, floor 0.147): it learned ABCD customers' act mix.
- **SFT-only cuts task success from 0.591 to 0.335.** This is the largest
  negative result of the phase. The model is too terse (47% of sampled replies
  are 2 words or fewer, against 31% of human turns in the same contexts), and a
  user who says too little fails tasks.
- **DPO is a clear regression** on every measure and is dropped. Mean words per
  sampled reply: 4.7 after SFT, 10.7 after round 1, 2.9 after round 2 (human
  about 6.7); train-only detector AUC 0.69, 0.83, 0.90. Cause (found by the
  auditor, confirmed): the preference margin summed token log-probabilities
  without length normalization.
- The fair RoBERTa's human-vs-human score on TAU-USI is 0.432, below chance.
  This is an unexplained ordering bias in that detector and should be treated
  as a defect of the measurement until understood.

### Two defects found by the auditor and confirmed

1. **Missing fast kernels.** The training log shows Qwen's Gated-DeltaNet
   layers running on a reference fallback because `flash-linear-attention` and
   `causal_conv1d` were not installed. I had uninstalled the former during
   Gate 2 after a compile failure instead of installing the build headers.
   Measured on the same A100: 0.32 SFT rows/s without it, 0.57 with it (1.8x,
   not the predicted 5 to 10x). `causal_conv1d` still fails to build
   (`failed-wheel-build-for-install`), so one fallback remains. All Qwen
   timings before this point, including Gate 2's 1.4 contexts/min, were taken
   on the fallback.
2. **Early-stop bias in the SFT loss.** With one row per step, the per-row mean
   loss gave the end-of-turn token of a 1-word reply about ten times the weight
   it has in a 15-word reply. Fixed with a token-weighted loss
   (`--token-weighted`, commit `7870622`).

### What is running (three A100s; one was deleted when its work finished)

| VM | Region | Work | State at 08:08 |
|---|---|---|---|
| usersim-p3-gpu | us-east1-b | DPO arm rulers and fair RoBERTa, for the record | TAU-USI scored; ABCD running; deleted when done |
| usersim-p3-c | us-west3-b | SFT-only rollouts | 164 tasks done; 45-task gate running; deleted when done |
| usersim-p3-d | us-west3-b | Full-size SFT: all 15,000 rows, token-weighted loss, fast attention kernel, telecom rows with an 8-tool list so they fit in memory | restarted 08:02; about 7.5 h at 0.55 rows/s |

GPU supply: the project has quota only for 40 GB A100s (16 per region, every
region; none for 80 GB A100 or H100). Subnets were added in us-west3, us-west4,
europe-west4, asia-southeast1, us-east4, us-east5 and us-south1; us-west3-b and
us-east1-b had stock.

### Operational errors in this phase (mine)

- Restarted two new VMs several times while they were still installing
  software, which truncated the Python interpreter on one and package metadata
  on the other; both had to be deleted and recreated.
- A log filter hid the error when rollouts died instantly (the truncated
  interpreter); rollouts now write a full log.
- The trainer's out-of-memory guard missed errors raised by the kernel
  library; the first full-size SFT attempt crashed after 80 rows.
- Described the 40 GB A100 as the cause of slow training when the cause was
  the missing kernels.

### Still to do before Checkpoint 2

SFT-only 45-task gate; bijective outcome alignment, trajectory classifier and
USI_5 on the new rollouts; DPO ABCD ruler and fair RoBERTa; `hidden_eval`
submission; evaluation of the full-size token-weighted SFT when it finishes
(rulers, rollouts, fair RoBERTa); `CHECKPOINT2_REPORT.md`.

## 1. Status by step

| Step | State |
|---|---|
| 3.0 join fix, regenerated outcome tables, USI upgrade | Done, committed (`54eda6c`, `35b436c`) |
| 3.1 single-pass preset, training data, trainer | Done, committed |
| 3.1 LoRA SFT | Done (reduced size, see section 4) |
| 3.1 DPO round 1 | Done |
| 3.1 DPO round 2 | Done at 05:50 UTC; final-model detector check running |
| 3.2 base Qwen evaluation | Done (second GPU) |
| 3.2 SFT-only arm evaluation | Running on the second GPU |
| 3.2 SFT + DPO arm evaluation | Starts on the first GPU after the detector check |
| 3.2 hidden_eval submission, bijective trajectory / USI / outcome scoring of new rollouts | Not started |
| Checkpoint 2 report | Not started |

## 2. Step 3.0 results

- **Join bug confirmed and fixed.** `run_outcome_alignment.py` and
  `run_disc_trajectory.py` joined TAU-USI to tau2 on the raw task number. Only
  96 of 164 tasks share a number (1 of 50 airline, 95 of 114 retail). Both now
  use `tau_usi_join.py`, which asserts `same_numeric_id_count == 1` on airline
  and `min_jaccard >= 0.25` (measured 0.264 airline, 0.319 retail).
- **Regenerated outcome alignment** (`results/outcomes/`). Correlation of
  per-task pass with the human pass rate, stock vs calibrated (`full`) user;
  human leave-one-out ceiling 0.474:

| Agent | r all, stock | r all, full | r airline, stock | r airline, full | Agree with human majority, stock | full |
|---|---|---|---|---|---|---|
| Claude Sonnet 4.6 | 0.24 | 0.26 | 0.23 | 0.33 | 0.69 | 0.69 |
| Claude Haiku 4.5 | 0.17 | 0.24 | 0.22 | 0.39 | 0.62 | 0.64 |
| DeepSeek V4.1 Flash | 0.26 | 0.27 | 0.35 | 0.39 | 0.70 | 0.67 |
| Gemini 2.5 Pro | 0.32 | 0.26 | 0.30 | 0.45 | 0.67 | 0.62 |
| Gemini 2.5 Flash | 0.16 | 0.22 | 0.29 | 0.31 | 0.60 | 0.57 |

  The airline figures reproduce the reviewer's. Airline: 5 of 5 agents improve.
  All 164 tasks: 4 of 5 improve in correlation; agreement with the human
  majority improves for 1, is unchanged for 1 and falls for 3. The 95% interval
  on r is about +/-0.15 at one trial per task, so no single difference is
  significant. The earlier "calibrated is worse" conclusion is withdrawn; a
  "calibrated is better" conclusion is not yet established either.
- **2x2 on the Gemini Flash agent** (style-only 164-task rollout added):
  r = 0.16 stock, 0.16 style, 0.17 ledger, 0.22 full.
- **USI** (`run_usi_paper_layout.py`): NRC emotion lexicon (anger, disgust,
  fear, sadness; our choice of categories, the paper does not say), wider pivot
  list, and (1-ECE)*100 with the bijective join. Human batch against batch:
  USI_5 90.6, ECE 0.085 (paper reports 0.081). Stock 60.5, ledger 75.3,
  full 78.1. LIWC2015 is proprietary and not used.
- **Trajectory classifier** regenerated; essentially unchanged (stock 0.915,
  full 0.828, floor 0.50).

## 3. A Gate 2 result that was wrong

Qwen3.8 writes tool calls as `<tool_call><function=name>...</function></tool_call>`.
The model server parsed only the JSON form, so in the Gate 2 Qwen 45-task gate
the simulated user's telecom tool calls were never executed. The Gate 2 Qwen
telecom numbers (stock 0.214, full 0.25) are invalid. Airline and retail were
unaffected (users have no tools there). The server now parses both forms
(`99b7f67`). Rerun with the fix, base Qwen: telecom 0.20 with 5.7 user tool
calls per task (previously 0), overall 45-task Pass^1 0.533.

## 4. Step 3.1: what was actually trained

Hardware available: one 40 GB A100 for training (us-east1-b), one more for
evaluation. No 80 GB A100 or H100 quota; A100s were out of stock in
us-central1 and us-west1. Measured SFT speed is 0.31 examples/s with 4-bit
QLoRA and gradient checkpointing (required to fit), so the spec's sizes were
not reachable in the time available.

| Item | Spec | Actual |
|---|---|---|
| SFT examples | 15,000, 1 epoch | 3,188 (first 3,188 of the shuffled 15,000-example file), 2.9 h |
| SFT loss | | 1.90 at 450 examples, 1.56 at 1,400, 1.56 at 3,188 |
| LoRA | r=16, alpha=32, all linear projections | as specified (12 module types, 116.7M trainable parameters) |
| DPO round 1 | 5,000 contexts, k=3 | 1,000 contexts, k=3, 760 pairs after the entity filter |
| DPO round 2 | 4,000 contexts, k=3 | 864 contexts, k=3, 758 pairs |
| DPO beta / lr | 0.15 / 2e-5 | as specified |
| Train-only detector | pair_text + RoBERTa on ABCD train | TF-IDF + RoBERTa, single-reply, cross-fitted by conversation, ABCD train only |

Training data (`build_lora_sft_data.py`, summary in
`results/lora/sft_data_summary.json`): 13,500 ABCD-train turns, 740 final turns
with `###STOP###`, 60 hand-off turns with `###TRANSFER###`, 700 telecom
tool-call / tool-report turns built from the tau2 telecom user-tool schemas and
real tool outputs. No TAU-USI, MultiWOZ, Taskmaster or tau2 task scenarios.
ABCD conversations in the bank's held-out split are excluded. Loss is computed
on the customer turn only; thinking mode is disabled.

Stage-A sanity gate: 200 ABCD dev turns, 0% empty replies; stop token emitted
on closing turns. The 9-task tau2 smoke test in the spec was not run
separately; the full 45-task gate for the SFT arm (running) covers it.

## 5. Finding that changed the plan: DPO round 1 increased detectability

The same train-only detector, cross-fitted, on fresh samples from each model:

| Model sampled | Contexts | TF-IDF AUC | RoBERTa AUC |
|---|---|---|---|
| after SFT | 1,000 | 0.689 | 0.630 |
| after DPO round 1 | 864 | 0.830 | 0.764 |
| after DPO round 2 (600 unused contexts) | | running | running |

DPO training itself behaved as designed (round 1 loss 0.69 to 0.55, margin
positive on 83% of pairs; round 2 loss fell to about 0.18). The model learned
to rank the human reply above its own sampled candidate, but its fresh samples
became easier to detect. Caveats: single-reply detector, training contexts,
different context sets for the two rows.

Consequence: the SFT-only adapter is evaluated in full as its own arm, so
Checkpoint 2 can compare base Qwen, SFT-only and SFT + DPO on the locked rulers.

## 6. Base Qwen results in hand (single call per turn, tool-call fix in place)

| Measure | Base Qwen3.8-27B |
|---|---|
| ABCD held-out (600 contexts) text detector | 0.905 [0.866, 0.941]; floor 0.541 |
| ABCD held-out embedding detector | 0.866; floor 0.503 |
| TAU-USI eval text detector (from Gate 2, same settings) | 0.853; floor 0.567 |
| 164 airline + retail tasks, Gemini 2.5 Flash agent, Pass^1 | 0.591 [0.512, 0.665] |
| 45-task gate Pass^1 | 0.533 (airline 0.733, retail 0.667, telecom 0.200) |

## 7. Deviations from the spec so far

1. Training sizes reduced as in section 4.
2. Train-only detector is single-reply rather than pairwise.
3. SFT-only added as an evaluated arm (section 5).
4. Fair RoBERTa will be trained on up to 5,000 ABCD-train contexts that no
   training stage used (rows 1,001+ of each DPO context file).
5. `preset="lora"` masks lookup identifiers only inside the scenario's
   "Known info" section; scenarios without that section are left unchanged.

## 8. Not yet done

Locked-ruler scores for the fine-tuned arms; fair RoBERTa; rollouts for the
fine-tuned arms; bijective trajectory, USI_5 and outcome alignment on the new
rollouts; `hidden_eval` submission; optional Gemini-ledger plus LoRA-rewrite
hybrid; `CHECKPOINT2_REPORT.md`. The multi-trial 278 x 6 matrix and the matched
OpenAI agent run are out of scope until after Checkpoint 2.
