# Checkpoint 4 report: single-call user cloned from TAU-USI participants

4 December 2026. Training on TAU-USI is covered by the authors' written
permission (`TAU_USI_PERMISSION.md`). No TAU-USI text is in this repository.

## 1. Result in one table

Held-out half of TAU-USI (tasks the clone never trained on). Haiku 4.5 agent,
three trials of 164 tasks for the conversation rows.

| | Humans | Gemini ledger + surface v3 (no training) | Qwen clone (this run) |
|---|---|---|---|
| Model calls per user turn | | 3 to 4 (closed model) | **1 (open model)** |
| Text detector, single turn | floor 0.567 | 0.792 | **0.678** |
| Embedding detector, single turn | floor 0.614 | 0.660 | **0.635** (interval overlaps the floor) |
| Behaviour distance, single turn | floor 0.112 | 0.107 | 0.101 |
| USI_5, held-out tasks | 89.2 | **87.2** | 77.6 |
| Pass rate | 0.64 | 0.567 | **0.591** |
| Outcome correlation with humans, 3 trials | 0.474 (ceiling) | **0.353** | 0.257 |
| Agreement with human majority | 0.738 | 0.640 | 0.646 |
| Trajectory classifier AUROC (0.5 = indistinguishable) | | **0.781** | 0.839 |
| User turns per conversation | 10.3 | 9.3 | 8.3 |

The clone is the best simulator turn by turn and the cheapest to run. In whole
conversations the untrained ledger arm is still ahead on USI, on outcome
correlation and on the trajectory classifier. Neither is at the human level.

## 2. Correction to earlier outcome numbers

`run_outcome_alignment.py` kept only the last trial when several trials
matched an arm. Every "3 trials" outcome figure reported before this file was
a single-trial figure. Fixed here (mean over trials per task). Corrected:

| Arm | Trials | Outcome r | 95% interval |
|---|---|---|---|
| Stock (Gemini), Haiku agent | 1 | 0.172 | 0.03 to 0.32 |
| Ledger, Haiku agent | 1 | 0.242 | 0.09 to 0.39 |
| Ledger + surface v3 | 3 | 0.353 | 0.20 to 0.48 |
| Clone | 3 | 0.257 | 0.10 to 0.40 |
| Clone with guards | 3 | 0.220 | 0.06 to 0.37 |

Checkpoint 3 said outcome agreement had not improved under surface v3 (0.199).
With all three trials it is 0.353, the highest of any arm. Averaging trials
raises r by itself, so the 1-trial rows are not comparable with the 3-trial
rows; the two 3-trial arms are comparable with each other. USI and trajectory
scripts already used all trials.

## 3. What was trained

- **Data.** Calibration half only. 62 tasks (186 conversations) for training,
  15 tasks (45 conversations) for validation, split by task; the 88-task
  evaluation half is untouched (`tau_usi_task_splits_v1.json`, kept with the
  data). 5,420 rows: 3,655 participant turns, each written with the tau2
  scenario and with the paragraph the participant read; 365 stop turns; 660
  telecom / stop / transfer anchors and 500 ABCD turns.
- **Format.** The exact prompt `CalibratedUserSimulator` uses with
  `preset="lora"`; opening-turn ID mask off. Builder: `build_tauusi_clone_data.py`.
- **Training.** Qwen3.8-27B, LoRA r=16 on all linear projections, one epoch,
  3.6 hours on `a2-highgpu-2g` (two A100-40GB, bf16), 0.42 rows/s, no row
  skipped, final loss 1.04. The 4-bit single-GPU path ran at 0.08 rows/s.
- **Serving.** vLLM 0.34 with the FP8 build on one A100-40GB
  (`gpu/VLLM_SERVING.md`). The 1,970-context ruler takes 17 minutes; three
  164-task trials in parallel take about 45 minutes. API cost of three trials
  with prompt caching: $10.63.

## 4. Validation checks (15 unseen tasks, 200 turns)

| | Participants | Clone |
|---|---|---|
| Words per turn | 8.6 | 8.2 |
| Two words or fewer | 33% | 37% |
| Starts lowercase | 39% | 37% |
| Ends with a period | 27% | 36% |
| Contains a question mark | 11.8% | 6.9% |

Invented identifiers: 0 of 44 ID-bearing turns. Verbatim copies of a training
turn of six words or more: 0. Stop predicted on 10 of 13 stop turns; stop
predicted on 13 of 187 turns where the participant continued.

## 5. Why the clone loses in conversations

USI_5 held-out 77.6: D2 94.0 is fine; D1 75.7 and D4 57.9 are low.

| Rate | Humans | Clone |
|---|---|---|
| Repeated trigrams across own turns | 4.7% | 19.9% |
| Dash in turn | 1.08% | 0% |
| Accusation | 0.14% | 0% |
| Information-seeking questions | 14.5% | 8.6% |
| Politeness markers | 14.5% | 9.2% |

- It repeats one of its own earlier messages when the agent does not comply
  (about 9% of turns are more than 60% repeated).
- Dash and accusation are rare events on which the Dice score is all or
  nothing; together they cost about 8 USI points and say little.
- It asks fewer questions and its conversations are shorter.
- It was trained one turn at a time on real histories; in a rollout it
  conditions on its own earlier turns, which it never saw in training.

**Guards did not help.** Resampling repeated turns and stops made while the
agent is waiting changed little: text detector 0.700 (0.678 without), USI_5
held-out 78.3, repeated trigrams 16.6%, pass rate 0.606, outcome r 0.220.

## 6. Caveats

- One training run, one seed.
- Only numbers marked held-out exclude training tasks. All-task figures for
  the clone include its 62 training tasks.
- The adapter was trained in bf16 and served on the FP8 base.
- Agent is Haiku 4.5, not the humans' GPT-5.2. No telecom run. No blind human
  test. USI is our reimplementation.
- The surface profile behind the ledger arm uses TAU-USI aggregates
  (Checkpoint 3, section 3); the clone uses TAU-USI turns directly.

## 7. Options from here

1. Train the clone on its own rollouts' failure modes: add turns that follow
   simulated (not real) histories, or weight stop and question turns, to close
   the conversation-level gap.
2. Put the clone behind the ledger: the ledger decides what to reveal, the
   clone writes the turn. This combines the arm that wins on conversations
   with the arm that wins on wording.
3. Cross-fit (train on the evaluation half, test on the calibration half) for
   a second estimate and twice the test tasks.
4. Matched GPT-5.2 run on the better of the two (needs the owner's key).

## 8. Files

Aggregates: `results/gate_rulers/tauusi_c4clone*`, `results/usi/usi_c4_*.json`,
`usi_c4g_*.json`, `results/outcomes/outcome_c4g.json`,
`results/disc_trajectory/disc_trajectory_c4*.json`. Code:
`build_tauusi_clone_data.py`, `gpu/c4_jobs_*.sh`, `clone_guards` in
`src/tau2/user/user_simulator_calibrated.py`. Adapter (private):
`gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3/out_usersim-c4-b/adapters/clone`.
