# Audit reply: TAU-USI training plan

7 December 2026. Reply to `TAU_USI_TRAINING_PLAN_FOR_AUDIT.md`. Checked against
the repository at `b288804` and the project's GCP quota. Nothing was trained.

## Verdict

The direction is right (clone participants end to end, single pass). Four
things in the plan must change before the dataset is built; one is blocking.

## Blocking: the proposed split contaminates every held-out number we have

The plan trains on 100 tasks drawn across all of TAU-USI. All existing
held-out results (rulers, USI `--half eval`, surface profile fitted on the
other half) use the split `half_of(task_key)`: 77 calibration tasks, 88
evaluation tasks. Any 100-task train set must take at least 23 tasks from the
evaluation half, after which no baseline in Checkpoints 2 and 3 is comparable
with the new model and the surface profile's held-out claim is void.

**Use a nested split instead:**

| Split | Tasks | Conversations | Source |
|---|---|---|---|
| Train | 62 | about 186 | calibration half |
| Val | 15 | about 45 | calibration half |
| Test | 88 | 264 | the existing evaluation half, untouched |

Cost: 38 fewer training tasks. Gain: a test set 76% larger than the proposed
50 tasks, and every earlier number stays valid as a baseline. If Stage 1 shows
that data volume is the limit, 5-fold cross-fitting (already in the plan as an
option) recovers the rest without touching this.

## Answers to the four questions

**1. Prompt format parity: not equal as proposed. Five differences.**

- *Scenario text.* The `Instruction:` paragraph the participant read is
  tau-bench v1 prose. At rollout the simulator gets `str(task.user_scenario)`
  of the tau2 task: a structured block (Persona / Reason for call / Known info /
  Unknown info / Task instructions). Training on the paragraph only is a
  train-test mismatch in exactly the place the last SFT failed. Fix: write each
  turn in both formats (the tau2 scenario through the bijective join, and the
  paragraph). This also provides the 2x without duplicating rows.
- *Task keys.* TAU-USI keys read `airline-0`; the join table uses `airline:0`,
  and v1 numbering is not tau2 numbering (1 of 50 airline ids coincide). A
  builder that skips the join silently gets no tau2 scenario.
- *Stop.* `/stop`, `/sop`, `/end` and `\reward` are separate participant
  messages after the agent's last reply, and lines starting `\tau` are control
  lines. The target is a standalone `###STOP###` after the final agent turn
  (216 of 219 calibration-half training conversations end that way), not a
  token appended to the last real message.
- *Agent side.* Agent messages carry tool and hidden tags and the canvas block;
  they must go through `visible_agent_text`, with consecutive agent messages
  merged. Participants speak first, so the tau2 greeting has to be inserted to
  match rollouts.
- *Turn count.* The plan cites 6,013 human turns. With commands dropped and
  consecutive participant messages merged, the calibration half has about
  2,400 turns in 231 conversations, so about 5,100 overall. The 3,650-turn
  train estimate is high by roughly a sixth even before the split change.

A builder with all five handled exists: `build_tauusi_clone_data.py`
(calibration half only; 4,882 rows from 219 conversations at the current
dev fraction).

**2. hidden_eval: no conflict.** The drop box holds ABCD contexts
(`abcd_train_*` ids), not TAU-USI tasks. It has also now returned results for
submission #1 (classifier `hc-2026-12-02`, ABCD held-out, pair accuracy):

| Arm | Pair accuracy | 95% CI |
|---|---|---|
| Human floor | 0.500 | 0.446 to 0.554 |
| Qwen base | 0.731 | 0.680 to 0.779 |
| Qwen SFT-only (ABCD) | 0.526 | 0.466 to 0.583 |
| Qwen base + humanizer | 0.690 | 0.631 to 0.745 |

The ABCD-trained SFT is inside the floor's interval on ABCD. That is direct
evidence that cloning works in-domain, and supports cloning on TAU-USI.

**3. GPU and serving.**

- *No 80 GB quota.* `NVIDIA_A100_80GB_GPUS` is 0 in every region checked and
  there is no H100 quota. Available: 16 A100-40GB per region. A 2-GPU machine
  (`a2-highgpu-2g`, 80 GB total) runs bf16 with the existing trainer.
- *Throughput in the plan is not supported by any measurement.* Measured here:
  0.3 to 0.55 rows/s on about 1k-token rows, 2.2 rows/s only on 150-token
  rows at batch 8. TAU-USI rows average about 2k tokens. 15k rows x 2 epochs
  at the measured rate is roughly 15 to 25 hours on one A100-40GB, not 1.5 to
  2 hours. FlashAttention-2 is not the lever on this architecture; the
  Gated-DeltaNet kernels (`flash-linear-attention`) are, and they gave 1.8x.
- *Rows over about 3.3k tokens ran out of memory on 40 GB.* The clone builder
  drops the oldest history to stay under a character budget; an 80 GB pair of
  GPUs would allow a larger budget.
- *Serving.* `qwen_server.py`. vLLM has not been shown to load this model. The
  single-pass design makes one call per turn, which removes the earlier
  serving problem.
- *Patch.* `clean_publishable_fixes_v2.patch` applies cleanly to `b288804`. It
  has not been applied or reviewed line by line. Its global $10 spend cap is
  compatible with the prompt-caching change already on the branch.

**4. Mixture: change it.**

- *35% permissive dialogue in the same prompt format is the same mistake as
  last time at a lower dose.* Measured: ABCD-only SFT moved behaviour away from
  TAU-USI participants (TV 0.088 to 0.199) and pushing toward ABCD brevity
  raised detectability on TAU-USI to 0.909. Keep it at most 10 to 15%, and
  prefer ABCD only: Taskmaster-2 is transcribed speech, which the Checkpoint 1
  spec excluded for that reason.
- *2x upsample plus 2 epochs shows each turn four times* from about 2,000
  train turns. Use the two scenario formats as the 2x, select the checkpoint
  on Val, and run a verbatim-reproduction check on Val prompts before any
  release (condition 3 of the permission).
- *Telecom anchors at 15%:* fine. The 700 existing rows can be reused.
- *Survey-conditioned slice:* no. Survey answers are written after the
  conversation and are not available to the simulator at run time.

## Proposed first run

Train: TAU-USI train tasks in two scenario formats (about 4,000 rows) + 700
telecom anchors + 500 ABCD rows. One epoch, checkpoints at 0.5 and 1.0, on one
A100-40GB (about 4 to 5 hours at the measured rate) or `a2-highgpu-2g`.
Evaluate on Val; then on the 88-task test half against the three existing
arms. Budget for API calls: under $15 with caching.

## Decision needed from the owner

The split. Everything else can proceed either way.
