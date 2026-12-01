# Checkpoint 2 report (Phase 3, Steps 3.0 to 3.2)

1 December 2026. Work stops here, as instructed, before the multi-trial
278 x 6 matrix, the matched OpenAI run and the blind human test.

## 1. Verdict

**The human floor is not reached, on either model.** No Phase 3 arm passes
Gate #6 (USI_5 about 88 to 91; humans score 90.7 on our extractor). The best
arm is Gemini 2.5 Flash with the slot ledger plus the learned humanizer at
USI_5 80.3. The best open-model arm, Qwen with the ledger plus the humanizer,
reaches 65.8 on the 50 airline tasks it completed (71.2 for the Gemini arm on
the same tasks).

What Phase 3 did establish:

1. The single-pass LoRA (SFT, and SFT + DPO) asked for in Step 3.1 does not
   work as a tau2 user. It learns ABCD customer voice and ignores the task
   scenario; task success fell from 0.591 to 0.335.
2. DPO as specified made the model more detectable, not less (cause: summed,
   not length-normalised, log-probability margin; replies collapsed to 2.9
   words).
3. A scenario-blind LoRA humanizer (rewrite a draft in a real customer's
   voice) is safe for task success but only moves surface style. Fidelity is
   decided by what the "brain" chooses to say, so the humanizer helps only
   behind the slot ledger.
4. Behaviour (what is said, and when) is at the human floor on TAU-USI for
   the ledger arms (TV 0.09 to 0.10, floor 0.112). Wording is not: every
   detector still separates every arm from humans.

## 2. What was done against the spec

| Step | Asked | Status |
|---|---|---|
| 3.0 | Bijective task join in outcome alignment and trajectory scripts; regenerate Table 4 (5 agents, 2x2) | Done (`tau_usi_join.py`; asserts 1 shared airline id, min Jaccard >= 0.25). Table 4 in `RESULTS_DRAFT.md` |
| 3.0 | NRC emotion lexicon and (1 - ECE) * 100 in the USI script | Done (`run_usi_paper_layout.py`) |
| 3.1 | Single-pass Qwen3.8-27B LoRA SFT | Trained (3,188 rows, time-boxed). Evaluated. Abandoned: ignores the scenario |
| 3.1 | 2-round adversarial DPO, train-only detector, entity preservation | Trained (2 rounds). Evaluated. Dropped: collapsed reply length |
| 3.1 | No TAU-USI / MultiWOZ / Taskmaster in training; typed ABCD + stop / tool-call turns | Held. Training data is ABCD train plus synthetic control turns |
| 3.2 | TAU-USI eval, ABCD held-out, fair RoBERTa, trajectory classifier, USI_5, 45-task and 164-task rollouts | Done for base, SFT, DPO (rulers only) and the humanizer arms |
| 3.2 | hidden_eval submission #1 | Uploaded to `hidden_eval/inbox/` (section 7). No result yet: nothing has written to `outbox/` |
| Auditor redirect | Scenario-blind LoRA humanizer behind base Qwen and behind the Gemini ledger | Done |
| Auditor redirect | Qwen + slot ledger + humanizer | Partial: 68 of 164 tasks finished inside the time limit (section 4) |
| Auditor redirect | USI_5 with an agent near GPT-5.2's pass rate | Done with Claude Haiku 4.5 (section 5) |

Deviations: SFT used 3,188 of 15,000 rows (loss flat; the 7.5 h full run was
stopped on the auditor's instruction once the scenario problem was found). DPO
rollouts were not run. All rollouts are one trial per task.

## 3. Single-turn rulers

Pair detectors: accuracy at telling the simulated reply from the human one
(0.5 is chance; the floor is a second human). TV: behaviour distance.

### TAU-USI eval (1,050 contexts)

| Arm | Text | Embedding | Behaviour TV | Fair RoBERTa |
|---|---|---|---|---|
| Human floor | 0.567 | 0.614 | 0.112 | 0.43 to 0.46 |
| Gemini stock | 0.942 | 0.868 | 0.217 | |
| Gemini ledger (full v6) | 0.839 | 0.697 | 0.093 | |
| Gemini ledger + humanizer | 0.823 | 0.678 | 0.098 | 0.696 |
| Qwen base | 0.853 | 0.765 | 0.088 | |
| Qwen SFT-only | 0.764 | 0.654 | 0.199 | 0.665 |
| Qwen SFT + DPO | 0.933 | 0.766 | 0.273 | 0.937 |
| Qwen base + humanizer | 0.804 | 0.682 | 0.102 | 0.747 |

### ABCD held-out (600 contexts, in-domain for the LoRAs)

| Arm | Text | Embedding | Behaviour TV | Fair RoBERTa |
|---|---|---|---|---|
| Human floor | 0.541 | 0.503 | 0.147 | 0.48 |
| Qwen base | 0.905 | 0.866 | 0.277 | |
| Qwen SFT-only | 0.771 | 0.624 | 0.149 | 0.805 |
| Qwen SFT + DPO | 0.922 | 0.816 | 0.461 | 0.968 |
| Qwen base + humanizer | 0.859 | 0.765 | 0.242 | 0.914 |

Reading:

- SFT-only has the best wording scores but the worst behaviour on TAU-USI
  (TV 0.199) and breaks rollouts (section 4).
- The humanizer keeps behaviour at the floor on TAU-USI and lowers the text
  detector by 0.05 (Qwen) and 0.016 (Gemini). That is a small effect.
- On ABCD the humanizer arm is still caught 86% of the time. Opening turns are
  the giveaway: the Qwen brain writes "Hi, my name is Joyce Wu. I'm calling
  because ...", the entity guard keeps the name, and real customers open with
  "I have a question about a purchase I made." Later turns look human.
- The fair RoBERTa scores its own floor below 0.5 on TAU-USI (0.43 to 0.46).
  The floor pair uses a human reply from another task, and the detector has
  learned topical fit to the agent turn. Its absolute numbers on TAU-USI are
  biased; the ordering of arms is still informative. Not fixed.

## 4. Whole conversations (164 tasks, Gemini 2.5 Flash agent, 1 trial)

Humans: pass rate 0.64 (GPT-5.2 agent), USI_5 90.7 (batch vs batch).

| User | Pass rate | USI_5 | D1 | D2 | D3 | D4 | ECE | Outcome r | Trajectory acc | Words / turn |
|---|---|---|---|---|---|---|---|---|---|---|
| Humans | 0.64 | 90.7 | 96.2 | 98.4 | 86.0 | 81.0 | 0.081 | 0.474 | 0.5 = chance | 10.7 |
| Gemini stock | 0.555 | 61.2 | 57.0 | 77.8 | 45.3 | 44.8 | 0.191 | 0.157 | 0.915 | 26.9 |
| Gemini ledger (full v6) | 0.476 | 78.4 | 69.7 | 93.0 | 77.9 | 79.5 | 0.283 | 0.222 | 0.828 | 11.6 |
| Gemini ledger + humanizer | 0.482 | 80.3 | 78.8 | 90.8 | 78.3 | 78.2 | 0.248 | 0.190 | 0.828 | 14.2 |
| Qwen base | 0.591 | 57.7 | 57.1 | 67.9 | 37.8 | 40.9 | 0.154 | 0.142 | 0.913 | 37.8 |
| Qwen SFT-only | 0.335 | 63.9 | 71.3 | 87.4 | 41.1 | 52.5 | 0.329 | 0.237 | 0.875 | 7.0 |
| Qwen base + humanizer | 0.683 | 62.4 | 69.2 | 72.6 | 39.9 | 47.6 | 0.173 | 0.211 | 0.907 | 30.6 |
| Qwen ledger + humanizer (68 of 164 tasks, see below) | 0.588 | 67.0 | 73.7 | 80.5 | 54.3 | 49.0 | 0.225 | 0.234 | 0.827 | 19.6 |

"Outcome r" is the Pearson correlation of per-task success with the human
pass rate (ceiling: one human batch against the others, 0.474).
"Trajectory acc" is the whole-conversation human-vs-simulator classifier.

Reading:

- Gemini ledger + humanizer is the best arm at 80.3, 10 points short. The
  humanizer adds 9 points on D1 and nothing elsewhere. The remaining gap is
  ECE (0.25 vs 0.08) and D1.
- Qwen base + humanizer does not break tasks (0.683) but barely changes
  fidelity. In rollouts the Qwen brain still writes 47-word openings (same as
  base Qwen) and 26-word later turns; the humanizer rewrites voice, not
  content. The ruler result (13.5 words) did not transfer to rollouts.
- **Qwen ledger + humanizer is incomplete.** It makes three or more Qwen calls
  per turn and finished all 50 airline tasks but only 18 of 114 retail tasks
  in its 14,000 s limit. It was not rerun. On the 50 airline tasks alone:

  | User (airline, 50 tasks) | Pass rate | USI_5 | D1 | D2 | D3 | D4 | Outcome r | Trajectory acc | Words / turn |
  |---|---|---|---|---|---|---|---|---|---|
  | Qwen base | 0.58 | 53.0 | 51.6 | 64.0 | 38.4 | 32.9 | 0.408 | 0.890 | 39.9 |
  | Qwen base + humanizer | 0.62 | 53.4 | 53.2 | 68.5 | 39.4 | 38.4 | 0.164 | 0.885 | 34.5 |
  | Qwen ledger + humanizer | 0.62 | 65.8 | 72.7 | 79.9 | 53.5 | 45.1 | 0.234 | 0.815 | 20.7 |
  | Gemini ledger + humanizer | 0.54 | 71.2 | 71.1 | 90.8 | 69.7 | 47.9 | 0.168 | 0.775 | 17.6 |

  The ledger is what moves the open model: +12 USI points over base Qwen and
  the trajectory classifier drops from 0.89 to 0.82, with task success intact.
  It is still 5 points behind the Gemini arm on the same tasks and writes 21
  words per turn against the humans' 12. Outcome correlations at n = 50 have
  intervals of about +/- 0.27 and do not separate the arms.
- No outcome-alignment difference between arms is significant at one trial
  per task (95% intervals on r are about +/- 0.15).
- The 45-task gate for Qwen base + humanizer: 0.467 (airline 0.667, retail
  0.6, telecom 0.133); base Qwen 0.533 (0.733 / 0.667 / 0.200).

## 5. Does a better-matched agent fix USI? (Claude Haiku 4.5 agent, 164 tasks)

The auditor's hypothesis was that the ECE term is depressed because the
Flash agent passes less often than the humans' GPT-5.2 agent.

| User (Gemini) | Pass rate | USI_5 | D1 | D2 | D3 | D4 | ECE | Outcome r |
|---|---|---|---|---|---|---|---|---|
| Stock | 0.628 | 58.9 | 47.4 | 77.8 | 51.9 | 41.6 | 0.240 | 0.172 |
| Ledger (full v6) | 0.591 | 78.9 | 70.2 | 93.6 | 80.0 | 75.2 | 0.244 | 0.242 |
| Ledger + humanizer | 0.573 | 78.4 | 78.1 | 91.8 | 81.9 | 66.6 | 0.262 | 0.249 |

It does not. With Haiku the pass rate is within 0.05 to 0.07 of the humans'
0.64 and ECE stays at 0.24 to 0.26. ECE here is computed from one binary
trial per task against a three-trial human rate, which sets a high minimum by
itself; the multi-trial run in Phase 4 is what can lower it, not the agent.
This has not been tested.

## 6. Why the floor was not reached

1. **Wording.** Every detector separates every arm from humans on single
   turns (best text score 0.764 for SFT, which is unusable; 0.80 to 0.82 for
   usable arms; floor 0.567).
2. **Content control on the open model.** Base Qwen dumps all known facts in
   the first turn and asks questions in 46% of turns. Only the ledger
   constrains that, and on Qwen the ledger arm is too slow to finish 164 tasks
   in four hours on one 40 GB A100.
3. **USI terms.** D1 (about 78 vs 96) and ECE (about 0.25 vs 0.08) account
   for almost all of the 10-point gap on the best arm.
4. **Measurement.** USI here is our regex and lexicon reimplementation, not
   the paper's code. It reproduces the human rates for short turns and
   politeness, and under-counts ids per turn (0.26 vs 2.6) and pivots (3.9%
   vs 8.4%).

## 7. hidden_eval submission #1

Uploaded 1 December 2026, 16:34 UTC, to
`gs://usersim-trace-store-347838016394/tau2_calibrated_user/hidden_eval/inbox/`,
ABCD held-out split only, schema as in `HIDDEN_CLASSIFIER_HANDOFF.md`:

| File | Pairs |
|---|---|
| `p3_humanfloor.jsonl` | 296 |
| `p3_qwen_base.jsonl` | 253 |
| `p3_qwen_sft_only.jsonl` | 266 |
| `p3_qwen_base_plus_humanizer.jsonl` | 255 |

Logged in `hidden_eval/log.jsonl`. These are the Phase 3 ABCD contexts
(`abcd_train_*` ids), not the 596 contexts of the earlier `detdata` files,
so the classifier's floor must be read from `p3_humanfloor.jsonl`. No Gemini
arm was submitted: no Gemini generation exists on these contexts. `outbox/`
is empty; no hidden classifier has run yet.

## 8. Errors in this phase (mine)

- Uninstalled the fast Gated-DeltaNet kernels after a build failure instead
  of installing `python3-dev`; Qwen ran 1.8x slower until the auditor found it.
- Reset two VMs during installation and corrupted them.
- Batched humanizer training at batch 16 ran out of memory on every batch for
  30 minutes and saved nothing.
- The first humanizer rollout hit its 9,000 s limit with 27 retail tasks
  unfinished (resumed and completed later).
- A re-queue guard matched its own shell trace, and a bare `wait` also waited
  on the model server; together about one GPU-hour idle on 1 December.

## 9. Open decisions for the owner

1. Whether to continue the open-model arm at all, given that its only viable
   form is ledger + humanizer (two to three calls per turn), not the
   single-pass LoRA in the roadmap.
2. Whether Gate #6 should stay at USI_5 88 to 91 measured with one trial per
   task, when the ECE term cannot approach the human value at one trial.
3. Whether to spend on the multi-trial matrix before the wording gap closes.
4. The matched OpenAI agent run has not been made and the key has not been
   used.

## 10. Files

- Aggregates: `results/gate_rulers/*p3*`, `results/roberta6k/roberta6k_fair_*.json`,
  `results/usi/usi_paper_layout_hum.json`, `results/usi/usi_paper_layout_haiku.json`,
  `results/outcomes/outcome_alignment_hum.json`, `results/outcomes/outcome_alignment_haiku_hum.json`,
  `results/disc_trajectory/disc_trajectory_hum.json`, `results/lora/`.
- Code: `gpu/lora_train.py`, `gpu/dpo_pairs.py`, `gpu/qwen_server.py`,
  `build_lora_sft_data.py`, `build_humanizer_data.py`, `tau_usi_join.py`,
  preset `humanize` in `src/tau2/user/user_simulator_calibrated.py`.
- Adapters (not in git): `gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3/out_usersim-p3-gpu/adapters/`
  (sft, dpo_r1, dpo_r2) and `.../out_usersim-p3-d/adapters/humanizer`.
- TAU-USI text is not in git, prompts or training data; only aggregates are committed.

## 11. Correction after audit (1 Dec 2026, later): ECE binning

The auditor found, and the code confirms, that the calibration term binned
tasks by the mean of the one-trial simulator arms being scored
(`run_usi_paper_layout.py`, and the same in `run_outcome_alignment.py`). That
conditions on the simulator's own noise and inflates its ECE; the human
batch-vs-batch number did not carry the same penalty. Both scripts now bin by
an index independent of the two series compared (a third human batch for USI;
the other arms for outcome alignment). No generation was rerun.

| Arm (164 tasks) | ECE before | ECE after | USI_5 before | USI_5 after |
|---|---|---|---|---|
| Humans, batch vs batch | 0.081 | 0.057 | 90.7 | 91.2 |
| Gemini ledger, Flash agent | 0.283 | 0.173 | 78.4 | 80.6 |
| Gemini ledger + humanizer, Flash agent | 0.248 | 0.171 | 80.3 | 81.8 |
| Gemini ledger, Haiku agent | 0.244 | 0.112 | 78.9 | 81.6 |
| Gemini ledger + humanizer, Haiku agent | 0.262 | 0.110 | 78.4 | 81.5 |
| Gemini stock, Flash agent | 0.191 | 0.146 | 61.2 | 62.1 |
| Qwen base | 0.154 | 0.142 | 57.7 | 57.9 |
| Qwen base + humanizer | 0.173 | 0.104 | 62.4 | 63.8 |

Consequences:

- **Section 5 was wrong.** With correct bins, the better-matched agent does
  lower ECE (0.17 with Flash, 0.11 with Haiku; humans 0.057).
- The fix is worth 1.5 to 3 USI points, not the gap: the best arms are at
  about 82 against 91.2. Gate #6 is still not passed.
- The rest of the gap on the best arm is D1 (78.8 vs 96.2). Two rates stand
  out in `usi_paper_layout_ecefix.json`: dashes 0.06% of turns vs 1.08% for
  humans, and politeness markers 8.3% vs 14.5%. Uncertainty markers are
  over-produced (12.0% vs 5.1%), as are pivots (7.2% vs 3.9%).
- Aggregates: `results/usi/usi_paper_layout_ecefix.json`,
  `results/outcomes/outcome_alignment_ecefix.json`.
