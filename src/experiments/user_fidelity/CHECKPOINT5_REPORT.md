# Checkpoint 5 report: Qwen3.8-27B clone, C5–C9

Date: 2026-12-05. Evaluation: 88 held-out TAU-USI tasks (airline + retail), 3 trials,
Claude Haiku 4.5 agent. Human references come from the three TAU-USI participant batches on the
same tasks (those conversations used a GPT-5.2 agent, so pass rates are not agent-matched).

## Settled configuration

`clone3` LoRA (r=16) on Qwen3.8-27B, one open call per turn, **temperature 1.0, top_p 0.95**,
thinking off, served with vLLM FP8 on one A100-40GB.

- `clone` (C4): SFT on the TAU-USI calibration half plus permissive data.
- `clone3` (C6b): `clone` + length-normalised DPO on 144 filtered, length-balanced pairs.
- Sampling (C7t/C8p): every clone rollout before C7t ran at temperature 0, because
  `run_tau2_gate.py` defaults the user to `temperature: 0.0`. Sampling removed the repetition
  and the zero-rate terms.

## Results

| Arm | ruler text / emb / TV | USI_5 | outcome r [95% CI] | traj. AUROC | trigram repeat | pass |
|---|---|---|---|---|---|---|
| Humans (floor / ceiling) | 0.567 / 0.614 / 0.112 | 89.2 ± 1.3 | 0.474 | 0.50 | 4.8% | 0.64 |
| v3 Gemini 2.5 Flash, ledger | 0.792 / 0.660 / 0.107 | 87.2 ± 2.1 | 0.353 [0.201, 0.481] | 0.781 | 5.8% | 0.567 |
| clone, T=0 (C4) | 0.678 / 0.635 / 0.101 | 77.6 | 0.257 | 0.839 | 19.0% | 0.591 |
| hybrid, airline only (C5) | – | 74.5 | – | – | 38.8% | 0.407 |
| clone2, T=0 (C6) | 0.727 / 0.631 / 0.129 | 63.5 | – | – | 3.6% | 0.526 |
| clone3, T=0 (C6b) | 0.684 / 0.612 / 0.101 | 77.2 ± 2.4 | 0.401 | 0.808 | 16.3% | 0.579 |
| clone3, T=1.0 (C7t) | 0.593 / 0.576 / 0.079 | 87.7 ± 0.6 | 0.265 [0.107, 0.422] | 0.681 | 4.3% | 0.575 |
| **clone3, T=1.0, top_p 0.95 (C8p)** | **0.574 / 0.554 / 0.073** | **87.8 ± 1.4** | **0.338 [0.185, 0.475]** | **0.662** | 5.3% | 0.535 |

C8p detail: D1 93.7, D2 92.6, D3 82.2, D4 86.3, ECE 0.158; agreement with human majority 0.616;
ID-like tokens not found in the scenario or history 1.8% (v3 2.2%); 6 pooled sampled trials
(C7t + C8p) give r 0.316 [0.159, 0.461], agreement 0.677.

RoBERTa pair detector (C9, C8p config; test = 864 held-out sim-vs-human pairs, 1,050 floor pairs):

| Detector | sim vs human | human vs human |
|---|---|---|
| Permissive bank (4,488 pairs), raw | 0.600 [0.568, 0.626] | 0.469 [0.433, 0.502] |
| Permissive bank, delex | 0.586 [0.550, 0.620] | 0.429 [0.398, 0.460] |
| In-domain (761 calibration pairs), 6 epochs, raw / delex | 0.509 / 0.457 | 0.461 / 0.494 |
| In-domain, 20 epochs, raw (2 seeds) | 0.458, 0.502 | 0.442, 0.490 |
| In-domain, 20 epochs, delex (2 seeds) | 0.487, 0.440 | 0.453, 0.389 |
| Floor control: human-vs-human calibration pairs, 20 epochs, delex | – | 0.558 [0.525, 0.591] |

Delex masks emails and every digit-bearing token; names are kept.

## Matched GPT-5.2 agent run (C10)

Humans in TAU-USI talked to `gpt-5.2`. This run uses the same agent (API defaults) with the
settled clone on the 92 held-out task keys, 3 trials. OpenAI usage: 23.5M prompt tokens (81.9%
cached), 0.38M completion tokens; about 16 USD at assumed list prices (1.75 / 0.175 / 14 USD
per 1M), not read from a bill.

**Correction.** `run_outcome_alignment` has no held-out filter, so every outcome number above
this section (r, agreement, pass rate, and the human ceiling 0.474 / 0.738 / 0.64) was computed
on all 164 tasks, including calibration-half tasks. The table below is held-out only.

| Held-out only (92 task keys) | pass | agreement [95% CI] | outcome r [95% CI] | outcome ECE | USI_5 | traj. AUROC | invented ids |
|---|---|---|---|---|---|---|---|
| Humans (leave-one-out) | 0.656 | 0.717 | 0.439 | 0.094 | 89.2 ± 1.3 | 0.50 | – |
| clone3, Haiku 4.5 agent | 0.507 | 0.598 [0.500, 0.696] | 0.293 [0.103, 0.466] | 0.149 | 87.8 ± 1.4 | 0.662 | 1.8% |
| **clone3, GPT-5.2 agent** | **0.587** | **0.707 [0.620, 0.794]** | **0.330 [0.151, 0.514]** | **0.098** | **90.4 ± 0.9** | **0.622** | 0.7% |

GPT-5.2 run detail: D1 95.3, D2 95.6, D3 84.8, D4 86.7, USI ECE 0.104; per trial pass 0.598 /
0.587 / 0.576; airline pass 0.487 (humans 0.564), r 0.365; retail pass 0.626 (humans 0.692),
r 0.285; 8.6 user turns per conversation (humans 10.4), 9.8 words per turn (humans 10.3).

Reading: with the agent matched, agreement with the human majority, outcome calibration and
USI_5 are at the human level. Outcome r (0.330) is still under the 0.35 bar and under the human
ceiling (0.439), with a wide interval. Pass rate is 7 points under humans and conversations are
about 1.7 user turns shorter.

**Disclosure check (owner's blind-test note) — corrected 2026-12-06.** The first version of
this table ran the "agent asks for a detail" regex on raw TAU-USI agent messages, which embed
tool calls and tool output. That inflated the human-side count of "asks" and understated how
often participants answer. With customer-visible agent text only (`visible_agent_text`),
held-out:

| | Humans | clone3, GPT-5.2 | clone3, Haiku | zt1, Haiku |
|---|---|---|---|---|
| Reply contains a value | 27.4% | 28.0% | 26.0% | 32.9% |
| Asked for 2+ details: gives all | 3.5% | 5.2% | 1.6% | 3.0% |
| Asked for 2+ details: gives none | 59.9% | 57.6% | 63.1% | 57.3% |
| Reply hedges | 8.3% | 8.4% | 7.1% | 9.1% |

(Uncorrected human figures were 23.3% / 1.5% / 71.4% / 6.9%.) clone3 is within about 2 points
of participants on every row. The over-disclosure gap reported earlier was mostly a measurement
artefact; it is one rater's impression plus a small residual on "gives all". Only zt1 gives
values clearly more often.

## C11 (over-disclosure DPO round) and zero-TAU-USI clone (zt1)

**C11: rejected.** One DPO round from clone3 on 100 withhold + 100 give pairs built from
calibration-half contexts (length-balanced, norm floor 10). Gate: ruler plus one GPT-5.2 trial on
the 92 held-out keys (5.50 USD at assumed prices).

| Gate | Bar | clone3 (trial 1) | C11 |
|---|---|---|---|
| pair_text | <= 0.59 | 0.574 | 0.618 [0.591, 0.645] |
| pass | >= 0.58 | 0.598 | 0.554 |
| asked 2+ details: gives all | 1-3% | 4.7% | 4.4% |
| user turns per conversation | >= 9.5 | 8.9 | 8.6 |

All four bars missed and disclosure did not move. The premise was wrong: the corrected
disclosure table above shows clone3 was already at the participants' rate (and the pair
statistics agreed: 28.6% vs 30.8% on 1,855 calibration contexts). The "gives all 1-3%" bar was
set from the uncorrected human figure. clone3 stays the
release candidate.

**zt1: clone recipe with no TAU-USI data.** SFT on 6,000 non-TAU-USI rows (audit agent's run),
same serving configuration, 92 held-out keys, Haiku 4.5 agent, 3 trials.

| Held-out, Haiku agent | ruler text / emb / TV | USI_5 | pass | agreement | outcome r [95% CI] | traj. AUROC |
|---|---|---|---|---|---|---|
| clone3 (trained on calibration half) | 0.574 / 0.554 / 0.073 | 87.8 +- 1.4 | 0.507 | 0.598 | 0.293 [0.103, 0.466] | 0.662 |
| zt1 (zero TAU-USI) | 0.608 / 0.601 / 0.134 | 82.1 +- 2.6 | 0.471 | 0.674 | 0.397 [0.207, 0.573] | 0.780 |

zt1 detail: D1 78.4, D2 92.9, D3 69.8, D4 87.8, ECE 0.185; reply has a value when asked 32.9%
(humans 27.4%). Reading: without TAU-USI the recipe is close on the single-turn text ruler but
misses the TV, USI_5 and trajectory bars; the TAU-USI calibration half buys about 6 USI points
and 0.12 trajectory AUROC. Outcome r is higher for zt1 but the intervals overlap. With every arm restricted to the
92 held-out keys, trajectory AUROC is 0.647 (clone3, Haiku), 0.622 (clone3, GPT-5.2) and 0.780
(zt1); the 0.662 in the table is clone3 on all 164 tasks.

**zt1 on all 164 tasks** (none seen in training; the audit agent ran the other 72 tasks),
Haiku agent, 3 trials: pass 0.516, agreement 0.646 [0.567, 0.720], r 0.371 [0.207, 0.516],
USI_5 82.4 +- 1.8 (D1 77.9, D3 69.8), ECE 0.131, trajectory AUROC 0.779. clone3 on the same
164 tasks (half of them in its training half): pass 0.535, agreement 0.616, r 0.338
[0.185, 0.475], USI_5 89.4 +- 1.1, AUROC 0.662.

## Outcome gap diagnosis (2026-12-06) and C12

**The outcome-r comparison above is not like-for-like.** The human ceiling (0.439) is one
participant against the mean of the other two; the simulator figure (0.330) is the mean of three
trials against the mean of three participants, which averaging flatters. Same shapes, held-out,
GPT-5.2 agent:

| | Humans | clone3 |
|---|---|---|
| One run vs mean of two participants | 0.434 | 0.183 |
| One run vs one other run of the same kind | 0.362 | 0.253 |
| Mean of 3 vs mean of 3 participants | 0.63 expected for a second human group (Spearman-Brown) | 0.330 |

So the simulator is at roughly half the human ceiling, and its own trial-to-trial consistency
is lower than participants' (0.253 vs 0.362).

**Where it diverges.** 13 of 92 tasks have simulator pass at least 0.67 below participants; 4
the other way. On those 13, participants use 13.5 turns and 125 words, the simulator 9.7 turns
and 82 words; 33 of 34 failing runs are database mismatches and 28 have a required agent action
that never happened.

**Verified cause on real prefixes.** On 1,970 held-out contexts where the participant kept
talking, clone3 ends the conversation in 3.3% of samples: 0% in turns 1-3, 2.8% in turns 4-7,
8.1% in turns 8-12, 10.3% after turn 12; 7.1% right after an agent confirmation, 13.9% after a
transfer mention, 17.9% after "anything else?". Compounded over a 12-turn conversation that is
roughly a 40% chance of leaving before the participant would have.

**C12 (running).** One preference round from clone3 on calibration-half pairs: participant
continued but a clone sample stops (prefer the participant's reply), balanced 1:1 with
participant stopped but a sample keeps talking (prefer stop). Gate: stop rate on held-out
prefixes, text ruler <= 0.59, then held-out Haiku x3 against clone3 (pass 0.507, r 0.293,
turns). GPT-5.2 only if that passes.

**C12 result: rejected.** Held-out, Haiku agent, 3 trials.

| | clone3 | C12 |
|---|---|---|
| Stops where the participant continued (single-turn) | 3.3% | 2.4% |
| Text ruler (bar <= 0.59) | 0.574 | 0.602 [0.570, 0.636] |
| User turns per conversation (humans 10.4) | 8.6 | 8.0 |
| Trajectory AUROC | 0.647 | 0.703 |
| Outcome r | 0.293 [0.103, 0.466] | 0.276 [0.097, 0.448] |
| Agreement / pass | 0.598 / 0.507 | 0.663 / 0.525 |
| USI_5 | 87.8 +- 1.4 | 87.1 +- 1.3 |

The single-turn stop rate fell but conversations got shorter and more detectable, and outcome
correlation did not move. Early stopping on real prefixes is real but is not what makes
rollouts short.

**Where the turns actually go (`run_phase_turns.py`).** User turns per phase, held-out, split
at the agent's tool calls:

| | before first lookup | lookup to first write | between writes | after last write | agent tool calls | ends in transfer |
|---|---|---|---|---|---|---|
| Humans, pass | 2.2 | 5.6 | 1.1 | 1.6 | 9.3 | 26% |
| clone3 + GPT-5.2, pass | 2.1 | 4.1 | 1.0 | 0.9 | 6.9 | 19% |
| Humans, fail | 2.2 | 6.5 | 2.0 | 1.8 | 11.4 | 4% |
| clone3 + GPT-5.2, fail | 2.2 | 4.2 | 1.6 | 1.3 | 7.9 | 20% |

Words per turn are the same in every phase. The deficit is 1.4-2.3 turns between the first
lookup and the first write: participants go back and forth more before anything is changed, and
their agent makes about 2.5-3.5 more tool calls. On failing tasks participants' conversations
almost never end in a transfer to a human agent (4%); the simulator's do 20% of the time, and
it gets fewer writes done (1.6 vs 2.1).

## Memorisation check

`run_memorisation_check.py`: simulator replies of 8+ words on held-out tasks against the 2,608
calibration-half participant replies the adapter was trained on. Reference: held-out
participants against the same calibration replies.

| Replies (8+ words) | n | exact copy of a training reply | shares an 8-gram with training |
|---|---|---|---|
| Held-out participants | 1,475 | 0.07% | 5.7% |
| clone3, Haiku agent | 1,173 | 0.34% | 4.4% |
| clone3, GPT-5.2 agent | 1,182 | 0.25% | 5.0% |
| zt1 (never saw TAU-USI) | 1,254 | 0.08% | 3.2% |
| v3 Gemini (no training) | 1,303 | 0.08% | 2.9% |

clone3 shares long phrases with the training replies no more often than held-out participants
do. Exact copies are 3-4 replies per 1,200, above the 1 per 1,300 of untrained arms; small, but
not zero. Longest run of consecutive words shared with any training reply, p99 / max:
held-out participants 10 / 17, clone3 9 / 19 (Haiku) and 8 / 13 (GPT-5.2), zt1 8 / 17.
Draft model card: `MODEL_CARD_DRAFT.md`.

## Bar status

| Item | Bar | C8p | Status |
|---|---|---|---|
| USI_5 held-out | ≥ 86 | 87.8 | met |
| Conditional TV | ≤ 0.112 | 0.073 | met |
| pair_text | ≤ 0.62 | 0.574 | met |
| pair_emb | ~0.614 | 0.554 | met |
| Trajectory AUROC | ≤ 0.70 | 0.662 | met |
| Trigram repeat | ≤ 8% | 5.3% | met |
| Outcome r (held-out, GPT-5.2 agent) | ≥ 0.35 | 0.330 [0.151, 0.514] | **not met**; human ceiling 0.439 |
| Delex RoBERTa | ≤ 0.60 | 0.586 | met on the point estimate; see caveat 1 |
| Telecom valid tool calls | ≥ 98% | 100% (336 / 336) | met; pass 0.20 vs 0.205 for the stock Gemini simulator, same agent and tasks |
| Matched GPT-5.2 agent run | – | agreement 0.707 vs 0.717, USI_5 90.4, AUROC 0.622 | run; see section above |
| Blind human test | – | 20 / 40 correct (50%) | one rater (the owner), single-turn held-out pairs |

## Caveats

1. **The human-vs-human pairs are not a chance floor for this detector.** The floor pairs put
   a participant's reply next to another participant's reply to the *most similar* agent turn
   (`floor_generation` in `run_gate_rulers.py`), so one side fits the context less well. A
   context-aware detector can learn that asymmetry (the floor control reaches 0.558), and the
   permissive-bank detector scores the floor at 0.429–0.469. The right reference for the RoBERTa
   detector is chance, 0.50. Against chance, the clone is detected at 0.586 delex
   [0.550, 0.620]: a small residual signal, inside the bar on the point estimate only.
2. **In-domain detector cannot learn the task.** Across six runs (6 and 20 epochs, raw and
   delex, two seeds) its training loss stayed at ln 2 on 761 simulator-vs-human calibration
   pairs, while the same recipe did learn human-vs-human pairs. Its sub-0.50 accuracies are an
   untrained model plus the strict `> 0.5` tie rule, not evidence. The honest reading is "not
   separable from 761 pairs", which is weak support, not a pass with a large detector.
3. **Pass rate is 10 points under humans** (0.535 vs 0.64). Failure types match v3 and
   clone3 at T=0 (DB-state mismatches dominate in all three), and humans talked to a different
   agent, so only the matched GPT-5.2 run can attribute the gap.
4. **Calibration.** ECE 0.158 is the weakest USI term (humans 0.051).
5. **Rejected along the way.** The hybrid (C5) was slow and repetitive; clone2 (C6) collapsed
   reply length to 5.1 words per turn.

6. **Telecom is zero-shot.** The clone never saw telecom or user-side tools in training. All
   336 tool calls were valid, 9 of 40 conversations hit the step limit, and the pass rate
   matches the stock simulator with the same agent.
7. **Blind test is one rater.** The owner picked the simulator in 20 of 40 pairs and noted the
   simulator seems to recount details more completely than real customers. The corrected
   disclosure table does not show a gap (28.0% vs 27.4% with the agent matched).

## TAU-USI conditions

Trained on the calibration half only under written permission from the dataset authors; the
evaluation half is held out. No raw TAU-USI text is in this repository. Before any release:
memorisation check, model-card statement and citation, and a heads-up to the authors.

## Split correction (6 Dec): 41 of the 92 "held-out" rollout tasks were in training

**Error (ours).** Training data kept tasks with `half_of("airline-0")` (hyphen key, as in the
TAU-USI file). The task list used for every whole-conversation score
(`gpu/heldout_task_keys_tau2.json`, `run_usi_paper_layout --half eval`, memorisation, disclosure,
phase scripts) hashed the colon form `"airline:0"`. The two hashes are unrelated, so the 92-task
list contains 41 tasks whose human conversations were in the training set and only 51 that were
not. Single-reply rulers (`run_gate_rulers`) use the hyphen key and were always clean.

**Fix.** `gpu/heldout_task_keys_tau2_v2.json` = the 88 tau2 tasks never trained on;
`gpu/heldout_task_keys_tau2_clean92.json` = the 51 of those that existing 92-task runs cover.
Scorers take `--task-keys-file`. Existing rollouts rescored, no new model calls (3 trials each):

| 51 unseen tasks | Humans | clone3, GPT-5.2 | clone3, Haiku | zt1, Haiku | v3 Gemini, Haiku | C12, Haiku | clone3 T=0.7 (C13), Haiku |
|---|---|---|---|---|---|---|---|
| Agreement with human majority | 0.680 | 0.745 [0.63, 0.86] | 0.608 [0.47, 0.73] | 0.745 | 0.765 | 0.745 | 0.725 |
| Per-task outcome r | 0.400 | 0.331 [0.08, 0.57] | 0.233 [-0.02, 0.44] | 0.433 [0.19, 0.63] | 0.415 | 0.319 | 0.318 |
| Outcome calibration error | 0.111 | 0.105 | 0.111 | 0.137 | 0.124 | 0.176 | 0.163 |
| Pass rate | 0.667 | 0.614 | 0.582 | 0.529 | 0.582 | 0.556 | 0.595 |
| USI_5 | 84.0 ± 3.5 | 87.8 ± 3.3 | 85.3 ± 2.3 | 80.0 ± 5.4 | 86.2 ± 1.6 | 83.6 ± 2.3 | 81.6 ± 4.1 |
| Trajectory AUROC (human floor acc p95 0.538) | 0.50 | 0.542 | 0.683 | 0.745 | 0.693 | 0.678 | 0.752 |
| User turns (humans 10.1) | 10.1 | 8.5 | 8.4 | 8.3 | 9.2 | 7.6 | 7.3 |

All 88 unseen tasks, Haiku agent (arms that were run on all 164 tasks):

| 88 unseen tasks | Humans | clone3 | zt1 | v3 Gemini |
|---|---|---|---|---|
| Agreement | 0.701 | 0.625 [0.51, 0.73] | 0.659 [0.56, 0.75] | 0.705 [0.60, 0.81] |
| r | 0.449 | 0.319 [0.12, 0.50] | 0.401 [0.22, 0.56] | 0.398 [0.21, 0.57] |
| Calibration error | 0.121 | 0.061 | 0.114 | 0.148 |
| USI_5 | 88.6 ± 4.1 | 88.9 ± 3.0 | 79.9 ± 2.1 | 88.7 ± 2.2 |
| Trajectory AUROC | 0.50 | 0.669 | 0.773 | 0.766 |

On the 41 tasks that were in training, clone3 is not better (GPT-5.2: agreement 0.659, r 0.326,
AUROC 0.552; Haiku: 0.585, 0.353, 0.559), so the leak did not inflate outcome numbers; with
Haiku the trajectory detector is lower on seen tasks (0.559 vs 0.683), which is a leak effect.

What changes: (a) every "held-out" whole-conversation number reported before this section is on
a 92-task list that is 45% training tasks and is superseded by the tables above; (b) with the
matched agent, on unseen tasks, the trajectory detector is at the human floor (0.542) and
agreement and USI are at or above the human values, but on only 51 tasks; (c) with Haiku the
outcome measures of clone3 are no better than the v3 Gemini baseline or zt1; clone3's advantage
there is USI and trajectory. (d) C13 (T=0.7): no outcome gain, worse trajectory and USI —
rejected. (e) Memorisation on the corrected split: exact copies 0.27–0.30% for clone3 vs 0.22%
held-out humans, 0.17% zt1, 0.08% v3; 8-word-run share 4.2–4.5% vs humans 7.1%.

Missing for a clean matched-agent claim: GPT-5.2 rollouts on the other 37 unseen tasks.

## C15: clone3 with the matched GPT-5.2 agent on all 88 unseen tasks (6 Dec)

Added 3 trials on the 37 unseen tasks C10 did not cover (`gpu/heldout_task_keys_tau2_rest37.json`),
scored together with C10 on `heldout_task_keys_tau2_v2.json` (264 conversations).

| 88 unseen tasks, GPT-5.2 agent | Humans | clone3 |
|---|---|---|
| Agreement with human majority | 0.701 | 0.682 [0.58, 0.77] |
| Per-task outcome r | 0.449 | 0.392 [0.21, 0.57] |
| Outcome calibration error | 0.083 | 0.178 |
| Pass rate | 0.629 | 0.602 |
| USI_5 | 88.6 ± 4.1 | 89.3 ± 2.9 |
| Trajectory detector AUROC (accuracy; human floor acc p95 0.546) | 0.50 | 0.622 (acc 0.581 [0.54, 0.62]) |
| User turns | 10.2 | 8.5 |

r passes the 0.35 target and its interval contains the human value. The trajectory detector is
above the floor on 88 tasks (0.622); the 0.542 on the 51-task subset did not hold. Conversations
remain about 1.7 user turns shorter than humans'.

## C14 (clone6): combined-mix retraining — not adopted (7 Dec)

Antigravity trained clone6: SFT on `c14_mix_train.jsonl` (stopped by the 4.5 h cap at 7,616 of
10,403 rows) plus the same 144-pair preference round as clone3. Its own evaluation timed out with
only the airline half complete; C16 reran the retail half (63 tasks, 1 trial). Agent for both
models is the local base Qwen3.8-27B (no API spend), so these numbers compare clone6 with clone3
only; they are not comparable with the GPT-5.2 or Haiku tables.

| 88 unseen tasks, local Qwen agent (airline 3 trials, retail 1 trial) | Humans | clone3 | clone6 |
|---|---|---|---|
| Agreement with human majority | 0.701 | 0.568 [0.47, 0.66] | 0.602 [0.50, 0.69] |
| Per-task outcome r | 0.449 | 0.143 [-0.06, 0.35] | 0.259 [0.05, 0.46] |
| Pass rate | 0.629 | 0.602 | 0.598 |
| USI_5 | 88.6 | 84.7 ± 3.1 | 85.3 ± 2.0 |
| Trajectory AUROC | 0.50 | 0.781 | 0.778 |
| User turns | 10.2 | 9.5 | 8.3 |
| Single replies: text / embedding detector, TV (floor 0.567 / 0.614 / 0.112) | – | 0.574 / 0.554 / 0.073 | 0.620 / 0.597 / 0.085 |

By domain the direction flips: airline (25 tasks, 3 trials) r 0.730 for clone3 vs 0.519 for
clone6, agreement 0.84 vs 0.64, AUROC 0.634 vs 0.721; retail (63 tasks, 1 trial) r -0.049 vs
0.163, agreement 0.46 vs 0.59, AUROC 0.831 vs 0.866. Intervals overlap everywhere. clone6 is
clearly worse on single replies and has shorter conversations (8.3 vs 9.5 turns), the opposite of
what is needed. Decision: keep clone3.

Method note: with the local agent clone3 scores r 0.143 and AUROC 0.781, against 0.392 and 0.622
with GPT-5.2 on the same tasks. The free local-agent gate is a weak proxy for the matched-agent
result and cannot by itself accept or reject a candidate on outcome measures.
