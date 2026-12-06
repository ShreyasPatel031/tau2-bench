# A human-calibrated open-model user simulator for tau2-bench: results draft v2

Date: 2026-12-06. Supersedes the summary of `RESULTS_DRAFT.md` (1 Dec). All numbers are from
`CHECKPOINT5_REPORT.md`; nothing here is new measurement.

## 1. Claim

A rank-16 LoRA on an open 27B model (Qwen3.8-27B, one call per turn, one A100-40GB) plays the
tau2-bench customer so that

1. **single replies are not told apart from real customers' replies** by a text detector, an
   embedding detector, a RoBERTa pair detector, or one blind human rater; and
2. **with the agent matched to the one the humans talked to (GPT-5.2), task outcomes agree with
   the human majority as often as another human does**, with human-level outcome calibration
   and USI.

It does **not** yet match humans over whole conversations: conversations are about two user
turns shorter, a trajectory detector reaches AUROC 0.62–0.65, and per-task outcome correlation
is below the human ceiling.

## 2. Setup

- Human reference: TAU-USI (495 conversations, 165 tasks, three participants per task, GPT-5.2
  agent), airline and retail. Tasks are split by hash; training used the calibration half only.
  Every number below is on the 92 held-out task keys unless stated.
- Simulator ("clone3"): supervised fine-tuning on the calibration half plus permissive dialogue
  data, then one length-normalised preference round on 144 pairs. Temperature 1.0, top_p 0.95.
- Floors and ceilings: human-vs-human for detectors; leave-one-participant-out for outcomes.

## 3. Single replies

| Detector (accuracy; lower is better) | Humans vs humans | clone3 vs humans |
|---|---|---|
| Text pair detector | 0.567 | 0.574 [0.542, 0.603] |
| Embedding pair detector | 0.614 | 0.554 |
| RoBERTa pair detector, identifiers masked | chance 0.50 | 0.586 [0.550, 0.620] |
| Blind human rater, 40 pairs | chance 0.50 | 0.50 (20 / 40) |

Conditional TV of reply-act distributions: 0.073 (human floor 0.112).

## 4. Whole conversations and outcomes (3 trials per task)

| | Humans | clone3, GPT-5.2 agent | clone3, Haiku 4.5 agent |
|---|---|---|---|
| Agreement with human majority outcome | 0.717 | 0.707 [0.620, 0.794] | 0.598 [0.500, 0.696] |
| Outcome calibration error | 0.094 | 0.098 | 0.149 |
| USI_5 | 89.2 ± 1.3 | 90.4 ± 0.9 | 87.8 ± 1.4 |
| Pass rate | 0.656 | 0.587 | 0.507 |
| Per-task outcome correlation r | 0.439 | 0.330 [0.151, 0.514] | 0.293 [0.103, 0.466] |
| Trajectory detector AUROC | 0.50 | 0.622 | 0.647 |
| User turns, passing / failing tasks | 11.5 / 13.5 | 9.1 / 10.2 | 8.7 / 10.1 |
| Tasks with mixed outcome across 3 | 43% | 54% | 46% |

The agent matters: the same simulator moves from 0.598 to 0.707 agreement when the agent is the
one the humans used. Comparisons of simulator and human pass rates across different agents are
not interpretable.

## 5. What the human data buys (ablation)

Same recipe trained with no TAU-USI data ("zt1", 6,000 non-TAU-USI rows), Haiku agent:

| | clone3 | zt1 |
|---|---|---|
| Text / embedding detector, TV (held-out) | 0.574 / 0.554 / 0.073 | 0.608 / 0.601 / 0.134 |
| USI_5 (held-out) | 87.8 ± 1.4 | 82.1 ± 2.6 |
| Trajectory AUROC (held-out) | 0.647 | 0.780 |
| Agreement / r (held-out) | 0.598 / 0.293 | 0.674 / 0.397 |
| All 164 tasks: agreement / r | 0.616 / 0.338 | 0.646 / 0.371 |
| Telecom, valid user tool calls | 336 / 336 | 321 / 321 |

Without human conversations from the benchmark the simulator is nearly as hard to spot one reply
at a time, but clearly easier to spot over a conversation and lower on USI. Outcome measures
overlap within their intervals; the data does not show that either is better there.

## 6. Negative results

- A second preference round against "over-disclosure" (C11) made the simulator more detectable
  (0.618) and changed nothing else. Its premise was a measurement error on our side: the
  human-side count used agent text that included tool output. Corrected, humans give a requested
  value 27.4% of the time and clone3 28.0%.
- A two-model hybrid and an earlier preference round (clone2) were slower or collapsed reply
  length.
- Greedy decoding (temperature 0), the harness default, produced repetition and inflated
  detectability; every earlier clone number at temperature 0 is superseded.

## 7. Limitations

- Shorter conversations and less persistence: after the agent's first refusal, participants
  continue about 8 turns on failing tasks, the simulator about 7; failing simulator
  conversations end on a transfer more often (rough estimate 21% vs 5%).
- Trajectory detector above chance; per-task outcome correlation below the human ceiling with a
  wide interval (92 tasks).
- Two domains, one benchmark, one blind rater on single turns only.
- Training data cannot be redistributed; the model is trained on TAU-USI under special
  permission (Zhou et al., 2026).
- Memorisation: phrase overlap with training replies is at the held-out human level (8-word
  runs 4.4–5.0% vs 5.7%); exact copies are 0.25–0.34% of long replies vs 0.07–0.08% for arms
  that never saw the data.

## 8. Open items before submission

1. Blind test on whole conversations with 3–5 raters.
2. Matched GPT-5.2 run for zt1 (owner decision, about 16 USD).
3. A third domain or agent for the outcome claims.
4. Heads-up to the TAU-USI authors.
