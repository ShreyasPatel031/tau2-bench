# A behaviorally calibrated user simulator for tau2-bench: results draft

Status: working draft, 30 Nov 2026. Every number comes from a committed
aggregate under `results/`; TAU-USI text is never used in prompts, banks,
vectors or this repository.

## 1. Summary

We replace the stock tau2-bench user with `CalibratedUserSimulator`, which
(i) parses the scenario into a slot ledger and withholds lookup facts until the
agent asks, (ii) schedules one behavior per turn from human statistics in a
permissively licensed 3-domain bank, and (iii) rewrites the draft in the style
of a sampled human persona under a fact-retention guard.

What the evidence supports:

 This holds for a Gemini 2.5 Flash user. A stock
   Qwen3.8-27B user is already at the floor (0.088) and the ledger does not
   help it (0.145); see section 6.
2. **The calibrated user changes benchmark outcomes.** Across five agents from
   three families, Pass^1 on 164 tasks falls by 4 to 14 points, by different
   amounts per agent, and one adjacent pair of agents changes order.
3. **Scenario facts are preserved** (slot retention 99.8%).

What it does not support:

4. **Wording is not human.** A text classifier separates the simulator from
   humans 84% of the time on TAU-USI (floor 57%); a RoBERTa detector trained on
   5.4k pairs reaches 65% on TAU-USI and 85% on the 3-domain set.
5. **Per-task outcomes are not closer to human outcomes.** With every agent
   tested, agreement with the human majority outcome is no higher, and for the
   stronger agents lower, under the calibrated user than under stock. None of
   these agents is the one the humans used (GPT-5.2).
6. **Scheduled behavior is followed only 71% of the time on TAU-USI** (target
   85%); 87% on the 3-domain set.

## 2. Setup

- Simulator: `src/tau2/user/user_simulator_calibrated.py`, presets `off`
  (identical to stock), `style`, `ledger`, `full`. Results are for v6
  (commit `70ee740`) unless stated.
- Human reference: TAU-USI, 495 conversations on 165 tau-bench airline and
  retail tasks, three annotators per task, agent GPT-5.2. Split by task into a
  calibration half (920 contexts) and a locked evaluation half (1,050
  contexts). Used for evaluation and for one aggregate pacing rate only.
- Calibration bank: 15,000 labeled human turns, none from TAU-USI
  (Taskmaster-2 and MultiWOZ flights, ABCD retail, SGD and RealUserSim
  troubleshooting). `data/calibration_3domain/`.
- Rulers: teacher-forced single-turn generation on TAU-USI and on held-out
  bank contexts (`run_gate_rulers.py`); full tau2 rollouts
  (`run_tau2_gate.py`). Detector numbers are accuracy at telling the
  simulator's reply from the human's reply to the same context; 0.5 is chance
  and human-vs-human is the floor.

## 3. Single-turn fidelity, Gemini 2.5 Flash as user

TAU-USI evaluation half:

| Arm | Text detector | Embedding detector | Behavior distance | Draft compliance | Slot retention |
|---|---|---|---|---|---|
| human vs human | 0.567 [0.528, 0.602] | 0.614 | floor 0.112 (p95 0.143) | | |
| stock | 0.942 | 0.868 | 0.217 | | |
| style | 0.846 | 0.736 | 0.212 | | 1.000 |
| ledger | 0.922 | 0.821 | 0.091 | 0.719 | |
| full | 0.839 | 0.697 | 0.093 | 0.708 | 0.998 |

3-domain bank, held-out:

| Arm | Text detector | Embedding detector | Behavior distance | Draft compliance |
|---|---|---|---|---|
| human vs human | 0.529 | 0.582 | floor 0.143 (p95 0.179) | |
| stock | 0.922 | 0.830 | 0.262 | |
| style | 0.772 | 0.720 | 0.249 | |
| ledger | 0.877 | 0.800 | 0.269 | 0.882 |
| full | 0.757 | 0.708 | 0.259 | 0.867 |

The behavior gain is specific to TAU-USI; on the 3-domain set no arm improves
on stock. RoBERTa-6k (trained on 3-domain pairs of the tested arm, never on
TAU-USI): `full` 0.649 [0.617, 0.683] on TAU-USI, 0.851 [0.822, 0.882] on the
3-domain set; floors 0.50 to 0.56.

Compliance confusion matrices: `GATE1_SCORECARD.md`, section 5. The largest
failure is "answer exactly" (321 scheduled): 141 comply, 83 become partial or
don't-know answers, 65 add unrequested detail.

## 4. Whole conversations and outcomes

164 airline and retail tasks, user = Gemini 2.5 Flash, one trial, agent
temperature 0.

| Agent | Pass^1 stock | Pass^1 full | Change |
|---|---|---|---|
| Claude Sonnet 4.6 | 0.823 [0.762, 0.878] | 0.713 [0.640, 0.780] | -0.110 |
| DeepSeek V4.1 Flash | 0.720 [0.646, 0.793] | 0.579 [0.500, 0.652] | -0.141 |
| Claude Haiku 4.5 | 0.628 [0.555, 0.701] | 0.591 [0.518, 0.665] | -0.037 |
| Gemini 2.5 Pro | 0.591 [0.518, 0.665] | 0.524 [0.445, 0.604] | -0.067 |
| Gemini 2.5 Flash | 0.555 [0.476, 0.628] | 0.476 [0.402, 0.555] | -0.079 |

Ranking under stock: Sonnet, DeepSeek, Haiku, Pro, Flash. Under the calibrated
user: Sonnet, Haiku, DeepSeek, Pro, Flash. The Haiku / DeepSeek swap is within
the confidence intervals.

Agreement with the TAU-USI human outcome on the same task (humans: 63.4% pass
with a GPT-5.2 agent; ceiling = one annotator against the other two):

| Agent | Agree with human majority, stock | full | Correlation with human pass rate, stock | full |
|---|---|---|---|---|
| human ceiling | 0.738 | | 0.479 | |
| Claude Sonnet 4.6 | 0.646 | 0.561 | 0.146 | 0.017 |
| DeepSeek V4.1 Flash | 0.640 | 0.610 | 0.189 | 0.158 |
| Gemini 2.5 Pro | 0.598 | 0.518 | 0.183 | 0.015 |
| Claude Haiku 4.5 | 0.537 | 0.561 | 0.012 | 0.072 |
| Gemini 2.5 Flash | 0.537 | 0.494 | 0.054 | 0.094 |

The calibrated user makes tasks harder, but not on the tasks where humans
failed. One known cause, fixed in v6, was the simulated user accepting an
offered hand-off with its request open (Pass^1 0.396 before the fix, 0.476
after, Gemini Flash agent). After the fix the user still says about half as
much per conversation as the stock user.

Whole-conversation classifier (user-side sequence features, Gemini Flash
agent; human-vs-human floor 0.49): stock 0.909, full 0.832, ledger 0.816.

## 5. USI

The repository's `tau2.metrics.user_fidelity` is a keyword re-implementation
of the TAU-USI paper's index. Two defects were found and are documented in
`run_usi_same_extractor.py` and `run_usi_paper_layout.py`:

- it compared keyword counts on simulators with the paper's published human
  rates, which come from a different extractor, so real humans scored 68.3
  against their own reference;
- its dimension layout differs from the paper's, and it omits the
  calibration-error term.

With the same extractor on both sides, in the paper's D1 to D4 layout, each
simulator scored against the three human batches (164 tasks, Gemini Flash
agent):

| | D1 | D2 | D3 | D4 | Mean |
|---|---|---|---|---|---|
| human batch vs batch (this extractor) | 96.2 | 98.4 | 86.0 | 77.5 | 89.5 |
| human row in the paper (Table 1) | 87.4 | 97.9 | 88.0 | 93.5 | |
| stock | 57.0 | 77.8 | 45.3 | 42.8 | 55.7 |
| ledger | 62.1 | 92.1 | 76.6 | 78.0 | 77.2 |
| full | 69.7 | 93.0 | 77.9 | 75.2 | 79.0 |

Our extractor does not reproduce the paper's human row (D1 and D4 differ by 9
and 16 points; our keyword lists find a pivot in 1.8% of human turns where the
paper states 8.4%). The paper publishes neither code nor word lists and uses a
proprietary lexicon, so these are not the paper's USI values. The direction is
stable under every variant computed: stock is far below the calibrated arms,
which are below humans.

## 6. Open model (Qwen3.8-27B, 4-bit, self-hosted)

Steering sweep, 120 3-domain dev contexts, decode-only activation steering
with one vector per scheduled behavior:

| Arm | Planned turns | Draft compliance | Slot retention | Text detector (5-fold) |
|---|---|---|---|---|
| stock | | | | 0.76 |
| full, alpha 0 | 100% | 0.82 | 1.00 | 0.78 |
| full, alpha 0.05 | 100% | 0.80 | 1.00 | 0.73 |
| full, alpha 0.1 | 100% | 0.82 | 1.00 | 0.72 |
| full, alpha 0.2 | 100% | 0.78 | 1.00 | 0.76 |

The ledger runs on the open model with compliance near 0.80. Steering has no
detectable effect at these strengths (differences are within roughly 0.08 at
n = 120).

TAU-USI evaluation half, Qwen as the user (1,970 contexts generated per arm,
no errors):

| Arm | Text detector | Embedding detector | Behavior distance | Draft compliance | Slot retention |
|---|---|---|---|---|---|
| human vs human | 0.567 | 0.614 | floor 0.112 | | |
| Qwen stock | 0.853 [0.83, 0.877] | 0.765 | 0.088 | | |
| Qwen full, alpha 0 | 0.795 [0.767, 0.822] | 0.679 | 0.145 | 0.719 | 0.9961 |

Stock Qwen is already inside the human behavior floor (it writes
13.5 words per turn and over-answers in
6.9% of replies, against 24% for
stock Gemini). The ledger does not improve Qwen's behavior mix; it raises the
distance to 0.145. It does lower detectability
somewhat and keeps facts. So the behavior gain reported in section 3 is a fix
for the stock Gemini user's verbosity, not a general property of the ledger.

45-task gate, Qwen as the user, Gemini 2.5 Flash agent (15 tasks per domain;
runs that ended in infrastructure errors are excluded):

| Arm | airline | retail | telecom | Overall |
|---|---|---|---|---|
| Qwen stock | 0.533 | 0.8 | 0.214 (n=14) | 0.523 (n=44) |
| Qwen full | 0.6 | 0.333 | 0.25 (n=12) | 0.405 (n=42) |

At 15 tasks per domain these differences are not statistically resolved. The
steered TAU-USI run was not carried out: the sweep above showed no effect of
steering, and Qwen generation ran at about 1.4 contexts per minute per GPU.

## 7. Limitations

- Outcome comparisons with humans use agents other than the one the humans
  talked to. The TAU-USI paper does the same in its robustness check and
  reports that absolute values are not comparable across agents.
- One trial per task; confidence intervals are about 0.07 on Pass^1.
- The simulator's internal behavior check uses the same eight categories as
  the compliance labeler, so compliance is partly self-graded. Detector and
  outcome numbers are independent of it.
- One pacing rate (0.63) is an aggregate from the TAU-USI calibration half.
- The 3-domain bank's telecom rows are mostly crowd paraphrases (SGD).
- No blind human test and no independent hidden classifier have been run on
  the final arms.
- USI as defined in the paper cannot be reproduced exactly (section 5).

## 8. Where things are

- Scorecard with confusion matrices: `GATE1_SCORECARD.md`
- Aggregates: `results/gate_rulers/`, `results/gate45/`, `results/roberta6k/`,
  `results/disc_trajectory/`, `results/outcomes/`, `results/usi/`,
  `results/steer/`
- Roadmap being followed: `PUBLICATION_ROADMAP_AND_AUDIT.md`
