# A behaviorally calibrated user simulator for tau2-bench: results draft

Status: working draft, 30 Nov 2026; Phase 3 results added 1 Dec 2026 (section 9). Every number comes from a committed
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
5. **Per-task agreement with human outcomes is not established.** With the
   corrected task join, correlation with human pass rates rises under the
   calibrated user for four of five agents (all five on airline), but no single
   difference is significant at one trial per task, and agreement with the
   human majority outcome does not improve. None of these agents is the one the
   humans used (GPT-5.2).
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

Agreement with the TAU-USI human outcome on the same task (humans: 64.0% pass
with a GPT-5.2 agent; ceiling = one annotator against the other two: agreement
0.738, correlation 0.474).

Correction, 30 Nov: an earlier version of this table joined TAU-USI tasks to
tau2 tasks by raw task number. TAU-USI uses tau-bench v1 numbering, and only 96
of 164 tasks (1 of 50 airline) share a number with tau2. All numbers below use
the bijective scenario join (`tau_usi_join.py`), which the scripts now assert.
The earlier conclusion that the calibrated user lowers agreement with humans
was an artefact of that bug and is withdrawn.

| Agent | r all, stock | r all, full | r airline, stock | r airline, full | r retail, stock | r retail, full | Agree, stock | Agree, full |
|---|---|---|---|---|---|---|---|---|
| Claude Sonnet 4.6 | 0.24 | 0.26 | 0.23 | 0.33 | 0.22 | 0.22 | 0.69 | 0.69 |
| DeepSeek V4.1 Flash | 0.26 | 0.27 | 0.35 | 0.39 | 0.22 | 0.23 | 0.69 | 0.67 |
| Gemini 2.5 Pro | 0.32 | 0.26 | 0.30 | 0.45 | 0.34 | 0.23 | 0.67 | 0.62 |
| Claude Haiku 4.5 | 0.17 | 0.24 | 0.22 | 0.39 | 0.12 | 0.16 | 0.62 | 0.64 |
| Gemini 2.5 Flash | 0.16 | 0.22 | 0.29 | 0.30 | 0.12 | 0.22 | 0.60 | 0.57 |

Correlation (r) is Pearson between the arm's pass (0/1) and the human pass rate
per task. On airline (50 tasks) all five agents correlate better with humans
under the calibrated user; on retail (114 tasks) two improve, two are flat and
one falls. Over all 164 tasks four of five improve. Agreement with the human
majority rises for one agent, is unchanged for one and falls for three. With
one trial per task the 95% interval on r is about +/-0.15 (wider per domain),
so none of these differences is individually significant; the consistent
airline direction is the main signal.

2x2 on the Gemini 2.5 Flash agent (style x behavior):

| User arm | Pass^1 | r with human pass rate [95% CI] | Agree with human majority | ECE (5 bins) |
|---|---|---|---|---|
| stock | 0.555 | 0.16 [0.008, 0.305] | 0.60 | 0.21 |
| style | 0.512 | 0.16 [0.026, 0.303] | 0.56 | 0.25 |
| ledger | 0.421 | 0.17 [0.019, 0.319] | 0.56 | 0.30 |
| full | 0.476 | 0.22 [0.08, 0.364] | 0.57 | 0.33 |

One known cause of lost tasks, fixed in v6, was the simulated user accepting an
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

**Correction (1 Dec 2026).** The telecom column above is invalid: the Qwen
server parsed only JSON tool calls, and Qwen emits an XML form, so the user's
telecom tool calls were dropped. With the parser fixed, base Qwen scores 0.533
overall on the gate (airline 0.733, retail 0.667, telecom 0.200, 5.7 user tool
calls per telecom task). The Qwen full row was not rerun.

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
- Phase 3 report: `CHECKPOINT2_REPORT.md`

## 9. Phase 3 (1 Dec 2026): trained open-model arms and a learned humanizer

Full tables and deviations are in `CHECKPOINT2_REPORT.md`. Summary:

- **Single-pass LoRA (SFT, SFT + DPO) on Qwen3.8-27B is not usable.** SFT has
  the lowest text-detector score of any arm (0.764 on TAU-USI) but ignores the
  task scenario: 164-task Pass^1 falls from 0.591 to 0.335 and behavior
  distance rises to 0.199. DPO with a summed log-probability margin collapsed
  reply length (2.9 words) and raised detectability (0.933).
- **A scenario-blind LoRA humanizer** (stiff draft to real ABCD customer turn,
  13,821 training pairs) keeps task success and behavior but changes wording
  only slightly:

| Arm (TAU-USI eval) | Text | Embedding | Behavior distance |
|---|---|---|---|
| human vs human | 0.567 | 0.614 | 0.112 |
| Gemini full v6 | 0.839 | 0.697 | 0.093 |
| Gemini full + humanizer | 0.823 | 0.678 | 0.098 |
| Qwen base | 0.853 | 0.765 | 0.088 |
| Qwen base + humanizer | 0.804 | 0.682 | 0.102 |

| User, 164 tasks, Flash agent | Pass^1 | USI_5 | Outcome r | Trajectory classifier |
|---|---|---|---|---|
| Humans | 0.64 | 90.7 | 0.474 | |
| Gemini stock | 0.555 | 61.2 | 0.157 | 0.915 |
| Gemini full v6 | 0.476 | 78.4 | 0.222 | 0.828 |
| Gemini full + humanizer | 0.482 | 80.3 | 0.190 | 0.828 |
| Qwen base | 0.591 | 57.7 | 0.142 | 0.913 |
| Qwen SFT-only | 0.335 | 63.9 | 0.237 | 0.875 |
| Qwen base + humanizer | 0.683 | 62.4 | 0.211 | 0.907 |
| Qwen full + humanizer (68 of 164 tasks finished) | 0.588 | 67.0 | 0.234 | 0.827 |

- **Qwen full + humanizer finished only 68 tasks** (all 50 airline, 18 retail)
  in its time limit. On the 50 airline tasks USI_5 is 65.8 against 53.0 for
  base Qwen and 71.2 for Gemini full + humanizer.
- **Agent matching does not repair the calibration term of USI.** Against
  Claude Haiku 4.5 (Pass^1 0.57 to 0.63, close to the humans' 0.64) ECE stays
  at 0.24 to 0.26 and USI_5 at 78.4 to 78.9.
- **No arm reaches the human USI (about 91) or any detector's human floor.**
