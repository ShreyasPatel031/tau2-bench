# Checkpoint 3 report: fix loop after the Checkpoint 2 audit

2 December 2026. All runs here use Gemini 2.5 Flash as the user model. Nothing
was run with the OpenAI key. No multi-trial 278-task matrix was run.

## 1. Result

| USI_5 | Humans (batch vs batch) | Stock user | Ledger (Checkpoint 2) | Ledger + surface profile v3 |
|---|---|---|---|---|
| All 164 tasks, Haiku 4.5 agent | 91.2 ± 0.6 | 61.3 | 81.6 | **88.7 ± 1.5** (3 trials) |
| All 164 tasks, Flash agent | 91.2 ± 0.6 | 62.1 | 80.6 | 86.6 ± 1.4 (2 trials) |
| Held-out half of tasks, Haiku agent | 89.2 ± 1.3 | 61.2 | 83.4 | **87.2 ± 2.1** (3 trials) |
| Held-out half of tasks, Flash agent | 89.2 ± 1.3 | 64.0 | 77.0 | 84.5 ± 1.3 (2 trials) |

On the half of tasks not used for calibration, with the agent whose pass rate
is closest to the humans' agent, the simulator's USI_5 interval overlaps the
human batch-vs-batch interval. Style and behaviour (mean of D1 to D4) are 87.4
against 87.8. The remaining difference is calibration (ECE 0.133 against
0.051).

Two things are **not** at the human level:

- **Single-turn wording.** The pair text detector on the held-out half is
  0.792 (0.839 before; human floor 0.567). The embedding detector is 0.660
  (floor 0.614). Behaviour distance is 0.107 (floor 0.112).
- **Outcome agreement per task.** Correlation with human pass rates did not
  improve (section 5).

## 2. What changed

1. **ECE binning fixed** (`run_usi_paper_layout.py`, `run_outcome_alignment.py`).
   Bins used the mean of the one-trial arms being scored. They now use an
   index independent of both compared series. Worth 1.5 to 3 USI points; it
   also showed that agent matching does lower ECE.
2. **Surface profile** (`surface_profile="tauusi_calib"` in
   `CalibratedUserSimulator`, off by default). A deterministic pass after the
   rewrite that moves surface habits to human rates, plus two scheduler scales
   and a final role-inversion scrub:

   | Habit | Humans | Simulator before |
   |---|---|---|
   | Opening turn starts with a greeting | 78% | 30% |
   | Turn ends with a period | 26% | 44% |
   | No capital letters | 27% | 11% |
   | No punctuation at all | 40% | 27% |
   | Contractions | 19% | 27% |
   | "Yes," / "No," with comma | 4.2% | 10.1% |
   | Starts with ok / okay | 3.7% | 9.4% |
   | Thanks | 3.7% | 8.6% |
   | Typographic apostrophe | 4.8% | 0.1% |
   | Dash in turn | 1.1% | 0.1% |
   | Bare acknowledgement ("yes", "ok") | 14.5% | 7.6% |
   | Pushback turns (rollouts) | 1.5% | 2.9% |
   | Clarifying questions (rollouts) | 0.45% | 0.86% |
   | Role inversion ("anything else I can help you with?") | 0% | 0.06 to 0.2% |

3. **`--half eval`** in `run_usi_paper_layout.py` scores only tasks of the
   held-out half (same task split as the rulers).

## 3. Disclosure: use of TAU-USI

- The surface profile is fitted on TAU-USI. It uses the scalar rates in the
  table above and nothing else: no TAU-USI text is in prompts, banks, training
  data or the repository. The owner approved calibration on TAU-USI aggregates
  on 2 December 2026. This is in addition to the one aggregate disclosed
  earlier (`multi_q_full_rate = 0.63`).
- The first nine rates were measured on the calibration half. The last five
  (dash, bare acknowledgement, pushback, clarifying question, role inversion)
  are USI's own reference rates over all human conversations, so the all-task
  USI is partly circular. **The held-out-half number is the one to cite**; the
  held-out conversations still contributed to those five reference rates, so
  a strictly clean version would re-derive them from the calibration half
  only. Not done.
- While diagnosing, ten TAU-USI pairs were sampled without filtering to the
  calibration half, so some held-out text was read once. Nothing from it was
  used. All later inspection was restricted to the calibration half.
- **No fine-tuning on TAU-USI.** The dataset's gated terms forbid training,
  fine-tuning or "otherwise improving" any LLM with it. Statistics-driven
  post-processing changes no model weights; that this is permitted is our
  reading, not something the terms state.

## 4. What did not work

Tuning half of TAU-USI (369 contexts), text detector, lower is better:

| Variant | Text | Note |
|---|---|---|
| Ledger as at Checkpoint 2 | 0.795 | |
| Guard relaxed to IDs / numbers / polarity | 0.797 | airline pass rate 0.64 → 0.50 (n = 50) |
| Compressive rewrite prompt | 0.829 | |
| Both | 0.909 | 6.4 words per turn; humans 11.7 |
| "Fit" rewrite (length follows draft, keep-hints, safer fallback) | 0.827 | |
| Surface profile v1 / v2 / v3 | 0.757 to 0.766 / 0.805 / 0.722 | two v1 runs differ by 0.01 |

Held-out half:

| Variant | Text | Embedding | Behaviour TV |
|---|---|---|---|
| Human floor | 0.567 | 0.614 | 0.112 |
| Ledger (same code) | 0.839 | 0.668 | 0.093 |
| Surface v1 | 0.802 | 0.653 | 0.085 |
| Surface v2 | 0.804 | 0.661 | 0.095 |
| Surface v3 | 0.792 | 0.660 | 0.107 |
| Fit + surface v1 | 0.822 | 0.699 | 0.079 |
| LoRA humanizer + surface v1 | 0.824 | 0.676 | 0.094 |
| Compressive LoRA humanizer (no surface profile) | 0.799 | 0.645 | 0.078 |

Findings against the audit's diagnosis:

- **Compression is the wrong direction on TAU-USI.** Its participants write
  11 to 12 word full sentences; ABCD customers write 7 to 8 word fragments.
  The ledger arm already matched TAU-USI length. The "drafts are too long"
  diagnosis holds for ABCD and for base Qwen, not here.
- **The slot guard does reject a lot** (25% of turns fall back to the
  unrewritten 26-word draft while rewritten turns average 7 words), but
  neither relaxing it nor replacing the fallback improved the detector.
- **The 1:1 fine-tuned rewriter does not beat the prompt rewriter** once the
  surface profile is on (0.824 against 0.792).
- **The compressive fine-tuned rewriter does help, contrary to what the
  prompt-compression result suggested.** Alone, without the surface profile,
  it scores 0.799 text / 0.645 embedding / TV 0.078 on the held-out half: as
  good as the prompt rewriter with the profile, and the best embedding and
  behaviour scores of any arm. It was trained on ABCD only. Its combination
  with the surface profile and its 164-task rollout were started afterwards
  (results in section 10 when available).

## 5. Outcomes and trajectories (164 tasks)

| User | Agent | Pass rate | Outcome r | Agree with human majority | Trajectory classifier, balanced acc / AUROC |
|---|---|---|---|---|---|
| Humans | GPT-5.2 | 0.64 | 0.474 (ceiling) | 0.738 | chance = 0.5 |
| Stock | Flash | 0.555 | 0.157 | 0.604 | 0.876 / 0.957 |
| Ledger | Flash | 0.476 | 0.222 | 0.573 | 0.723 / 0.852 |
| Ledger + surface v3 (2 trials) | Flash | 0.457 | 0.253 | 0.604 | 0.740 / 0.823 |
| Stock | Haiku | 0.628 | 0.172 | 0.616 | 0.880 / 0.944 |
| Ledger | Haiku | 0.591 | 0.242 | 0.640 | 0.642 / 0.772 |
| Ledger + surface v3 (3 trials) | Haiku | 0.543 | 0.199 | 0.591 | 0.723 / 0.781 |

- The surface profile changes how turns look, not which tasks succeed. Outcome
  correlation moves within its interval (about ± 0.15).
- The calibrated user is harder than the humans were: 0.54 with Haiku and 0.46
  with Flash against 0.64. That is the source of the remaining ECE.
- The whole-conversation classifier still separates simulator from human
  (AUROC about 0.78 to 0.82); the surface profile did not move it.

## 6. USI by dimension (Haiku agent, 3 trials)

| | D1 | D2 | D3 | D4 | ECE | USI_5 |
|---|---|---|---|---|---|---|
| Humans, all tasks | 96.2 | 98.4 | 86.0 | 81.0 | 0.057 | 91.2 |
| Surface v3, all tasks | 93.4 | 94.6 | 84.0 | 82.0 | 0.106 | 88.7 |
| Humans, held-out half | 93.6 | 97.4 | 75.8 | 84.3 | 0.051 | 89.2 |
| Surface v3, held-out half | 92.5 | 94.6 | 82.1 | 80.4 | 0.133 | 87.2 |

D3 and D4 are built from rare events (accusations occur in 0.14% of human
turns) and move by 5 to 10 points between single-trial runs.

## 7. Gate #6

The gate was USI_5 about 88 to 91. With the Haiku agent the all-task value is
88.7 and the held-out value 87.2 against a human 89.2 on the same tasks.
Whether that passes is the owner's call; the caveats are section 3
(calibrated on TAU-USI aggregates), the agent (not the humans' GPT-5.2), and
that USI is our reimplementation.

## 8. Not done / next

1. **Matched GPT-5.2 run** (164 tasks, 3 trials, stock against surface v3).
   This is now the most informative run because the remaining gap is the
   calibration term. It needs the owner's go-ahead for the OpenAI key.
2. Third Flash trial: one airline task hung and the run was cut; Flash numbers
   are 2 trials.
3. Re-derive the five rollout-level rates from the calibration half only.
4. Open model: the ledger and the surface profile are model-independent and
   have not yet been run on Qwen; that needs faster serving first (68 of 164
   tasks in 4 hours at Checkpoint 2).
5. Fair-RoBERTa floor fix and the blind human spot-check.
6. Wording: no arm is near the single-turn floor.

## 9. Files

- Aggregates: `results/usi/usi_c3_final_all.json`, `usi_c3_final_eval.json`,
  `usi_c3.json`, `usi_c3_v3*.json`, `results/outcomes/outcome_c3.json`,
  `results/disc_trajectory/disc_trajectory_c3.json`,
  `results/gate_rulers/tauusi*c3*`.
- Code: `SURFACE_PROFILES`, `apply_surface_profile`, `guard_mode`,
  `realize_mode` in `src/tau2/user/user_simulator_calibrated.py`;
  `build_humanizer_data.py --mode compress`; `gpu/c3_jobs_*.sh`.

## 10. Compressive humanizer with the surface profile (added 2 Dec, 07:05 UTC)

Held-out TAU-USI ruler, Gemini ledger brain:

| Rewriter | Text | Embedding | Behaviour TV |
|---|---|---|---|
| Prompt rewriter + surface v3 | 0.792 | 0.660 | 0.107 |
| Compressive LoRA humanizer alone | 0.799 | 0.645 | 0.078 |
| Compressive LoRA humanizer + surface v3 | **0.779** | 0.671 | 0.097 |

164 tasks, Claude Haiku 4.5 agent:

| User | Trials | Pass rate | USI_5 all | USI_5 held-out half | D1 | D4 | ECE | Outcome r | Trajectory AUROC | Words / turn |
|---|---|---|---|---|---|---|---|---|---|---|
| Humans | 3 | 0.64 | 91.2 | 89.2 | 96.2 | 81.0 | 0.057 | 0.474 | | 10.7 |
| Prompt rewriter + surface v3 | 3 | 0.543 | **88.7** | **87.2** | 93.4 | 82.0 | 0.106 | 0.199 | 0.781 | 11.6 |
| Compressive humanizer + surface v3 | 1 | 0.610 | 84.4 | 82.0 | 85.9 | 70.4 | 0.110 | 0.224 | 0.835 | 13.4 |

- The fine-tuned rewriter gives the best single-turn text score (0.779) but a
  lower USI in rollouts (84.4 against 88.7): D1 and D4 drop and turns are
  longer. The surface profile's probabilities were fitted to the prompt
  rewriter's output and were applied unchanged to the humanizer's; they were
  not re-fitted.
- The two rulers disagree about which arm is better, so neither rewriter is
  clearly ahead. The prompt rewriter + surface v3 stays the reference arm
  because it needs no GPU and has three trials.
- Single trials vary: one of the three prompt-rewriter trials alone gives pass
  rate 0.61, outcome r 0.326 and ECE 0.073; the three together give 0.543,
  0.199 and 0.106.
- All GPU VMs are deleted; the CPU runner is stopped.
