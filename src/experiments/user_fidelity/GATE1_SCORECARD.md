# Gate 1 scorecard — Gemini 2.5 Flash as user (Checkpoint 1)

All numbers are produced by `run_gate_rulers.py`, `run_tau2_gate.py`, `run_disc_trajectory.py` and `gpu/train_roberta_pairs.py` through `tau2.user.CalibratedUserSimulator`. TAU-USI is used as an evaluation ruler only (eval half reported; no TAU-USI text in prompts, banks, vectors or this repository). Detector numbers are accuracy at telling the simulator's reply from the human's reply to the same context; 0.5 is chance, and the human-vs-human row is the floor a perfect simulator would reach.

Code versions: `stock`/`style` and the first `ledger`/`full` rows are v5 (commit 3736e10). v6 (commit 70ee740) adds one planner rule: do not accept an offered hand-off while goals are open.

## 1. TAU-USI eval half (primary ruler, 1,050 contexts)

| Arm | Text detector (TF-IDF + style) [95% CI] | Embedding detector | Behavior distance (cond. TV) | Draft compliance | Slot retention | Words / turn |
|---|---|---|---|---|---|---|
| human vs human (floor) | 0.567 [0.528, 0.602] | 0.614 | – | – | – | – |
| stock (v5) | 0.942 [0.927, 0.958] | 0.868 | 0.217 | – | – | 24.3 |
| style (v5) | 0.846 [0.824, 0.868] | 0.736 | 0.212 | – | 1.0 | 21.5 |
| ledger (v5) | 0.932 [0.913, 0.949] | 0.814 | 0.099 | 0.711 | – | 14.7 |
| full (v5) | 0.821 [0.796, 0.849] | 0.68 | 0.093 | 0.704 | 0.9976 | 12.4 |
| ledger (v6) | 0.922 [0.904, 0.939] | 0.821 | 0.091 | 0.719 | – | 15.1 |
| full (v6) | 0.839 [0.811, 0.865] | 0.697 | 0.093 | 0.708 | 0.9976 | 12.7 |

Human behavior split-half floor (cond. TV): 0.112 (p95 0.143).

## 2. 3-domain permissive bank, held-out (secondary ruler: airline, retail, telecom)

| Arm | Text detector (TF-IDF + style) [95% CI] | Embedding detector | Behavior distance (cond. TV) | Draft compliance | Slot retention | Words / turn |
|---|---|---|---|---|---|---|
| human vs human (floor) | 0.529 [0.494, 0.562] | 0.582 | – | – | – | – |
| stock (v5) | 0.922 [0.899, 0.943] | 0.83 | 0.262 | – | – | 40.9 |
| style (v5) | 0.772 [0.732, 0.81] | 0.72 | 0.249 | – | 0.9989 | 31.5 |
| ledger (v5) | 0.871 [0.844, 0.898] | 0.783 | 0.248 | 0.886 | – | 11.8 |
| full (v5) | 0.768 [0.733, 0.806] | 0.716 | 0.271 | 0.883 | 0.9975 | 10.1 |
| ledger (v6) | 0.877 [0.849, 0.901] | 0.8 | 0.269 | 0.882 | – | 11.9 |
| full (v6) | 0.757 [0.723, 0.791] | 0.708 | 0.259 | 0.867 | 0.9976 | 11.0 |

Human behavior split-half floor (cond. TV): 0.143 (p95 0.179).

## 3. RoBERTa-6k (trained on ~5.4k 3-domain pairs, never TAU-USI; tested without further fitting)

| Test set | Trained on stock pairs | Trained on full (v5) pairs |
|---|---|---|
| tauusi_humanfloor (n=1050) | 0.557 [0.52, 0.592] | 0.502 [0.468, 0.538] |
| tauusi_stock (n=936) | 0.939 [0.926, 0.953] | 0.38 [0.345, 0.424] |
| tauusi_style (n=972) | 0.728 [0.692, 0.765] | 0.504 [0.466, 0.542] |
| tauusi_ledger (n=954) | 0.866 [0.845, 0.888] | 0.601 [0.566, 0.637] |
| tauusi_full (n=997) | 0.639 [0.601, 0.676] | 0.649 [0.617, 0.683] |
| bank3d_humanfloor (n=722) | 0.503 [0.464, 0.541] | 0.501 [0.464, 0.536] |
| bank3d_stock (n=669) | 0.925 [0.897, 0.952] | 0.688 [0.648, 0.724] |
| bank3d_style (n=661) | 0.663 [0.626, 0.699] | 0.793 [0.76, 0.825] |
| bank3d_ledger (n=668) | 0.774 [0.743, 0.808] | 0.817 [0.786, 0.847] |
| bank3d_full (n=673) | 0.522 [0.478, 0.563] | 0.851 [0.822, 0.882] |

Read the column whose training arm matches the tested arm. A detector trained on stock mostly learns stock's tells, so its score on `full` is a lower bound.

## 4. Outcomes (agent: Gemini 2.5 Flash, T=0)

### 164 airline + retail tasks (all TAU-USI-domain tasks)

| Arm | Pass^1 [95% CI] | USI (D1–D4) | Slot retention | Trajectory classifier acc. [95% CI] | Words / turn |
|---|---|---|---|---|---|
| stock+traj | 0.555 [0.476, 0.628] | 68.19 | – | 0.909 [0.886, 0.93] | 26.9 |
| full+traj | 0.396 [0.323, 0.476] | 63.53 | 0.9972 | 0.791 [0.762, 0.82] | 11.6 |
| full+traj6 | 0.476 [0.402, 0.555] | 66.95 | 0.9982 | 0.832 [0.808, 0.858] | 11.6 |
| ledger+traj6 | 0.421 [0.348, 0.5] | 61.42 | None | 0.816 [0.79, 0.843] | 15.1 |

Trajectory classifier human-vs-human floor: 0.489 (p95 0.534); humans average 10.7 words per turn and 10.3 turns. The TAU-USI humans talked to a GPT-5.2 agent, these rollouts use a Gemini agent, so part of the trajectory gap is the agent.

### 45-task gate (15 airline + 15 retail + 15 telecom)

| Arm | Pass^1 [95% CI] | airline | retail | telecom | USI (all) |
|---|---|---|---|---|---|
| stock | 0.467 [0.311, 0.622] | 0.533 | 0.533 | 0.333 | – |
| off | 0.467 [0.333, 0.6] | 0.733 | 0.533 | 0.133 | – |
| stock+rep2 | 0.489 [0.333, 0.644] | 0.667 | 0.533 | 0.267 | – |
| ledger | 0.378 [0.244, 0.533] | 0.6 | 0.4 | 0.133 | – |
| ledger+v2 | 0.467 [0.333, 0.6] | 0.733 | 0.4 | 0.267 | – |
| full+v3 | 0.4 [0.244, 0.556] | 0.6 | 0.467 | 0.133 | – |
| ledger+v3 | 0.422 [0.289, 0.578] | 0.533 | 0.533 | 0.2 | – |
| full+v4 | 0.378 [0.244, 0.511] | 0.533 | 0.4 | 0.2 | – |
| ledger+v4 | 0.378 [0.244, 0.533] | 0.6 | 0.333 | 0.2 | – |
| full+v5 | 0.422 [0.289, 0.578] | 0.667 | 0.4 | 0.2 | 65.84 |
| ledger+v5 | 0.356 [0.222, 0.511] | 0.467 | 0.4 | 0.2 | 58.75 |
| stock+rep3 | 0.4 [0.244, 0.533] | 0.667 | 0.467 | 0.067 | 62.0 |
| style+v5 | 0.378 [0.244, 0.533] | 0.533 | 0.4 | 0.2 | 70.63 |
| full+v6 | 0.378 [0.244, 0.533] | 0.533 | 0.4 | 0.2 | 63.79 |
| ledger+v6 | 0.4 [0.267, 0.556] | 0.6 | 0.4 | 0.2 | 66.92 |
| style+v6 | 0.467 [0.333, 0.6] | 0.733 | 0.467 | 0.2 | 72.55 |

Stock repeated three times ranges 0.40–0.49, so at 45 tasks no arm differs detectably from stock. Preset `off` uses a byte-identical prompt to stock.

## 5. Behavior compliance confusion matrix (scheduled behavior vs behavior realized in the draft)

Realized behavior is labeled by an external Gemini labeler (self-agreement 0.96 on a 351-draft sample). `opening` counts as compliant when realized as new_request / answer_exact / over_answer; `lookup_friction` when realized as partial_or_unknown; `close` when the stop token is emitted.

### TAU-USI eval half, full (v6) — compliance 0.708 (n=1011)

| Scheduled \ Realized | answer_exact | over_answer | partial_or_unknown | question_back | pushback | terse_ack | new_request | close | n |
|---|---|---|---|---|---|---|---|---|---|
| answer_exact | 141 | 65 | 83 | 2 | 2 | 20 | 8 | 0 | 321 |
| terse_ack | 17 | 16 | 7 | 3 | 11 | 210 | 32 | 0 | 296 |
| opening | 0 | 7 | 0 | 0 | 0 | 0 | 106 | 0 | 113 |
| partial_or_unknown | 1 | 4 | 84 | 2 | 0 | 0 | 3 | 0 | 94 |
| pushback | 1 | 1 | 0 | 1 | 46 | 1 | 7 | 0 | 57 |
| question_back | 4 | 1 | 1 | 31 | 0 | 1 | 4 | 0 | 42 |
| new_request | 2 | 7 | 0 | 1 | 8 | 3 | 15 | 0 | 36 |
| close | 0 | 1 | 0 | 0 | 1 | 20 | 0 | 4 | 26 |
| over_answer | 1 | 13 | 2 | 0 | 0 | 0 | 3 | 0 | 19 |
| lookup_friction | 0 | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 7 |

### TAU-USI eval half, ledger (v6) — compliance 0.719 (n=1008)

| Scheduled \ Realized | answer_exact | over_answer | partial_or_unknown | question_back | pushback | terse_ack | new_request | close | n |
|---|---|---|---|---|---|---|---|---|---|
| answer_exact | 134 | 48 | 97 | 2 | 1 | 18 | 8 | 0 | 308 |
| terse_ack | 11 | 16 | 5 | 5 | 7 | 211 | 34 | 0 | 289 |
| opening | 0 | 3 | 0 | 0 | 0 | 0 | 110 | 0 | 113 |
| partial_or_unknown | 1 | 9 | 91 | 1 | 1 | 1 | 3 | 0 | 107 |
| pushback | 1 | 2 | 1 | 1 | 42 | 4 | 5 | 0 | 56 |
| question_back | 3 | 3 | 0 | 32 | 1 | 1 | 6 | 0 | 46 |
| new_request | 1 | 9 | 0 | 0 | 10 | 2 | 16 | 0 | 38 |
| close | 0 | 0 | 0 | 0 | 0 | 20 | 0 | 6 | 26 |
| over_answer | 2 | 13 | 2 | 0 | 0 | 0 | 2 | 0 | 19 |
| lookup_friction | 1 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 6 |

### 3-domain held-out, full (v6) — compliance 0.867 (n=683)

| Scheduled \ Realized | answer_exact | over_answer | partial_or_unknown | question_back | pushback | terse_ack | new_request | close | n |
|---|---|---|---|---|---|---|---|---|---|
| terse_ack | 2 | 2 | 3 | 0 | 7 | 207 | 8 | 0 | 229 |
| answer_exact | 131 | 13 | 6 | 0 | 1 | 6 | 7 | 0 | 164 |
| close | 0 | 1 | 0 | 0 | 0 | 44 | 1 | 38 | 84 |
| question_back | 0 | 5 | 1 | 44 | 0 | 0 | 16 | 0 | 66 |
| new_request | 0 | 4 | 0 | 3 | 1 | 1 | 53 | 0 | 62 |
| opening | 0 | 0 | 0 | 0 | 0 | 0 | 36 | 0 | 36 |
| partial_or_unknown | 1 | 2 | 12 | 0 | 0 | 0 | 0 | 0 | 15 |
| pushback | 0 | 1 | 0 | 0 | 10 | 0 | 1 | 0 | 12 |
| over_answer | 0 | 10 | 0 | 0 | 1 | 0 | 0 | 0 | 11 |
| lookup_friction | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 4 |

