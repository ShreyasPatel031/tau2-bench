# Model card (draft): clone3 user simulator for tau2-bench

Status: draft for owner review. Not released. Release needs the owner's decision and a heads-up
to the TAU-USI authors.

## What it is

A LoRA adapter (rank 16) on Qwen3.8-27B that plays the customer in tau2-bench airline and retail
tasks. One model call per turn. Serving configuration used for every number below: vLLM, FP8,
one A100-40GB, temperature 1.0, top_p 0.95, thinking off.

## Intended use

Research and evaluation of customer-service agents. Not for deployment against real customers,
and not for impersonating real people.

## Training data

- Supervised fine-tuning on the calibration half of TAU-USI plus permissively licensed dialogue
  data, then one length-normalised preference-tuning round on 144 pairs.
- **This model was trained on TAU-USI under special permission from the dataset authors
  (Zhou et al., 2026).** Raw TAU-USI data is not redistributed with this model or repository.
- The TAU-USI evaluation half (92 tau2 task keys) was never used for training or pair mining.

## Results (92 held-out tasks, 3 trials)

| | Humans | clone3, GPT-5.2 agent | clone3, Haiku 4.5 agent |
|---|---|---|---|
| Single-turn text detector accuracy | 0.567 | 0.574 [0.542, 0.603] | same replies |
| Single-turn embedding detector accuracy | 0.614 | 0.554 | same replies |
| RoBERTa pair detector, identifiers masked (chance 0.50) | – | 0.586 [0.550, 0.620] | same replies |
| Conditional TV | 0.112 | 0.073 | same replies |
| Outcome calibration error (ECE) | 0.094 | 0.098 | 0.149 |
| USI_5 | 89.2 ± 1.3 | 90.4 ± 0.9 | 87.8 ± 1.4 |
| Agreement with human majority outcome | 0.717 | 0.707 [0.620, 0.794] | 0.598 [0.500, 0.696] |
| Outcome correlation r | 0.439 | 0.330 [0.151, 0.514] | 0.293 [0.103, 0.466] |
| Task pass rate | 0.656 | 0.587 | 0.507 |
| Whole-conversation detector AUROC | 0.50 | 0.622 | 0.647 |

Humans in TAU-USI talked to a GPT-5.2 agent, so the GPT-5.2 column is the matched comparison.
Blind test: one rater picked the simulator in 20 of 40 single-turn pairs.
Telecom (never seen in training): 336 of 336 user tool calls valid on 40 tasks.

## Companion result: same recipe without TAU-USI

Adapter trained on 6,000 non-TAU-USI rows only, Haiku 4.5 agent, all 164 tasks, 3 trials:
single-turn text detector 0.608, embedding detector 0.601, USI_5 82.4 ± 1.8, agreement 0.646,
outcome r 0.371 [0.207, 0.516], whole-conversation AUROC 0.779, telecom 321 of 321 user tool
calls valid. TAU-USI training mainly improves style match and whole-conversation
detectability; outcome measures are within each other's intervals.

## Known limitations

- Conversations are about 2 user turns shorter than human ones, and the simulator gives up
  earlier on tasks that fail (10.2 vs 13.5 user turns).
- After the agent first refuses something, participants keep going for about 8 more turns on
  tasks that fail; the simulator for about 7. Failing simulator conversations end on a transfer
  to a human agent more often (rough regex estimate: 21% vs 5%).
- One blind rater felt the simulator recounts details too completely. Measured disclosure rates
  are within about 2 points of participants (gives a value when asked: 28.0% vs 27.4%).
- Whole conversations are detectable above chance (AUROC 0.62–0.65).
- Outcome correlation is below the human ceiling, with a wide interval.
- Evaluated on two domains and 92 held-out tasks; one blind rater.

## Memorisation

Replies on held-out tasks compared with the 2,608 calibration-half replies used for training
(`run_memorisation_check.py`; scenario wording is not excluded, so shared phrases include task
vocabulary).

| | exact copy of a training reply (8+ words) | shares an 8-word run | longest shared run, p99 / max (words) |
|---|---|---|---|
| Held-out participants | 0.07% | 5.7% | 10 / 17 |
| clone3, Haiku agent | 0.34% | 4.4% | 9 / 19 |
| clone3, GPT-5.2 agent | 0.25% | 5.0% | 8 / 13 |
| Same recipe, no TAU-USI | 0.08% | 3.2% | 8 / 17 |

Phrase overlap is at or below what held-out participants show. Exact copies are rare (3–4 per
1,200 replies) but more frequent than in arms that never saw TAU-USI.

## Citation

Cite TAU-USI (Zhou et al., 2026) and tau2-bench when using this model.
