# User Simulator Fidelity & the Calibrated User Simulator

This page covers two additive tools:

- `tau2 user-fidelity` scores saved simulations against real-human reference panels.
- `calibrated_user_simulator` is a drop-in `--user` that makes user behavior closer to how humans behave and more consistent across user LLMs.

Neither changes the default `user_simulator`, any frozen benchmark manifest, or
`GUIDELINE_TEMPLATE_VERSION`.

## Quick start (two commands)

```bash
# 1. Score any saved tau2 run against the human reference panels
UV_FROZEN=1 uv run tau2 user-fidelity \
  data/tau2/results/final/gpt-4.1-2025-04-14_retail_default_gpt-4.1-2025-04-14_4trials.json \
  --embedding-model BAAI/bge-small-en-v1.5

# 2. Run tau2 with the calibrated user on any user LLM
UV_FROZEN=1 uv run tau2 run --domain telecom --benchmark none \
  --user calibrated_user_simulator \
  --user-llm gemini/gemini-2.5-flash \
  --agent-llm openai/gpt-4.1 --num-tasks 20
```

## `tau2 user-fidelity`

Implemented in `src/tau2/metrics/user_fidelity.py`. For a simulation file it reports:

- **D1–D6 behavioral panel**: communication style, information disclosure and pacing,
  clarification, error reaction, dual-control tool use, and outcome
  calibration. Each dimension is compared to each human panel with Sorensen-Dice,
  which gives the USI score.
- **Embedding geometry**: delexicalized `(agent turn -> user turn)` pairs are embedded
  with any LiteLLM or sentence-transformers model and projected onto 128 frozen
  anchors, so scores from different embedding models are comparable. The report
  includes RBF-MMD, Frechet distance, C2ST AUROC and k-NN precision/recall.

Human references: `ABCD v1.1` (MIT), `Salesforce/RealUserSim` (ODC-BY), and
published aggregate rates for `cmu-lti/tau-usi`. TAU-USI is CC-BY-NC with no LLM training
allowed, so it is used **only for held-out evaluation**: the shipped anchors and the
calibrated simulator contain no TAU-USI text.

## `calibrated_user_simulator`

`src/tau2/user/user_simulator_calibrated.py` subclasses `UserSimulator`. It uses the same
system prompt, scenario, tools and control tokens (`###STOP###`, `###TRANSFER###`,
`###OUT-OF-SCOPE###`) and adds three optional layers:

| Layer | What it does | Why |
| :--- | :--- | :--- |
| Dialogue-state controller | Classifies the latest agent turn (opening, single or multi question, confirmation, tool result, agent error/refusal, floor grant) and adds a short guidance note to that turn's generation. The note is not stored in history. | 65–69% of the human-vs-simulator gap depends on dialogue state: not ending when the agent offers to wrap up, hunting for checklist items at the end, claiming updates nobody made, and slipping into the agent role. |
| Scenario-blind realizer | Rewrites the text-only draft into human surface style. It sees only the agent's last message and the draft, never the scenario. Tool calls and control tokens bypass it. | Persona and style prompting inside the scenario prompt raises hallucinations. Separating the two stops style rules from leaking or overriding scenario facts. |
| Best-of-k anchor reranker | Proposes `k` rewrites and rejects any that drop or invent an entity, contain control tokens, or speak as the agent. Picks the one closest to human anchor turns and farthest from default-simulator anchors in the configured embedding space. Falls back to the draft. | Grounds style choices in data from real humans, under whatever embedding model you use. |

### Configuration

Pass options through `--user-llm-args` under `calibration`, or set the
`TAU2_CALIBRATED_USER_CONFIG` environment variable (JSON):

```bash
--user-llm-args '{"temperature": 0.0, "calibration": {"preset": "C", "rerank_k": 4, "embedding_model": "BAAI/bge-small-en-v1.5"}}'
```

| Preset | Controller | Realizer | k | LLM calls per text turn |
| :--- | :---: | :---: | :---: | :--- |
| `C` (default) | yes | yes | 4 | 2 (the realizer returns k variants in one call) |
| `A` | yes | yes | 1 | 2 |
| `B` | no | no | 4 | 4 full drafts, reranked |
| `controller_only` | yes | no | 1 | 1 |
| `off` | no | no | 1 | 1 (same as `user_simulator`) |

Other options: `embedding_model` (default `local/char-ngram-256`, which runs offline
with no API key), `realizer_llm` (defaults to `--user-llm`), `realizer_temperature`
(0.9), `anchor_top_n` (5), and `record_trace` (true).

With `record_trace` on, every user message stores
`raw_data["calibrated_user"]`: the dialogue state, the directive, the
draft, the candidates, rejection reasons and reranker scores. A reviewer can
audit exactly what the layers changed.

### Results

See `src/experiments/user_fidelity/results/calibrated_ablation/` and
`src/experiments/user_fidelity/HANDOFF.md` for the ablation on the tasks
whose PASS/FAIL flips across user LLMs.

### Tests

`tests/test_calibrated_user.py` covers the classifier, guards, presets, config resolution,
that directives are never stored in history, that the realizer never sees the scenario,
that tool calls pass through untouched, and the draft fallback. It runs
offline with mocked LLM calls.
