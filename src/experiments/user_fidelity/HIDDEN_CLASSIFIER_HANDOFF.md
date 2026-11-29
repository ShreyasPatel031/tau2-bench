# Handoff: hidden third classifier (human vs simulated user)

You are building a detector that the simulator team never sees inside. It is
the only blind check on whether a simulated customer reply can be told apart
from a real one. This page says what to train and test on, so all detectors
are scored on the same thing, and how the simulator side will call it without
breaking the blind.

## The task

Each example is one moment in a real customer-service chat (ABCD v1.1):

- `agent`: the support agent's last message
- `human`: what the real customer replied
- `sim`: what a simulated customer (Gemini 2.5 Flash plus a prompt-only
  pipeline) replied to the same agent message, given the same scenario

The north-star question: **given the agent message and a reply (or both
replies), can a classifier tell which one is the AI?** Chance is 50%.

## Data

`gs://usersim-trace-store-347838016394/tau2_calibrated_user/detector/detdata/`

One JSONL per simulator version, one line per context:

```json
{"context_id": "abcd_5190_t3", "split": "tune", "agent": "...", "human": "...", "sim": "...", "turn": 3}
```

| File | What the `sim` field is | tune | heldout |
|---|---|---|---|
| `v0.jsonl` | stock tau2 user-simulator prompt (baseline) | 304 | 292 |
| `v1.jsonl` | v0 rewritten with style rules | 304 | 291 |
| `v2.jsonl` | v0 rewritten in a retrieved real customer's style | 304 | 292 |
| `v3.jsonl` | v2 plus deterministic capitalization/punctuation copy | 304 | 292 |
| `v5.jsonl` | v3 plus a meaning check with retries | 304 | 292 |
| `v6.jsonl` | v5 plus length gate and opener/question rules (current best) | 304 | 292 |
| `humanfloor.jsonl` | **control:** `sim` is a real human's reply to a similar agent message from a different ABCD chat (no AI) | 304 | 292 |

The same 596 contexts are used in every file (v1 is missing one).

**Split rule:** `split = "tune" if int(md5(context_id).hexdigest(), 16) % 2 == 0 else "heldout"`.
The simulator team has looked at the `tune` split while building v1 to v6.
The `heldout` split has only ever been scored, never inspected for tuning.

## What to train on

Any of these, your choice:

1. The `tune` split of the files above (labels: `human` = 0, `sim` = 1).
2. ABCD v1.1's own `train` split, for human replies
   (`gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/abcd/abcd_v1.1.json`).
   The simulator pipeline uses ABCD `train` as its bank of style examples, so
   a detector trained on it is not independent of the simulator; prefer (1)
   or your own data for the simulated side.
3. Your own simulated replies, if you want more training data.

**Do not train on, tune on, or inspect the `heldout` split.** It is the
shared test set for every detector.

## What to report

Score each file's `heldout` split. Report both modes if you can:

- **Pair mode** (primary, matches a person doing a blind A/B test): the
  classifier sees `agent`, and the two replies in random order, and says
  which is the AI. Report accuracy, with a 95% confidence interval.
- **Single mode:** the classifier sees `agent` plus one reply and outputs
  P(AI). Report AUROC over all human and sim replies.

Always include `humanfloor` in the run: it is the classifier's own noise
floor. A version counts as **indistinguishable** only if its score is within
the confidence interval of `humanfloor`, not merely near 50%.

Current scores on `heldout`, pair mode, for comparison (do not use these to
design yours):

| Detector | humanfloor | v0 | v6 |
|---|---|---|---|
| TF-IDF char+word+style, logistic regression | 0.53 | 0.92 | 0.69 |
| Embedding difference (gemini text-embedding-004), logistic regression | 0.48 | 0.89 | 0.57 |
| Claude Sonnet 4.5, 40 labeled examples | 0.55 | 0.85 | 0.54 |
| Fine-tuned RoBERTa-base, 5-fold | 0.50 | 0.93 | 0.52 |
| Blind human (the project owner, 20 pairs) | n/a | n/a | 0.65 |

## How the simulator side will call it (keeping it held out)

The simulator team must not see the classifier's features, weights, prompts
or per-example outputs, or they can optimize against it. So the interface is a
drop box that returns aggregate numbers only:

1. **Input.** The simulator side uploads a new version to
   `gs://usersim-trace-store-347838016394/tau2_calibrated_user/hidden_eval/inbox/<version>.jsonl`,
   same schema as above, heldout split only. It always includes a fresh copy of
   `humanfloor.jsonl` for the same contexts.
2. **You run** the classifier on everything in `inbox/` that has no result yet.
3. **Output.** Write
   `gs://usersim-trace-store-347838016394/tau2_calibrated_user/hidden_eval/outbox/<version>.json`
   containing only aggregates:

   ```json
   {"version": "v7", "n_pairs": 292, "pair_accuracy": 0.61, "pair_ci95": [0.55, 0.67],
    "single_auroc": 0.63, "humanfloor_pair_accuracy": 0.51, "classifier_version": "hc-2026-11-30"}
   ```

   No per-pair predictions, no feature lists, no examples.
4. **Call budget.** The simulator side submits only finished candidate
   versions, at most once per version and at most about 5 submissions in
   total before the classifier is refreshed. Every submission is logged in
   `hidden_eval/log.jsonl` (version, date, who submitted). If the simulator
   team asks why a version failed, the answer is no more specific than the
   aggregate score.

If a drop box is awkward, an HTTP endpoint with the same contract (POST a GCS
URI or the JSONL, get the aggregate JSON back) is fine.

## Coming next

- An open-weight simulator (Qwen3.8-27B) will produce the same files under the
  same context IDs, so the classifier should not depend on Gemini-specific
  quirks if it is to be reused.
- New versions (v7 onward) will use the same 596 contexts and split.
- RealUserSim (open-ended assistant chats) is out of scope for now.
