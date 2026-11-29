"""v7: sample WHAT the simulated user does from the human behavior distribution.

Step 1 (label, aggregate only): an LLM labels (agent turn type, user behavior)
for real human replies in ABCD train and in the TAU-USI calibration half. Only
the per-turn-type behavior COUNTS are kept; no TAU-USI text is stored or used
in prompts.

Step 2 (generate): for each context, label the agent turn type, sample a
behavior from P(behavior | turn type) of the target population (ABCD counts
for ABCD contexts, TAU-USI calibration-half counts for TAU-USI contexts), ask
the scenario-aware simulator for a draft that does that behavior, then apply
the v6 style pipeline (ABCD donor style copy + meaning check + length gate).

Scoring reuses the shared splits: ABCD tune/heldout and TAU-USI calib/eval.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_v7_behavior \
      --human-dir /path/external_human
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from experiments.user_fidelity import vertex_simple as vs
from experiments.user_fidelity.build_exhaustive_dataset import (
    _build_user_sys_prompt,
    _prefix_to_sim_messages,
)
from experiments.user_fidelity.gpu.build_steer_inputs import abcd_train_contexts
from experiments.user_fidelity.run_indistinguishability import (
    REWRITE_V6,
    Retriever,
    clean,
    gen_guarded,
    load_contexts,
    load_human_bank,
    run_cached,
    split_of,
)
from experiments.user_fidelity.run_tau_usi_eval import load_contexts as load_tau
from experiments.user_fidelity.run_tau_usi_eval import stats

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/v7_behavior"
MODEL = "gemini-2.5-flash"

TURN_TYPES = [
    "greeting",
    "ask_info",
    "offer_options",
    "confirm",
    "inform",
    "problem",
    "wrap_up",
    "other",
]
BEHAVIORS = {
    "answer_exact": "Answer exactly what the agent asked, nothing more.",
    "over_answer": "Answer, and also add a related detail or your next request in the same message.",
    "partial_or_unknown": "Give only part of what was asked, or say you don't have it handy / aren't sure / don't remember. If it's needed for your goal you can offer to look for it.",
    "question_back": "Instead of just answering, ask the agent a question (about what they said, the options, or what happens next).",
    "pushback": "Push back or show impatience: disagree, complain, insist, or chase the agent (e.g. 'hello?', 'is it done?').",
    "terse_ack": "Reply with a very short acknowledgement, yes/no, or a one-word choice.",
    "new_request": "Move on to your next goal or question.",
    "close": "End the conversation (you're done).",
}

LABEL_PROMPT = """Label one moment in a customer-service chat.

Agent said: <agent>{agent}</agent>
Customer replied: <reply>{reply}</reply>

1. agent_turn: what the agent's message mainly does. One of:
   greeting (opens the chat / asks how to help), ask_info (asks for specific
   information), offer_options (lists choices), confirm (asks the customer to
   confirm or approve something), inform (gives information or a result, no
   question), problem (reports an error, refusal or limitation), wrap_up
   (asks if there is anything else / says goodbye), other
2. behavior: what the customer's reply mainly does. One of:
   answer_exact (answers what was asked, nothing more), over_answer (answers and
   adds unrequested details or requests), partial_or_unknown (gives part of
   what was asked, or doesn't know/remember/have it), question_back (asks the
   agent a question), pushback (disagrees, complains, insists, impatient),
   terse_ack (very short ok/yes/no/choice), new_request (raises a new goal),
   close (ends the conversation)

Return JSON: {{"agent_turn": "...", "behavior": "..."}}"""

TURN_PROMPT = """What does this customer-service agent message mainly do? One of:
greeting, ask_info, offer_options, confirm, inform, problem, wrap_up, other.
<agent>{agent}</agent>
Return JSON: {{"agent_turn": "..."}}"""


def _json(out: str) -> dict:
    try:
        return json.loads(out[out.index("{") : out.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {}


def label_pair(agent: str, reply: str) -> tuple[str, str]:
    j = _json(
        vs.chat(
            MODEL,
            [
                {
                    "role": "user",
                    "content": LABEL_PROMPT.format(
                        agent=agent[:700], reply=reply[:500]
                    ),
                }
            ],
            temperature=0,
            max_tokens=60,
        )
    )
    t, b = j.get("agent_turn", "other"), j.get("behavior", "answer_exact")
    return (t if t in TURN_TYPES else "other", b if b in BEHAVIORS else "answer_exact")


def label_turn(agent: str) -> str:
    j = _json(
        vs.chat(
            MODEL,
            [{"role": "user", "content": TURN_PROMPT.format(agent=agent[:700])}],
            temperature=0,
            max_tokens=30,
        )
    )
    t = j.get("agent_turn", "other")
    return t if t in TURN_TYPES else "other"


def behavior_counts(
    pairs: list[tuple[str, str]], workers: int
) -> dict[str, dict[str, int]]:
    with ThreadPoolExecutor(workers) as pool:
        labs = list(pool.map(lambda p: label_pair(*p), pairs))
    counts: dict[str, Counter] = defaultdict(Counter)
    for t, b in labs:
        counts[t][b] += 1
    return {t: dict(c) for t, c in counts.items()}


def gen_v7(counts: dict[str, dict[str, int]], seed: int):
    def fn(c: dict) -> dict:
        rng = random.Random(f"{seed}:{c['context_id']}")
        turn = label_turn(c["prev_agent_text"])
        dist = counts.get(turn) or counts.get("other") or {"answer_exact": 1}
        beh = rng.choices(list(dist), weights=list(dist.values()))[0]
        sys_prompt = _build_user_sys_prompt(c["instructions"]) + (
            "\n\n<turn_guidance>For your next message only: "
            + BEHAVIORS[beh]
            + " Only mention details the agent asked for or that you already gave; "
            "do not volunteer IDs, payment details or other facts early.</turn_guidance>"
        )
        msgs = _prefix_to_sim_messages(sys_prompt, c["prefix_turns"])
        text = clean(vs.chat(MODEL, msgs, temperature=0.7, max_tokens=512))
        return {"text": text, "turn": turn, "behavior": beh}

    return fn


def score(ctxs, gens, split_key, train_val) -> dict:
    from experiments.user_fidelity.run_detectors_v2 import judge_fs, pair_emb, pair_text

    rows = []
    for c in ctxs:
        g = gens.get(c["context_id"])
        h = clean(c["human_turn_text"])
        if g and g.get("text") and h and g["text"] != h:
            rows.append(
                {
                    "context_id": c["context_id"],
                    "agent": c["prev_agent_text"],
                    "human": h,
                    "sim": g["text"],
                    "split": "tune" if split_key(c) == train_val else "heldout",
                }
            )
    tr = [r for r in rows if r["split"] == "tune"]
    te = [r for r in rows if r["split"] == "heldout"]
    return {
        "n_test": len(te),
        "pair_text_acc": round(pair_text(tr, te), 3),
        "pair_emb_acc": round(pair_emb(tr, te, "gemini/text-embedding-004"), 3),
        "judge_fewshot_acc": round(judge_fs(tr, te, 40, 150, 7), 3),
        "sim_stats": stats([r["sim"] for r in te]),
        "human_stats": stats([r["human"] for r in te]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--n-label-abcd", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gdir = OUT / "generations"

    abcd = [
        c
        for c in load_contexts(args.human_dir)
        if c["source_dataset"] == "abcd" and clean(c["human_turn_text"])
    ]
    tau = load_tau(args.human_dir / "tau_usi", 4, 5)

    cpath = OUT / "behavior_counts.json"
    if cpath.exists():
        counts = json.loads(cpath.read_text())
    else:
        train = abcd_train_contexts(
            args.human_dir / "abcd" / "abcd_v1.1.json", args.n_label_abcd, 11
        )
        counts = {
            "abcd_train": behavior_counts(
                [(c["agent"], c["human"]) for c in train], args.workers
            ),
            "tauusi_calib": behavior_counts(
                [
                    (c["prev_agent_text"], clean(c["human_turn_text"]))
                    for c in tau
                    if c["half"] == "calib"
                ],
                args.workers,
            ),
        }
        cpath.write_text(json.dumps(counts, indent=2))
    print(f"[counts] spend=${vs.spend_usd():.2f}", flush=True)
    for pop, ct in counts.items():
        tot = Counter()
        for d in ct.values():
            tot.update(d)
        n = sum(tot.values())
        print(
            f"  {pop}: n={n} "
            + ", ".join(f"{b} {100 * v / n:.0f}%" for b, v in tot.most_common()),
            flush=True,
        )

    bank = load_human_bank(args.human_dir)
    report: dict[str, Any] = {"behavior_counts": counts}
    for name, ctxs, pop, key, train_val in (
        ("abcd", abcd, "abcd_train", lambda c: split_of(c["context_id"]), "tune"),
        ("tauusi", tau, "tauusi_calib", lambda c: c["half"], "calib"),
    ):
        drafts = run_cached(
            gdir / f"{name}_v7draft.jsonl",
            ctxs,
            gen_v7(counts[pop], args.seed),
            args.workers,
        )
        have = [c for c in ctxs if c["context_id"] in drafts]
        final = run_cached(
            gdir / f"{name}_v7.jsonl",
            have,
            gen_guarded(
                MODEL,
                drafts,
                Retriever(bank),
                args.seed,
                REWRITE_V6,
                {},
                tries=4,
                length_gate=True,
            ),
            args.workers,
        )
        final_q = run_cached(
            gdir / f"{name}_v7q.jsonl",
            have,
            gen_guarded(
                MODEL,
                drafts,
                Retriever(bank),
                args.seed,
                REWRITE_V6,
                {},
                tries=4,
                length_gate=True,
                keep_questions=True,
            ),
            args.workers,
        )
        sampled = Counter(d.get("behavior") for d in drafts.values())
        prev = json.loads((OUT / "v7_results.json").read_text()).get(name, {})
        report[name] = {
            "v7draft": prev.get("v7draft") or score(ctxs, drafts, key, train_val),
            "v7": prev.get("v7") or score(ctxs, final, key, train_val),
            "v7q": score(ctxs, final_q, key, train_val),
            "sampled_behaviors": dict(sampled),
        }
        print(
            f"[score] {name}: draft {json.dumps({k: v for k, v in report[name]['v7draft'].items() if 'stats' not in k})}",
            flush=True,
        )
        print(
            f"[score] {name}: v7q   {json.dumps({k: v for k, v in report[name]['v7q'].items() if 'stats' not in k})}",
            flush=True,
        )
        print(
            f"[score] {name}: v7    {json.dumps({k: v for k, v in report[name]['v7'].items() if 'stats' not in k})}  spend=${vs.spend_usd():.2f}",
            flush=True,
        )
    report["spend_usd"] = vs.spend_usd()
    (OUT / "v7_results.json").write_text(json.dumps(report, indent=2))
    print(f"[saved] {OUT / 'v7_results.json'}", flush=True)


if __name__ == "__main__":
    main()
