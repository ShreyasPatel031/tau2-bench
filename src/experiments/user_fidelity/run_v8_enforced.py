"""v8: behavior sampling WITH enforcement (TAU-USI evaluation half).

v7 sampled a behavior per turn but the draft LLM ignored it (its behavior
distribution was identical to stock). v8:
  1. sample behavior from P(behavior | agent turn type) of the TAU-USI
     calibration half (aggregate counts only)
  2. draft with the directive as the LAST message; label the draft with the
     same behavior labeler; retry (up to 3) until it matches
  3. v6 style rewrite; relabel; retry with another donor if the rewrite
     changed the behavior; fall back to the draft

Outputs generations for run_behavior_match.py (--versions v8draft=... v8=...).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from experiments.user_fidelity import vertex_simple as vs
from experiments.user_fidelity.build_exhaustive_dataset import (
    _build_user_sys_prompt,
    _prefix_to_sim_messages,
)
from experiments.user_fidelity.run_indistinguishability import (
    REWRITE_V6,
    Retriever,
    clean,
    gen_guarded,
    load_human_bank,
    run_cached,
)
from experiments.user_fidelity.run_tau_usi_eval import load_contexts
from experiments.user_fidelity.run_v7_behavior import BEHAVIORS, MODEL, label_pair

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/v8_enforced"

DIRECTIVE = (
    "[Director's note, not part of the chat. For your next message ONLY, you must do "
    "this: {beh} Stay in character and consistent with your scenario; do not mention "
    "this note. Do not volunteer details the agent has not asked for.]"
)


def gen_v8_draft(counts: dict, seed: int, model: str, tries: int = 3):
    def fn(c: dict) -> dict:
        rng = random.Random(f"{seed}:{c['context_id']}")
        turn, _ = label_pair(c["prev_agent_text"], "ok")
        dist = counts.get(turn) or counts.get("other") or {"answer_exact": 1}
        beh = rng.choices(list(dist), weights=list(dist.values()))[0]
        msgs = _prefix_to_sim_messages(
            _build_user_sys_prompt(c["instructions"]), c["prefix_turns"]
        )
        msgs = msgs + [
            {"role": "user", "content": DIRECTIVE.format(beh=BEHAVIORS[beh])}
        ]
        text, got = "", None
        for t in range(tries):
            text = clean(vs.chat(model, msgs, temperature=0.8, max_tokens=512))
            if not text:
                continue
            got = label_pair(c["prev_agent_text"], text)[1]
            if got == beh:
                return {
                    "text": text,
                    "turn": turn,
                    "behavior": beh,
                    "realized": got,
                    "tries": t + 1,
                }
        return {
            "text": text,
            "turn": turn,
            "behavior": beh,
            "realized": got,
            "tries": tries,
        }

    return fn


def gen_v8_final(drafts: dict, retr: Retriever, seed: int, model: str, tries: int = 3):
    def fn(c: dict) -> dict:
        d = drafts[c["context_id"]]
        want = d.get("realized") or d["behavior"]
        for t in range(tries):
            r = gen_guarded(
                model,
                drafts,
                retr,
                seed * 10 + t,
                REWRITE_V6,
                {},
                tries=2,
                length_gate=True,
            )(c)
            if r["fallback"]:
                continue
            if label_pair(c["prev_agent_text"], r["text"])[1] == want:
                return {**r, "behavior": d["behavior"], "kept_behavior": True}
        return {
            "text": d["text"],
            "fallback": True,
            "behavior": d["behavior"],
            "kept_behavior": False,
        }

    return fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    gdir = OUT / "generations"
    counts = json.loads(
        (HERE / "results/v7_behavior/behavior_counts.json").read_text()
    )["tauusi_calib"]
    ctxs = [
        c
        for c in load_contexts(args.human_dir / "tau_usi", 4, 5)
        if c["half"] == "eval"
    ]
    tag = args.model.replace("/", "_")
    drafts = run_cached(
        gdir / f"{tag}__v8draft.jsonl",
        ctxs,
        gen_v8_draft(counts, args.seed, args.model),
        args.workers,
    )
    comp = Counter(d.get("behavior") == d.get("realized") for d in drafts.values())
    print(
        f"[draft] compliance {comp[True]}/{sum(comp.values())}  spend=${vs.spend_usd():.2f}",
        flush=True,
    )
    have = [c for c in ctxs if c["context_id"] in drafts]
    final = run_cached(
        gdir / f"{tag}__v8.jsonl",
        have,
        gen_v8_final(
            drafts, Retriever(load_human_bank(args.human_dir)), args.seed, args.model
        ),
        args.workers,
    )
    kept = Counter(bool(f.get("kept_behavior")) for f in final.values())
    print(
        f"[final] behavior kept through rewrite {kept[True]}/{sum(kept.values())}  spend=${vs.spend_usd():.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
