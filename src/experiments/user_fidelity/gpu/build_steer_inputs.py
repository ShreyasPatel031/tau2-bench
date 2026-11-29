"""Build chat inputs for open-model steering experiments.

Writes one JSONL with {id, set, messages, human, agent, turn}:
  abcd_train   : ABCD train contexts, used to compute steering vectors
  abcd_tune    : the shared ABCD tune split (for sweeps)
  abcd_heldout : the shared ABCD heldout split (final ABCD test)
  tauusi_eval  : TAU-USI evaluation half (final transfer test; never used to
                 build steering vectors or prompts)

`messages` is the stock tau2 user-simulator prompt (system + flipped history),
identical to what Gemini v0 receives.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from experiments.user_fidelity.build_exhaustive_dataset import (
    _build_user_sys_prompt,
    _format_abcd_scenario,
    _merge_abcd_turns,
    _prefix_to_sim_messages,
)
from experiments.user_fidelity.run_indistinguishability import (
    clean,
    load_contexts,
    split_of,
)
from experiments.user_fidelity.run_tau_usi_eval import load_contexts as load_tau


def abcd_train_contexts(abcd_path: Path, n: int, seed: int) -> list[dict]:
    abcd = json.load(open(abcd_path))
    pool = []
    for convo in abcd["train"]:
        turns = _merge_abcd_turns(convo.get("original", []))
        instr = _format_abcd_scenario(convo.get("scenario") or {})
        for i, t in enumerate(turns):
            if (
                t["role"] == "user"
                and i > 0
                and turns[i - 1]["role"] == "agent"
                and clean(t["content"])
            ):
                pool.append(
                    {
                        "id": f"abcdtrain_{convo['convo_id']}_t{i}",
                        "instructions": instr,
                        "prefix_turns": turns[:i],
                        "agent": turns[i - 1]["content"],
                        "human": clean(t["content"]),
                        "turn": i,
                    }
                )
    random.Random(seed).shuffle(pool)
    return pool[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=3000)
    args = ap.parse_args()
    rows = []
    for c in abcd_train_contexts(
        args.human_dir / "abcd" / "abcd_v1.1.json", args.n_train, 3
    ):
        msgs = _prefix_to_sim_messages(
            _build_user_sys_prompt(c["instructions"]), c["prefix_turns"]
        )
        rows.append(
            {
                "id": c["id"],
                "set": "abcd_train",
                "messages": msgs,
                "human": c["human"],
                "agent": c["agent"],
                "turn": c["turn"],
            }
        )
    for c in load_contexts(args.human_dir):
        if c["source_dataset"] != "abcd" or not clean(c["human_turn_text"]):
            continue
        msgs = _prefix_to_sim_messages(
            _build_user_sys_prompt(c["instructions"]), c["prefix_turns"]
        )
        sp = "abcd_tune" if split_of(c["context_id"]) == "tune" else "abcd_heldout"
        rows.append(
            {
                "id": c["context_id"],
                "set": sp,
                "messages": msgs,
                "human": clean(c["human_turn_text"]),
                "agent": c["prev_agent_text"],
                "turn": int(c["turn_index"]),
            }
        )
    for c in load_tau(args.human_dir / "tau_usi", 4, 5):
        if c["half"] != "eval":
            continue
        msgs = _prefix_to_sim_messages(
            _build_user_sys_prompt(c["instructions"]), c["prefix_turns"]
        )
        rows.append(
            {
                "id": c["context_id"],
                "set": "tauusi_eval",
                "messages": msgs,
                "human": clean(c["human_turn_text"]),
                "agent": c["prev_agent_text"],
                "turn": c["turn_index"],
            }
        )
    args.out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    )
    from collections import Counter

    print(Counter(r["set"] for r in rows))


if __name__ == "__main__":
    main()
