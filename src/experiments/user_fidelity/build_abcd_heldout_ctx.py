"""ABCD typed-chat held-out ruler contexts in the tau2 scenario-card format.

Phase 3, Step 3.2. Conversations come from ABCD `train` but only those the
calibration bank marks as held out (`split_of(...) == "heldout"`), which the
LoRA training set excludes. One customer turn per conversation, 600 contexts,
split in half by conversation for fitting and testing the pair detectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from experiments.user_fidelity.build_calibration_3domain import split_of
from experiments.user_fidelity.build_lora_sft_data import (
    GREETING,
    merged_turns,
    scenario_card,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    rng = random.Random(7)
    abcd = json.load(open(args.human_dir / "abcd" / "abcd_v1.1.json"))
    rows = []
    for conv in abcd["train"]:
        cid = f"abcd_train_{conv['convo_id']}"
        if split_of(cid) != "heldout":
            continue
        turns = merged_turns(conv)
        if not turns:
            continue
        if turns[0][0] == "customer":
            turns = [("agent", GREETING)] + turns
        cust = [
            i
            for i, (s, t) in enumerate(turns)
            if s == "customer" and 1 <= len(t.split()) <= 60
        ]
        if not cust:
            continue
        i = rng.choice(cust)
        h = int(hashlib.md5(("abcdheld:" + cid).encode()).hexdigest(), 16)
        rows.append(
            {
                "id": f"{cid}_t{i}",
                "conv_id": cid,
                "domain": "retail",
                "split": "heldout" if h % 2 else "tune",
                "scenario": scenario_card(conv, turns),
                "history": [
                    {"role": "agent" if s == "agent" else "user", "content": t}
                    for s, t in turns[:i]
                ],
                "agent": turns[i - 1][1],
                "human": turns[i][1],
            }
        )
    rng.shuffle(rows)
    rows = rows[: args.n]
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "contexts;", sum(r["split"] == "heldout" for r in rows), "test")


if __name__ == "__main__":
    main()
