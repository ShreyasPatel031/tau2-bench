"""Inputs for behavior-conditioned steering vectors (runs locally, needs tau2).

From the train split of `data/calibration_3domain` (0% TAU-USI): up to N rows
per user behavior, balanced over the three domains, each rendered as the stock
tau2 user-simulator chat (system prompt with the row's scenario + flipped
history). The GPU job contrasts the real human reply with the model's own.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

from experiments.user_fidelity.build_exhaustive_dataset import (
    _build_user_sys_prompt,
    _prefix_to_sim_messages,
)
from tau2.user.user_simulator_calibrated import BANK_PATH

BEHAVIORS = [
    "answer_exact",
    "over_answer",
    "partial_or_unknown",
    "question_back",
    "pushback",
    "terse_ack",
    "new_request",
    "close",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-behavior", type=int, default=300)
    args = ap.parse_args()
    rng = random.Random(21)
    by: dict = defaultdict(lambda: defaultdict(list))
    for line in gzip.open(BANK_PATH, "rt", encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == "train" and r.get("behavior") in BEHAVIORS:
            by[r["behavior"]][r["domain"]].append(r)
    out = []
    for b in BEHAVIORS:
        doms = list(by[b])
        per = args.per_behavior // max(1, len(doms))
        for d in doms:
            for r in rng.sample(by[b][d], min(per, len(by[b][d]))):
                msgs = _prefix_to_sim_messages(
                    _build_user_sys_prompt(r["scenario"]), r["history"]
                )
                out.append(
                    {
                        "id": r["id"],
                        "behavior": b,
                        "domain": d,
                        "messages": msgs,
                        "human": r["human"],
                    }
                )
    args.out.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n"
    )
    print({b: sum(x["behavior"] == b for x in out) for b in BEHAVIORS})


if __name__ == "__main__":
    main()
