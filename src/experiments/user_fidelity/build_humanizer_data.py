"""Training pairs for a scenario-blind humanizer (Phase 3 pivot).

A single-pass fine-tune on ABCD turns learned ABCD customers' behavior as well
as their wording: it ignored the tau2 scenario, invented ABCD-style order
numbers and accepted hand-offs (Pass^1 0.591 -> 0.335). The humanizer keeps the
base model (or the slot-ledger simulator) as the brain and only learns wording:

    (agent turn, stiff draft with the same facts)  ->  the real customer turn

Stiff drafts are back-translations of real ABCD-train customer turns written by
Gemini 2.5 Flash in the register of a stock LLM user simulator. No TAU-USI,
MultiWOZ, Taskmaster or tau2 task text is used. The prompt format here is the
one `CalibratedUserSimulator` uses for its learned realizer.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.build_humanizer_data \
      --lora-data /path/lora_data --out-dir /path/lora_data
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau2.user.user_simulator_calibrated import (
    HUMANIZER_SYSTEM,
    HUMANIZER_SYSTEM_C,
    humanizer_user_prompt,
    value_in_text,
)

STIFF = [
    "Rewrite this customer chat message the way a polite AI assistant would "
    "phrase it: complete sentences, correct capitalization and punctuation.",
    "Rewrite this customer chat message in the style of a helpful, somewhat "
    "wordy AI role-playing a customer: full sentences, courteous, explicit.",
]
RULES = (
    " Keep every fact, name, number and ID exactly as written. Do not add or "
    "remove information. Keep a question a question. Output only the rewritten "
    "message.\n\nAgent said: {agent}\nCustomer message: {human}"
)
# Compressive pairs: the draft says what the human said, wrapped in the padding
# an LLM user adds (greeting, framing, restating the agent, justification,
# courtesy). The padding carries no new facts, so the model learns to drop
# padding, not facts. Target stays the real customer turn.
VERBOSE = [
    "Rewrite this customer chat message the way a wordy AI role-playing a "
    "customer would write it, in {n} to {m} words: full sentences, a greeting or "
    "acknowledgement, explicit framing of each value ('My order ID is ...'), a "
    "restatement of what the agent asked, and a courteous closing.",
    "Expand this customer chat message into {n} to {m} words the way an LLM "
    "user simulator writes: polite, explicit, complete sentences, explaining "
    "its own reasoning and feelings and thanking the agent.",
]
VRULES = (
    " The padding must not introduce any new fact, name, number, ID, product "
    "or request: only wording. Keep every fact, name, number and ID of the "
    "original exactly. Keep a question a question and a no a no. Output only "
    "the rewritten message.\n\nAgent said: {agent}\nCustomer message: {human}"
)
ENT_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b[A-Za-z]*\d[A-Za-z0-9]*\b"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora-data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--mode", choices=["stiff", "compress"], default="stiff")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument(
        "--rows-file",
        type=Path,
        default=None,
        help="clone rows (messages + target) to use instead of the ABCD files, "
        "e.g. TAU-USI calibration-half turns (training permitted, never committed)",
    )
    ap.add_argument("--tag", default="", help="output name suffix for --rows-file")
    args = ap.parse_args()
    from experiments.user_fidelity.vertex_llm_bridge import register_vertex_bridge
    from tau2.data_model.message import UserMessage
    from tau2.utils.llm_utils import generate

    register_vertex_bridge()
    load = lambda p: [json.loads(x) for x in open(p)]  # noqa: E731
    if args.rows_file:
        seen: set[str] = set()
        src = []
        for r in load(args.rows_file):
            if r.get("kind") != "tauusi_clone" or not r["id"].endswith("_tau2"):
                continue
            agent = next(
                (m["content"] for m in reversed(r["messages"]) if m["role"] == "user"), ""
            )
            human = r["target"]["content"]
            if len(human.split()) < 1 or r["id"] in seen:
                continue
            seen.add(r["id"])
            src.append({"id": r["id"], "agent": agent, "human": human})
    rows = [r for r in load(args.lora_data / "sft.jsonl") if r["kind"] == "abcd"]
    rows += load(args.lora_data / "dpo_r1.jsonl")
    rows = rows[args.skip : args.skip + args.n]
    dev = load(args.lora_data / "dev.jsonl")

    def one(r: dict) -> dict | None:
        rng = random.Random(r["id"])
        if args.mode == "compress":
            hw = len(r["human"].split())
            n = max(12, min(30, 3 * hw + 8))
            prompt = rng.choice(VERBOSE).format(n=n, m=n + 14) + VRULES.format(
                agent=r["agent"][-400:], human=r["human"]
            )
        else:
            prompt = rng.choice(STIFF) + RULES.format(
                agent=r["agent"][-400:], human=r["human"]
            )
        try:
            out = generate(
                model="vbridge/gemini-2.5-flash",
                messages=[UserMessage(role="user", content=prompt)],
                temperature=0.7,
                thinking_budget=0,
                max_tokens=200,
            ).content
        except Exception:
            return None
        draft = re.sub(r"\s+", " ", out or "").strip().strip('"')
        if not draft or draft.lower() == r["human"].lower():
            return None
        if args.mode == "compress":
            # no identifier may appear in the draft that the human did not give
            he = {e.lower() for e in ENT_RE.findall(r["human"] + " " + r["agent"])}
            if any(e.lower() not in he for e in ENT_RE.findall(draft)):
                return None
            if len(draft.split()) < 1.5 * len(r["human"].split()) + 4:
                return None
        # the draft must carry every identifier of the human turn
        for e in ENT_RE.findall(r["human"]):
            if not value_in_text(e, draft):
                return None
        return {
            "id": r["id"],
            "kind": "humanizer",
            "agent": r["agent"],
            "human": r["human"],
            "draft": draft,
            "messages": [
                {
                    "role": "system",
                    "content": HUMANIZER_SYSTEM_C
                    if args.mode == "compress"
                    else HUMANIZER_SYSTEM,
                },
                {"role": "user", "content": humanizer_user_prompt(r["agent"], draft)},
            ],
            "target": {"content": r["human"]},
        }

    sfx = "_c" if args.mode == "compress" else ""
    jobs = ((f"humanizer_train{sfx}", rows), (f"humanizer_dev{sfx}", dev))
    if args.rows_file:
        jobs = ((f"humanizer_{args.tag}", src),)
    for name, src in jobs:
        with ThreadPoolExecutor(args.workers) as pool:
            out = [x for x in pool.map(one, src) if x]
        with open(args.out_dir / f"{name}.jsonl", "w") as f:
            for x in out:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        dw = sum(len(x["draft"].split()) for x in out) / max(1, len(out))
        hw = sum(len(x["human"].split()) for x in out) / max(1, len(out))
        print(
            f"{name}: {len(out)}/{len(src)} kept; draft {dw:.1f} words, human {hw:.1f}"
        )


if __name__ == "__main__":
    main()
