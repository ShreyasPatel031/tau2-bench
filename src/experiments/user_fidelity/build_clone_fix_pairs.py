"""Preference pairs that teach the cloned user not to repeat itself or quit early.

Design agreed with the audit (AUDIT_RESPONSE_C5_START.md): run the clone live on
its own TRAINING tasks, find the turns where it repeated one of its earlier
messages or ended the conversation while the agent was waiting, sample
alternatives for the same context from the clone, and prefer one that does
neither. Rejected = the failure turn, chosen = the first clean alternative.
No evaluation-half task is read: the rollouts are restricted to training tasks
before this script runs, and that is asserted here.

Outputs (simulator text only, no TAU-USI text):
  fix_ctx.jsonl    {"id", "messages", "target"}   context rows for the trainer
  fix_pairs.jsonl  {"id", "pos", "neg", "why"}

Usage:
  python -m experiments.user_fidelity.build_clone_fix_pairs --runs 'glob' \
      --train-keys keys.json --api-base http://127.0.0.1:8001/v1 --model clone --out-dir DIR
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tau2.user.user_simulator import UserSimulator
from tau2.user.user_simulator_calibrated import (
    _AGENT_WAITING_RE,
    _ANYTHING_ELSE_RE,
    _trigrams,
    split_control_tokens,
)


def failure(candidate: str, previous: list[str], agent_text: str, thresh: float):
    body, tokens = split_control_tokens(candidate or "")
    if "###STOP###" in tokens:
        tail = (agent_text or "")[-400:]
        if _AGENT_WAITING_RE.search(tail) and not _ANYTHING_ELSE_RE.search(tail):
            return "stop_while_asked"
        return None
    grams = _trigrams(body)
    if len(grams) >= 4:
        seen = {g for p in previous for g in _trigrams(p)}
        if sum(g in seen for g in grams) / len(grams) > thresh:
            return "repeat"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--train-keys", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", default="clone")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--thresh", type=float, default=0.45)
    args = ap.parse_args()
    from openai import OpenAI

    from tau2.registry import registry

    keep = set(json.load(open(args.train_keys)))
    scen = {}
    for dom in ("airline", "retail"):
        for t in registry.get_tasks_loader(dom)():
            scen[f"{dom}:{t.id}"] = str(t.user_scenario)
    ctxs, stats = [], Counter()
    for p in sorted(glob.glob(args.runs)):
        f = Path(p) / "results.json" if Path(p).is_dir() else Path(p)
        dom = Path(p).name.split("_")[2]
        for si, s in enumerate(json.load(open(f))["simulations"]):
            key = f"{dom}:{s['task_id']}"
            assert key in keep, f"{key} is not a training task"
            sysm = {
                "role": "system",
                "content": UserSimulator(
                    llm="none", instructions=scen[key]
                ).system_prompt,
            }
            hist, prev, last_agent, n = [], [], "", 0
            for m in s["messages"]:
                c = m.get("content")
                if not c or m["role"] not in ("user", "assistant"):
                    continue
                if m["role"] == "assistant":
                    hist.append({"role": "user", "content": c})
                    last_agent = c
                    continue
                stats["user_turns"] += 1
                why = failure(c, prev, last_agent, args.thresh)
                if why and hist:
                    stats[why] += 1
                    ctxs.append(
                        {
                            "id": f"{Path(p).name}_{si}_u{n}",
                            "messages": [sysm, *hist],
                            "target": {"content": c},
                            "why": why,
                            "prev": list(prev),
                            "agent": last_agent,
                        }
                    )
                hist.append({"role": "assistant", "content": c})
                prev.append(split_control_tokens(c)[0])
                n += 1
    client = OpenAI(base_url=args.api_base, api_key="x", timeout=600)

    def alt(c: dict):
        r = client.chat.completions.create(
            model=args.model,
            messages=c["messages"],
            n=args.k,
            temperature=1.0,
            max_tokens=220,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        for ch in r.choices:
            t = (ch.message.content or "").strip()
            if t and t != c["target"]["content"].strip():
                if failure(t, c["prev"], c["agent"], args.thresh) is None:
                    return t
        return None

    with ThreadPoolExecutor(32) as ex:
        alts = list(ex.map(alt, ctxs))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_pairs = 0
    with (
        open(args.out_dir / "fix_ctx.jsonl", "w") as fc,
        open(args.out_dir / "fix_pairs.jsonl", "w") as fp,
    ):
        for c, a in zip(ctxs, alts):
            if not a:
                stats["no_clean_alternative"] += 1
                continue
            fc.write(json.dumps({k: c[k] for k in ("id", "messages", "target")}) + "\n")
            fp.write(
                json.dumps(
                    {
                        "id": c["id"],
                        "pos": a,
                        "neg": c["target"]["content"],
                        "why": c["why"],
                    }
                )
                + "\n"
            )
            n_pairs += 1
    print("[fix]", json.dumps({"pairs": n_pairs, **stats}), flush=True)


if __name__ == "__main__":
    main()
