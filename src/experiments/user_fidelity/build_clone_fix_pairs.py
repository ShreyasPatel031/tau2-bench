"""Preference pairs that teach the cloned user not to repeat itself or quit early.

Design agreed with the audit (AUDIT_RESPONSE_C5_START.md): run the clone live on
its own TRAINING tasks, find the turns where it repeated one of its earlier
messages or ended the conversation while the agent was waiting, sample
alternatives for the same context from the clone, and prefer one that does
neither. Rejected = the failure turn, chosen = the clean alternative with the
lowest overlap with the earlier turns. Rollouts of other tasks are skipped, so
no evaluation-half task is read.

Second pair type (AUDIT_RESPONSE_C5_MID.md), enabled with --real-rows: on the
REAL prefixes of the training tasks, sample the clone once; when the sample shows
one of the measured tells (uncontracted wording, an unasked slot label, a stock
"I want to" opener, a missing question, a final period) and the participant's
turn does not, chosen = the participant's turn and rejected = the clone's.
These rows contain TAU-USI text: keep the output off git (TAU_USI_PERMISSION.md).

Outputs (the live-rollout pairs are simulator text only):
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
import random
import re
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


TELLS = {
    "uncontracted": re.compile(
        r"\b(do not|did not|does not|am not|is not|are not|cannot|will not|would not|"
        r"have not|i am|i would|i will|i have|it is|that is)\b",
        re.I,
    ),
    "slot_label": re.compile(
        r"\b(my (user ?id|zip|zip code|name|email|order id|reservation id) is|user ?id is)\b",
        re.I,
    ),
    "want_opener": re.compile(r"^\W*i (want|would like|need) to\b", re.I),
}


def tell(sim: str, real: str) -> str | None:
    """Name of a measured clone tell present in `sim` and absent from `real`."""
    for name, rx in TELLS.items():
        if rx.search(sim) and not rx.search(real):
            return name
    if "?" in real and "?" not in sim:
        return "no_question"
    if sim.rstrip().endswith(".") and not real.rstrip().endswith("."):
        return "final_period"
    return None


def real_pairs(args, client) -> tuple[list[dict], Counter]:
    keep = set(json.load(open(args.train_keys)))
    rows = [json.loads(x) for x in open(args.real_rows)]
    rows = [
        r
        for r in rows
        if r.get("kind") == "tauusi_clone"
        and r["task_key"].replace("-", ":") in keep
        and "###" not in r["target"]["content"]
    ]
    random.Random(0).shuffle(rows)
    rows = rows[: args.real_sample]

    def gen(r):
        try:
            out = client.chat.completions.create(
                model=args.model,
                messages=r["messages"],
                temperature=0.7,
                max_tokens=220,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return (out.choices[0].message.content or "").strip()
        except Exception:
            return ""

    with ThreadPoolExecutor(32) as ex:
        sims = list(ex.map(gen, rows))
    out, stats = [], Counter()
    for r, sim in zip(rows, sims):
        real = r["target"]["content"].strip()
        stats["real_sampled"] += 1
        if not sim or "###" in sim or sim == real:
            continue
        why = tell(sim, real)
        if not why or stats["real_" + why] >= args.real_per_tell:
            continue
        stats["real_" + why] += 1
        out.append(
            {
                "id": "real_" + r["id"],
                "messages": r["messages"],
                "target": {"content": sim},
                "pos": real,
                "why": "real_" + why,
            }
        )
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--train-keys", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", default="clone")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--thresh", type=float, default=0.45)
    ap.add_argument("--max-live", type=int, default=400)
    ap.add_argument("--real-rows", default="", help="clone training rows (jsonl)")
    ap.add_argument("--real-sample", type=int, default=2500)
    ap.add_argument("--real-per-tell", type=int, default=100)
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
            if key not in keep:
                stats["skipped_non_training"] += 1
                continue
            stats["training_rollouts"] += 1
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
        seen = {g for p in c["prev"] for g in _trigrams(p)}
        best = None
        for ch in r.choices:
            t = (ch.message.content or "").strip()
            if t and t != c["target"]["content"].strip():
                if failure(t, c["prev"], c["agent"], args.thresh) is None:
                    grams = _trigrams(split_control_tokens(t)[0])
                    ov = sum(g in seen for g in grams) / max(1, len(grams))
                    if best is None or ov < best[0]:
                        best = (ov, t)
        return best[1] if best else None

    random.Random(0).shuffle(ctxs)
    ctxs = ctxs[: args.max_live * 2]
    with ThreadPoolExecutor(32) as ex:
        alts = list(ex.map(alt, ctxs))
    reals, rstats = real_pairs(args, client) if args.real_rows else ([], Counter())
    stats.update(rstats)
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
            if n_pairs >= args.max_live:
                break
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
        for c in reals:
            fc.write(json.dumps({k: c[k] for k in ("id", "messages", "target")}) + "\n")
            fp.write(
                json.dumps(
                    {
                        "id": c["id"],
                        "pos": c["pos"],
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
