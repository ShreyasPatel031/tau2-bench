"""Preference pairs for stop calibration (C12).

On held-out prefixes clone3 ends the conversation in 3.3% of turns where the participant kept
talking (8-10% after turn 8, 7% after an agent confirmation). For calibration-half contexts,
sample the served clone and build:

  early_stop: participant continued, a sample stops      (pos = participant reply, neg = stop)
  overstay:   participant stopped, a sample keeps talking (pos = stop, neg = that sample)

Both kinds are kept 1:1 so the adapter learns when to stop, not "never stop".
"""

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STOP = "###STOP###"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--train-keys", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", default="clone3")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--per-kind", type=int, default=120)
    a = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(base_url=a.api_base, api_key="x")
    keep = set(json.load(open(a.train_keys)))
    rows = [json.loads(x) for x in open(a.rows)]
    rows = [
        r
        for r in rows
        if r.get("kind") in ("tauusi_clone", "tauusi_stop") and r["task_key"].replace("-", ":") in keep
    ]
    random.Random(12).shuffle(rows)

    def gen(r):
        try:
            out = client.chat.completions.create(
                model=a.model,
                messages=r["messages"],
                temperature=1.0,
                top_p=0.95,
                n=a.k,
                max_tokens=220,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return [(c.message.content or "").strip() for c in out.choices]
        except Exception:
            return []

    with ThreadPoolExecutor(32) as ex:
        sims = list(ex.map(gen, rows))
    st = Counter()
    cand = {"early_stop": [], "overstay": []}
    for r, ss in zip(rows, sims):
        real = r["target"]["content"].strip()
        n_user = sum(1 for m in r["messages"] if m["role"] == "assistant")  # roles are flipped
        human_stops = STOP in real
        st["ctx_stop" if human_stops else "ctx_continue"] += 1
        for s in ss:
            st["samples_stop_ctx" if human_stops else "samples_continue_ctx"] += 1
            if STOP in s:
                st["sim_stops_when_human_stops" if human_stops else "sim_stops_when_human_continues"] += 1
        if not ss:
            continue
        if not human_stops and any(STOP in s for s in ss):
            cand["early_stop"].append((n_user, r, real, STOP))
        elif human_stops:
            cont = [s for s in ss if s and STOP not in s]
            if cont:
                cand["overstay"].append((n_user, r, STOP, random.Random(r["id"]).choice(cont)))
    n = min(a.per_kind, len(cand["early_stop"]), len(cand["overstay"]) or a.per_kind)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with open(a.out_dir / "fix_ctx.jsonl", "w") as fc, open(a.out_dir / "fix_pairs.jsonl", "w") as fp:
        for kind, items in cand.items():
            for _, r, pos, neg in items[:n]:
                i = f"stop_{kind}_{r['id']}"
                fc.write(json.dumps({"id": i, "messages": r["messages"], "target": {"content": neg}}) + "\n")
                fp.write(json.dumps({"id": i, "pos": pos, "neg": neg, "why": kind}) + "\n")
                st["pairs_" + kind] += 1
    rep = {
        **st,
        "cand_early_stop": len(cand["early_stop"]),
        "cand_overstay": len(cand["overstay"]),
        "p_stop_when_human_continues": round(st["sim_stops_when_human_continues"] / max(1, st["samples_continue_ctx"]), 4),
        "p_stop_when_human_stops": round(st["sim_stops_when_human_stops"] / max(1, st["samples_stop_ctx"]), 4),
    }
    json.dump(rep, open(a.out_dir / "stop_pairs_stats.json", "w"), indent=1)
    print("[stopfix]", json.dumps(rep))


if __name__ == "__main__":
    main()
