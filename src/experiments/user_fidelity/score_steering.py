"""Score Qwen steering sweep outputs on the ABCD tune contexts.

For each generation file (stock Qwen and each layer/strength setting) it
reports pairwise detector accuracy with 5-fold cross-validation grouped by
context (TF-IDF+style and embedding difference), basic style statistics, and
the share of empty / stop-only replies. Lower accuracy = closer to human.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.score_steering \
      --inputs inputs.jsonl --gen-dir out/
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from experiments.user_fidelity.run_detectors_v2 import pair_emb, pair_text
from experiments.user_fidelity.run_indistinguishability import clean
from experiments.user_fidelity.run_tau_usi_eval import stats


CONSIST = """A simulated customer is role-playing this scenario:
<scenario>{scenario}</scenario>

The support agent just said: <agent>{agent}</agent>
The customer replied: <reply>{reply}</reply>

Does the reply state any fact (name, number, ID, address, order detail,
situation) that contradicts the scenario or is invented beyond it? Leaving
details out, being vague, or saying "I don't know" is fine.
Return JSON: {{"wrong_or_invented_fact": true|false}}"""


def consistency_rate(rows, inp) -> float:
    from concurrent.futures import ThreadPoolExecutor

    from experiments.user_fidelity import vertex_simple as vs

    def one(r):
        sys_msg = inp[r["context_id"]]["messages"][0]["content"]
        scen = sys_msg.split("<scenario>")[-1].split("</scenario>")[0][-2000:]
        out = vs.chat(
            "gemini-2.5-flash",
            [
                {
                    "role": "user",
                    "content": CONSIST.format(
                        scenario=scen, agent=r["agent"][:600], reply=r["sim"][:600]
                    ),
                }
            ],
            temperature=0.0,
            max_tokens=40,
        )
        try:
            return bool(
                json.loads(out[out.index("{") : out.rindex("}") + 1])[
                    "wrong_or_invented_fact"
                ]
            )
        except (ValueError, KeyError):
            return None

    with ThreadPoolExecutor(32) as pool:
        res = [x for x in pool.map(one, rows) if x is not None]
    return round(100 * sum(res) / max(1, len(res)), 1)


def cv_acc(rows, fn, k=5, seed=0) -> float:
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    accs = []
    for f in folds:
        te = [rows[i] for i in f]
        tr = [rows[i] for i in idx if i not in set(f)]
        accs.append(fn(tr, te) * len(te))
    return sum(accs) / len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--pattern", default="q_*.jsonl")
    ap.add_argument("--set", default="abcd_tune")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--consistency", action="store_true")
    args = ap.parse_args()
    inp = {json.loads(x)["id"]: json.loads(x) for x in open(args.inputs) if x.strip()}
    results = {}
    for p in sorted(args.gen_dir.glob(args.pattern)):
        gens = [json.loads(x) for x in open(p) if x.strip()]
        gens = [g for g in gens if g.get("set") == args.set][: args.limit]
        if len(gens) < 50:
            continue
        rows, empty = [], 0
        for g in gens:
            r = inp[g["id"]]
            sim = clean(g["text"])
            if not sim:
                empty += 1
                continue
            rows.append(
                {
                    "context_id": g["id"],
                    "agent": r["agent"],
                    "human": r["human"],
                    "sim": sim,
                }
            )
        res = {
            "n": len(rows),
            "empty_or_stop_pct": round(100 * empty / len(gens), 1),
            "pair_text_acc_cv": round(cv_acc(rows, pair_text), 3),
            "pair_emb_acc_cv": round(
                cv_acc(
                    rows, lambda tr, te: pair_emb(tr, te, "gemini/text-embedding-004")
                ),
                3,
            ),
            "wrong_fact_pct": consistency_rate(rows, inp) if args.consistency else None,
            "sim_stats": stats([r["sim"] for r in rows]),
        }
        results[p.stem] = res
        print(
            p.stem,
            json.dumps({k: v for k, v in res.items() if k != "sim_stats"}),
            flush=True,
        )
    results["_human_stats"] = stats(
        [inp[g]["human"] for g in list(inp) if inp[g]["set"] == args.set][: args.limit]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
