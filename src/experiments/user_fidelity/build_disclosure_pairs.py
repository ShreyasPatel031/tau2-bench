"""Preference pairs for over-disclosure (C11).

The clone hands over requested details more readily than TAU-USI participants do.
For calibration-half contexts where the agent asks for a detail, sample the served
clone and pair it with the participant's reply:

  withhold: the sample contains more values than the participant's reply (pos = participant)
  give:     the participant gives a value and the sample gives fewer   (pos = participant)

The two kinds are kept 1:1 so the adapter learns the participant's rate, not "never answer".
"""

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ASK = re.compile(
    r"\b(order (id|number)|user id|reservation (id|number)|confirmation|zip|email|first and last name"
    r"|full name|payment method|item id|flight number|date of birth|address|last four"
    r"|which (item|order|flight|card))",
    re.I,
)
VAL = re.compile(r"#?\b(?=\w*\d)[\w@.#-]{3,}\b|\b[\w.]+@[\w.]+\b")


def n_val(t: str) -> int:
    return len(set(VAL.findall(t)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="clone training rows (jsonl)")
    ap.add_argument("--train-keys", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--model", default="clone3")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--per-kind", type=int, default=100)
    a = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(base_url=a.api_base, api_key="x")
    keep = set(json.load(open(a.train_keys)))
    rows = [json.loads(x) for x in open(a.rows)]
    rows = [
        r
        for r in rows
        if r.get("kind") == "tauusi_clone"
        and r["task_key"].replace("-", ":") in keep
        and "###" not in r["target"]["content"]
        and ASK.search(r["messages"][-1].get("content") or "")
    ]
    random.Random(11).shuffle(rows)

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
    cand = {"withhold": [], "give": []}
    for r, ss in zip(rows, sims):
        real = r["target"]["content"].strip()
        hv, hw = n_val(real), len(real.split())
        st["ctx"] += 1
        st["human_has_value"] += hv > 0
        for s in ss:
            st["samples"] += 1
            st["sim_has_value"] += n_val(s) > 0
            st["sim_words"] += len(s.split())
        st["human_words"] += hw
        ss = [s for s in ss if s and "###" not in s and s != real]
        # length balance: neither side more than twice the other (plus slack)
        bal = [s for s in ss if len(s.split()) <= 2 * hw + 4 and hw <= 2 * len(s.split()) + 4]
        more = [s for s in bal if n_val(s) > hv]
        less = [s for s in bal if n_val(s) < hv]
        if more:
            cand["withhold"].append((r, real, max(more, key=n_val)))
        elif less:
            cand["give"].append((r, real, min(less, key=n_val)))
    n = min(a.per_kind, len(cand["withhold"]), len(cand["give"]) or a.per_kind)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    wl = Counter()
    with open(a.out_dir / "fix_ctx.jsonl", "w") as fc, open(a.out_dir / "fix_pairs.jsonl", "w") as fp:
        for kind, items in cand.items():
            for r, real, sim in items[:n]:
                i = f"disc_{kind}_{r['id']}"
                fc.write(json.dumps({"id": i, "messages": r["messages"], "target": {"content": sim}}) + "\n")
                fp.write(json.dumps({"id": i, "pos": real, "neg": sim, "why": kind}) + "\n")
                st["pairs_" + kind] += 1
                wl[kind + "_pos_words"] += len(real.split())
                wl[kind + "_neg_words"] += len(sim.split())
    st["cand_withhold"], st["cand_give"] = len(cand["withhold"]), len(cand["give"])
    rep = {
        **st,
        "human_value_rate": round(st["human_has_value"] / max(1, st["ctx"]), 3),
        "sim_value_rate": round(st["sim_has_value"] / max(1, st["samples"]), 3),
        **{k: round(v / max(1, n), 1) for k, v in wl.items()},
    }
    json.dump(rep, open(a.out_dir / "disclosure_pairs_stats.json", "w"), indent=1)
    print("[disc]", json.dumps(rep))


if __name__ == "__main__":
    main()
