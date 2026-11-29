"""Final held-out scoring for Qwen3.8-27B: stock vs best steering setting.

ABCD: detectors trained on the tune split, tested on the heldout split (same
protocol as the Gemini numbers).
TAU-USI: only the evaluation half was generated for Qwen (TAU-USI never used
to build steering vectors), so detectors use 5-fold cross-validation within it.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.score_qwen_final \
      --inputs inputs.jsonl --gen-dir out/ --out results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.user_fidelity.run_detectors_v2 import judge_fs, pair_emb, pair_text
from experiments.user_fidelity.run_indistinguishability import clean
from experiments.user_fidelity.run_tau_usi_eval import stats
from experiments.user_fidelity.score_steering import consistency_rate, cv_acc


def rows_for(gens, inp, sets):
    rows = []
    for g in gens:
        r = inp.get(g["id"])
        if not r or r["set"] not in sets:
            continue
        sim = clean(g["text"])
        if sim and sim != r["human"]:
            rows.append(
                {
                    "context_id": g["id"],
                    "set": r["set"],
                    "agent": r["agent"],
                    "human": r["human"],
                    "sim": sim,
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=["q_v0_eval", "q_steerbest_eval"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    inp = {json.loads(x)["id"]: json.loads(x) for x in open(args.inputs) if x.strip()}
    emb = lambda tr, te: pair_emb(tr, te, "gemini/text-embedding-004")  # noqa: E731
    report = {}
    for name in args.names:
        gens = [
            json.loads(x) for x in open(args.gen_dir / f"{name}.jsonl") if x.strip()
        ]
        tr = rows_for(gens, inp, {"abcd_tune"})
        te = rows_for(gens, inp, {"abcd_heldout"})
        tau = rows_for(gens, inp, {"tauusi_eval"})
        res = {
            "abcd_heldout": {
                "n": len(te),
                "pair_text_acc": round(pair_text(tr, te), 3),
                "pair_emb_acc": round(emb(tr, te), 3),
                "judge_fewshot_acc": round(judge_fs(tr, te, 40, 150, 7), 3),
                "wrong_fact_pct": consistency_rate(te, inp),
                "sim_stats": stats([r["sim"] for r in te]),
            },
            "tauusi_eval_cv": {
                "n": len(tau),
                "pair_text_acc": round(cv_acc(tau, pair_text), 3),
                "pair_emb_acc": round(cv_acc(tau, emb), 3),
                "wrong_fact_pct": consistency_rate(tau, inp),
                "sim_stats": stats([r["sim"] for r in tau]),
            },
        }
        report[name] = res
        for k, v in res.items():
            print(
                name,
                k,
                json.dumps({a: b for a, b in v.items() if a != "sim_stats"}),
                flush=True,
            )
    report["_human_stats"] = {
        s: stats([r["human"] for r in inp.values() if r["set"] == s])
        for s in ("abcd_heldout", "tauusi_eval")
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
