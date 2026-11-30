"""USI with the same extractor on both sides.

`tau2.metrics.user_fidelity` scores simulators with keyword regexes but, when no
human data is on disk, compares them with the PUBLISHED TAU-USI human rates,
which were produced by a different (LLM-judge) extractor. Real TAU-USI humans
then score only ~68 against their own published reference (affect ~31).

This script recomputes the human panel from the 495 TAU-USI conversations with
the same regex extractor, reports the human split-half ceiling, and rescores
tau2 rollouts against both references. TAU-USI is used for evaluation only;
only aggregates are written.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_usi_same_extractor \
      --human-dir /path/external_human --runs "stock=results/gate45/runs/gate_stock+traj_*"
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np

from tau2.metrics import user_fidelity as uf

HERE = Path(__file__).resolve().parent
KEYS = ("USI_d1_d4", "D1_style", "D2_pacing", "D3_clarification", "D4_affect_reaction")
RATES = (*uf.D4_METRICS, "wds_per_turn")


def score(agg: dict, ref: dict) -> dict:
    r = uf.score_against_human_reference(agg, ref)
    return {k: round(float(r[k]), 1) for k in KEYS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="arm=glob ...")
    ap.add_argument("--out-name", default="usi_same_extractor.json")
    args = ap.parse_args()
    published = uf.load_reference_bundle()["panels"]["tau_usi"]
    live = uf.load_reference_bundle(human_data_dir=args.human_dir)
    humans = live["human_calls"]["tau_usi"]
    regex_ref = live["panels"]["tau_usi"]
    h_agg = uf.aggregate_behavioral_panel(humans)
    rng = random.Random(0)
    halves = []
    for _ in range(50):
        idx = list(range(len(humans)))
        rng.shuffle(idx)
        a = uf.aggregate_behavioral_panel([humans[i] for i in idx[: len(idx) // 2]])
        b = uf.aggregate_behavioral_panel([humans[i] for i in idx[len(idx) // 2 :]])
        halves.append(score(a, b["metrics"]))
    report = {
        "n_human_conversations": len(humans),
        "human_rates_published": {k: published.get(k) for k in RATES},
        "human_rates_same_regex": {k: round(regex_ref[k], 2) for k in RATES},
        "humans_vs_published_reference": score(h_agg, published),
        "human_split_half_same_extractor": {
            k: {
                "mean": round(float(np.mean([h[k] for h in halves])), 1),
                "p5": round(float(np.percentile([h[k] for h in halves], 5)), 1),
            }
            for k in KEYS
        },
        "arms": {},
    }
    for spec in args.runs:
        arm, pattern = spec.split("=", 1)
        calls = []
        for p in sorted(glob.glob(pattern)):
            calls += uf.load_tau2_results_calls(Path(p))[1]
        if not calls:
            continue
        agg = uf.aggregate_behavioral_panel(calls)
        report["arms"][arm] = {
            "n": len(calls),
            "rates": {k: round(agg["metrics"][k], 2) for k in RATES},
            "vs_published_reference": score(agg, published),
            "vs_same_extractor_humans": score(agg, regex_ref),
        }
        print(f"[usi] {arm}: {json.dumps(report['arms'][arm])}", flush=True)
    out = HERE / "results/usi" / args.out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("[usi] human split-half:", report["human_split_half_same_extractor"])


if __name__ == "__main__":
    main()
