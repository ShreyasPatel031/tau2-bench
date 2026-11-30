"""USI in the paper's layout, with the paper's human check.

Zhou et al. (arXiv:2603.11245, Sec. 3.2 and App. A.4) define
  D1 (8): Wds/trn, Short%, Polite%, Dash%, Ack%, VerbCV, Repeat%, IDConf%
  D2 (4): FrntId%, IDs/trn, Wds/trn, Open.Wds
  D3 (5): Uncert%, Certn%, Pushbk%, ClarfyQ%, InfoQ%
  D4 (3): Emot%, Accuse%, Pivot%
each metric scored by Dice against a human batch, dimension = mean Dice, a
simulator compared with each of the three human annotation batches (mean, std).
USI also averages in (1-ECE)*100 and, with survey data, Eval; those two are NOT
computed here, so this reports the D1-D4 mean only.

The paper publishes no code and no word lists (it cites LIWC2015 and the NRC
emotion lexicon for some features), so the extractor here is this repository's
keyword / regex extractor. The check below says how far that is from the paper:
the three human batches scored against each other should give about
D1 87.4, D2 97.9, D3 88.0, D4 93.5 (Table 1), and the paper states human rates
Short% 29.0, Polite% 15.3, IDs/trn 2.6, Uncert% 7.3, Certn% 1.0, Pivot% 8.4.

TAU-USI is used for evaluation only; only aggregates are written.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
from pathlib import Path

import numpy as np

from tau2.metrics import user_fidelity as uf

HERE = Path(__file__).resolve().parent
LAYOUT = {
    "D1": [
        "wds_per_turn",
        "short_turn_pct",
        "polite_pct",
        "dash_pct",
        "ack_only_pct",
        "verbosity_cv",
        "trigram_repeat_pct",
        "identity_confusion_pct",
    ],
    "D2": ["frontload_pct", "ids_per_turn", "wds_per_turn", "opener_words"],
    "D3": [
        "uncertainty_pct",
        "certainty_pct",
        "pushback_pct",
        "clarify_q_pct",
        "info_q_pct",
    ],
    "D4": ["emotion_pct", "accusation_pct", "pivot_pct"],
}
PAPER_HUMAN_DIMS = {"D1": 87.4, "D2": 97.9, "D3": 88.0, "D4": 93.5}
PAPER_HUMAN_RATES = {
    "short_turn_pct": 29.0,
    "polite_pct": 15.3,
    "ids_per_turn": 2.6,
    "uncertainty_pct": 7.3,
    "certainty_pct": 1.0,
    "pivot_pct": 8.4,
}


def dims(sim: dict, hum: dict) -> dict:
    out = {}
    for d, keys in LAYOUT.items():
        out[d] = float(
            np.mean([uf.compute_sorensen_dice(sim[k], hum[k]) for k in keys])
        )
    out["D1_D4_mean"] = float(np.mean([out[d] for d in LAYOUT]))
    return out


def ms(rows: list[dict]) -> dict:
    return {
        k: [
            round(float(np.mean([r[k] for r in rows])), 1),
            round(float(np.std([r[k] for r in rows])), 1),
        ]
        for k in rows[0]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="arm=glob ...")
    ap.add_argument("--out-name", default="usi_paper_layout.json")
    args = ap.parse_args()
    calls = uf.load_reference_bundle(human_data_dir=args.human_dir)["human_calls"][
        "tau_usi"
    ]
    batches: dict[str, list] = {"ann1": [], "ann2": [], "ann3": []}
    for c in calls:
        cid = str(getattr(c, "call_id", "") or getattr(c, "instance_id", ""))
        b = (
            "ann2"
            if cid.endswith("_ann2")
            else "ann3"
            if cid.endswith("_ann3")
            else "ann1"
        )
        batches[b].append(c)
    panels = {
        b: uf.aggregate_behavioral_panel(v)["metrics"] for b, v in batches.items() if v
    }
    allp = uf.aggregate_behavioral_panel(calls)["metrics"]
    human = ms(
        [dims(panels[a], panels[b]) for a, b in itertools.permutations(panels, 2)]
    )
    keys = sorted({k for v in LAYOUT.values() for k in v})
    report = {
        "batch_sizes": {b: len(v) for b, v in batches.items()},
        "human_inter_batch_this_extractor": human,
        "human_table1_paper": PAPER_HUMAN_DIMS,
        "human_rates_this_extractor": {k: round(allp[k], 2) for k in keys},
        "human_rates_stated_in_paper": PAPER_HUMAN_RATES,
        "arms": {},
    }
    print("[human] batches", report["batch_sizes"])
    print("[human] inter-batch, this extractor:", human)
    print("[human] paper Table 1:", PAPER_HUMAN_DIMS)
    print(
        "[human] rates ours vs paper:",
        {k: (round(allp[k], 2), v) for k, v in PAPER_HUMAN_RATES.items()},
    )
    for spec in args.runs:
        arm, pattern = spec.split("=", 1)
        sc = []
        for p in sorted(glob.glob(pattern)):
            sc += uf.load_tau2_results_calls(Path(p))[1]
        if not sc:
            continue
        sp = uf.aggregate_behavioral_panel(sc)["metrics"]
        report["arms"][arm] = {
            "n": len(sc),
            "vs_three_human_batches": ms([dims(sp, h) for h in panels.values()]),
            "rates": {k: round(sp[k], 2) for k in keys},
        }
        print(
            f"[usi] {arm}: {report['arms'][arm]['vs_three_human_batches']}", flush=True
        )
    out = HERE / "results/usi" / args.out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
