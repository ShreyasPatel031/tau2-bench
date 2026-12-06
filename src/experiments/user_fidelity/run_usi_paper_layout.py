"""USI in the paper's layout, with the paper's human check.

Zhou et al. (arXiv:2603.11245, Sec. 3.2 and App. A.4) define
  D1 (8): Wds/trn, Short%, Polite%, Dash%, Ack%, VerbCV, Repeat%, IDConf%
  D2 (4): FrntId%, IDs/trn, Wds/trn, Open.Wds
  D3 (5): Uncert%, Certn%, Pushbk%, ClarfyQ%, InfoQ%
  D4 (3): Emot%, Accuse%, Pivot%
each metric scored by Dice against a human batch, dimension = mean Dice, a
simulator compared with each of the three human annotation batches (mean, std).
USI also averages in (1-ECE)*100 and, with survey data, Eval. This script
reports the D1-D4 mean and USI_5 = (D1+D2+D3+D4+(1-ECE)*100)/5; Eval needs the
post-task survey and is not computed. ECE follows Sec. 3.2: tasks are put in
five equal-width difficulty bins (difficulty = mean pass rate over the
simulator arms given to this script), and ECE is the bin-weighted absolute gap
between simulator and human pass rates. Human and tau2 tasks are joined through
the bijective scenario map (`tau_usi_join`), never by raw task number.

Emot% uses the public NRC Word-Emotion Association Lexicon (Mohammad and
Turney, 2013; free for research, not redistributed here: pass `--nrc-json`).
A turn counts if it has a word tagged anger, disgust, fear or sadness. The
paper does not say which NRC categories it uses, so this is our choice.
LIWC2015, which the paper also cites, is proprietary and is not used. Pivot%
uses a wider phrase list than `tau2.metrics.user_fidelity`.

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
import re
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


PIVOT_RE = re.compile(
    r"\b(?:actually|instead|on second thought|never\s*mind|forget (?:that|it)"
    r"|how about|what about|what if|or maybe|let'?s (?:just|try|go with|do)"
    r"|in that case|otherwise|rather|change (?:that|it) to|switch (?:to|it)"
    r"|different (?:one|option|item|plan)|scratch that)\b",
    re.I,
)
NRC_NEG = ("anger", "disgust", "fear", "sadness")
WORD_RE = re.compile(r"[a-z']+")


def load_nrc(path: Path | None) -> set[str]:
    if not path or not path.exists():
        return set()
    lex = json.load(open(path))
    return {w for w, cats in lex.items() if any(c in cats for c in NRC_NEG)}


def lexical_overrides(calls, nrc: set[str]) -> dict:
    """Emot% (NRC) and Pivot% (wide list), as % of user turns per call, averaged."""
    emo, piv = [], []
    for c in calls:
        turns = [t.text for t in c.turns if t.role == "user" and t.text.strip()]
        if not turns:
            continue
        piv.append(100 * np.mean([bool(PIVOT_RE.search(t)) for t in turns]))
        if nrc:
            emo.append(
                100
                * np.mean(
                    [any(w in nrc for w in WORD_RE.findall(t.lower())) for t in turns]
                )
            )
    out = {"pivot_pct": float(np.mean(piv))}
    if nrc:
        out["emotion_pct"] = float(np.mean(emo))
    return out


def panel(calls, nrc: set[str]) -> dict:
    m = dict(uf.aggregate_behavioral_panel(calls)["metrics"])
    m.update(lexical_overrides(calls, nrc))
    return m


def task_pass(calls, tmap: dict | None = None) -> dict[str, float]:
    """Mean pass per tau2 task key. Human calls are mapped through `tmap`."""
    acc: dict[str, list[float]] = {}
    for c in calls:
        if c.reward is None:
            continue
        if tmap is None:
            key = f"{c.domain}:{c.task_id}"
        else:
            base = re.sub(r"_ann\d+$", "", str(c.call_id))
            dom, idx = base.rsplit("_", 1)
            key = tmap.get(f"{dom}:{idx}")
        if key:
            acc.setdefault(key, []).append(float(c.reward >= 1.0))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def ece5(a: dict, b: dict, diff: dict) -> float:
    keys = [k for k in a if k in b and k in diff]
    if not keys:
        return float("nan")
    x = np.array([a[k] for k in keys])
    y = np.array([b[k] for k in keys])
    d = np.array([diff[k] for k in keys])
    e = 0.0
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        if m.any():
            e += m.mean() * abs(x[m].mean() - y[m].mean())
    return float(e)


def dims(sim: dict, hum: dict) -> dict:
    out = {}
    for d, keys in LAYOUT.items():
        out[d] = float(
            np.mean([uf.compute_sorensen_dice(sim[k], hum[k]) for k in keys])
        )
    out["D1_D4_mean"] = float(np.mean([out[d] for d in LAYOUT]))
    return out


def ms(rows: list[dict]) -> dict:
    """Mean and std over rows; ECE keeps three decimals."""
    out = {}
    for k in rows[0]:
        nd = 3 if k == "ECE" else 1
        out[k] = [
            round(float(np.mean([r[k] for r in rows])), nd),
            round(float(np.std([r[k] for r in rows])), nd),
        ]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="*", default=[], help="arm=glob ...")
    ap.add_argument("--out-name", default="usi_paper_layout.json")
    ap.add_argument("--nrc-json", type=Path, default=None, help="NRC lexicon json")
    ap.add_argument(
        "--half",
        choices=["all", "calib", "eval"],
        default="all",
        help="score only tasks of one TAU-USI half (same task split as the rulers)",
    )
    ap.add_argument(
        "--task-keys-file",
        default="",
        help="JSON list of tau2 dom:task keys to keep (overrides --half)",
    )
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
    from experiments.user_fidelity.tau_usi_join import tau_usi_to_tau2

    nrc = load_nrc(args.nrc_json)
    tmap = tau_usi_to_tau2(args.human_dir)
    keep_sim: set[str] | None = None
    if args.task_keys_file:
        keep_sim = set(json.load(open(args.task_keys_file)))

        def _t2(c) -> str:
            base = re.sub(r"_ann\d+$", "", str(c.call_id))
            dom, idx = base.rsplit("_", 1)
            return tmap.get(f"{dom}:{idx}", "")

        batches = {b: [c for c in v if _t2(c) in keep_sim] for b, v in batches.items()}
        calls = [c for v in batches.values() for c in v]
    elif args.half != "all":
        from experiments.user_fidelity.run_tau_usi_eval import half_of

        def v1key(c) -> str:
            base = re.sub(r"_ann\d+$", "", str(c.call_id))
            dom, idx = base.rsplit("_", 1)
            return f"{dom}:{idx}"

        batches = {
            b: [c for c in v if half_of(v1key(c)) == args.half]
            for b, v in batches.items()
        }
        calls = [c for v in batches.values() for c in v]
        keep_sim = {t2 for t1, t2 in tmap.items() if half_of(t1) == args.half}
    panels = {b: panel(v, nrc) for b, v in batches.items() if v}
    hpass = {b: task_pass(v, tmap) for b, v in batches.items() if v}
    allp = panel(calls, nrc)
    arms = {}
    for spec in args.runs:
        arm, pattern = spec.split("=", 1)
        sc = []
        for p in sorted(glob.glob(pattern)):
            sc += uf.load_tau2_results_calls(Path(p))[1]
        if keep_sim is not None:
            sc = [c for c in sc if f"{c.domain}:{c.task_id}" in keep_sim]
        if sc:
            arms[arm] = sc
    spass = {a: task_pass(v) for a, v in arms.items()}
    tasks = sorted(set().union(*[set(v) for v in spass.values()])) if spass else []
    # Difficulty bins must be independent of both series being compared. Binning
    # by the mean of the scored one-trial arms (the earlier behaviour) conditions
    # on the simulator's own noise and forces a large gap in the extreme bins.
    # Each comparison x vs human batch b is binned by a third human batch c.
    diff = bool(tasks)

    def ece_vs(x: dict, b: str, exclude: tuple = ()) -> float:
        others = [c for c in hpass if c != b and c not in exclude]
        return float(np.mean([ece5(x, hpass[b], hpass[c]) for c in others]))

    def with_ece(d: dict, e: float) -> dict:
        d = dict(d)
        d["ECE"] = e
        d["USI_5"] = float(np.mean([d["D1"], d["D2"], d["D3"], d["D4"], (1 - e) * 100]))
        return d

    pairs = list(itertools.permutations(panels, 2))
    human = ms(
        [
            with_ece(dims(panels[a], panels[b]), ece_vs(hpass[a], b, (a,)))
            if diff
            else dims(panels[a], panels[b])
            for a, b in pairs
        ]
    )
    keys = sorted({k for v in LAYOUT.values() for k in v})
    report = {
        "nrc_lexicon_loaded": bool(nrc),
        "join": "bijective scenario map",
        "half": args.half,
        "ece_bins": "third human batch (independent of both compared series)",
        "batch_sizes": {b: len(v) for b, v in batches.items()},
        "human_inter_batch_this_extractor": human,
        "human_table1_paper": PAPER_HUMAN_DIMS,
        "human_rates_this_extractor": {k: round(allp[k], 2) for k in keys},
        "human_rates_stated_in_paper": PAPER_HUMAN_RATES,
        "arms": {},
    }
    print("[human] batches", report["batch_sizes"], "NRC loaded:", bool(nrc))
    print("[human] inter-batch, this extractor:", human)
    print("[human] paper Table 1:", PAPER_HUMAN_DIMS)
    print(
        "[human] rates ours vs paper:",
        {k: (round(allp[k], 2), v) for k, v in PAPER_HUMAN_RATES.items()},
        "| emotion_pct",
        round(allp["emotion_pct"], 2),
    )
    for arm, sc in arms.items():
        sp = panel(sc, nrc)
        report["arms"][arm] = {
            "n": len(sc),
            "vs_three_human_batches": ms(
                [
                    with_ece(dims(sp, panels[b]), ece_vs(spass[arm], b))
                    for b in panels
                ]
            ),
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
