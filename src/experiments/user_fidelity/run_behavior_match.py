"""Behavior match on TAU-USI (evaluation half): does the simulator DO what
real users do at the same moments?

For every context (real GPT-5.2 agent turn from TAU-USI) an LLM labels the
agent turn type and the behavior of (a) the real human reply and (b) each
simulator version's reply. We report:

* behavior distribution per version vs humans, and the total-variation (TV)
  distance conditional on agent turn type (weighted by turn-type frequency)
* the human-vs-human floor: TV between two random halves of the human
  conversations (mean over splits)
* same-context agreement: how often sim behavior == the human's behavior

Only aggregate counts are written; no TAU-USI text is stored.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.user_fidelity import vertex_simple as vs
from experiments.user_fidelity.run_indistinguishability import cached_jsonl, clean
from experiments.user_fidelity.run_tau_usi_eval import load_contexts
from experiments.user_fidelity.run_v7_behavior import BEHAVIORS, label_pair

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/behavior_match"


def cond_tv(a: dict, b: dict) -> float:
    """TV distance between P(behavior | turn type), weighted by turn frequency."""
    tot = sum(sum(c.values()) for c in a.values()) or 1
    tv = 0.0
    for t, ca in a.items():
        cb = b.get(t, Counter())
        na, nb = sum(ca.values()), sum(cb.values())
        if not na or not nb:
            continue
        d = 0.5 * sum(abs(ca.get(k, 0) / na - cb.get(k, 0) / nb) for k in BEHAVIORS)
        tv += d * na / tot
    return tv


def table(labels: list[tuple[str, str]]) -> dict:
    out: dict = defaultdict(Counter)
    for t, b in labels:
        out[t][b] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--versions", nargs="+", default=[])
    ap.add_argument("--workers", type=int, default=48)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ctxs = [
        c
        for c in load_contexts(args.human_dir / "tau_usi", 4, 5)
        if c["half"] == "eval"
    ]
    res_dir = HERE / "results"
    files = {
        "v0": res_dir / "tau_usi_eval/generations/v0.jsonl",
        "v6": res_dir / "tau_usi_eval/generations/v6.jsonl",
        "v7draft": res_dir / "v7_behavior/generations/tauusi_v7draft.jsonl",
        "v7": res_dir / "v7_behavior/generations/tauusi_v7.jsonl",
        "v7q": res_dir / "v7_behavior/generations/tauusi_v7q.jsonl",
    }
    for extra in args.versions:  # name=path
        n, p = extra.split("=", 1)
        files[n] = Path(p)

    def label_all(pairs):
        with ThreadPoolExecutor(args.workers) as pool:
            return list(pool.map(lambda p: label_pair(*p), pairs))

    human = label_all(
        [(c["prev_agent_text"], clean(c["human_turn_text"])) for c in ctxs]
    )
    h_tab = table(human)
    # human-vs-human floor: split conversations in two halves, 50 times
    rng = random.Random(0)
    convs = sorted({c["conv_id"] for c in ctxs})
    floors = []
    for _ in range(50):
        a = set(rng.sample(convs, len(convs) // 2))
        ta = table([lab for c, lab in zip(ctxs, human) if c["conv_id"] in a])
        tb = table([lab for c, lab in zip(ctxs, human) if c["conv_id"] not in a])
        floors.append(cond_tv(ta, tb))
    hb = Counter(b for _, b in human)
    n = len(human)
    report = {
        "n_contexts": n,
        "human": {"behavior_pct": {k: round(100 * hb[k] / n, 1) for k in BEHAVIORS}},
        "floor_cond_tv_split_half": round(sum(floors) / len(floors), 3),
        "versions": {},
    }
    print(
        f"[human] {report['human']['behavior_pct']} floor TV={report['floor_cond_tv_split_half']}",
        flush=True,
    )
    for name, path in files.items():
        if not path.exists():
            continue
        g = cached_jsonl(path)
        idx = [i for i, c in enumerate(ctxs) if c["context_id"] in g]
        labs = label_all(
            [
                (ctxs[i]["prev_agent_text"], g[ctxs[i]["context_id"]]["text"])
                for i in idx
            ]
        )
        # use the HUMAN-context turn type for both, so only behavior differs
        s_tab = table([(human[i][0], lab[1]) for i, lab in zip(idx, labs)])
        h_sub = table([human[i] for i in idx])
        sb = Counter(lab[1] for lab in labs)
        m = len(labs)
        report["versions"][name] = {
            "n": m,
            "cond_tv_vs_human": round(cond_tv(h_sub, s_tab), 3),
            "same_context_agreement": round(
                sum(human[i][1] == lab[1] for i, lab in zip(idx, labs)) / m, 3
            ),
            "behavior_pct": {k: round(100 * sb[k] / m, 1) for k in BEHAVIORS},
        }
        print(
            f"[{name}] TV={report['versions'][name]['cond_tv_vs_human']} agree={report['versions'][name]['same_context_agreement']} {report['versions'][name]['behavior_pct']}  spend=${vs.spend_usd():.2f}",
            flush=True,
        )
    (OUT / "behavior_match_tauusi_eval.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
