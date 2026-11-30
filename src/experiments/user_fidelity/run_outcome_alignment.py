"""Task-level outcome alignment between simulated-user rollouts and TAU-USI humans.

For each of the 164/165 airline + retail tasks, TAU-USI has three human
conversations with a reward. This compares a rollout arm's per-task pass with
the human pass rate on the same task: agreement with the human majority,
Pearson r with the human pass rate, mean absolute error, and a 5-bin
calibration error (ECE, paper-style: |sim rate - human rate| per difficulty
bin, weighted), with task-clustered bootstrap CIs, plus the human leave-one-out
ceiling (one annotator against the other two).

CAVEAT: TAU-USI humans talked to a GPT-5.2 agent; rollouts here may use another
agent, which shifts pass rates independently of the user. Compare arms with
each other. TAU-USI is evaluation-only; only aggregates are written.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def human_rewards(human_dir: Path) -> dict[str, list[float]]:
    data = json.load(
        open(human_dir / "tau_usi" / "data" / "tau_bench_tasks_unified.json")
    )
    out: dict[str, list[float]] = defaultdict(list)
    for rec in data.values():
        msgs = rec.get("conversation") or []
        m = re.search(r"task_index:(\S+)", str(msgs[0].get("content")) if msgs else "")
        if m and rec.get("reward") is not None:
            dom, tid = m.group(1).rsplit("-", 1)
            out[f"{dom}:{tid}"].append(float(rec["reward"] >= 1.0))
    return out


def sim_pass(pattern: str) -> dict[str, float]:
    out = {}
    for p in sorted(glob.glob(pattern)):
        f = Path(p) / "results.json" if Path(p).is_dir() else Path(p)
        dom = Path(p).name.split("_")[2]
        for s in json.load(open(f))["simulations"]:
            if s.get("reward_info"):
                out[f"{dom}:{s['task_id']}"] = float(s["reward_info"]["reward"] >= 1.0)
    return out


def stats(sim: np.ndarray, hum: np.ndarray, diff: np.ndarray) -> dict:
    maj = (hum >= 0.5).astype(float)
    ece = 0.0
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (diff >= lo) & (diff < hi)
        if m.any():
            ece += m.mean() * abs(sim[m].mean() - hum[m].mean())
    r = float(np.corrcoef(sim, hum)[0, 1]) if sim.std() > 0 and hum.std() > 0 else 0.0
    return {
        "pass_rate": float(sim.mean()),
        "human_pass_rate": float(hum.mean()),
        "agree_with_human_majority": float((sim == maj).mean()),
        "pearson_r": r,
        "mae": float(np.abs(sim - hum).mean()),
        "ece5": float(ece),
    }


def boot(sim, hum, diff, n=1000):
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(n):
        i = rng.integers(0, len(sim), len(sim))
        rows.append(stats(sim[i], hum[i], diff[i]))
    return {
        k: [
            round(float(np.percentile([r[k] for r in rows], 2.5)), 3),
            round(float(np.percentile([r[k] for r in rows], 97.5)), 3),
        ]
        for k in rows[0]
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out-name", default="outcome_alignment.json")
    args = ap.parse_args()
    hr = human_rewards(args.human_dir)
    arms = {s.split("=", 1)[0]: sim_pass(s.split("=", 1)[1]) for s in args.runs}
    # difficulty: mean simulated pass over all arms (fixed label per task)
    common = sorted(set(hr).intersection(*[set(a) for a in arms.values()]))
    diff = np.array([np.mean([a[t] for a in arms.values()]) for t in common])
    hum = np.array([np.mean(hr[t]) for t in common])
    report = {"n_tasks": len(common), "arms": {}}
    # human ceiling: one annotator vs the mean of the other two
    loo = []
    for j in range(3):
        ok = [t for t in common if len(hr[t]) == 3]
        s = np.array([hr[t][j] for t in ok])
        h = np.array([np.mean(hr[t][:j] + hr[t][j + 1 :]) for t in ok])
        d = np.array([np.mean([a[t] for a in arms.values()]) for t in ok])
        loo.append(stats(s, h, d))
    report["human_leave_one_out"] = {
        k: round(float(np.mean([x[k] for x in loo])), 3) for k in loo[0]
    }
    print("[human LOO]", report["human_leave_one_out"])
    for name, a in arms.items():
        sim = np.array([a[t] for t in common])
        st = {k: round(v, 3) for k, v in stats(sim, hum, diff).items()}
        report["arms"][name] = {"point": st, "ci95": boot(sim, hum, diff)}
        print(
            f"[align] {name}: {st}  CI agree {report['arms'][name]['ci95']['agree_with_human_majority']} r {report['arms'][name]['ci95']['pearson_r']}"
        )
    out = HERE / "results/outcomes" / args.out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
