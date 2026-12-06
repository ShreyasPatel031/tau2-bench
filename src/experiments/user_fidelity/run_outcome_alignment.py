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
    """Human pass/fail per tau2 task, joined through the bijective scenario map."""
    from experiments.user_fidelity.tau_usi_join import tau_usi_to_tau2

    tmap = tau_usi_to_tau2(human_dir)
    data = json.load(
        open(human_dir / "tau_usi" / "data" / "tau_bench_tasks_unified.json")
    )
    out: dict[str, list[float]] = defaultdict(list)
    for rec in data.values():
        msgs = rec.get("conversation") or []
        m = re.search(r"task_index:(\S+)", str(msgs[0].get("content")) if msgs else "")
        if m and rec.get("reward") is not None:
            dom, tid = m.group(1).rsplit("-", 1)
            key = tmap.get(f"{dom}:{tid}")
            if key:  # one TAU-USI retail task has no tau2 counterpart
                out[key].append(float(rec["reward"] >= 1.0))
    return out


def sim_pass(pattern: str) -> dict[str, float]:
    """Mean pass per task over every run the pattern matches (all trials)."""
    acc: dict[str, list[float]] = {}
    for p in sorted(glob.glob(pattern)):
        f = Path(p) / "results.json" if Path(p).is_dir() else Path(p)
        dom = Path(p).name.split("_")[2]
        for s in json.load(open(f))["simulations"]:
            if s.get("reward_info"):
                acc.setdefault(f"{dom}:{s['task_id']}", []).append(
                    float(s["reward_info"]["reward"] >= 1.0)
                )
    return {k: float(np.mean(v)) for k, v in acc.items()}


def stats(sim: np.ndarray, hum: np.ndarray, diff: np.ndarray) -> dict:
    maj = (hum >= 0.5).astype(float)
    ece = 0.0
    edges = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (diff >= lo) & (diff < hi)
        if m.any():
            ece += m.mean() * abs(sim[m].mean() - hum[m].mean())
    r = float(np.corrcoef(sim, hum)[0, 1]) if sim.std() > 0 and hum.std() > 0 else 0.0
    rho = 0.0
    if sim.std() > 0 and hum.std() > 0:
        from scipy.stats import spearmanr

        rho = float(spearmanr(sim, hum).statistic)
    return {
        "pass_rate": float(sim.mean()),
        "human_pass_rate": float(hum.mean()),
        "agree_with_human_majority": float(((sim >= 0.5).astype(float) == maj).mean()),
        "pearson_r": r,
        "spearman_rho": rho,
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
    ap.add_argument("--task-keys-file", default="", help="JSON list of tau2 dom:task keys to keep")
    args = ap.parse_args()
    hr = human_rewards(args.human_dir)
    if args.task_keys_file:
        keep = set(json.load(open(args.task_keys_file)))
        hr = {t: v for t, v in hr.items() if t in keep}
    arms = {s.split("=", 1)[0]: sim_pass(s.split("=", 1)[1]) for s in args.runs}
    # difficulty: mean simulated pass over all arms (fixed label per task)
    common = sorted(set(hr).intersection(*[set(a) for a in arms.values()]))
    diff = np.array([np.mean([a[t] for a in arms.values()]) for t in common])
    hum = np.array([np.mean(hr[t]) for t in common])
    report = {"n_tasks": len(common), "join": "bijective scenario map", "arms": {}}
    doms = sorted({t.split(":")[0] for t in common})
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
        # bin by the other arms only: including the scored arm's own single
        # trial in the difficulty index inflates its calibration error
        rest = [b for n2, b in arms.items() if n2 != name]
        if rest:
            diff = np.array([np.mean([b[t] for b in rest]) for t in common])
        st = {k: round(v, 3) for k, v in stats(sim, hum, diff).items()}
        report["arms"][name] = {"point": st, "ci95": boot(sim, hum, diff)}
        report["arms"][name]["by_domain"] = {}
        for d in doms:
            m = np.array([t.startswith(d + ":") for t in common])
            report["arms"][name]["by_domain"][d] = {
                k: round(v, 3) for k, v in stats(sim[m], hum[m], diff[m]).items()
            }
        print(
            f"[align] {name}: {st}  CI agree {report['arms'][name]['ci95']['agree_with_human_majority']} r {report['arms'][name]['ci95']['pearson_r']}"
        )
    out = HERE / "results/outcomes" / args.out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
