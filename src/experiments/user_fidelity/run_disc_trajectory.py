"""disc_trajectory: multi-turn trajectory classifier (roadmap Phase 0, check 3).

Can a classifier tell a simulated user's WHOLE conversation from a real
TAU-USI user's, using only the user-side sequence (not single-turn wording)?

Features per conversation (user messages only): number of turns, word-count
curve over the first turns, total / mean / max words, share of very short
turns, questions, politeness, pushback-like turns, turn index where the first
identifier (ID / email / long number) is revealed, identifiers in the opening,
and how the conversation ends.

Simulated side: tau2 rollouts on airline + retail (the TAU-USI domains).
Human side: the 495 TAU-USI conversations. Classifier: gradient boosting,
5-fold CV grouped by task; accuracy and AUROC with task-clustered bootstrap
95% CIs. Floor: the same classifier on random human-vs-human label splits.

CAVEAT: TAU-USI humans talked to a GPT-5.2 agent; our rollouts use a different
agent, so agent-driven differences (e.g. number of turns) inflate
detectability. Compare arms with each other, not only against the floor.

TAU-USI is used for evaluation only; only aggregates are written.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_disc_trajectory \
      --human-dir /path/external_human --runs "stock=results/gate45/runs/gate_stock_*" ...
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/disc_trajectory"
ID_RE = re.compile(r"@|#\w|\b[A-Za-z_]*\d[A-Za-z0-9_]{3,}\b|\b\d{4,}\b")
CONTROL_RE = re.compile(r"###[A-Z-]+###")
K = 6


def feats(turns: list[str]) -> list[float]:
    turns = [re.sub(r"\s+", " ", CONTROL_RE.sub(" ", t)).strip() for t in turns]
    turns = [t for t in turns if t]
    if not turns:
        return [0.0] * (K + 12)
    w = [len(t.split()) for t in turns]
    first_id = next((i for i, t in enumerate(turns) if ID_RE.search(t)), len(turns))
    curve = (w + [0] * K)[:K]
    return [
        float(len(turns)),
        float(sum(w)),
        float(np.mean(w)),
        float(np.max(w)),
        float(np.std(w)),
        float(np.mean([x <= 3 for x in w])),
        float(np.mean(["?" in t for t in turns])),
        float(
            np.mean(
                [
                    bool(re.search(r"thank|please|sorry|appreciate", t.lower()))
                    for t in turns
                ]
            )
        ),
        float(
            np.mean(
                [
                    bool(
                        re.search(
                            r"\b(no,|but|still|not what|again|why|wrong)\b", t.lower()
                        )
                    )
                    for t in turns
                ]
            )
        ),
        float(first_id),
        float(first_id / len(turns)),
        float(len(ID_RE.findall(turns[0]))),
        *[float(x) for x in curve],
    ]


def human_trajs(human_dir: Path) -> list[dict]:
    from tau2.metrics.user_fidelity import _TAU_USI_CMD_SET

    data = json.load(
        open(human_dir / "tau_usi" / "data" / "tau_bench_tasks_unified.json")
    )
    from experiments.user_fidelity.tau_usi_join import tau_usi_to_tau2

    tmap = tau_usi_to_tau2(human_dir)
    out = []
    for inst, rec in data.items():
        msgs = rec.get("conversation") or []
        m = re.search(r"task_index:(\S+)", str(msgs[0].get("content")) if msgs else "")
        turns = []
        for x in msgs:
            c = str(x.get("content") or "").strip()
            if x.get("role") != "user" or not c or c.lower().startswith("\\tau"):
                continue
            if c.lower() in _TAU_USI_CMD_SET:
                break
            turns.append(c)
        if turns and m:
            dom, tid = m.group(1).rsplit("-", 1)
            key = tmap.get(f"{dom}:{tid}")
            if key:  # joined to the tau2 task through the bijective scenario map
                out.append({"cluster": key, "domain": dom, "turns": turns})
    return out


def sim_trajs(pattern: str) -> list[dict]:
    out = []
    for p in sorted(glob.glob(pattern)):
        f = Path(p) / "results.json" if Path(p).is_dir() else Path(p)
        d = json.load(open(f))
        dom = (
            d.get("info", {}).get("environment_info", {}).get("domain_name")
            or Path(p).name.split("_")[2]
        )
        if dom not in ("airline", "retail"):
            continue
        for s in d["simulations"]:
            turns = [
                m["content"]
                for m in s["messages"]
                if m["role"] == "user" and m.get("content")
            ]
            if turns:
                out.append(
                    {"cluster": f"{dom}:{s['task_id']}", "domain": dom, "turns": turns}
                )
    return out


def cv_scores(X, y, groups, seed=0):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        clf = GradientBoostingClassifier(
            n_estimators=150, max_depth=3, random_state=seed
        )
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return oof, float(((oof > 0.5) == y).mean()), float(roc_auc_score(y, oof))


def boot(oof, y, groups, n=1000, seed=0):
    by = defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    keys = list(by)
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n):
        idx = [i for k in rng.integers(0, len(keys), len(keys)) for i in by[keys[k]]]
        accs.append(((oof[idx] > 0.5) == y[idx]).mean())
    return [
        round(float(np.percentile(accs, 2.5)), 3),
        round(float(np.percentile(accs, 97.5)), 3),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="arm=glob ...")
    ap.add_argument("--out-name", default="disc_trajectory.json")
    ap.add_argument("--task-keys-file", default="", help="JSON list of dom:task keys to keep")
    args = ap.parse_args()
    keep = set(json.load(open(args.task_keys_file))) if args.task_keys_file else None
    hum = human_trajs(args.human_dir)
    if keep:
        hum = [h for h in hum if h["cluster"] in keep]
    Xh = np.array([feats(h["turns"]) for h in hum])
    gh = np.array([h["cluster"] for h in hum])
    report: dict = {"n_human": len(hum), "arms": {}}

    # floor: random human-vs-human label splits (balanced to the sim sample size later)
    rng = random.Random(0)
    fl = []
    for r in range(20):
        idx = list(range(len(hum)))
        rng.shuffle(idx)
        y = np.zeros(len(hum), dtype=int)
        y[idx[: len(idx) // 2]] = 1
        fl.append(cv_scores(Xh, y, gh, seed=r)[1])
    report["floor_human_vs_human_acc"] = {
        "mean": round(float(np.mean(fl)), 3),
        "p95": round(float(np.percentile(fl, 95)), 3),
    }
    print("[floor]", report["floor_human_vs_human_acc"], flush=True)

    for spec in args.runs:

        arm, pattern = spec.split("=", 1)
        sim = [s for s in sim_trajs(pattern) if not keep or s["cluster"] in keep]
        if len(sim) < 20:
            print(f"[skip] {arm}: only {len(sim)} trajectories")
            continue
        tasks = {s["cluster"] for s in sim}
        hsel = [i for i, h in enumerate(hum) if h["cluster"] in tasks]
        Xs = np.array([feats(s["turns"]) for s in sim])
        X = np.vstack([Xh[hsel], Xs])
        y = np.array([0] * len(hsel) + [1] * len(sim))
        g = np.concatenate([gh[hsel], np.array([s["cluster"] for s in sim])])
        oof, acc, auc = cv_scores(X, y, g)
        # balanced accuracy, since humans have 3 conversations per task
        bal = float(
            (((oof > 0.5) == y)[y == 0].mean() + ((oof > 0.5) == y)[y == 1].mean()) / 2
        )
        report["arms"][arm] = {
            "n_sim": len(sim),
            "n_human_matched": len(hsel),
            "accuracy": round(acc, 3),
            "balanced_accuracy": round(bal, 3),
            "auroc": round(auc, 3),
            "accuracy_ci95": boot(oof, y, g),
            "sim_turns_mean": round(float(Xs[:, 0].mean()), 2),
            "human_turns_mean": round(float(Xh[hsel][:, 0].mean()), 2),
            "sim_words_per_turn": round(float(Xs[:, 2].mean()), 1),
            "human_words_per_turn": round(float(Xh[hsel][:, 2].mean()), 1),
            "sim_first_id_turn": round(float(Xs[:, 9].mean()), 2),
            "human_first_id_turn": round(float(Xh[hsel][:, 9].mean()), 2),
        }
        print(f"[traj] {arm}: {json.dumps(report['arms'][arm])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / args.out_name).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
