"""Memorisation check: do simulator replies copy TAU-USI calibration-half replies?

Compares simulator user turns with the calibration-half participant replies the adapter was
trained on. Reference rate: held-out participant replies against the same calibration replies
(people reuse stock phrases too). Prints counts only, never text.
"""

import argparse
import glob
import json
import os
import re
from pathlib import Path

from experiments.user_fidelity.run_tau_usi_eval import half_of


def norm(t: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", t.lower()).split()


def grams(w: list[str], n: int) -> set:
    return {tuple(w[i : i + n]) for i in range(len(w) - n + 1)}


TRAIN_BY_N: dict = {}


def longest_run(w: list[str]) -> int:
    """Longest run of consecutive words that also appears in some training reply."""
    best = 0
    for n in range(1, len(w) + 1):
        if not (grams(w, n) & TRAIN_BY_N.get(n, set())):
            break
        best = n
    return best


def rate(replies: list[str], train_full: set, train_g: set, n: int, min_words: int) -> dict:
    long = [norm(r) for r in replies]
    runs = sorted(longest_run(w) for w in long if w)
    long = [w for w in long if len(w) >= min_words]
    exact = sum(1 for w in long if " ".join(w) in train_full)
    share = sum(1 for w in long if grams(w, n) & train_g)
    return {
        "replies": len(long),
        "exact_copy_pct": round(100 * exact / max(1, len(long)), 2),
        f"shares_{n}gram_pct": round(100 * share / max(1, len(long)), 2),
        "longest_shared_run_p99": runs[int(0.99 * (len(runs) - 1))] if runs else 0,
        "longest_shared_run_max": runs[-1] if runs else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="arm=glob ...")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-words", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--task-keys-file", default="", help="keep only these dom:task keys in simulator runs")
    a = ap.parse_args()
    d = json.load(open(a.human_dir / "tau_usi/data/tau_bench_tasks_unified.json"))
    cal, held = [], []
    for k, v in d.items():
        base = re.sub(r"_ann\d+$", "", k)
        dom, idx = base.rsplit("_", 1)
        us = [m.get("content") or "" for m in v["conversation"][2:] if m["role"] == "user"]
        (held if half_of(f"{dom}:{idx}") == "eval" else cal).extend(us)
    tw = [norm(r) for r in cal]
    train_full = {" ".join(w) for w in tw if len(w) >= a.min_words}
    train_g = set().union(*(grams(w, a.n) for w in tw))
    for n in range(1, max(len(w) for w in tw) + 1):
        TRAIN_BY_N[n] = set().union(*(grams(w, n) for w in tw))
    rep = {"calibration_replies": len(cal), "heldout_humans": rate(held, train_full, train_g, a.n, a.min_words)}
    keep = set(json.load(open(a.task_keys_file))) if a.task_keys_file else None
    for spec in a.runs:
        arm, pat = spec.split("=", 1)
        rs = []
        for p in glob.glob(pat):
            f = p if os.path.isfile(p) else os.path.join(p, "results.json")
            dom = "airline" if "airline" in p else "retail"
            for s in json.load(open(f))["simulations"]:
                if keep and f"{dom}:{s['task_id']}" not in keep:
                    continue
                rs += [m.get("content") or "" for m in s["messages"] if m["role"] == "user"]
        rep[arm] = rate(rs, train_full, train_g, a.n, a.min_words)
    for k, v in rep.items():
        print("[mem]", k, v)
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
