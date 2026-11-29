"""Does the ABCD-tuned humanizing pipeline hold on real tau-bench users (TAU-USI)?

TAU-USI (cmu-lti/tau-usi, CC-BY-NC-4.0, no LLM training) has 495 real people
doing 165 tau-bench airline/retail tasks. We use it for EVALUATION and for
AGGREGATE CALIBRATION ONLY:

* split by task (md5 of task id) into a calibration half and an evaluation half
* no TAU-USI text ever enters a prompt, an example bank, or model weights;
  style donors stay from ABCD train
* calibration uses only aggregate statistics of the calibration half's human
  replies (a histogram over length / capitalization / punctuation / question
  bins), which reweights which ABCD donors are sampled

Variants (Gemini 2.5 Flash):
  v0      stock tau2 user-simulator prompt with the task instruction
  v6      ABCD-tuned pipeline (donor style copy + meaning check + length gate)
  v6cal   v6 with donor sampling reweighted to the calibration-half histogram
  floor   a real TAU-USI reply to a similar agent message from another task in
          the same half (human vs human control)

Scored on the evaluation half with pairwise detectors trained on the
calibration half (TF-IDF+style, embedding difference) and a few-shot judge.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_tau_usi_eval \
      --human-dir /path/external_human --stage all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from experiments.user_fidelity import vertex_simple as vs
from experiments.user_fidelity.run_indistinguishability import (
    REWRITE_V6,
    Retriever,
    clean,
    gen_guarded,
    gen_v0,
    load_human_bank,
    run_cached,
)
from tau2.metrics.user_fidelity import (
    _TAU_USI_CMD_SET,
    _TAU_USI_HIDDEN_TAG_RE,
    _TAU_USI_TOOL_TAG_RE,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/tau_usi_eval"
GREETING = "Hi! How can I help you today?"


def half_of(task_key: str) -> str:
    return (
        "calib"
        if int(hashlib.md5(task_key.encode()).hexdigest(), 16) % 2 == 0
        else "eval"
    )


def visible_agent_text(content: str) -> str:
    t = _TAU_USI_TOOL_TAG_RE.sub(" ", content)
    t = re.sub(r"<function=.*?</function>", " ", t, flags=re.S)
    t = _TAU_USI_HIDDEN_TAG_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def instruction_of(msgs: list[dict]) -> str:
    for m in msgs:
        c = str(m.get("content") or "")
        if m.get("role") == "assistant" and "<|canvas|>" in c and "Instruction" in c:
            body = c.split("<|canvas|>", 1)[1]
            body = re.split(r"<\|/?canvas\|>", body)[0]
            body = re.sub(r"\*\*Instruction:\*\*", "", body)
            return re.sub(r"\s+", " ", body).strip()
    return ""


def load_contexts(tau_dir: Path, per_conv: int, seed: int) -> list[dict[str, Any]]:
    data = json.load(open(tau_dir / "data" / "tau_bench_tasks_unified.json"))
    rng = random.Random(seed)
    out = []
    for inst_id, rec in sorted(data.items()):
        msgs = rec.get("conversation") or []
        instr = instruction_of(msgs)
        if not instr:
            continue
        dom = inst_id.split("_")[0]
        first = str(msgs[0].get("content") or "") if msgs else ""
        m_idx = re.search(r"task_index:(\S+)", first)
        task_key = m_idx.group(1) if m_idx else f"{dom}:{rec.get('task_id')}"
        hist: list[dict[str, str]] = []
        cands = []
        for m in msgs:
            role, c = m.get("role"), str(m.get("content") or "").strip()
            if not c:
                continue
            if role == "user":
                low = c.lower()
                if low.startswith("\\tau"):
                    continue
                if low in _TAU_USI_CMD_SET:
                    break
                prev_agent = next(
                    (h["content"] for h in reversed(hist) if h["role"] == "agent"), ""
                )
                n_user = sum(h["role"] == "user" for h in hist)
                cands.append(
                    {
                        "context_id": f"tauusi_{inst_id}_u{n_user}",
                        "task_key": task_key,
                        "conv_id": inst_id,
                        "domain": dom,
                        "source_dataset": "tau_usi",
                        "half": half_of(task_key),
                        "instructions": instr,
                        "prefix_turns": list(hist[-10:])
                        or [{"role": "agent", "content": GREETING}],
                        "prev_agent_text": prev_agent or GREETING,
                        "human_turn_text": c,
                        "turn_index": n_user + 1,
                    }
                )
                hist.append({"role": "user", "content": c})
            elif role == "assistant":
                vis = visible_agent_text(c)
                if vis and "<|canvas|>" not in c:
                    hist.append({"role": "agent", "content": vis})
        cands = [x for x in cands if clean(x["human_turn_text"])]
        out.extend(rng.sample(cands, min(per_conv, len(cands))))
    return out


# --- aggregate calibration -------------------------------------------------


def style_bin(t: str) -> tuple:
    n = len(t.split())
    lb = next(i for i, b in enumerate([1, 3, 7, 15, 30, 10**9]) if n <= b)
    return (lb, t[:1].isupper(), t.rstrip()[-1:] in ".!?", "?" in t)


def histogram(texts: list[str]) -> dict:
    c = Counter(style_bin(clean(t)) for t in texts if clean(t))
    tot = sum(c.values())
    return {k: v / tot for k, v in c.items()}


class WeightedRetriever(Retriever):
    """ABCD donors sampled with importance weights p_target(bin) / p_abcd(bin)."""

    def __init__(self, bank, target: dict):
        super().__init__(bank)
        src = histogram([b["human"] for b in bank])
        self.w = np.array(
            [
                min(
                    10.0,
                    target.get(style_bin(b["human"]), 0.0)
                    / max(src.get(style_bin(b["human"]), 1e-9), 1e-9),
                )
                for b in bank
            ]
        )

    def top(self, agent_text, opening, k, rng):
        q = self.vec.transform([agent_text])
        sims = (self.mat @ q.T).toarray().ravel()
        sims = np.where(self.opening == opening, sims, sims - 0.15)
        idx = np.argsort(-sims)[: k * 8]
        p = self.w[idx] + 1e-6
        p = p / p.sum()
        np_rng = np.random.default_rng(rng.randrange(2**32))
        pick = np_rng.choice(idx, size=min(k, len(idx)), replace=False, p=p)
        return [self.bank[i] for i in pick]


# --- floor ---------------------------------------------------------------


def make_floor(ctxs: list[dict]) -> dict[str, dict]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    out = {}
    for half in ("calib", "eval"):
        sel = [c for c in ctxs if c["half"] == half]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        M = vec.fit_transform([c["prev_agent_text"] for c in sel])
        S = (M @ M.T).toarray()
        for i, c in enumerate(sel):
            order = np.argsort(-S[i])
            j = next(j for j in order if sel[j]["task_key"] != c["task_key"])
            out[c["context_id"]] = {"text": clean(sel[j]["human_turn_text"])}
    return out


# --- scoring ---------------------------------------------------------------


def to_rows(ctxs, gen) -> list[dict]:
    rows = []
    for c in ctxs:
        g = gen.get(c["context_id"])
        h = clean(c["human_turn_text"])
        if g and g.get("text") and h and g["text"] != h:
            rows.append(
                {
                    "context_id": c["context_id"],
                    "split": "tune" if c["half"] == "calib" else "heldout",
                    "agent": c["prev_agent_text"],
                    "human": h,
                    "sim": g["text"],
                    "turn": c["turn_index"],
                }
            )
    return rows


def stats(texts: list[str]) -> dict:
    w = [len(t.split()) for t in texts]
    return {
        "words_mean": round(float(np.mean(w)), 1),
        "words_median": float(np.median(w)),
        "starts_upper": round(float(np.mean([t[:1].isupper() for t in texts])), 2),
        "ends_punct": round(
            float(np.mean([t.rstrip()[-1:] in ".!?" for t in texts])), 2
        ),
        "has_q": round(float(np.mean(["?" in t for t in texts])), 2),
        "upper_ratio": round(
            float(
                np.mean([sum(ch.isupper() for ch in t) / max(1, len(t)) for t in texts])
            ),
            3,
        ),
        "polite": round(
            float(
                np.mean(
                    [
                        bool(re.search(r"thank|please|sorry|appreciate", t.lower()))
                        for t in texts
                    ]
                )
            ),
            2,
        ),
    }


def main() -> None:
    from experiments.user_fidelity.run_detectors_v2 import judge_fs, pair_emb, pair_text

    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--per-conv", type=int, default=4)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--judge-n", type=int, default=150)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gdir = OUT / "generations"

    ctxs = load_contexts(args.human_dir / "tau_usi", args.per_conv, args.seed)
    halves = Counter(c["half"] for c in ctxs)
    print(
        f"[data] {len(ctxs)} TAU-USI contexts {dict(halves)} from {len({c['conv_id'] for c in ctxs})} conversations",
        flush=True,
    )

    bank = load_human_bank(args.human_dir)
    model = "gemini-2.5-flash"
    gens: dict[str, dict] = {}
    gens["v0"] = run_cached(gdir / "v0.jsonl", ctxs, gen_v0(model), args.workers)
    have = [c for c in ctxs if c["context_id"] in gens["v0"]]
    gens["v6"] = run_cached(
        gdir / "v6.jsonl",
        have,
        gen_guarded(
            model,
            gens["v0"],
            Retriever(bank),
            args.seed,
            REWRITE_V6,
            {},
            tries=4,
            length_gate=True,
        ),
        args.workers,
    )
    calib_humans = [c["human_turn_text"] for c in ctxs if c["half"] == "calib"]
    target = histogram(calib_humans)
    gens["v6cal"] = run_cached(
        gdir / "v6cal.jsonl",
        have,
        gen_guarded(
            model,
            gens["v0"],
            WeightedRetriever(bank, target),
            args.seed,
            REWRITE_V6,
            {},
            tries=4,
            length_gate=True,
        ),
        args.workers,
    )
    gens["floor"] = make_floor(ctxs)

    report: dict[str, Any] = {
        "n_contexts": len(ctxs),
        "halves": dict(halves),
        "calibration_target_histogram": {
            str(k): round(v, 4) for k, v in sorted(target.items())
        },
        "aggregate_stats_calib_half": {
            "human": stats([clean(t) for t in calib_humans])
        },
        "variants": {},
    }
    for v in ("floor", "v0", "v6", "v6cal"):
        rows = to_rows(ctxs, gens[v])
        tr = [r for r in rows if r["split"] == "tune"]
        te = [r for r in rows if r["split"] == "heldout"]
        res = {
            "n_train": len(tr),
            "n_test": len(te),
            "pair_text_acc": round(pair_text(tr, te), 3),
            "pair_emb_acc": round(pair_emb(tr, te, "gemini/text-embedding-004"), 3),
            "stats_eval_sim": stats([r["sim"] for r in te]),
            "fallback_pct": round(
                100
                * float(
                    np.mean(
                        [
                            bool(gens[v].get(r["context_id"], {}).get("fallback"))
                            for r in te
                        ]
                    )
                ),
                1,
            ),
        }
        report["aggregate_stats_calib_half"][v] = stats([r["sim"] for r in tr])
        if not args.skip_judge:
            res["judge_fewshot_acc"] = round(judge_fs(tr, te, 40, args.judge_n, 7), 3)
        report["variants"][v] = res
        (OUT / f"pairs_{v}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n"
        )
        print(
            f"[score] {v}: {json.dumps({k: x for k, x in res.items() if k != 'stats_eval_sim'})}  spend=${vs.spend_usd():.2f}",
            flush=True,
        )
    report["aggregate_stats_eval_human"] = stats(
        [clean(c["human_turn_text"]) for c in ctxs if c["half"] == "eval"]
    )
    report["spend_usd"] = vs.spend_usd()
    (OUT / "tau_usi_results.json").write_text(json.dumps(report, indent=2))
    print(f"[saved] {OUT / 'tau_usi_results.json'}", flush=True)


if __name__ == "__main__":
    main()
