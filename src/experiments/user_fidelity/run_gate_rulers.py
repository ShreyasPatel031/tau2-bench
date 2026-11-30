"""Phase 0 rulers: teacher-forced turn scoring THROUGH the tau2 simulators.

Every reply is produced by `tau2.user` code (`UserSimulator` for the stock arm,
`CalibratedUserSimulator` presets for the others) using
`get_init_state(message_history=...)` + `generate_next_message(...)`.

Rulers
  tauusi : PRIMARY. TAU-USI contexts (real GPT-5.2 agent turns). Detectors are
           fit on the calib half and tested on the locked eval half. TAU-USI
           text is never used in prompts, banks or vectors; generations and
           pair files are gitignored (aggregates only are committed).
  bank3d : SECONDARY. Held-out conversations of the permissive 3-domain bank,
           200 test turns per domain, the rest of the held-out split fits the
           detectors.

Per arm: pair_text / pair_emb accuracy with 1,000x cluster bootstrap 95% CIs
(cluster = task or conversation), human-vs-human floor, behavior distance to
humans (conditional TV, with split-half floor), scheduled-vs-realized behavior
confusion matrix (Gate 1a), slot retention, realization rate.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_gate_rulers \
      --human-dir /path/external_human --ruler tauusi --arms stock style ledger full
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/gate_rulers"
GREETING = "Hi! How can I help you today?"
CONTROL_RE = re.compile(r"###[A-Z-]+###")
LABELS8 = [
    "answer_exact",
    "over_answer",
    "partial_or_unknown",
    "question_back",
    "pushback",
    "terse_ack",
    "new_request",
    "close",
]


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", CONTROL_RE.sub(" ", t or "")).strip()


# ---------------------------------------------------------------------------
# Contexts
# ---------------------------------------------------------------------------


def tauusi_contexts(human_dir: Path) -> list[dict]:
    from experiments.user_fidelity.run_tau_usi_eval import load_contexts

    out = []
    for c in load_contexts(human_dir / "tau_usi", 4, 5):
        out.append(
            {
                "id": c["context_id"],
                "cluster": c["task_key"],
                "domain": c["domain"],
                "split": "tune" if c["half"] == "calib" else "heldout",
                "instructions": c["instructions"],
                "history": c["prefix_turns"],
                "agent": c["prev_agent_text"],
                "human": clean(c["human_turn_text"]),
            }
        )
    return out


def bank_contexts(per_domain: int = 200, seed: int = 9) -> list[dict]:
    from tau2.user.user_simulator_calibrated import BANK_PATH

    rows = [json.loads(x) for x in gzip.open(BANK_PATH, "rt", encoding="utf-8")]
    held = [r for r in rows if r["split"] == "heldout"]
    rng = random.Random(seed)
    out = []
    for dom in ("airline", "retail", "telecom"):
        d = [r for r in held if r["domain"] == dom]
        rng.shuffle(d)
        convs_test: set[str] = set()
        n_test = 0
        for r in d:
            if n_test < per_domain:
                convs_test.add(r["conv_id"])
                n_test += 1
        for r in d:
            out.append(
                {
                    "id": r["id"],
                    "cluster": r["conv_id"],
                    "domain": dom,
                    "split": "heldout" if r["conv_id"] in convs_test else "tune",
                    "instructions": r["scenario"],
                    "history": r["history"],
                    "agent": r["agent"],
                    "human": clean(r["human"]),
                }
            )
    return out


# ---------------------------------------------------------------------------
# Generation through tau2.user
# ---------------------------------------------------------------------------


def make_generator(arm: str, llm: str, llm_extra=None, cal_extra=None):
    llm_extra, cal_extra = dict(llm_extra or {}), dict(cal_extra or {})
    from tau2.data_model.message import AssistantMessage, UserMessage
    from tau2.user.user_simulator import UserSimulator
    from tau2.user.user_simulator_calibrated import CalibratedUserSimulator

    def fn(c: dict) -> dict:
        hist = []
        for t in c["history"]:
            if t["role"] == "user":
                hist.append(UserMessage(role="user", content=t["content"]))
            else:
                hist.append(AssistantMessage(role="assistant", content=t["content"]))
        if hist and isinstance(hist[0], UserMessage):
            # TAU-USI users speak first: keep their opening, add the greeting.
            hist.insert(0, AssistantMessage(role="assistant", content=GREETING))
        if hist and isinstance(hist[-1], AssistantMessage):
            last, prior = hist[-1], hist[:-1]
        else:
            last, prior = (
                AssistantMessage(role="assistant", content=c["agent"] or GREETING),
                hist,
            )
        seed = int(hashlib.md5(c["id"].encode()).hexdigest()[:6], 16)
        if arm == "stock":
            sim = UserSimulator(
                llm=llm,
                instructions=c["instructions"],
                llm_args={"temperature": 0.7, **llm_extra},
            )
        else:
            sim = CalibratedUserSimulator(
                llm=llm,
                instructions=c["instructions"],
                llm_args={"temperature": 0.7, **llm_extra},
                calibration={"preset": arm.split("+")[0], "seed": seed, **cal_extra},
            )
        state = sim.get_init_state(message_history=prior)
        msg, _ = sim.generate_next_message(last, state)
        trace = ((msg.raw_data or {}).get("calibrated_user") or {}).get("turn") or {}
        return {
            "text": clean(msg.content or ""),
            "stop": bool(msg.content and "###" in msg.content),
            "behavior": trace.get("behavior"),
            "agent_act": trace.get("agent_act"),
            "draft": clean(trace.get("draft") or ""),
            "realized": trace.get("realized"),
            "slots_used": trace.get("slots_used") or 0,
            "slots_kept": trace.get("slots_kept") or 0,
            "reject": trace.get("reject_reasons"),
            "note": trace.get("note") or "",
            "verified": trace.get("verified"),
            "verify_retries": trace.get("verify_retries") or 0,
            "repaired": bool(trace.get("repaired")),
        }

    return fn


def run_cached(
    path: Path, ctxs: list[dict], fn, workers: int, shard: str = ""
) -> dict[str, dict]:
    """Generate with a resumable cache.

    One process tops out on client-side CPU, so large runs use several
    `--shard k/n --gen-only` processes; each writes its own `.shardK.jsonl`
    file and every reader merges all of them.
    """
    done: dict[str, dict] = {}
    for src in [path, *sorted(path.parent.glob(path.stem + ".shard*.jsonl"))]:
        if not src.exists():
            continue
        for line in open(src):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("text") is not None and not r.get("error"):
                done[r["id"]] = r
    if shard:
        path = path.with_name(f"{path.stem}.shard{shard.split('/')[0]}.jsonl")
    todo = [c for c in ctxs if c["id"] not in done]
    if os.environ.get("RULER_SCORE_ONLY"):
        todo = []  # score whatever has been generated; never call the user model
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(c):
        try:
            rec = fn(c)
        except Exception as e:  # keep the batch going
            rec = {"text": None, "error": str(e)[:300]}
        rec["id"] = c["id"]
        return rec

    if todo:
        with ThreadPoolExecutor(workers) as pool, open(path, "a") as f:
            futs = [pool.submit(one, c) for c in todo]
            for i, rec in enumerate(f_.result() for f_ in as_completed(futs)):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if rec.get("text") is not None and not rec.get("error"):
                    done[rec["id"]] = rec
                f.flush()
                if (i + 1) % 20 == 0:
                    print(f"[gen] {path.name} {i + 1}/{len(todo)}", flush=True)
    return done


def floor_generation(ctxs: list[dict]) -> dict[str, dict]:
    """Human-vs-human control: another human's reply to the most similar agent
    turn from a different cluster in the same split."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    out = {}
    for split in ("tune", "heldout"):
        sel = [c for c in ctxs if c["split"] == split]
        if len(sel) < 5:
            continue
        M = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(
            [c["agent"] for c in sel]
        )
        S = (M @ M.T).toarray()
        for i, c in enumerate(sel):
            j = next(
                (
                    j
                    for j in np.argsort(-S[i])
                    if sel[j]["cluster"] != c["cluster"]
                    and sel[j]["human"] != c["human"]
                ),
                None,
            )
            if j is not None:
                out[c["id"]] = {"text": sel[j]["human"]}
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def pair_rows(ctxs, gen):
    rows = []
    for c in ctxs:
        g = gen.get(c["id"])
        if g and g.get("text") and c["human"] and g["text"] != c["human"]:
            rows.append(
                {
                    **{
                        k: c[k]
                        for k in ("id", "cluster", "domain", "split", "agent", "human")
                    },
                    "sim": g["text"],
                    "context_id": c["id"],
                }
            )
    return rows


def write_pairs(path: Path, rows: list[dict]) -> None:
    """Pair files for external detectors (RoBERTa-6k, hidden_eval). Gitignored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pair_text_correct(tr, te) -> np.ndarray:
    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from experiments.user_fidelity.run_detectors_v2 import pairs, surface

    rng = random.Random(0)
    ptr, pte = pairs(tr, rng), pairs(te, rng)
    corpus = [x for r in tr for x in (r["human"], r["sim"])]
    cv = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 4),
        lowercase=False,
        sublinear_tf=True,
        min_df=2,
    ).fit(corpus)
    wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(corpus)

    def X(ps):
        a, b = [p[1] for p in ps], [p[2] for p in ps]
        return hstack(
            [
                cv.transform(b) - cv.transform(a),
                wv.transform(b) - wv.transform(a),
                csr_matrix(
                    np.array([surface(y) for y in b])
                    - np.array([surface(x) for x in a])
                ),
            ]
        ).tocsr()

    clf = LogisticRegression(max_iter=3000, C=2.0).fit(X(ptr), [p[3] for p in ptr])
    return (clf.predict(X(pte)) == np.array([p[3] for p in pte])).astype(float)


def pair_emb_correct(tr, te, model="gemini/text-embedding-004") -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    from experiments.user_fidelity.run_detectors_v2 import pairs
    from tau2.metrics.user_fidelity import EmbeddingProvider, delexicalize_text

    prov = EmbeddingProvider(model)
    rng = random.Random(1)
    ptr, pte = pairs(tr, rng), pairs(te, rng)

    def E(ps):
        ta = [
            f"Agent: {delexicalize_text(p[0]['agent'])[:400]}\nUser: {delexicalize_text(p[1])[:400]}"
            for p in ps
        ]
        tb = [
            f"Agent: {delexicalize_text(p[0]['agent'])[:400]}\nUser: {delexicalize_text(p[2])[:400]}"
            for p in ps
        ]
        return prov.embed(tb) - prov.embed(ta)

    clf = LogisticRegression(max_iter=3000).fit(E(ptr), [p[3] for p in ptr])
    return (clf.predict(E(pte)) == np.array([p[3] for p in pte])).astype(float)


def cluster_ci(
    correct: np.ndarray, clusters: list[str], n: int = 1000, seed: int = 0
) -> list[float]:
    by: dict[str, list[float]] = defaultdict(list)
    for x, c in zip(correct, clusters):
        by[c].append(float(x))
    keys = list(by)
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        v = [x for i in pick for x in by[keys[i]]]
        means.append(np.mean(v))
    return [
        round(float(np.percentile(means, 2.5)), 3),
        round(float(np.percentile(means, 97.5)), 3),
    ]


def detect(rows) -> dict:
    tr = [r for r in rows if r["split"] == "tune"]
    te = [r for r in rows if r["split"] == "heldout"]
    cl = [r["cluster"] for r in te]
    out: dict[str, Any] = {"n_train": len(tr), "n_test": len(te)}
    for name, fn in (("pair_text", pair_text_correct), ("pair_emb", pair_emb_correct)):
        c = fn(tr, te)
        out[name] = {"acc": round(float(c.mean()), 3), "ci95": cluster_ci(c, cl)}
        by_dom = defaultdict(list)
        for x, r in zip(c, te):
            by_dom[r["domain"]].append(x)
        out[name]["by_domain"] = {
            d: round(float(np.mean(v)), 3) for d, v in by_dom.items()
        }
    return out


_OK = {
    "lookup_friction": {"partial_or_unknown"},
    "opening": {"new_request", "answer_exact", "over_answer"},
    "tool_observation": set(LABELS8),
}


def complies(g: dict, realized: str) -> bool:
    """Scheduled-vs-realized agreement for one generation record.

    A closing counts if the stop token was emitted; a multi-question turn where
    the plan held some answers back counts if it is labeled partial.
    """
    s = g.get("behavior")
    if realized == s or realized in _OK.get(s, set()):
        return True
    if s == "close" and g.get("stop"):
        return True
    if s == "answer_exact" and g.get("note") == "partial_multi_question":
        return realized == "partial_or_unknown"
    return False


def behavior_block(ctxs, gen, human_labels, workers) -> dict:
    """Scheduled-vs-realized confusion + distance to human behavior (eval half)."""
    from experiments.user_fidelity.run_behavior_match import cond_tv, table
    from experiments.user_fidelity.run_v7_behavior import label_pair

    idx = [
        i
        for i, c in enumerate(ctxs)
        if c["split"] == "heldout" and gen.get(c["id"], {}).get("text")
    ]
    with ThreadPoolExecutor(workers) as pool:
        fin = list(
            pool.map(
                lambda i: label_pair(ctxs[i]["agent"], gen[ctxs[i]["id"]]["text"]), idx
            )
        )
    h_sub = table([human_labels[i] for i in idx])
    s_tab = table([(human_labels[i][0], lab[1]) for i, lab in zip(idx, fin)])
    sb = Counter(lab[1] for lab in fin)
    out = {
        "n": len(idx),
        "cond_tv_vs_human": round(cond_tv(h_sub, s_tab), 3),
        "behavior_pct": {k: round(100 * sb[k] / max(1, len(idx)), 1) for k in LABELS8},
    }
    sched = [(gen[ctxs[i]["id"]].get("behavior"), lab[1]) for i, lab in zip(idx, fin)]
    sched = [(s, r) for s, r in sched if s]
    if sched:
        {
            "lookup_friction": {"partial_or_unknown"},
            "opening": {"new_request", "answer_exact", "over_answer"},
            "tool_observation": set(LABELS8),
        }
        conf: dict[str, Counter] = defaultdict(Counter)
        for s, r in sched:
            conf[s][r] += 1
        comp = [
            complies(gen[ctxs[i]["id"]], lab[1])
            for i, lab in zip(idx, fin)
            if gen[ctxs[i]["id"]].get("behavior")
        ]
        out["scheduled_vs_realized_final"] = {
            "compliance": round(float(np.mean(comp)), 3),
            "n": len(sched),
            "confusion": {s: dict(c) for s, c in conf.items()},
        }
        # draft compliance (Gate 1a is defined on drafts, before realization)
        d_idx = [
            i
            for i in idx
            if gen[ctxs[i]["id"]].get("draft") and gen[ctxs[i]["id"]].get("behavior")
        ]
        with ThreadPoolExecutor(workers) as pool:
            dl = list(
                pool.map(
                    lambda i: label_pair(ctxs[i]["agent"], gen[ctxs[i]["id"]]["draft"]),
                    d_idx,
                )
            )
        dconf: dict[str, Counter] = defaultdict(Counter)
        dcomp = []
        for i, lab in zip(d_idx, dl):
            s = gen[ctxs[i]["id"]]["behavior"]
            dconf[s][lab[1]] += 1
            dcomp.append(complies(gen[ctxs[i]["id"]], lab[1]))
        out["scheduled_vs_realized_draft"] = {
            "compliance": round(float(np.mean(dcomp)), 3) if dcomp else None,
            "n": len(dcomp),
            "confusion": {s: dict(c) for s, c in dconf.items()},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--ruler", choices=["tauusi", "bank3d", "ctxfile"], required=True)
    ap.add_argument("--ctx-file", type=Path, default=None, help="for --ruler ctxfile")
    ap.add_argument("--arms", nargs="+", default=["stock", "style", "ledger", "full"])
    ap.add_argument("--user-llm", default="vbridge/gemini-2.5-flash")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--splits", nargs="+", default=["tune", "heldout"])
    ap.add_argument("--no-behavior", action="store_true")
    ap.add_argument("--dev", action="store_true", help="calib half only, split by task")
    ap.add_argument("--tag", default="")
    ap.add_argument("--user-llm-args", default="{}", help="JSON merged into llm_args")
    ap.add_argument("--calibration", default="{}", help="JSON merged into calibration")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gen-only", action="store_true", help="generate, do not score")
    ap.add_argument("--shard", default="", help="k/n: only contexts with hash%n==k")
    ap.add_argument("--budget-cap-usd", type=float, default=60.0)
    args = ap.parse_args()
    import os

    os.environ["TAU2_VBRIDGE_MAX_USD"] = str(args.budget_cap_usd)
    from experiments.user_fidelity.vertex_llm_bridge import (
        get_vbridge_spend_summary,
        register_vertex_bridge,
    )

    register_vertex_bridge()
    tagm = args.user_llm.split("/")[-1].replace("@", "_")
    if args.ruler == "tauusi":
        ctxs = tauusi_contexts(args.human_dir)
    elif args.ruler == "bank3d":
        ctxs = bank_contexts()
    else:
        ctxs = [
            {
                "id": r["id"],
                "cluster": r["conv_id"],
                "domain": r["domain"],
                "split": r.get("split", "tune"),
                "instructions": r["scenario"],
                "history": r["history"],
                "agent": r["agent"],
                "human": clean(r["human"]),
            }
            for r in map(json.loads, open(args.ctx_file))
        ]
    if args.dev:
        # Dev iteration never touches the locked eval half: split calib by task.
        ctxs = [c for c in ctxs if c["split"] == "tune"]
        for c in ctxs:
            h = int(hashlib.md5(("dev:" + c["cluster"]).encode()).hexdigest(), 16)
            c["split"] = "heldout" if h % 2 else "tune"
    ctxs = [c for c in ctxs if c["human"] and c["split"] in args.splits]
    if args.limit:
        random.Random(3).shuffle(ctxs)
        ctxs = ctxs[: args.limit]
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        ctxs = [
            c
            for c in ctxs
            if int(hashlib.md5(c["id"].encode()).hexdigest(), 16) % n == k
        ]
    name = (
        args.ruler + ("_dev" if args.dev else "") + (f"_{args.tag}" if args.tag else "")
    )
    gdir = OUT / "generations" / name
    print(
        f"[data] {args.ruler}: {Counter(c['split'] for c in ctxs)} contexts", flush=True
    )

    sfile = OUT / f"{name}__{tagm}.json"
    report = (
        json.loads(sfile.read_text())
        if sfile.exists()
        else {"ruler": args.ruler, "user_llm": args.user_llm, "arms": {}}
    )

    human_labels = None
    if not args.no_behavior:
        from experiments.user_fidelity.run_behavior_match import cond_tv, table
        from experiments.user_fidelity.run_v7_behavior import label_pair

        lab_path = gdir / "_human_labels.json"
        if lab_path.exists():
            cache = json.loads(lab_path.read_text())
        else:
            with ThreadPoolExecutor(args.workers) as pool:
                labs = list(
                    pool.map(lambda c: label_pair(c["agent"], c["human"]), ctxs)
                )
            cache = {c["id"]: list(lab) for c, lab in zip(ctxs, labs)}
            gdir.mkdir(parents=True, exist_ok=True)
            lab_path.write_text(json.dumps(cache))
        human_labels = [
            tuple(cache.get(c["id"], ("other", "answer_exact"))) for c in ctxs
        ]
        held = [i for i, c in enumerate(ctxs) if c["split"] == "heldout"]
        rng = random.Random(0)
        clusters = sorted({ctxs[i]["cluster"] for i in held})
        fl = []
        for _ in range(50):
            a = set(rng.sample(clusters, len(clusters) // 2))
            fl.append(
                cond_tv(
                    table([human_labels[i] for i in held if ctxs[i]["cluster"] in a]),
                    table(
                        [human_labels[i] for i in held if ctxs[i]["cluster"] not in a]
                    ),
                )
            )
        hb = Counter(human_labels[i][1] for i in held)
        report["human_behavior"] = {
            "behavior_pct": {
                k: round(100 * hb[k] / max(1, len(held)), 1) for k in LABELS8
            },
            "floor_cond_tv_split_half": round(float(np.mean(fl)), 3),
            "floor_cond_tv_p95": round(float(np.percentile(fl, 95)), 3),
        }

    if args.gen_only:
        for arm in args.arms:
            gen = run_cached(
                gdir / f"{tagm}__{arm}.jsonl",
                ctxs,
                make_generator(
                    arm,
                    args.user_llm,
                    json.loads(args.user_llm_args),
                    json.loads(args.calibration),
                ),
                args.workers,
                args.shard,
            )
            print(f"[gen-only] {arm}: {len(gen)}/{len(ctxs)}", flush=True)
        return
    fgen = floor_generation(ctxs)
    write_pairs(gdir / "pairs__humanfloor.jsonl", pair_rows(ctxs, fgen))
    report["arms"]["humanfloor"] = detect(pair_rows(ctxs, fgen))
    print(
        f"[score] humanfloor {json.dumps({k: v for k, v in report['arms']['humanfloor'].items() if k.startswith('pair')})}",
        flush=True,
    )
    sfile.parent.mkdir(parents=True, exist_ok=True)
    sfile.write_text(json.dumps(report, indent=2))

    for arm in args.arms:
        gen = run_cached(
            gdir / f"{tagm}__{arm}.jsonl",
            ctxs,
            make_generator(
                arm,
                args.user_llm,
                json.loads(args.user_llm_args),
                json.loads(args.calibration),
            ),
            args.workers,
        )
        rows = pair_rows(ctxs, gen)
        write_pairs(gdir / f"pairs__{tagm}__{arm}.jsonl", rows)
        res = detect(rows)
        held = [
            gen[c["id"]] for c in ctxs if c["split"] == "heldout" and c["id"] in gen
        ]
        used = sum(g.get("slots_used") or 0 for g in held)
        kept = sum(g.get("slots_kept") or 0 for g in held)
        words = [len(g["text"].split()) for g in held if g.get("text")]
        res.update(
            {
                "n_generated": len(gen),
                "empty_pct": round(
                    100 * float(np.mean([not g.get("text") for g in held])), 1
                )
                if held
                else None,
                "words_mean": round(float(np.mean(words)), 1) if words else None,
                "slot_retention": round(kept / used, 4) if used else None,
                "slots_used": used,
                "realized_pct": round(
                    100 * float(np.mean([bool(g.get("realized")) for g in held])), 1
                )
                if held
                else None,
            }
        )
        if human_labels is not None:
            res["behavior"] = behavior_block(ctxs, gen, human_labels, args.workers)
        report["arms"][arm] = res
        report["spend_vbridge_usd"] = get_vbridge_spend_summary().get("total_usd")
        sfile.write_text(json.dumps(report, indent=2))
        b = res.get("behavior", {})
        print(
            f"[score] {arm}: text {res['pair_text']['acc']} {res['pair_text']['ci95']} emb {res['pair_emb']['acc']} "
            f"TV {b.get('cond_tv_vs_human')} draft-compliance {(b.get('scheduled_vs_realized_draft') or {}).get('compliance')} "
            f"retention {res['slot_retention']} realized {res['realized_pct']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
