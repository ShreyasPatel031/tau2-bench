"""Bottom-up, LLM-described Human-vs-Sim differences with held-out verification.

Method (after Zhong et al., "Describing Differences between Text Distributions
with Natural Language", ICML 2022; Dunlap et al., "VisDiff", CVPR 2024):

1. Split the 1,000 paired contexts into a proposal half and a held-out half.
2. PROPOSE: show an LLM batches of (agent turn, real human reply, simulator
   reply) from the proposal half and ask for testable hypotheses of the form
   "compared with the human, the simulator reply ...". Each is tagged as
   BEHAVIOR or CONTENT (content = differences that stem from the simulator not
   knowing the human's private situation).
3. MERGE: deduplicate all proposals into <= N distinct hypotheses.
4. VERIFY (blind): on held-out contexts, a judge sees the agent turn and two
   replies in random order (human vs one simulator family), without labels, and
   says for every hypothesis which reply it describes (A / B / neither).
   Control: the same judging on simulator-vs-simulator pairs, where a real
   human-vs-sim difference should not fire asymmetrically.
5. SCORE per hypothesis: accuracy (judge picks the simulator when it picks one),
   rate difference P(sim) - P(human) over all pairs, two-sided binomial test with
   Benjamini-Hochberg FDR, per family, and by opening vs later turn.

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_difference_interpretation \
      --data-dir /path/to/paired_data
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results/difference_interpretation"
MODEL = "gemini-2.5-flash"
PRICE_IN, PRICE_OUT = 0.30, 2.50  # USD per 1M tokens
CONCURRENCY = 48

_tok = {"t": None, "exp": 0.0}
_lock = threading.Lock()
_spend = {"in": 0, "out": 0}


def _token() -> tuple[str, str]:
    with _lock:
        if _tok["t"] is None or time.time() > _tok["exp"]:
            _tok["t"] = subprocess.check_output(
                ["gcloud", "auth", "print-access-token"], text=True
            ).strip()
            _tok["proj"] = subprocess.check_output(
                ["gcloud", "config", "get-value", "project"], text=True
            ).strip()
            _tok["exp"] = time.time() + 1800
        return _tok["t"], _tok["proj"]


def call(prompt: str, *, think: bool = False, max_out: int = 4096) -> dict:
    tok, proj = _token()
    url = (
        f"https://us-central1-aiplatform.googleapis.com/v1/projects/{proj}"
        f"/locations/us-central1/publishers/google/models/{MODEL}:generateContent"
    )
    cfg: dict[str, Any] = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
        "maxOutputTokens": max_out,
    }
    if not think:
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": cfg,
    }
    for attempt in range(6):
        try:
            r = httpx.post(
                url, json=body, headers={"Authorization": f"Bearer {tok}"}, timeout=180
            )
            if r.status_code in (429, 500, 503):
                time.sleep(2**attempt)
                continue
            r.raise_for_status()
            d = r.json()
            u = d.get("usageMetadata", {})
            with _lock:
                _spend["in"] += u.get("promptTokenCount", 0)
                _spend["out"] += u.get("candidatesTokenCount", 0) + u.get(
                    "thoughtsTokenCount", 0
                )
            text = d["candidates"][0]["content"]["parts"][0]["text"]
            m = re.search(r"[\{\[].*[\}\]]", text, re.S)
            return json.loads(m.group(0) if m else text)
        except (httpx.HTTPError, KeyError, json.JSONDecodeError):
            time.sleep(2**attempt)
    return {}


def spend_usd() -> float:
    return (_spend["in"] * PRICE_IN + _spend["out"] * PRICE_OUT) / 1e6


# ---------------------------------------------------------------------------


def load(data_dir: Path):
    with gzip.open(data_dir / "counterfactual_turns.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ctx: dict[str, dict[str, Any]] = {}
    for r in rows:
        c = ctx.setdefault(
            r["context_id"],
            {
                "agent": r["prev_agent_text"],
                "dataset": r["source_dataset"],
                "turn": int(r.get("turn_index") or 0),
                "replies": {},
            },
        )
        c["replies"][r["model_short"]] = (r["cleaned_text"] or "").strip()
    families = sorted({r["model_short"] for r in rows} - {"human"})
    ok = {
        k: v
        for k, v in ctx.items()
        if all(v["replies"].get(m) for m in ["human", *families])
    }
    return ok, families


def clip(s: str, n: int = 500) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[:n] + " …"


PROPOSE_PROMPT = """You study how LLM user simulators differ from real humans in
customer-service and assistant chats. Below are {n} examples. Each shows the
agent's message, the REAL HUMAN's reply, and a SIMULATOR's reply to the same
agent message.

{examples}

Write up to 8 hypotheses about systematic differences. Each must be:
- a property of ONE reply given the agent message, checkable by a reader
  ("Compared with the human reply, the simulator reply ...");
- specific and concrete (not "more natural" or "less human");
- tagged "CONTENT" if it arises because the simulator does not know the human's
  real situation or exact request, otherwise "BEHAVIOR".

Return JSON: {{"hypotheses": [{{"text": "...", "type": "BEHAVIOR|CONTENT"}}]}}"""

MERGE_PROMPT = """Below are candidate hypotheses about how LLM user simulators
differ from real humans. Merge duplicates and near-duplicates and return at most
{k} distinct, concrete, checkable hypotheses, each phrased as a property of a
single reply ("The reply ..."), so a blind reader can judge which of two replies
it describes. Keep the CONTENT/BEHAVIOR tag. Prefer hypotheses supported by many
candidates. Give each a short id (snake_case).

Candidates:
{cands}

Return JSON: {{"hypotheses": [{{"id": "...", "text": "The reply ...", "type": "BEHAVIOR|CONTENT", "support": <number of candidates merged>}}]}}"""

VERIFY_PROMPT = """An agent in a chat wrote:
<agent>{agent}</agent>

Two possible user replies:
<A>{a}</A>
<B>{b}</B>

For each property below, say which reply it describes better: "A", "B", or
"neither" (if both or neither fit about equally).

{props}

Return JSON: {{"answers": {{"<id>": "A|B|neither", ...}}}}"""


def propose(contexts, families, n_batches, batch_size, rng) -> list[dict]:
    ids = list(contexts)
    jobs = []
    for _ in range(n_batches):
        batch = rng.sample(ids, batch_size)
        ex = []
        for i, cid in enumerate(batch, 1):
            c = contexts[cid]
            fam = rng.choice(families)
            ex.append(
                f"[{i}] AGENT: {clip(c['agent'], 350)}\n    HUMAN: {clip(c['replies']['human'])}\n"
                f"    SIMULATOR: {clip(c['replies'][fam])}"
            )
        jobs.append(PROPOSE_PROMPT.format(n=len(batch), examples="\n\n".join(ex)))
    with ThreadPoolExecutor(CONCURRENCY) as pool:
        outs = list(pool.map(lambda p: call(p, think=True, max_out=8192), jobs))
    return [h for o in outs for h in o.get("hypotheses", []) if h.get("text")]


def merge(cands: list[dict], k: int) -> list[dict]:
    text = "\n".join(f"- [{c.get('type', '?')}] {c['text']}" for c in cands)
    out = call(MERGE_PROMPT.format(k=k, cands=text), think=True, max_out=32768)
    hyps = out.get("hypotheses", [])
    seen, uniq = set(), []
    for h in hyps:
        hid = (
            re.sub(r"[^a-z0-9_]", "_", str(h.get("id", "")).lower())[:40]
            or f"h{len(uniq)}"
        )
        if hid in seen:
            hid = f"{hid}_{len(uniq)}"
        seen.add(hid)
        uniq.append({**h, "id": hid})
    return uniq


def verify(contexts, families, hyps, held_ids, n_ctx, n_control, rng) -> list[dict]:
    props = "\n".join(f"- {h['id']}: {h['text']}" for h in hyps)
    jobs = []
    for cid in held_ids[:n_ctx]:
        for fam in families:
            jobs.append((cid, "human", fam))
    for cid in held_ids[n_ctx : n_ctx + n_control]:
        f1, f2 = rng.sample(families, 2)
        jobs.append((cid, f1, f2))

    def run(job):
        cid, x, y = job
        c = contexts[cid]
        flip = rng.random() < 0.5
        a, b = (y, x) if flip else (x, y)
        out = call(
            VERIFY_PROMPT.format(
                agent=clip(c["agent"], 600),
                a=clip(c["replies"][a], 700),
                b=clip(c["replies"][b], 700),
                props=props,
            ),
            max_out=2048,
        )
        ans = out.get("answers", {}) if isinstance(out, dict) else {}
        picks = {}
        for h in hyps:
            v = str(ans.get(h["id"], "neither")).strip().upper()
            picks[h["id"]] = {"A": a, "B": b}.get(v, "neither")
        return {"cid": cid, "x": x, "y": y, "picks": picks}

    done = [0]

    def run_logged(job):
        out = run(job)
        with _lock:
            done[0] += 1
            if done[0] % 100 == 0:
                print(
                    f"[verify] {done[0]}/{len(jobs)} spend=${spend_usd():.2f}",
                    flush=True,
                )
        return out

    with ThreadPoolExecutor(CONCURRENCY) as pool:
        return list(pool.map(run_logged, jobs))


def bh(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    q = [0.0] * n
    prev = 1.0
    for rank, i in reversed(list(enumerate(order, 1))):
        prev = min(prev, pvals[i] * n / rank)
        q[i] = prev
    return q


def score(contexts, families, hyps, judgments) -> list[dict]:
    res = []
    for h in hyps:
        hid = h["id"]
        tally = defaultdict(lambda: {"sim": 0, "human": 0, "neither": 0})
        ctrl = {"x": 0, "y": 0, "neither": 0}
        for j in judgments:
            p = j["picks"][hid]
            if j["x"] == "human":
                key = (
                    "neither"
                    if p == "neither"
                    else ("human" if p == "human" else "sim")
                )
                c = contexts[j["cid"]]
                for g in (
                    "all",
                    f"family={j['y']}",
                    "turn=opening" if c["turn"] <= 1 else "turn=later",
                ):
                    tally[g][key] += 1
            else:
                ctrl[
                    "neither" if p == "neither" else ("x" if p == j["x"] else "y")
                ] += 1
        a = tally["all"]
        n_dec = a["sim"] + a["human"]
        n_all = n_dec + a["neither"]
        p = binomtest(a["sim"], n_dec, 0.5).pvalue if n_dec else 1.0
        c_dec = ctrl["x"] + ctrl["y"]

        def rate(t):
            n = t["sim"] + t["human"] + t["neither"]
            return round(100 * (t["sim"] - t["human"]) / n, 1) if n else None

        res.append(
            {
                **h,
                "n_pairs": n_all,
                "fires_pct": round(100 * n_dec / n_all, 1) if n_all else 0,
                "accuracy_sim_when_decided": round(a["sim"] / n_dec, 3)
                if n_dec
                else None,
                "rate_diff_sim_minus_human_pp": rate(a),
                "p_value": p,
                "control_sim_vs_sim_fires_pct": round(
                    100 * c_dec / max(1, sum(ctrl.values())), 1
                ),
                "by_family_rate_diff_pp": {
                    f: rate(tally[f"family={f}"]) for f in families
                },
                "opening_rate_diff_pp": rate(tally["turn=opening"]),
                "later_rate_diff_pp": rate(tally["turn=later"]),
            }
        )
    for r, q in zip(res, bh([r["p_value"] for r in res])):
        r["fdr_q"] = q
        r["validated"] = bool(
            q < 0.01
            and r["accuracy_sim_when_decided"] is not None
            and (
                r["accuracy_sim_when_decided"] >= 0.75
                or r["accuracy_sim_when_decided"] <= 0.25
            )
            and r["fires_pct"] >= 5
        )
    return sorted(res, key=lambda r: -abs(r["rate_diff_sim_minus_human_pp"] or 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--n-batches", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--max-hypotheses", type=int, default=20)
    ap.add_argument("--n-verify-contexts", type=int, default=250)
    ap.add_argument("--n-control", type=int, default=150)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    global CONCURRENCY
    CONCURRENCY = args.concurrency
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = OUT_DIR / "_hypotheses_cache.json"

    contexts, families = load(args.data_dir)
    ids = sorted(contexts)
    rng.shuffle(ids)
    half = len(ids) // 2
    prop_ids, held_ids = ids[:half], ids[half:]
    print(f"[data] {len(contexts)} contexts, families={families}", flush=True)

    saved = json.loads(cache.read_text()) if cache.exists() else {}
    if saved.get("hypotheses"):
        cands, hyps = saved["candidates"], saved["hypotheses"]
        print(f"[cache] {len(cands)} candidates, {len(hyps)} hypotheses", flush=True)
    elif saved.get("candidates"):
        cands = saved["candidates"]
        hyps = merge(cands, args.max_hypotheses)
        print(f"[merge] {len(hyps)} hypotheses  spend=${spend_usd():.2f}", flush=True)
        cache.write_text(
            json.dumps({"candidates": cands, "hypotheses": hyps}, indent=2)
        )
    else:
        cands = propose(
            {k: contexts[k] for k in prop_ids},
            families,
            args.n_batches,
            args.batch_size,
            rng,
        )
        print(
            f"[propose] {len(cands)} candidates  spend=${spend_usd():.2f}", flush=True
        )
        hyps = merge(cands, args.max_hypotheses)
        print(f"[merge] {len(hyps)} hypotheses  spend=${spend_usd():.2f}", flush=True)
        cache.write_text(
            json.dumps({"candidates": cands, "hypotheses": hyps}, indent=2)
        )

    if not hyps:
        raise SystemExit("No hypotheses to verify; stopping before any judge calls.")
    if args.merge_only:
        print(json.dumps(hyps, indent=2))
        return

    judgments = verify(
        contexts, families, hyps, held_ids, args.n_verify_contexts, args.n_control, rng
    )
    print(f"[verify] {len(judgments)} judgments  spend=${spend_usd():.2f}", flush=True)
    results = score(contexts, families, hyps, judgments)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "method": "propose-merge-verify (Zhong et al. 2022; Dunlap et al. 2024)",
        "judge_and_proposer": MODEL,
        "families": families,
        "n_proposal_contexts": len(prop_ids),
        "n_heldout_contexts_verified": args.n_verify_contexts,
        "n_control_pairs": args.n_control,
        "spend_usd": round(spend_usd(), 2),
        "candidates": cands,
        "hypotheses": results,
    }
    path = OUT_DIR / "difference_interpretation_results.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[saved] {path} spend=${spend_usd():.2f}", flush=True)


if __name__ == "__main__":
    main()
