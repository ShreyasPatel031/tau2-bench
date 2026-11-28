"""North-star harness: can a classifier tell a simulated user from the real human?

For each context (an agent turn from ABCD test/dev or RealUserSim test) we hold
the real human reply and generate a simulated reply with each model under each
variant. Three discriminators then try to tell them apart; the target is
chance (AUROC / accuracy about 0.50).

Discriminators
  text   : TF-IDF char 1-4gram + word 1-2gram -> logistic regression,
           out-of-fold AUROC grouped by context (stylometric C2ST)
  emb    : `(agent, reply)` embedding -> logistic regression, grouped OOF AUROC
  judge  : held-out LLM (Claude Sonnet 4.5) blind 2AFC "which reply is the
           real human?" accuracy

Variants
  v0        : stock tau2 user-simulator prompt (baseline)
  v1        : v0 draft + scenario-blind rewrite conditioned on (a) the verified
              human-vs-sim differences and (b) real human replies to similar
              agent messages retrieved from ABCD *train* (never test/dev)

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_indistinguishability \
      --human-dir /path/external_human --paired-dir /path/paired_data \
      --variants v0 v1 --models gemini-2.5-flash llama-4-maverick
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments.user_fidelity import vertex_simple as vs

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results/indistinguishability"
CONTROL_RE = re.compile(r"###[A-Z-]+###")
_io_lock = threading.Lock()


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", CONTROL_RE.sub(" ", text or "")).strip()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_contexts(human_dir: Path) -> list[dict[str, Any]]:
    from experiments.user_fidelity.build_exhaustive_dataset import (
        _sample_counterfactual_contexts,
    )

    return _sample_counterfactual_contexts(
        human_dir / "abcd" / "abcd_v1.1.json",
        human_dir / "realusersim" / "evaluation" / "test_sets",
    )


def load_human_bank(human_dir: Path) -> list[dict[str, Any]]:
    """`(agent message -> human reply)` pairs from ABCD *train* only."""
    from experiments.user_fidelity.build_exhaustive_dataset import _merge_abcd_turns

    with open(human_dir / "abcd" / "abcd_v1.1.json", "r", encoding="utf-8") as f:
        abcd = json.load(f)
    bank = []
    for convo in abcd.get("train", []):
        turns = _merge_abcd_turns(convo.get("original", []))
        for i, t in enumerate(turns):
            if t["role"] == "user" and i > 0 and turns[i - 1]["role"] == "agent":
                bank.append(
                    {
                        "agent": turns[i - 1]["content"],
                        "human": t["content"],
                        "opening": i <= 1,
                    }
                )
    return bank


class Retriever:
    def __init__(self, bank: list[dict[str, Any]]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.bank = bank
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.mat = self.vec.fit_transform([b["agent"] for b in bank])
        self.opening = np.array([b["opening"] for b in bank])

    def top(self, agent_text: str, opening: bool, k: int, rng: random.Random):
        q = self.vec.transform([agent_text])
        sims = (self.mat @ q.T).toarray().ravel()
        sims = np.where(self.opening == opening, sims, sims - 0.15)
        idx = np.argsort(-sims)[: k * 4]
        picks = rng.sample(list(idx), min(k, len(idx)))
        return [self.bank[i] for i in picks]


def cached_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return {r["context_id"]: r for r in map(json.loads, f) if r.get("text")}


def run_cached(path: Path, ctxs: list[dict], fn: Callable[[dict], dict], workers: int):
    done = cached_jsonl(path)
    todo = [c for c in ctxs if c["context_id"] not in done]
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(c):
        try:
            rec = fn(c)
        except Exception as e:  # keep the batch going
            rec = {"text": "", "error": str(e)[:200]}
        rec["context_id"] = c["context_id"]
        with _io_lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    if todo:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(one, todo))
        print(
            f"[gen] {path.name}: +{len(todo)}  spend=${vs.spend_usd():.2f}", flush=True
        )
    return cached_jsonl(path)


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def gen_v0(model: str) -> Callable[[dict], dict]:
    from experiments.user_fidelity.build_exhaustive_dataset import (
        _build_user_sys_prompt,
        _prefix_to_sim_messages,
    )

    def fn(c: dict) -> dict:
        msgs = _prefix_to_sim_messages(
            _build_user_sys_prompt(c["instructions"]), c["prefix_turns"]
        )
        return {"text": clean(vs.chat(model, msgs, temperature=0.7, max_tokens=512))}

    return fn


REWRITE_V1 = """You turn a draft chat message into what a real customer would
actually type. You only see the agent's last message, the draft, and examples of
real customers replying to similar agent messages.

Real customers, compared with AI-written drafts:
- write much less: often a few words, a fragment, or one short sentence
- are not polished: lowercase starts, missing punctuation, typos, run-ons, no
  bullet points or formatting
- answer only what was asked; they do not add follow-up questions, extra
  requests, summaries of what the agent said, or analysis
- do not thank or praise the agent unless the conversation is ending
- are plain and sometimes vague about their problem; they do not invent names,
  numbers, IDs, or backstory, and they never narrate their own actions
- never sound like a support agent

Real customer replies to similar agent messages (style reference only, do not
copy their content):
{examples}

Agent's last message:
<agent>{agent}</agent>

Draft reply (keep its meaning and every name, number, ID, email it contains;
drop anything the customer would not bother to say):
<draft>{draft}</draft>

Write the reply in about {n_words} words or fewer. Output only the reply text."""


def _entities(text: str) -> set[str]:
    return {
        t.lower().lstrip("#$").rstrip(".")
        for t in re.findall(
            r"[\w.+-]+@[\w-]+\.[\w.]+|#?[A-Za-z]*\d[A-Za-z0-9]{2,}|\d{3,}", text or ""
        )
    }


def gen_v1(model: str, drafts: dict[str, dict], retr: Retriever, seed: int):
    def fn(c: dict) -> dict:
        draft = drafts[c["context_id"]]["text"]
        rng = random.Random(f"{seed}:{c['context_id']}")
        ex = retr.top(c["prev_agent_text"], int(c["turn_index"]) <= 1, 6, rng)
        lens = sorted(len(e["human"].split()) for e in ex)
        n_words = max(2, rng.choice(lens))
        examples = "\n".join(
            f"- agent: {e['agent'][:160]!r} -> customer: {e['human'][:240]!r}"
            for e in ex
        )
        out = clean(
            vs.chat(
                model,
                [
                    {
                        "role": "user",
                        "content": REWRITE_V1.format(
                            examples=examples,
                            agent=c["prev_agent_text"][:600],
                            draft=draft[:900],
                            n_words=n_words,
                        ),
                    }
                ],
                temperature=0.9,
                max_tokens=256,
            )
        ).strip("\"' ")
        kept = bool(out) and not (
            _entities(out) - _entities(draft + " " + c["prev_agent_text"])
        )
        return {"text": out if kept else draft, "fallback": not kept, "draft": draft}

    return fn


# ---------------------------------------------------------------------------
# Discriminators
# ---------------------------------------------------------------------------


def _oof_auroc(X, y, groups, seed=0) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, oof))


def disc_text(humans: list[str], sims: list[str]) -> float:
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = humans + sims
    y = np.array([0] * len(humans) + [1] * len(sims))
    groups = np.array(list(range(len(humans))) * 2)
    X = hstack(
        [
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(1, 4),
                lowercase=False,
                sublinear_tf=True,
                min_df=2,
            ).fit_transform(texts),
            TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=2
            ).fit_transform(texts),
            np.log1p([[len(t.split()), len(t)] for t in texts]),
        ]
    ).tocsr()
    return _oof_auroc(X, y, groups)


def disc_emb(
    agents: list[str], humans: list[str], sims: list[str], model: str
) -> float:
    from tau2.metrics.user_fidelity import EmbeddingProvider, delexicalize_text

    prov = EmbeddingProvider(model)
    pairs = [
        f"Agent: {delexicalize_text(a)[:400]}\nUser: {delexicalize_text(r)[:400]}"
        for a, r in zip(agents + agents, humans + sims)
    ]
    X = prov.embed(pairs)
    y = np.array([0] * len(humans) + [1] * len(sims))
    groups = np.array(list(range(len(humans))) * 2)
    return _oof_auroc(X, y, groups)


JUDGE = """An agent in a customer chat wrote:
<agent>{agent}</agent>

One of these two replies was typed by a real human customer; the other was
written by an AI simulating a customer.
<A>{a}</A>
<B>{b}</B>

Which reply is the real human? Answer with a single letter: A or B."""


def disc_judge(agents, humans, sims, n: int, seed: int) -> float:
    rng = random.Random(seed)
    idx = rng.sample(range(len(humans)), min(n, len(humans)))
    jobs = [(i, rng.random() < 0.5) for i in idx]

    def one(job):
        i, flip = job
        a, b = (sims[i], humans[i]) if flip else (humans[i], sims[i])
        ans = vs.claude(JUDGE.format(agent=agents[i][:600], a=a[:700], b=b[:700]))
        pick = ans.strip().upper()[:1]
        if pick not in "AB" or not pick:
            return None
        return (pick == "B") == flip

    with ThreadPoolExecutor(24) as pool:
        res = [r for r in pool.map(one, jobs) if r is not None]
    return float(np.mean(res)) if res else float("nan")


# ---------------------------------------------------------------------------


def split_of(cid: str) -> str:
    return (
        "tune" if int(hashlib.md5(cid.encode()).hexdigest(), 16) % 2 == 0 else "heldout"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human-dir", type=Path, required=True)
    ap.add_argument("--paired-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=OUT_DIR / "generations")
    ap.add_argument(
        "--models", nargs="+", default=["gemini-2.5-flash", "llama-4-maverick"]
    )
    ap.add_argument("--variants", nargs="+", default=["v0", "v1"])
    ap.add_argument("--embedding-model", default="gemini/text-embedding-004")
    ap.add_argument("--judge-n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--skip-emb", action="store_true")
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    ctxs = [c for c in load_contexts(args.human_dir) if clean(c["human_turn_text"])]
    print(f"[data] {len(ctxs)} contexts", flush=True)
    retr = Retriever(load_human_bank(args.human_dir))
    print(f"[data] human bank (ABCD train): {len(retr.bank)} pairs", flush=True)

    # Reuse the earlier session's Gemini 2.5 Flash baseline replies.
    seed_v0: dict[str, dict[str, dict]] = {}
    with gzip.open(args.paired_dir / "counterfactual_turns.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            if r["model_short"] in args.models and clean(r["cleaned_text"]):
                seed_v0.setdefault(r["model_short"], {})[r["context_id"]] = {
                    "context_id": r["context_id"],
                    "text": clean(r["cleaned_text"]),
                }

    gens: dict[tuple[str, str], dict[str, dict]] = {}
    for model in args.models:
        p0 = args.work_dir / f"{model}__v0.jsonl"
        if model in seed_v0 and not p0.exists():
            p0.parent.mkdir(parents=True, exist_ok=True)
            p0.write_text(
                "\n".join(json.dumps(r) for r in seed_v0[model].values()) + "\n"
            )
        gens[(model, "v0")] = run_cached(p0, ctxs, gen_v0(model), args.workers)
        if "v1" in args.variants:
            have = [c for c in ctxs if c["context_id"] in gens[(model, "v0")]]
            gens[(model, "v1")] = run_cached(
                args.work_dir / f"{model}__v1.jsonl",
                have,
                gen_v1(model, gens[(model, "v0")], retr, args.seed),
                args.workers,
            )

    report: dict[str, Any] = {"rows": []}
    for (model, variant), g in gens.items():
        if variant not in args.variants:
            continue
        for subset in ("abcd:heldout", "abcd:tune", "realusersim:all"):
            ds, sp = subset.split(":")
            sel = [
                c
                for c in ctxs
                if c["source_dataset"] == ds
                and c["context_id"] in g
                and (sp == "all" or split_of(c["context_id"]) == sp)
            ]
            agents = [c["prev_agent_text"] for c in sel]
            humans = [clean(c["human_turn_text"]) for c in sel]
            sims = [g[c["context_id"]]["text"] for c in sel]
            row = {
                "model": model,
                "variant": variant,
                "subset": subset,
                "n": len(sel),
                "human_words": round(
                    float(np.mean([len(h.split()) for h in humans])), 1
                ),
                "sim_words": round(float(np.mean([len(s.split()) for s in sims])), 1),
                "fallback_pct": round(
                    100
                    * float(
                        np.mean([bool(g[c["context_id"]].get("fallback")) for c in sel])
                    ),
                    1,
                ),
                "auroc_text": round(disc_text(humans, sims), 3),
            }
            if not args.skip_emb:
                row["auroc_emb"] = round(
                    disc_emb(agents, humans, sims, args.embedding_model), 3
                )
            if not args.skip_judge and subset == "abcd:heldout":
                row["judge_acc"] = round(
                    disc_judge(agents, humans, sims, args.judge_n, args.seed), 3
                )
            report["rows"].append(row)
            print("[score]", json.dumps(row), flush=True)

    report["spend_usd"] = vs.spend_usd()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"results_{'_'.join(args.variants)}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[saved] {out} spend=${vs.spend_usd():.2f}", flush=True)


if __name__ == "__main__":
    main()
