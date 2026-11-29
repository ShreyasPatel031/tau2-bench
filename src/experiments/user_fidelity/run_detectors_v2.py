"""Stronger detectors for human-vs-simulated user replies.

Fixes two weaknesses of the first round:
1. Single-reply classifiers cannot see the contrast a person sees in a blind
   A/B test. The pairwise detectors get BOTH replies to the same agent turn and
   must say which is simulated (accuracy, 0.5 = chance).
2. The zero-shot LLM judge relied on its own prior ("terse = human") and was
   fooled by a simulator that overshoots. The few-shot judge first sees labeled
   pairs from the tuning split, so it can learn whichever way the tell points.

Detectors (train on the tune split / pool, test on the held-out split):
  pair_text  : TF-IDF(reply_1) - TF-IDF(reply_2) + length/punctuation diffs -> LR
  pair_emb   : E(agent, reply_1) - E(agent, reply_2) -> LR
  judge_fs   : Claude Sonnet 4.5 with k labeled example pairs, then blind A/B

Usage:
  UV_FROZEN=1 uv run python -m experiments.user_fidelity.run_detectors_v2 \
      --data-dir /path/detdata --variants v0 v6 humanfloor
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.user_fidelity import vertex_simple as vs

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/indistinguishability/detectors_v2.json"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def surface(t: str) -> list[float]:
    w = t.split()
    n = max(1, len(w))
    return [
        np.log1p(len(w)),
        np.log1p(len(t)),
        float(t[:1].islower()),
        float(t[-1:] in ".!?"),
        t.count(",") / n,
        sum(c in ".!?" for c in t) / n,
        float("?" in t),
        float("!" in t),
        sum(c.isupper() for c in t) / max(1, len(t)),
        float(bool(re.search(r"\bI\b", t))),
        float(bool(re.search(r"\bi\b", t))),
        float(bool(re.search(r"thank|please|sorry|appreciate", t.lower()))),
        float(bool(re.match(r"(yes|yeah|yep|no|nope|ok|okay|sure)\b", t.lower()))),
    ]


def pairs(rows, rng):
    """Each context once, random order; label 1 = second reply is simulated."""
    out = []
    for r in rows:
        flip = rng.random() < 0.5
        a, b = (r["sim"], r["human"]) if flip else (r["human"], r["sim"])
        out.append((r, a, b, 0 if flip else 1))
    return out


def pair_text(tr, te) -> float:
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
        a = [p[1] for p in ps]
        b = [p[2] for p in ps]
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
    return float(np.mean(clf.predict(X(pte)) == np.array([p[3] for p in pte])))


def pair_emb(tr, te, model) -> float:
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

    clf = LogisticRegression(max_iter=3000, C=1.0).fit(E(ptr), [p[3] for p in ptr])
    return float(np.mean(clf.predict(E(pte)) == np.array([p[3] for p in pte])))


JUDGE_FS = """You will learn to tell real human customers from an AI that
simulates customers in a support chat. The AI is designed to imitate humans, so
do not rely on assumptions about how AIs write; learn from the labeled examples.

Labeled examples (agent message, two replies, and which one was the AI):
{examples}

Now the test case.
Agent: {agent}
Reply A: {a}
Reply B: {b}

Which reply was written by the AI? Answer with one letter: A or B."""


def judge_fs(tr, te, k: int, n: int, seed: int) -> float:
    rng = random.Random(seed)
    shots = pairs(rng.sample(tr, k), rng)
    ex = "\n\n".join(
        f"Agent: {p[0]['agent'][:200]}\nReply A: {p[1][:200]}\nReply B: {p[2][:200]}\nAI: {'B' if p[3] else 'A'}"
        for p in shots
    )
    tests = pairs(rng.sample(te, min(n, len(te))), rng)

    def one(p):
        out = vs.claude(
            JUDGE_FS.format(
                examples=ex, agent=p[0]["agent"][:400], a=p[1][:400], b=p[2][:400]
            ),
            max_tokens=4,
            prefill="The AI reply is",
        ).upper()
        m = re.search(r"\b([AB])\b", out)
        ans = m.group(1) if m else ""
        if ans not in ("A", "B"):
            return None
        return (ans == "B") == bool(p[3])

    with ThreadPoolExecutor(24) as pool:
        res = [r for r in pool.map(one, tests) if r is not None]
    return float(np.mean(res)) if res else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--embedding-model", default="gemini/text-embedding-004")
    ap.add_argument("--shots", type=int, default=40)
    ap.add_argument("--judge-n", type=int, default=200)
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--judge-only", action="store_true")
    args = ap.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for v in args.variants:
        rows = load(args.data_dir / f"{v}.jsonl")
        tr = [r for r in rows if r["split"] == "tune"]
        te = [r for r in rows if r["split"] == "heldout"]
        res = results.get(v, {}) if args.judge_only else {}
        if not args.judge_only:
            res.update(
                {
                    "n_train": len(tr),
                    "n_test": len(te),
                    "pair_text_acc": round(pair_text(tr, te), 3),
                    "pair_emb_acc": round(pair_emb(tr, te, args.embedding_model), 3),
                }
            )
        if not args.skip_judge:
            res["judge_fewshot_acc"] = round(
                judge_fs(tr, te, args.shots, args.judge_n, 7), 3
            )
        results[v] = res
        print(json.dumps({v: res}), f"spend=${vs.spend_usd():.2f}", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
