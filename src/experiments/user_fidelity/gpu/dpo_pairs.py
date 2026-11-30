"""Build DPO preference pairs from sampled candidates with a train-only detector.

Phase 3, Step 3.1, Stage B. For every ABCD-train context with k sampled
replies:
  1. keep only candidates that preserve every number / identifier / email the
     real customer turn contains (no fact-dropping shortcut), are non-empty and
     carry no control token;
  2. score them with a human-vs-simulator detector fitted only on these
     ABCD-train contexts (TF-IDF + logistic regression, optionally averaged
     with a RoBERTa classifier), cross-fitted by conversation so a reply is
     never scored by a model that saw it;
  3. emit (positive = real human turn, negative = most simulator-like valid
     candidate).

The detector never sees ABCD held-out data or TAU-USI.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ENT_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b[A-Za-z]*\d[A-Za-z0-9]*\b"
)
CONTROL_RE = re.compile(r"###[A-Z-]+###")


def entities(t: str) -> set[str]:
    return {m.lower() for m in ENT_RE.findall(t or "")}


def valid(c: str, human: str) -> bool:
    c = (c or "").strip()
    if not c or CONTROL_RE.search(c) or c.lower() == human.lower():
        return False
    if len(c.split()) > 80 or "<tool_call>" in c:
        return False
    return entities(human) <= entities(c)


def tfidf_scores(texts, y, groups, seed=0):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    p = np.zeros(len(texts))
    for tr, te in GroupKFold(5).split(texts, y, groups):
        vc = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 4),
            sublinear_tf=True,
            lowercase=False,
            min_df=2,
        )
        vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        xtr = [texts[i] for i in tr]
        xte = [texts[i] for i in te]
        Xtr = hstack([vc.fit_transform(xtr), vw.fit_transform(xtr)]).tocsr()
        Xte = hstack([vc.transform(xte), vw.transform(xte)]).tocsr()
        clf = LogisticRegression(C=4.0, max_iter=400)
        clf.fit(Xtr, y[tr])
        p[te] = clf.predict_proba(Xte)[:, 1]
    return p


def roberta_scores(texts, y, groups, epochs=1, bs=32):
    import torch
    from sklearn.model_selection import GroupKFold
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-base")
    p = np.zeros(len(texts))
    for tr, te in GroupKFold(2).split(texts, y, groups):
        model = AutoModelForSequenceClassification.from_pretrained(
            "FacebookAI/roberta-base", num_labels=2
        ).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
        model.train()
        rng = np.random.default_rng(0)
        for _ in range(epochs):
            order = rng.permutation(tr)
            for i in range(0, len(order), bs):
                b = order[i : i + bs]
                enc = tok(
                    [texts[j] for j in b],
                    truncation=True,
                    max_length=96,
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                loss = model(**enc, labels=torch.tensor(y[b]).cuda()).loss
                loss.backward()
                opt.step()
                opt.zero_grad()
        model.eval()
        with torch.no_grad():
            for i in range(0, len(te), 128):
                b = te[i : i + 128]
                enc = tok(
                    [texts[j] for j in b],
                    truncation=True,
                    max_length=96,
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                p[b] = (
                    torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
                )
        del model
        torch.cuda.empty_cache()
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--roberta", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(x) for x in open(args.cands) if x.strip()]
    texts, y, groups, owner = [], [], [], []
    n_cand = n_valid = 0
    for k, r in enumerate(rows):
        conv = r["id"].rsplit("_u", 1)[0]
        texts.append(r["human"])
        y.append(0)
        groups.append(conv)
        owner.append((k, None))
        for j, c in enumerate(r["cands"]):
            n_cand += 1
            if valid(c, r["human"]):
                n_valid += 1
                texts.append(c.strip())
                y.append(1)
                groups.append(conv)
                owner.append((k, j))
    y = np.array(y)
    groups = np.array(groups)
    from sklearn.metrics import roc_auc_score

    p = tfidf_scores(texts, y, groups)
    report = {
        "contexts": len(rows),
        "candidates": n_cand,
        "valid_candidates": n_valid,
        "detector_auc_tfidf": round(float(roc_auc_score(y, p)), 4),
    }
    if args.roberta:
        try:
            pr = roberta_scores(texts, y, groups)
            report["detector_auc_roberta"] = round(float(roc_auc_score(y, pr)), 4)
            p = (p + pr) / 2
            report["detector_auc_mean"] = round(float(roc_auc_score(y, p)), 4)
        except Exception as e:  # the TF-IDF detector alone is still valid
            report["roberta_error"] = str(e)[:200]
    best: dict[int, tuple[float, str]] = {}
    for (k, j), prob, t in zip(owner, p, texts):
        if j is not None and (k not in best or prob > best[k][0]):
            best[k] = (float(prob), t)
    with open(args.out, "w") as f:
        for k, (prob, t) in best.items():
            r = rows[k]
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "pos": r["human"],
                        "neg": t,
                        "p_sim": round(prob, 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    report["pairs"] = len(best)
    report["mean_p_sim_of_negatives"] = round(
        float(np.mean([v[0] for v in best.values()])), 4
    )
    Path(args.out).with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print("[pairs]", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
