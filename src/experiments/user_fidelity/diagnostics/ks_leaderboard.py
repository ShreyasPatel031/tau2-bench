import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from experiments.user_fidelity.run_indistinguishability import (
    OUT_DIR,
    clean,
    load_contexts,
    split_of,
)

S = sys.argv[1]
variants = sys.argv[2:]
model = "gemini-2.5-flash"
ctxs = [
    c
    for c in load_contexts(Path(S) / "external_human")
    if c["source_dataset"] == "abcd" and split_of(c["context_id"]) == "tune"
]
STOP = set(
    "the a an is are was were be to of and in on for it that this i you my me we do does did have has had not no yes ok okay so but or if with at by from as can will would could just".split()
)


def feats(t, agent):
    w = t.split()
    wl = [x.lower().strip(".,!?'\"") for x in w]
    n = max(1, len(w))
    aw = set(x.lower().strip(".,!?") for x in agent.split())
    return {
        "words": len(w),
        "chars_per_word": len(t) / n,
        "upper_ratio": sum(c.isupper() for c in t) / max(1, len(t)),
        "digit_ratio": sum(c.isdigit() for c in t) / max(1, len(t)),
        "punct_per_word": sum(c in ".,!?;:" for c in t) / n,
        "comma_per_word": t.count(",") / n,
        "starts_lower": float(t[:1].islower()),
        "ends_punct": float(t[-1:] in ".!?"),
        "has_q": float("?" in t),
        "has_excl": float("!" in t),
        "sentences": sum(t.count(p) for p in ".!?"),
        "stop_ratio": sum(x in STOP for x in wl) / n,
        "type_token": len(set(wl)) / n,
        "contraction": float(bool(re.search(r"\w['’]\w", t))),
        "missing_apostrophe": float(
            bool(
                re.search(
                    r"\b(dont|cant|thats|im|ive|didnt|doesnt|wont|isnt|its)\b",
                    t.lower(),
                )
            )
        ),
        "first_person": sum(x in ("i", "my", "me", "i'm", "im", "i've") for x in wl)
        / n,
        "polite": float(bool(re.search(r"thank|please|sorry|appreciate", t.lower()))),
        "opener_yes_no_ok": float(
            bool(
                re.match(
                    r"(yes|yeah|yep|no|nope|ok|okay|sure|oh|hi|hello)\b", t.lower()
                )
            )
        ),
        "agent_overlap": len(set(wl) & aw) / n,
        "long_word_ratio": sum(len(x) >= 7 for x in wl) / n,
        "repeat_chars": float(bool(re.search(r"(.)\1\1", t))),
        "all_lower": float(t == t.lower()),
        "mean_word_len": float(np.mean([len(x) for x in wl])) if wl else 0,
    }


for v in variants:
    g = {
        r["context_id"]: r
        for r in map(json.loads, open(OUT_DIR / "generations" / f"{model}__{v}.jsonl"))
        if r.get("text")
    }
    sel = [c for c in ctxs if c["context_id"] in g]
    H = [feats(clean(c["human_turn_text"]), c["prev_agent_text"]) for c in sel]
    M = [feats(g[c["context_id"]]["text"], c["prev_agent_text"]) for c in sel]
    rows = []
    for k in H[0]:
        h = np.array([x[k] for x in H])
        m = np.array([x[k] for x in M])
        d, p = ks_2samp(h, m)
        rows.append(
            (
                d,
                p * len(H[0]),
                k,
                h.mean(),
                m.mean(),
                (m.std() + 1e-9) / (h.std() + 1e-9),
            )
        )
    print(
        f"== {v} (n={len(sel)})  KS-D  bonf-p  metric  human_mean  sim_mean  spread_ratio"
    )
    for d, p, k, hm, mm, sr in sorted(rows, reverse=True)[:12]:
        print(f"  {d:.3f} {min(p, 1):.3f} {k:20s} {hm:7.3f} {mm:7.3f} {sr:5.2f}")
    # tree C2ST with context + permutation importance
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict

    keys = list(H[0])

    def ctxf(c):
        return [
            int(c["turn_index"]),
            len(c["prev_agent_text"].split()),
            float("?" in c["prev_agent_text"]),
        ]

    X = np.array([[x[k] for k in keys] + ctxf(c) for x, c in zip(H + M, sel + sel)])
    y = np.array([0] * len(H) + [1] * len(M))
    gr = np.array(list(range(len(H))) * 2)
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05)
    oof = cross_val_predict(
        clf, X, y, groups=gr, cv=GroupKFold(5), method="predict_proba"
    )[:, 1]
    print(f"  tree C2ST AUROC on these features + context: {roc_auc_score(y, oof):.3f}")
    clf.fit(X, y)
    pi = permutation_importance(
        clf, X, y, n_repeats=5, random_state=0, scoring="roc_auc"
    )
    names = keys + ["ctx_turn_index", "ctx_agent_words", "ctx_agent_has_q"]
    o = np.argsort(-pi.importances_mean)[:6]
    print(
        "  top importances:",
        [(names[i], round(float(pi.importances_mean[i]), 3)) for i in o],
    )
