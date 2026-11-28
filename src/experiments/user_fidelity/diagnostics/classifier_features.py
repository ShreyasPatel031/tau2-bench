import json
import random
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.user_fidelity.run_indistinguishability import (
    OUT_DIR,
    clean,
    load_contexts,
    split_of,
)

S = sys.argv[1]
variant = sys.argv[2]
model = sys.argv[3] if len(sys.argv) > 3 else "gemini-2.5-flash"
ctxs = [
    c
    for c in load_contexts(Path(S) / "external_human")
    if c["source_dataset"] == "abcd" and split_of(c["context_id"]) == "tune"
]
g = {
    r["context_id"]: r
    for r in map(
        json.loads, open(OUT_DIR / "generations" / f"{model}__{variant}.jsonl")
    )
    if r.get("text")
}
sel = [c for c in ctxs if c["context_id"] in g]
H = [clean(c["human_turn_text"]) for c in sel]
M = [g[c["context_id"]]["text"] for c in sel]


def stats(T):
    w = [len(t.split()) for t in T]
    return dict(
        words_mean=round(np.mean(w), 1),
        words_median=float(np.median(w)),
        words_p90=float(np.percentile(w, 90)),
        le3=round(np.mean([x <= 3 for x in w]), 2),
        lower_start=round(np.mean([t[:1].islower() for t in T]), 2),
        end_punct=round(np.mean([t[-1:] in ".!?" for t in T]), 2),
        has_comma=round(np.mean(["," in t for t in T]), 2),
        apostrophe=round(np.mean(["'" in t or "’" in t for t in T]), 2),
        curly=round(np.mean(["’" in t for t in T]), 2),
        qmark=round(np.mean(["?" in t for t in T]), 2),
        excl=round(np.mean(["!" in t for t in T]), 2),
        allcaps_I=round(np.mean([" I " in f" {t} " for t in T]), 2),
        lower_i=round(np.mean([" i " in f" {t} " for t in T]), 2),
        multi_sent=round(np.mean([sum(t.count(p) for p in ".!?") >= 2 for t in T]), 2),
        thanks=round(np.mean(["thank" in t.lower() for t in T]), 2),
        dots=round(np.mean(["..." in t for t in T]), 2),
    )


print("HUMAN", stats(H))
print("SIM  ", stats(M))
for name, vec in [
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3)),
    (
        "char",
        TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False, min_df=3),
    ),
]:
    X = vec.fit_transform(H + M)
    y = [0] * len(H) + [1] * len(M)
    clf = LogisticRegression(max_iter=2000).fit(X, y)
    f = np.array(vec.get_feature_names_out())
    o = np.argsort(clf.coef_[0])
    print(name, "HUMAN-ish:", [repr(x) for x in f[o[:22]]])
    print(name, "SIM-ish:", [repr(x) for x in f[o[-22:]]])
random.seed(1)
for c in random.sample(sel, 12):
    print("A:", c["prev_agent_text"][:90].replace("\n", " "))
    print("   H:", clean(c["human_turn_text"])[:130])
    print("   S:", g[c["context_id"]]["text"][:130])
