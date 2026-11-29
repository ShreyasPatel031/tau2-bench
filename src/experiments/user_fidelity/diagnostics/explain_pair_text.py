"""Interpret the pairwise text detector: feature-group ablation, top weights,
most-confident pairs. Usage: python -m ... <detdata_dir> <variant>"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.user_fidelity.run_detectors_v2 import pairs, surface

SURF = [
    "log_words",
    "log_chars",
    "starts_lower",
    "ends_punct",
    "comma_rate",
    "punct_rate",
    "has_q",
    "has_excl",
    "upper_ratio",
    "has_I",
    "has_i",
    "polite",
    "opens_yes_no_ok",
]

d, v = Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(x) for x in open(d / f"{v}.jsonl") if x.strip()]
tr = [r for r in rows if r["split"] == "tune"]
te = [r for r in rows if r["split"] == "heldout"]
rng = random.Random(0)
ptr, pte = pairs(tr, rng), pairs(te, rng)
corpus = [x for r in tr for x in (r["human"], r["sim"])]
cv = TfidfVectorizer(
    analyzer="char", ngram_range=(1, 4), lowercase=False, sublinear_tf=True, min_df=2
).fit(corpus)
wv = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit(corpus)


def blocks(ps):
    a = [p[1] for p in ps]
    b = [p[2] for p in ps]
    return {
        "char": cv.transform(b) - cv.transform(a),
        "word": wv.transform(b) - wv.transform(a),
        "surface": csr_matrix(
            np.array([surface(y) for y in b]) - np.array([surface(x) for x in a])
        ),
    }


Btr, Bte = blocks(ptr), blocks(pte)
ytr = np.array([p[3] for p in ptr])
yte = np.array([p[3] for p in pte])


def fit(names, C=2.0):
    Xtr = hstack([Btr[n] for n in names]).tocsr()
    Xte = hstack([Bte[n] for n in names]).tocsr()
    clf = LogisticRegression(max_iter=3000, C=C).fit(Xtr, ytr)
    return clf, float(np.mean(clf.predict(Xte) == yte)), Xte


print(f"== {v}: feature-group ablation (held-out pair accuracy)")
for names in (
    ["char", "word", "surface"],
    ["char"],
    ["word"],
    ["surface"],
    ["char", "word"],
    ["word", "surface"],
):
    print(f"  {'+'.join(names):22s} {fit(names)[1]:.3f}")

clf, acc, Xte = fit(["char", "word", "surface"])
w = clf.coef_[0]
nc, nw = len(cv.vocabulary_), len(wv.vocabulary_)
names = (
    ["c:" + t for t in cv.get_feature_names_out()]
    + ["w:" + t for t in wv.get_feature_names_out()]
    + ["s:" + t for t in SURF]
)
o = np.argsort(w)
print("\n  positive weight = feature MORE present in the SIMULATED reply")
print(
    "  top SIM features:  ", [(names[i], round(float(w[i]), 2)) for i in o[-25:][::-1]]
)
print("  top HUMAN features:", [(names[i], round(float(w[i]), 2)) for i in o[:25]])
print(
    "  surface weights:   ",
    [(SURF[j], round(float(w[nc + nw + j]), 2)) for j in range(len(SURF))],
)

# contribution share by group on held-out decisions
contrib = {}
for g, sl in (
    ("char", slice(0, nc)),
    ("word", slice(nc, nc + nw)),
    ("surface", slice(nc + nw, None)),
):
    contrib[g] = float(np.mean(np.abs(Xte[:, sl] @ w[sl])))
tot = sum(contrib.values())
print(
    "\n  mean |contribution| share:", {k: round(x / tot, 2) for k, x in contrib.items()}
)

p = clf.predict_proba(Xte)[:, 1]
conf = np.abs(p - 0.5)
print("\n  most confident CORRECT held-out pairs:")
for i in np.argsort(-conf)[:40]:
    if (p[i] > 0.5) == bool(yte[i]):
        r, a, b, lab = pte[i]
        sim, hum = (b, a) if lab else (a, b)
        print(
            f"   agent: {r['agent'][:80]!r}\n     SIM: {sim[:110]!r}\n     HUM: {hum[:110]!r}"
        )
        if sum(1 for _ in range(1)) and i in np.argsort(-conf)[:12]:
            pass
