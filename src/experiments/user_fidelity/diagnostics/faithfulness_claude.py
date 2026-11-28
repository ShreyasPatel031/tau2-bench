import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.user_fidelity import vertex_simple as vs
from experiments.user_fidelity.run_indistinguishability import (
    FAITHFUL,
    OUT_DIR,
    load_contexts,
    split_of,
)

S = sys.argv[1]
model = "gemini-2.5-flash"
ctxs = [
    c
    for c in load_contexts(Path(S) / "external_human")
    if c["source_dataset"] == "abcd" and split_of(c["context_id"]) == "heldout"
]


def load(v):
    return {
        r["context_id"]: r
        for r in map(json.loads, open(OUT_DIR / "generations" / f"{model}__{v}.jsonl"))
        if r.get("text")
    }


v0 = load("v0")
for v in sys.argv[2:]:
    g = load(v)
    sel = [c for c in ctxs if c["context_id"] in g and c["context_id"] in v0]

    def one(c):
        out = vs.claude(
            FAITHFUL.format(
                agent=c["prev_agent_text"][:500],
                draft=v0[c["context_id"]]["text"][:700],
                text=g[c["context_id"]]["text"][:700],
            )
            + "\nOutput only the JSON.",
            max_tokens=60,
        )
        try:
            j = json.loads(out[out.index("{") : out.rindex("}") + 1])
            return bool(j["same_intent"]), bool(j["wrong_or_new_facts"])
        except Exception:
            return None

    with ThreadPoolExecutor(24) as p:
        res = [r for r in p.map(one, sel) if r]
    n = len(res)
    print(
        f"{v}: n={n} same_intent={100 * sum(a for a, _ in res) / n:.1f}% wrong_or_new_facts={100 * sum(b for _, b in res) / n:.1f}% clean={100 * sum(a and not b for a, b in res) / n:.1f}%"
    )
print("spend", vs.spend_usd())
