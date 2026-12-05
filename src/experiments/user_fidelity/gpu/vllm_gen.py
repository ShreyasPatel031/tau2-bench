"""Generate one reply per context from a vLLM-served adapter (OpenAI API).

Same row format in/out as `lora_train.py gen`, but through the served FP8 model
so detector training data comes from the exact model + sampling that is scored.

  python vllm_gen.py --data ctx.jsonl --out gen.jsonl --model clone3 --temp 1.0 --top-p 0.95
"""

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.data) if x.strip()]

    def one(r):
        body = {
            "model": a.model,
            "messages": r["messages"],
            "max_tokens": a.max_new,
            "temperature": a.temp,
            "top_p": a.top_p,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if r.get("tools"):
            body["tools"] = r["tools"]
        req = urllib.request.Request(
            a.base + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer x"},
        )
        for _ in range(3):
            try:
                out = json.load(urllib.request.urlopen(req, timeout=300))
                return (out["choices"][0]["message"].get("content") or "").strip()
            except Exception as e:  # noqa: BLE001
                err = e
        print("[gen] fail", r.get("id"), repr(err)[:150], flush=True)
        return ""

    with ThreadPoolExecutor(a.workers) as ex:
        sims = list(ex.map(one, rows))
    with open(a.out, "w") as f:
        for r, s in zip(rows, sims):
            f.write(json.dumps({"id": r["id"], "kind": r.get("kind"), "agent": r.get("agent"), "human": r.get("human"), "sim": s}, ensure_ascii=False) + "\n")
    empty = sum(not s for s in sims) / max(1, len(sims))
    print(f"[gen] wrote {len(rows)} rows, empty {empty:.3f}", flush=True)


if __name__ == "__main__":
    main()
