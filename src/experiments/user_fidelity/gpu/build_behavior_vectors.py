"""Behavior-conditioned contrastive steering vectors for Qwen3.8-27B (GPU).

For each user behavior b (labels from the permissive 3-domain bank):
    v_b[layer] = mean_h( act(prompt + HUMAN reply)[pos=-1] | human did b )
               - mean_q( act(prompt + MODEL's own stock reply)[pos=-1] | same contexts )
so each vector carries "what a human doing b looks like, relative to what the
model does by default at those same moments". No TAU-USI data is involved.
Output: {behavior: {layer: tensor}} + a JSON with counts and per-layer norms.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from qwen_server import load_model  # same loader / jinja fix


def chat(tok, messages):
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(messages, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    rows = [json.loads(x) for x in open(args.inputs) if x.strip()]
    tok, model, layers = load_model()
    n_layers = len(layers)

    # 1) the model's own stock replies (batched)
    torch.manual_seed(0)
    for i in range(0, len(rows), args.batch):
        batch = rows[i : i + args.batch]
        enc = tok(
            [chat(tok, r["messages"]) for r in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=120,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
            )
        for r, g in zip(batch, gen[:, enc["input_ids"].shape[1] :]):
            t = tok.decode(g, skip_special_tokens=True)
            r["model"] = t.split("</think>", 1)[-1].replace("<think>", "").strip()
        if i % 240 == 0:
            print(f"[gen] {i}/{len(rows)}", flush=True)

    # 2) activations at the last position of prompt+reply, all layers
    captured = {}
    hooks = [
        layers[li].register_forward_hook(
            lambda m, inp, out, li=li: captured.__setitem__(
                li,
                (out[0] if isinstance(out, tuple) else out)[0, -1]
                .detach()
                .float()
                .cpu(),
            )
        )
        for li in range(n_layers)
    ]
    sums = {
        "human": defaultdict(lambda: torch.zeros(n_layers, model.config.hidden_size)),
        "model": defaultdict(lambda: torch.zeros(n_layers, model.config.hidden_size)),
    }
    counts = defaultdict(int)
    for k, r in enumerate(rows):
        if not r.get("model") or "###" in r["model"]:
            continue
        prompt = chat(tok, r["messages"])
        for side in ("human", "model"):
            ids = tok(
                prompt + r[side], return_tensors="pt", truncation=True, max_length=4200
            )["input_ids"].cuda()
            with torch.no_grad():
                model(input_ids=ids)
            sums[side][r["behavior"]] += torch.stack(
                [captured[li] for li in range(n_layers)]
            )
        counts[r["behavior"]] += 1
        if k % 200 == 0:
            print(f"[act] {k}/{len(rows)}", flush=True)
    for h in hooks:
        h.remove()
    vectors, norms = {}, {}
    for b, n in counts.items():
        diff = (sums["human"][b] - sums["model"][b]) / n
        vectors[b] = {li: diff[li] for li in range(n_layers)}
        norms[b] = [round(float(diff[li].norm()), 3) for li in range(n_layers)]
    tot = sum(counts.values())
    allv = sum((sums["human"][b] - sums["model"][b]) for b in counts) / tot
    vectors["all"] = {li: allv[li] for li in range(n_layers)}
    torch.save(vectors, args.out)
    args.out.with_suffix(".json").write_text(
        json.dumps({"counts": dict(counts), "norms": norms})
    )
    print(f"[vectors] saved {dict(counts)}", flush=True)


if __name__ == "__main__":
    main()
