"""RoBERTa-6k: pairwise human-vs-simulator detector trained on thousands of pairs.

Roadmap Phase 0, check 2 (fixes the n=304 collapse of the earlier RoBERTa run).
Train on context-matched pairs from the permissive 3-domain TRAIN bank (never
TAU-USI), then test, without any further fitting, on:
  * the TAU-USI eval pairs (primary ruler)
  * the 3-domain held-out pairs (secondary ruler)
  * the matching human-vs-human floor files

Input rows: {"agent", "human", "sim", "cluster"?}. Each pair is used in both
orders; a test pair's decision averages the two orders. Reports accuracy with a
cluster bootstrap 95% CI.

Usage (GPU):
  python train_roberta_pairs.py --train train_pairs.jsonl \
      --test tauusi_eval=te.jsonl tauusi_floor=tf.jsonl --out roberta6k.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SEP = " </s> "


def load(p):
    return [json.loads(x) for x in open(p) if x.strip()]


DELEX = False


def delex(t):
    """Mask entity values so the detector cannot key on ids/numbers/emails."""
    if not DELEX:
        return t
    t = re.sub(r"\S+@\S+\.\w+", "<EMAIL>", t)
    return re.sub(r"[#$]?\b(?=\w*\d)[\w.,/-]*\w\b", "<ID>", t)


def texts(rows):
    out, y = [], []
    for r in rows:
        a = delex(r["agent"][-300:])
        h, s = delex(r["human"]), delex(r["sim"])
        out += [
            a + SEP + h + SEP + s,
            a + SEP + s + SEP + h,
        ]
        y += [1, 0]  # 1 = second reply is the simulated one
    return out, y


def batches(tok, tx, ys, bs, max_len, shuffle, seed):
    idx = list(range(len(tx)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i : i + bs]
        enc = tok(
            [tx[j] for j in b],
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        yield (
            {k: v.cuda() for k, v in enc.items()},
            (torch.tensor([ys[j] for j in b]).cuda() if ys else None),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", nargs="+", required=True, help="name=path ...")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="FacebookAI/roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delex", action="store_true")
    args = ap.parse_args()
    global DELEX
    DELEX = args.delex
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2
    ).cuda()
    tr = load(args.train)
    tx, ty = texts(tr)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tx) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.1
    )
    model.train()
    for ep in range(args.epochs):
        losses = []
        for enc, y in batches(tok, tx, ty, args.bs, args.max_len, True, args.seed + ep):
            loss = model(**enc, labels=y).loss
            losses.append(float(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        print(
            f"[train] epoch {ep} loss {np.mean(losses):.4f} n_pairs={len(tr)}",
            flush=True,
        )
    model.eval()
    report = {"model": args.model, "delex": args.delex, "n_train_pairs": len(tr), "tests": {}}
    for spec in args.test:
        name, path = spec.split("=", 1)
        te = load(path)
        ex, _ = texts(te)
        probs = []
        with torch.no_grad():
            for enc, _ in batches(tok, ex, None, 64, args.max_len, False, 0):
                probs += (
                    torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist()
                )
        p = np.nan_to_num(np.array(probs), nan=0.5)
        correct = (((p[0::2] + (1 - p[1::2])) / 2) > 0.5).astype(float)
        by = defaultdict(list)
        for c, r in zip(correct, te):
            by[r.get("cluster") or r.get("context_id") or str(len(by))].append(c)
        keys = list(by)
        rng = np.random.default_rng(0)
        boots = [
            np.mean(
                [x for k in rng.integers(0, len(keys), len(keys)) for x in by[keys[k]]]
            )
            for _ in range(1000)
        ]
        report["tests"][name] = {
            "n": len(te),
            "acc": round(float(correct.mean()), 3),
            "ci95": [
                round(float(np.percentile(boots, 2.5)), 3),
                round(float(np.percentile(boots, 97.5)), 3),
            ],
        }
        print(f"[test] {name}: {report['tests'][name]}", flush=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
