"""Fine-tuned transformer detectors for human-vs-simulated user replies (GPU).

Two detectors, both scored with 5-fold cross-validation grouped by context
(the same context never appears in train and test):

* single : input "agent [SEP] reply", label 1 = simulated. AUROC.
* pair   : input "agent [SEP] reply_1 [SEP] reply_2" for the human and the
           simulated reply to the SAME agent turn, label = which one is
           simulated. Each pair is used in both orders. Accuracy (0.5 = chance).
           This mirrors a person doing a blind A/B test.

Input: one jsonl per variant with {context_id, agent, human, sim}.
Usage (on the GPU VM):
  python train_detectors.py --data-dir detdata --variants v0 v6 humanfloor
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def train_eval(model_name, tr_texts, tr_y, te_texts, epochs, lr, bs, max_len, seed):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2
    ).cuda()

    def batches(texts, ys, shuffle):
        idx = list(range(len(texts)))
        if shuffle:
            random.Random(seed).shuffle(idx)
        for i in range(0, len(idx), bs):
            b = idx[i : i + bs]
            enc = tok(
                [texts[j] for j in b],
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            )
            yield (
                {k: v.cuda() for k, v in enc.items()},
                (torch.tensor([ys[j] for j in b]).cuda() if ys is not None else None),
            )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(tr_texts) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    model.train()
    for ep in range(epochs):
        losses = []
        for enc, y in batches(tr_texts, tr_y, True):
            with torch.autocast("cuda", enabled=False):
                loss = model(**enc, labels=y).loss
            losses.append(float(loss))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        print(
            f"  epoch {ep} mean loss {np.nanmean(losses):.4f} nan={int(np.isnan(losses).sum())}",
            flush=True,
        )
    model.eval()
    probs = []
    with torch.no_grad():
        for enc, _ in batches(te_texts, None, False):
            with torch.autocast("cuda", enabled=False):
                logits = model(**enc).logits.float()
            probs.extend(torch.softmax(logits, -1)[:, 1].cpu().tolist())
    del model
    torch.cuda.empty_cache()
    probs = np.array(probs)
    if np.isnan(probs).any():
        print(
            f"  WARNING {int(np.isnan(probs).sum())} NaN probs; set to 0.5", flush=True
        )
    return np.nan_to_num(probs, nan=0.5)


def run_variant(rows, args):
    sep = " [SEP] "
    groups = np.arange(len(rows))
    out = {}

    # single-reply detector
    texts = [r["agent"][-400:] + sep + r["human"] for r in rows] + [
        r["agent"][-400:] + sep + r["sim"] for r in rows
    ]
    y = np.array([0] * len(rows) + [1] * len(rows))
    g = np.concatenate([groups, groups])
    oof = np.zeros(len(texts))
    for k, (tr, te) in enumerate(GroupKFold(5).split(texts, y, g)):
        oof[te] = train_eval(
            args.model,
            [texts[i] for i in tr],
            y[tr].tolist(),
            [texts[i] for i in te],
            args.epochs,
            args.lr,
            args.bs,
            args.max_len,
            args.seed + k,
        )
    out["single_auroc"] = round(float(roc_auc_score(y, oof)), 3)

    # pairwise detector (both orders)
    ptexts, py, pg = [], [], []
    for i, r in enumerate(rows):
        a = r["agent"][-300:]
        ptexts += [
            a + sep + r["human"] + sep + r["sim"],
            a + sep + r["sim"] + sep + r["human"],
        ]
        py += [1, 0]  # label 1 = second reply is the simulated one
        pg += [i, i]
    py, pg = np.array(py), np.array(pg)
    poof = np.zeros(len(ptexts))
    for k, (tr, te) in enumerate(GroupKFold(5).split(ptexts, py, pg)):
        poof[te] = train_eval(
            args.model,
            [ptexts[i] for i in tr],
            py[tr].tolist(),
            [ptexts[i] for i in te],
            args.epochs,
            args.lr,
            args.bs,
            args.max_len,
            args.seed + 10 + k,
        )
    # Per context, average the two orders into one decision.
    p_second_sim = (poof[0::2] + (1 - poof[1::2])) / 2
    out["pair_accuracy"] = round(float(np.mean(p_second_sim > 0.5)), 3)
    out["pair_auroc"] = round(float(roc_auc_score(py, poof)), 3)
    out["n_contexts"] = len(rows)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--model", default="FacebookAI/roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("detector_results.json"))
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for v in args.variants:
        rows = load(args.data_dir / f"{v}.jsonl")
        results[v] = {"model": args.model, **run_variant(rows, args)}
        print(json.dumps({v: results[v]}), flush=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
