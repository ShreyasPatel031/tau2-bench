"""LoRA SFT, candidate sampling and DPO for the single-pass open-model user.

Phase 3, Step 3.1. One file, four subcommands, all resumable and time-boxed so
a run on a single GPU cannot overrun silently:

  sft     cross-entropy on the customer turn only (prompt tokens masked)
  sample  k sampled replies per context from an adapter
  dpo     DPO against a frozen reference (the adapter the round starts from)
  gen     greedy/sampled replies for a sanity or evaluation file

Example rows: {"messages": [...], "target": {"content", "tool_calls"?},
"tools"?: [...]} as written by `build_lora_sft_data.py`. Thinking mode is
disabled in the chat template everywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

MODEL = "Qwen/Qwen3.8-27B"
TARGET_TOKENS_NORM = 10.0  # about the mean number of target tokens per turn


def shrink_tools(row: dict, keep: int, seed: int = 0) -> dict:
    """Keep the tools a row actually calls plus a few others.

    The 30 telecom tool schemas take about 2,700 prompt tokens, which does not
    fit in training memory with the fast attention kernel. The tool-call format
    is preserved with a smaller tool list.
    """
    tools = row.get("tools")
    if not tools or len(tools) <= keep:
        return row
    used = set()
    for m in row["messages"] + [row["target"]]:
        for tc in m.get("tool_calls") or []:
            used.add(tc["function"]["name"])
    name = lambda t: (t.get("function") or t).get("name")  # noqa: E731
    must = [t for t in tools if name(t) in used]
    rest = [t for t in tools if name(t) not in used]
    random.Random(f"{seed}:{row.get('id')}").shuffle(rest)
    out = dict(row)
    out["tools"] = must + rest[: max(0, keep - len(must))]
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_rows(path, limit=0):
    rows = [json.loads(x) for x in open(path) if x.strip()]
    return rows[:limit] if limit else rows


def load_base(four_bit: bool | None = None):
    import transformers
    from transformers import AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_gpu = torch.cuda.device_count()
    mem = (
        sum(torch.cuda.get_device_properties(i).total_memory for i in range(n_gpu))
        / 2**30
    )
    if four_bit is None:
        four_bit = mem < 75  # bf16 weights are ~54 GB; leave room for activations
    # With several GPUs the bf16 model is spread across them (no quantization).
    kw = dict(device_map="auto" if n_gpu > 1 else "cuda:0", dtype=torch.bfloat16)
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = transformers.AutoModelForCausalLM.from_pretrained(MODEL, **kw)
    log(f"[model] loaded 4bit={four_bit} gpus={n_gpu} gpu_mem={mem:.0f}GB")
    return tok, model, four_bit


def lora_targets(model) -> list[str]:
    """Names of the linear projections inside the transformer blocks."""
    names = set()
    for n, m in model.named_modules():
        if "layers." in n and isinstance(m, torch.nn.Linear):
            names.add(n.rsplit(".", 1)[-1])
    names.discard("lm_head")
    return sorted(names)


def template(tok, messages, tools=None, gen=True):
    kw = dict(tokenize=False, add_generation_prompt=gen)
    if tools:
        kw["tools"] = tools
    msgs = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        msgs.append(m)
    try:
        return tok.apply_chat_template(msgs, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, **kw)


def target_text(tok, row, target=None) -> str:
    """Assistant turn exactly as the chat template renders it (incl. end token)."""
    target = target or row["target"]
    msgs, tools = row["messages"], row.get("tools")
    a = {"role": "assistant", "content": target.get("content") or ""}
    if target.get("tool_calls"):
        a["tool_calls"] = target["tool_calls"]
    full = template(tok, msgs + [a], tools, gen=False)
    head = template(tok, msgs, tools, gen=False)
    tail = full[len(head) :] if full.startswith(head) else full
    start = "<|im_start|>assistant\n"
    if tail.startswith(start):
        tail = tail[len(start) :]
    # drop an empty think block if the template writes one into history turns
    for junk in ("<think>\n\n</think>\n\n", "<think>\n</think>\n"):
        if tail.startswith(junk):
            tail = tail[len(junk) :]
    return tail.rstrip("\n")


def encode(tok, row, max_len, target=None):
    p = tok(template(tok, row["messages"], row.get("tools")), add_special_tokens=False)[
        "input_ids"
    ]
    t = tok(target_text(tok, row, target), add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:
        return None
    ids = torch.tensor([p + t])
    labels = torch.tensor([[-100] * len(p) + t])
    return ids, labels


def seq_logp(model, ids, labels):
    """Sum of token log-probabilities over the target span."""
    out = model(input_ids=ids.cuda())
    logits = out.logits[0, :-1].float()
    lab = labels[0, 1:].to(logits.device)
    m = lab != -100
    lp = torch.log_softmax(logits[m], -1).gather(1, lab[m][:, None]).sum()
    return lp, int(m.sum())


def make_lora(model, four_bit, r, alpha):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # A 27B model does not fit backward activations in 40 GB without this.
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    tm = lora_targets(model)
    log("[lora] target modules:", tm)
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.05,
        target_modules=tm,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, cfg)


def cmd_sft(a):
    tok, model, four_bit = load_base()
    model = make_lora(model, four_bit, a.r, a.alpha)
    model.print_trainable_parameters()
    rows = load_rows(a.data, a.limit)
    if a.max_tools:
        rows = [shrink_tools(r, a.max_tools) for r in rows]
    random.Random(a.seed).shuffle(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state = out / "state.json"
    start = 0
    if state.exists() and (out / "adapter_config.json").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(out / "adapter_model.safetensors"))
        start = json.loads(state.read_text())["rows_done"]
        log(f"[sft] resumed at row {start}")
    if a.bs > 1:
        return sft_batched(a, tok, model, rows, out, state, start)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(rows) / a.accum)
    warm = max(1, int(0.03 * total))

    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        return (
            a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        )

    model.train()
    t0 = time.time()
    last_save = t0
    losses, skipped, ntok = [], 0, 0
    opt.zero_grad()
    for i in range(start, len(rows)):
        enc = encode(tok, rows[i], a.max_len)
        if enc is None:
            skipped += 1
            continue
        ids, labels = enc
        try:
            loss = model(input_ids=ids.cuda(), labels=labels.cuda()).loss
            if a.token_weighted:
                # With one row per step, a per-row mean gives the end-of-turn
                # token of a 1-word reply ten times the weight it has in a
                # 15-word reply and teaches the model to stop early. Weight
                # every target token equally instead (TARGET_TOKENS_NORM keeps
                # the step size comparable with the per-row mean).
                n_tok = int((labels != -100).sum())
                (loss * (n_tok / (TARGET_TOKENS_NORM * a.accum))).backward()
            else:
                (loss / a.accum).backward()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            skipped += 1
            opt.zero_grad()
            torch.cuda.empty_cache()
            log(f"[sft] OOM on row {i} ({ids.shape[1]} tokens), skipped")
            continue
        losses.append(float(loss))
        ntok += ids.shape[1]
        if (i + 1) % a.accum == 0:
            step = (i + 1) // a.accum
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
        if (i + 1) % 80 == 0:
            el = time.time() - t0
            rate = (i + 1 - start) / el
            log(
                f"[sft] row {i + 1}/{len(rows)} loss {sum(losses[-80:]) / len(losses[-80:]):.4f} "
                f"{rate:.2f} rows/s eta {(len(rows) - i - 1) / rate / 3600:.2f}h skipped {skipped}"
            )
        hours = (time.time() - t0) / 3600
        stop = a.max_hours and hours > a.max_hours
        if time.time() - last_save > 1500 or stop or i + 1 == len(rows):
            model.save_pretrained(out)
            state.write_text(
                json.dumps(
                    {
                        "rows_done": i + 1,
                        "rows_total": len(rows),
                        "mean_loss_last_500": sum(losses[-500:])
                        / max(1, len(losses[-500:])),
                        "skipped_too_long": skipped,
                        "hours": hours,
                        "stopped_on_time_budget": bool(stop),
                    }
                )
            )
            last_save = time.time()
            log(f"[sft] saved at row {i + 1}")
        if stop:
            log(f"[sft] time budget reached after {i + 1} rows")
            break
    log("[sft] done", state.read_text())


def sft_batched(a, tok, model, rows, out, state, start):
    """SFT with real batches (short prompts): one optimizer step per batch.

    The loss is the mean over all target tokens in the batch, so every target
    token has equal weight (no early-stop bias from per-row means).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(rows) / a.bs)
    warm = max(1, int(0.03 * total))

    def lr_at(step):
        if step < warm:
            return a.lr * (step + 1) / warm
        return (
            a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        )

    pad = tok.pad_token_id
    model.train()
    t0 = time.time()
    last_save = t0
    losses, skipped = [], 0
    bs = a.bs
    b = start
    step = 0
    ooms = 0
    while b < len(rows):
        encs = [encode(tok, r, a.max_len) for r in rows[b : b + bs]]
        skipped += sum(e is None for e in encs)
        encs = [e for e in encs if e is not None]
        if not encs:
            b += bs
            continue
        n = max(e[0].shape[1] for e in encs)
        ids = torch.full((len(encs), n), pad, dtype=torch.long)
        lab = torch.full((len(encs), n), -100, dtype=torch.long)
        att = torch.zeros((len(encs), n), dtype=torch.long)
        for k, (i_, l_) in enumerate(encs):
            m = i_.shape[1]
            ids[k, :m], lab[k, :m], att[k, :m] = i_[0], l_[0], 1
        for g in opt.param_groups:
            g["lr"] = lr_at(min(step, total - 1))
        try:
            loss = model(
                input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()
            ).loss
            loss.backward()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            opt.zero_grad()
            torch.cuda.empty_cache()
            ooms += 1
            if bs > 1:
                # retry the same rows with half the batch instead of skipping
                bs = max(1, bs // 2)
                total = math.ceil(len(rows) / bs)
                log(f"[sft] OOM at row {b}; batch size now {bs}")
                continue
            if ooms > 50 and not losses:
                raise RuntimeError("every batch runs out of memory") from e
            skipped += len(encs)
            b += bs
            continue
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(float(loss))
        done = min(len(rows), b + bs)
        b += bs
        step += 1
        if step % 10 == 0:
            rate = (done - start) / (time.time() - t0)
            log(
                f"[sft] row {done}/{len(rows)} loss {sum(losses[-10:]) / len(losses[-10:]):.4f} "
                f"{rate:.2f} rows/s eta {(len(rows) - done) / rate / 3600:.2f}h skipped {skipped}"
            )
        hours = (time.time() - t0) / 3600
        stop = a.max_hours and hours > a.max_hours
        if time.time() - last_save > 1200 or stop or done == len(rows):
            model.save_pretrained(out)
            state.write_text(
                json.dumps(
                    {
                        "rows_done": done,
                        "rows_total": len(rows),
                        "batch_size": bs,
                        "mean_loss_last_50_batches": sum(losses[-50:])
                        / max(1, len(losses[-50:])),
                        "skipped": skipped,
                        "hours": hours,
                        "stopped_on_time_budget": bool(stop),
                    }
                )
            )
            last_save = time.time()
            log(f"[sft] saved at row {done}")
        if stop:
            log(f"[sft] time budget reached after {done} rows")
            break
    if losses:
        model.save_pretrained(out)  # always leave an adapter behind
        if not state.exists():
            state.write_text(json.dumps({"rows_done": b, "batch_size": bs}))
    log("[sft] done", state.read_text() if state.exists() else "no steps taken")


def load_adapter(model, path, trainable=False):
    from peft import PeftModel

    return PeftModel.from_pretrained(model, path, is_trainable=trainable)


def generate(tok, model, rows, k, temp, max_new, bs):
    tok.padding_side = "left"
    outs = []
    for i in range(0, len(rows), bs):
        b = rows[i : i + bs]
        prompts = [template(tok, r["messages"], r.get("tools")) for r in b]
        enc = tok(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to("cuda")
        with torch.no_grad():
            g = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=temp > 0,
                temperature=temp if temp > 0 else None,
                top_p=0.95 if temp > 0 else None,
                num_return_sequences=k,
                pad_token_id=tok.pad_token_id,
            )
        g = g[:, enc["input_ids"].shape[1] :]
        texts = tok.batch_decode(g, skip_special_tokens=True)
        for j in range(len(b)):
            outs.append(
                [
                    t.replace("<think>", "").replace("</think>", "").strip()
                    for t in texts[j * k : (j + 1) * k]
                ]
            )
    return outs


def cmd_sample(a):
    tok, model, _ = load_base()
    if a.adapter:
        model = load_adapter(model, a.adapter)
    model.eval()
    rows = [r for r in load_rows(a.data, a.limit) if not r.get("tools")]
    out = Path(a.out)
    done = {json.loads(x)["id"] for x in open(out)} if out.exists() else set()
    rows = [r for r in rows if r["id"] not in done]
    log(f"[sample] {len(rows)} contexts to do, {len(done)} done")
    t0 = time.time()
    with open(out, "a") as f:
        for i in range(0, len(rows), a.bs * 8):
            chunk = rows[i : i + a.bs * 8]
            chunk.sort(
                key=lambda r: sum(len(m.get("content") or "") for m in r["messages"])
            )
            cands = generate(tok, model, chunk, a.k, a.temp, a.max_new, a.bs)
            for r, c in zip(chunk, cands):
                f.write(
                    json.dumps(
                        {
                            "id": r["id"],
                            "agent": r.get("agent"),
                            "human": r.get("human"),
                            "cands": c,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            n = i + len(chunk)
            rate = n / (time.time() - t0)
            log(
                f"[sample] {n}/{len(rows)} {rate:.2f} ctx/s eta {(len(rows) - n) / rate / 3600:.2f}h"
            )
            if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
                log("[sample] time budget reached")
                break
    log("[sample] done")


def cmd_dpo(a):
    tok, model, _ = load_base()
    model = load_adapter(model, a.adapter_in, trainable=True)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    ctx = {r["id"]: r for r in load_rows(a.data)}
    pairs = [p for p in load_rows(a.pairs, a.limit) if p["id"] in ctx]
    random.Random(a.seed).shuffle(pairs)
    replay = load_rows(a.replay) if a.replay else []
    random.Random(a.seed + 1).shuffle(replay)
    log(
        f"[dpo] {len(pairs)} preference pairs, beta {a.beta}, replay rows {len(replay)}"
    )
    enc = []
    for p in pairs:
        r = ctx[p["id"]]
        pos = encode(tok, r, a.max_len, {"content": p["pos"]})
        neg = encode(tok, r, a.max_len, {"content": p["neg"]})
        if pos and neg:
            enc.append((pos, neg))
    # reference log-probabilities from the starting adapter (frozen copy = now)
    model.eval()
    refs = []
    t0 = time.time()
    with torch.no_grad():
        for i, (pos, neg) in enumerate(enc):
            (lp0, n_p), (ln0, n_n) = seq_logp(model, *pos), seq_logp(model, *neg)
            if a.norm:
                lp0, ln0 = lp0 / max(a.norm_min, n_p), ln0 / max(a.norm_min, n_n)
            refs.append((float(lp0), float(ln0)))
            if (i + 1) % 400 == 0:
                log(
                    f"[dpo] ref {i + 1}/{len(enc)} {(i + 1) / (time.time() - t0):.2f} pairs/s"
                )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    model.train()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    losses, wins = [], []
    opt.zero_grad()
    for i, ((pos, neg), (rp, rn)) in enumerate(zip(enc, refs)):
        try:
            lp, n_p = seq_logp(model, *pos)
            ln, n_n = seq_logp(model, *neg)
            if a.norm:  # per-token margins: no reward for simply being shorter
                lp, ln = lp / max(a.norm_min, n_p), ln / max(a.norm_min, n_n)
            margin = (lp - rp) - (ln - rn)
            loss = -torch.nn.functional.logsigmoid(a.beta * margin)
            if replay:  # keep the cloned behaviour: one supervised row per pair
                rr = replay[i % len(replay)]
                renc = encode(tok, rr, a.max_len)
                if renc:
                    rlp, rn_tok = seq_logp(model, *renc)
                    loss = loss + a.replay_weight * (-rlp / max(1, rn_tok))
            (loss / a.accum).backward()
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" not in str(e).lower():
                raise
            opt.zero_grad()
            torch.cuda.empty_cache()
            log(f"[dpo] OOM on pair {i}, skipped")
            continue
        losses.append(float(loss))
        wins.append(float(margin > 0))
        if (i + 1) % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
        if (i + 1) % 80 == 0:
            rate = (i + 1) / (time.time() - t0)
            log(
                f"[dpo] pair {i + 1}/{len(enc)} loss {sum(losses[-80:]) / 80:.4f} "
                f"margin>0 {sum(wins[-80:]) / 80:.2f} {rate:.2f} pairs/s eta {(len(enc) - i - 1) / rate / 3600:.2f}h"
            )
        if a.max_hours and (time.time() - t0) / 3600 > a.max_hours:
            log(f"[dpo] time budget reached after {i + 1} pairs")
            break
    model.save_pretrained(out)
    (out / "state.json").write_text(
        json.dumps(
            {
                "pairs_used": len(losses),
                "pairs_total": len(enc),
                "mean_loss_last_500": sum(losses[-500:]) / max(1, len(losses[-500:])),
                "margin_positive_last_500": sum(wins[-500:]) / max(1, len(wins[-500:])),
            }
        )
    )
    log("[dpo] done", (out / "state.json").read_text())


def cmd_gen(a):
    tok, model, _ = load_base()
    if a.adapter:
        model = load_adapter(model, a.adapter)
    model.eval()
    rows = load_rows(a.data, a.limit)
    cands = generate(tok, model, rows, 1, a.temp, a.max_new, a.bs)
    with open(a.out, "w") as f:
        for r, c in zip(rows, cands):
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "kind": r.get("kind"),
                        "agent": r.get("agent"),
                        "human": r.get("human"),
                        "target": r.get("target"),
                        "sim": c[0],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    empty = sum(not c[0].strip() for c in cands) / max(1, len(cands))
    log(f"[gen] wrote {len(rows)} rows, empty {empty:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sft")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--r", type=int, default=16)
    s.add_argument("--alpha", type=int, default=32)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--accum", type=int, default=8)
    s.add_argument("--max-len", type=int, default=4096)
    s.add_argument("--token-weighted", action="store_true")
    s.add_argument("--bs", type=int, default=1, help="real batch size (short prompts)")
    s.add_argument("--max-tools", type=int, default=0)
    s.add_argument("--max-hours", type=float, default=0)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_sft)
    s = sub.add_parser("sample")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--adapter", default="")
    s.add_argument("--k", type=int, default=3)
    s.add_argument("--temp", type=float, default=0.8)
    s.add_argument("--max-new", type=int, default=80)
    s.add_argument("--bs", type=int, default=6)
    s.add_argument("--max-hours", type=float, default=0)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_sample)
    s = sub.add_parser("dpo")
    s.add_argument("--data", required=True)
    s.add_argument("--pairs", required=True)
    s.add_argument("--adapter-in", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--beta", type=float, default=0.15)
    s.add_argument("--norm-min", type=int, default=1, help="floor on the token count used by --norm")
    s.add_argument("--replay", default="", help="SFT rows mixed in, one per pair")
    s.add_argument("--replay-weight", type=float, default=1.0)
    s.add_argument(
        "--norm",
        action="store_true",
        help="length-normalised (per-token) log-probabilities in the margin",
    )
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--accum", type=int, default=8)
    s.add_argument("--max-len", type=int, default=2048)
    s.add_argument("--max-hours", type=float, default=0)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_dpo)
    s = sub.add_parser("gen")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--adapter", default="")
    s.add_argument("--temp", type=float, default=0.7)
    s.add_argument("--max-new", type=int, default=120)
    s.add_argument("--bs", type=int, default=8)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_gen)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
