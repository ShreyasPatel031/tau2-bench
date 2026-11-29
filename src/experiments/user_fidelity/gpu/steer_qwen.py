"""Open-model user simulator with activation steering (GPU job).

Jobs (JSON passed with --job):
  {"type": "gen", "name": "...", "sets": ["abcd_tune"], "limit": 0,
   "steer": null | {"vectors": "vectors.pt", "layers": [24], "alpha": 4.0}}
      Generate one simulated reply per input with the stock tau2 user prompt,
      optionally adding alpha * unit steering vector * residual-norm at the
      given decoder layers on every generated token.
  {"type": "vectors", "name": "...", "gen": "<gen job name>", "set": "abcd_train"}
      Contrastive activation addition: for each context, mean residual
      activation over the reply tokens for (prompt + human reply) and
      (prompt + model reply); per-layer vector = mean(human) - mean(model).
Outputs go to <workdir>/out/<name>.*
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import subprocess
import sys

try:  # the VM image ships jinja2 3.0.x; chat templates need >= 3.1
    import jinja2

    if tuple(int(x) for x in jinja2.__version__.split(".")[:2]) < (3, 1):
        raise ImportError
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "jinja2>=3.1"], check=True
    )
    import os

    os.execv(sys.executable, [sys.executable] + sys.argv)  # restart with new jinja2

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen3.8-27B"


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = None
    errors = []
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            import transformers

            cls = getattr(transformers, cls_name)
            model = cls.from_pretrained(
                MODEL,
                quantization_config=q,
                device_map="cuda:0",
                torch_dtype=torch.bfloat16,
            )
            print(f"[load] {cls_name} ok", flush=True)
            break
        except Exception as e:  # try the next loader
            errors.append(f"{cls_name}: {e}")
    if model is None:
        raise RuntimeError("could not load model: " + " | ".join(errors))
    model.eval()
    return tok, model


def decoder_layers(model):
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and name.endswith("layers"):
            if best is None or len(mod) > len(best[1]):
                best = (name, mod)
    print(f"[layers] {best[0]} n={len(best[1])}", flush=True)
    return best[1]


def chat_prompt(tok, messages):
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(messages, enable_thinking=False, **kw)
    except TypeError:
        return tok.apply_chat_template(messages, **kw)


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


class Steerer:
    def __init__(self, layers, vectors: dict[int, torch.Tensor], alpha: float):
        self.handles = []
        for li, v in vectors.items():
            unit = (v / v.norm()).to(torch.bfloat16).cuda()

            def hook(mod, inp, out, unit=unit):
                hs = out[0] if isinstance(out, tuple) else out
                # alpha = steering size as a fraction of each token's residual norm
                hs = hs + alpha * hs.norm(dim=-1, keepdim=True) * unit
                return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

            self.handles.append(layers[li].register_forward_hook(hook))

    def remove(self):
        for h in self.handles:
            h.remove()


def run_gen(job, rows, tok, model, layers, out_dir: Path):
    sel = [r for r in rows if r["set"] in job["sets"]]
    if job.get("limit"):
        sel = sel[: job["limit"]]
    steer = None
    if job.get("steer"):
        vecs = torch.load(out_dir / job["steer"]["vectors"])
        steer = Steerer(
            layers,
            {li: vecs[li] for li in job["steer"]["layers"]},
            job["steer"]["alpha"],
        )
    bs = job.get("batch_size", 16)
    out_path = out_dir / f"{job['name']}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(x)["id"] for x in open(out_path) if x.strip()}
    sel = [r for r in sel if r["id"] not in done]
    torch.manual_seed(job.get("seed", 0))
    t0 = time.time()
    with open(out_path, "a") as f:
        for i in range(0, len(sel), bs):
            batch = sel[i : i + bs]
            prompts = [chat_prompt(tok, r["messages"]) for r in batch]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=3072,
            ).to("cuda")
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=job.get("max_new_tokens", 160),
                    do_sample=True,
                    temperature=job.get("temperature", 0.7),
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            for r, g in zip(batch, gen[:, enc["input_ids"].shape[1] :]):
                text = strip_think(tok.decode(g, skip_special_tokens=True))
                f.write(
                    json.dumps(
                        {"id": r["id"], "set": r["set"], "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(
                f"[gen] {job['name']} {i + len(batch)}/{len(sel)} {time.time() - t0:.0f}s",
                flush=True,
            )
    if steer:
        steer.remove()


def run_vectors(job, rows, tok, model, layers, out_dir: Path):
    gen = {
        json.loads(x)["id"]: json.loads(x)["text"]
        for x in open(out_dir / f"{job['gen']}.jsonl")
    }
    sel = [r for r in rows if r["set"] == job["set"] and gen.get(r["id"])]
    n_layers = len(layers)
    sums = {"human": None, "model": None}
    counts = {"human": 0, "model": 0}
    captured = {}

    def make_hook(li):
        def hook(mod, inp, out):
            captured[li] = (out[0] if isinstance(out, tuple) else out).detach()

        return hook

    handles = [
        layers[li].register_forward_hook(make_hook(li)) for li in range(n_layers)
    ]
    try:
        for k, r in enumerate(sel):
            prompt = chat_prompt(tok, r["messages"])
            p_ids = tok(prompt, return_tensors="pt", truncation=True, max_length=3072)[
                "input_ids"
            ]
            for side, reply in (("human", r["human"]), ("model", gen[r["id"]])):
                ids = tok(
                    prompt + reply,
                    return_tensors="pt",
                    truncation=True,
                    max_length=3200,
                )["input_ids"].cuda()
                start = p_ids.shape[1]
                if ids.shape[1] <= start:
                    continue
                with torch.no_grad():
                    model(input_ids=ids)
                m = torch.stack(
                    [captured[li][0, start:].float().mean(0) for li in range(n_layers)]
                )
                sums[side] = m if sums[side] is None else sums[side] + m
                counts[side] += 1
            if k % 100 == 0:
                print(f"[vectors] {k}/{len(sel)}", flush=True)
    finally:
        for h in handles:
            h.remove()
    diff = sums["human"] / counts["human"] - sums["model"] / counts["model"]
    torch.save(
        {li: diff[li].cpu() for li in range(n_layers)}, out_dir / f"{job['name']}.pt"
    )
    norms = [round(float(diff[li].norm()), 3) for li in range(n_layers)]
    (out_dir / f"{job['name']}.json").write_text(
        json.dumps({"counts": counts, "layer_norms": norms})
    )
    print(f"[vectors] saved; counts={counts}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, required=True, help="JSON list of jobs")
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in open(args.inputs) if x.strip()]
    tok, model = load_model()
    layers = decoder_layers(model)
    for job in json.loads(args.jobs.read_text()):
        marker = args.out_dir / f"{job['name']}.done"
        if marker.exists():
            continue
        print(f"[job] {job}", flush=True)
        {"gen": run_gen, "vectors": run_vectors}[job["type"]](
            job, rows, tok, model, layers, args.out_dir
        )
        marker.write_text("ok")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
