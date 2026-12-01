"""OpenAI-compatible local server for Qwen3.8-27B with decode-only steering.

Roadmap Phase 2. Lets `CalibratedUserSimulator` (through LiteLLM,
`--user-llm openai/qwen3.8-27b` with `api_base=http://127.0.0.1:8000/v1`) run a
100% open-weight user, including tool calls for telecom.

* micro-batching: requests arriving within a short window are generated
  together (grouped by sampling settings)
* steering is applied ONLY on decode steps (`hidden.shape[1] == 1`), so the
  prompt prefill / KV cache is never perturbed; each row of a batch gets its own
  vector (`extra_body={"steer": {"behavior": "...", "alpha": 0.1}}`)
* vectors: `{behavior: {layer: tensor}}` saved by `build_behavior_vectors.py`

Usage: python qwen_server.py --port 8000 [--vectors vectors.pt --layer 16]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:  # the VM image ships jinja2 3.0.x; chat templates need >= 3.1
    from importlib.metadata import version as _pkg_version

    # newer jinja2 releases have no `__version__` attribute
    _jv = _pkg_version("jinja2") or "3.1"  # broken metadata: assume recent
    if tuple(int(x) for x in _jv.split(".")[:2]) < (3, 1):
        raise ImportError
except ImportError:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "jinja2>=3.1"], check=True
    )
    import os

    os.execv(sys.executable, [sys.executable] + sys.argv)

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen3.8-27B"
TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
XML_TOOL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S
)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)


def load_model(adapter: str | None = None):
    import transformers

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=q, device_map="cuda:0", dtype=torch.bfloat16
    )
    if adapter:
        # LoRA adapter for the single-pass fine-tuned user (Phase 3).
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        print(f"[adapter] loaded {adapter}", flush=True)
    model.eval()
    layers = max(
        (
            m
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.ModuleList) and n.endswith("layers")
        ),
        key=len,
    )
    return tok, model, layers


class Engine:
    def __init__(
        self,
        vectors_path: str | None,
        layer: int,
        max_batch: int,
        window_ms: int,
        adapter: str | None = None,
    ):
        self.tok, self.model, self.layers = load_model(adapter)
        self.layer = layer
        self.vectors: dict[str, torch.Tensor] = {}
        if vectors_path:
            raw = torch.load(vectors_path)
            for beh, by_layer in raw.items():
                v = by_layer[layer].float()
                self.vectors[beh] = (v / v.norm()).to(torch.bfloat16).cuda()
            print(f"[vectors] {sorted(self.vectors)} @ layer {layer}", flush=True)
        self.steer_rows: torch.Tensor | None = None  # (B, D), already scaled by alpha
        self.layers[layer].register_forward_hook(self._hook)
        self.q: queue.Queue = queue.Queue()
        self.max_batch, self.window = max_batch, window_ms / 1000
        self.stats = {"requests": 0, "batches": 0, "steered": 0}
        threading.Thread(target=self._loop, daemon=True).start()

    def _hook(self, mod, inp, out):
        if self.steer_rows is None:
            return None
        hs = out[0] if isinstance(out, tuple) else out
        if hs.shape[1] != 1:  # prefill pass: leave the prompt / KV cache untouched
            return None
        if hs.shape[0] != self.steer_rows.shape[0]:
            return None
        hs = hs + self.steer_rows[:, None, :] * hs.norm(dim=-1, keepdim=True)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    def prompt(self, messages, tools):
        msgs = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"] or "{}")
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
                    tcs.append({"type": "function", "function": fn})
                m["tool_calls"] = tcs
            if m.get("content") is None:
                m["content"] = ""
            msgs.append(m)
        kw = dict(tokenize=False, add_generation_prompt=True)
        if tools:
            kw["tools"] = tools
        try:
            return self.tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        except TypeError:
            return self.tok.apply_chat_template(msgs, **kw)

    def submit(self, req: dict) -> dict:
        ev = threading.Event()
        item = {"req": req, "ev": ev, "out": None}
        self.q.put(item)
        ev.wait()
        return item["out"]

    def _loop(self):
        while True:
            first = self.q.get()
            batch = [first]
            key = self._key(first["req"])
            deadline = time.time() + self.window
            held = []
            while len(batch) < self.max_batch and time.time() < deadline:
                try:
                    it = self.q.get(timeout=max(0.0, deadline - time.time()))
                except queue.Empty:
                    break
                (batch if self._key(it["req"]) == key else held).append(it)
            for it in held:
                self.q.put(it)
            try:
                outs = self._generate([b["req"] for b in batch])
            except Exception as e:  # report to every waiter
                torch.cuda.empty_cache()
                outs = [{"error": str(e)[:300]}] * len(batch)
            for b, o in zip(batch, outs):
                b["out"] = o
                b["ev"].set()

    @staticmethod
    def _key(req):
        # Group by sampling temperature only: mixing token limits in one batch
        # keeps batches full (rows stop at EOS; longer limits just allow more).
        # ...but keep long generations (ledger JSON) apart from short ones: a
        # batch runs until its longest row stops, so one long row would hold up
        # eleven chat-length replies.
        return (
            round(float(req.get("temperature", 0.7)), 2),
            int(req.get("max_tokens") or 512) > 600,
            # {"adapter": false} runs the base model on a server that has a
            # LoRA adapter loaded, so stock and fine-tuned arms share one GPU.
            bool(req.get("adapter", True)),
        )

    def _generate(self, reqs: list[dict]) -> list[dict]:
        temp, _, use_adapter = self._key(reqs[0])
        limits = [int(r.get("max_tokens") or 512) for r in reqs]
        max_new = max(limits)
        prompts = [self.prompt(r["messages"], r.get("tools")) for r in reqs]
        enc = self.tok(
            prompts, return_tensors="pt", padding=True, truncation=True, max_length=6000
        ).to("cuda")
        rows = torch.zeros(
            (len(reqs), self.model.config.hidden_size),
            dtype=torch.bfloat16,
            device="cuda",
        )
        any_steer = False
        for i, r in enumerate(reqs):
            st = r.get("steer") or {}
            v = self.vectors.get(st.get("behavior"))
            if v is not None and float(st.get("alpha") or 0) != 0:
                rows[i] = float(st["alpha"]) * v
                any_steer = True
                self.stats["steered"] += 1
        self.steer_rows = rows if any_steer else None
        try:
            off = (
                self.model.disable_adapter()
                if not use_adapter and hasattr(self.model, "disable_adapter")
                else contextlib.nullcontext()
            )
            with torch.no_grad(), off:
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=min(max_new, 1536),
                    do_sample=temp > 0,
                    temperature=temp if temp > 0 else None,
                    top_p=0.95 if temp > 0 else None,
                    pad_token_id=self.tok.pad_token_id,
                )
        finally:
            self.steer_rows = None
        self.stats["requests"] += len(reqs)
        self.stats["batches"] += 1
        outs = []
        n_in = enc["attention_mask"].sum(1).tolist()
        for i, g in enumerate(gen[:, enc["input_ids"].shape[1] :]):
            g = g[: limits[i]]  # each row keeps its own token limit
            text = self.tok.decode(g, skip_special_tokens=True)
            if "</think>" in text:
                text = text.split("</think>", 1)[1]
            text = text.replace("<think>", "").strip()
            calls = []
            # Qwen3.8's template writes tool calls as
            # <tool_call><function=name><parameter=k>v</parameter></function></tool_call>
            for m in XML_TOOL_RE.finditer(text):
                args = {}
                for pm in XML_PARAM_RE.finditer(m.group(2)):
                    v = pm.group(2).strip()
                    try:
                        v = json.loads(v)
                    except (json.JSONDecodeError, ValueError):
                        pass
                    args[pm.group(1)] = v
                calls.append(
                    {
                        "id": "call_" + uuid.uuid4().hex[:12],
                        "type": "function",
                        "function": {
                            "name": m.group(1).strip(),
                            "arguments": json.dumps(args),
                        },
                    }
                )
            text = XML_TOOL_RE.sub("", text)
            for m in TOOL_RE.finditer(text):
                try:
                    d = json.loads(m.group(1))
                    calls.append(
                        {
                            "id": "call_" + uuid.uuid4().hex[:12],
                            "type": "function",
                            "function": {
                                "name": d.get("name"),
                                "arguments": json.dumps(d.get("arguments") or {}),
                            },
                        }
                    )
                except json.JSONDecodeError:
                    pass
            content = TOOL_RE.sub("", text).strip() or None
            msg: dict = {"role": "assistant", "content": content}
            if calls:
                msg["tool_calls"] = calls
            n_out = int((g != self.tok.pad_token_id).sum())
            outs.append(
                {
                    "id": "chatcmpl-" + uuid.uuid4().hex[:12],
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "qwen3.8-27b",
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": "tool_calls" if calls else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": int(n_in[i]),
                        "completion_tokens": n_out,
                        "total_tokens": int(n_in[i]) + n_out,
                    },
                }
            )
        return outs


def make_handler(engine: Engine):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(
                200,
                {
                    "status": "ok",
                    "stats": engine.stats,
                    "vectors": sorted(engine.vectors),
                },
            )

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": {"message": "bad json"}})
            out = engine.submit(req)
            if "error" in out:
                return self._send(500, {"error": {"message": out["error"]}})
            self._send(200, out)

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vectors", default=None)
    ap.add_argument("--layer", type=int, default=16)
    ap.add_argument("--max-batch", type=int, default=12)
    ap.add_argument("--window-ms", type=int, default=60)
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory")
    args = ap.parse_args()
    engine = Engine(
        args.vectors, args.layer, args.max_batch, args.window_ms, args.adapter
    )
    print(f"[server] ready on :{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
