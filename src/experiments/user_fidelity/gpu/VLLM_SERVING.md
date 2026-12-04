# Serving Qwen3.8-27B with vLLM (measured 4 Dec 2026)

vLLM supports this model officially (>= 0.17.0; recipe at
https://recipes.vllm.ai/Qwen/Qwen3.8-27B). Verified here on one A100-40GB with
vLLM 0.34.0, torch 2.14.0+cu132.

## Working command

```bash
uv venv /opt/vllm --python 3.12
uv pip install --python /opt/vllm/bin/python vllm "transformers>=5.8.0" --torch-backend auto   # once; do not re-run with -U

/opt/vllm/bin/vllm serve Qwen/Qwen3.8-27B-FP8 --port 8001 --served-model-name base \
  --tensor-parallel-size 1 --max-model-len 16384 --max-num-seqs 96 --gpu-memory-utilization 0.93 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --enable-lora --max-lora-rank 16 --lora-modules humc=/path/to/adapter
```

Start-up takes about 2 minutes once the weights are cached. GPU memory in use: 37 GB.

## Measured throughput (FP8 build, one A100-40GB)

1,818-token prompt, 48 output tokens, thinking off.

| Model | Concurrency | Requests/s | Output tokens/s |
|---|---|---|---|
| base | 32 | 12.0 | 221 |
| base | 64 | 11.7 | 216 |
| LoRA adapter (`humc`) | 32 | 9.7 | 173 |
| LoRA adapter (`humc`) | 64 | 9.2 | 163 |

`qwen_server.py` on the same GPU handled roughly 0.3 to 0.6 requests/s, so this
is about 20x. The benchmark prompts share a long prefix, which vLLM caches; real
rollouts share less, so expect lower numbers there. Not yet measured on a rollout.

## How to call it

- OpenAI-compatible API at `http://<host>:8001/v1`.
- **The model name selects the adapter**: `base` for the plain model, the
  `--lora-modules` name (here `humc`) for an adapter. The old
  `extra_body: {"adapter": false}` flag of `qwen_server.py` is not used.
- **Thinking is on by default.** Turn it off per request with
  `extra_body: {"chat_template_kwargs": {"enable_thinking": false}}`.
- Tool calls come back as OpenAI `tool_calls` (parser `qwen3_coder`).
- In this repo: `--user-llm openai/base` (or `openai/<adapter>`) with
  `--user-llm-args '{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'`;
  for the learned rewriter, `humanizer_llm: "openai/<adapter>"` with the same args.

## Limits and open points

- `--max-num-seqs` must be at most about 150 on 40 GB: each running sequence
  needs one recurrent-state ("Mamba cache") block, and the default of 256 makes
  the server exit at start-up.
- Installing vLLM twice with `-U` left torch and torchaudio on different CUDA
  builds and the server would not start. Install once.
- The INT4 build (`RedHatAI/Qwen3.8-27B-INT4`, 17 GB) loaded in the first probe
  but failed in the last one with `FileNotFoundError: ninja` (a kernel is
  compiled at start-up). Not pursued; `uv pip install ninja` is the likely fix.
- **Adapter equivalence is not verified.** Our adapters were trained against a
  bitsandbytes 4-bit base and are served here on the FP8 base. The adapter
  loads and changes the output, but its outputs have not been compared with
  the original server's on the humanizer dev set. Do that before trusting
  scores from an adapter served this way; adapters trained from now on can be
  checked on the serving base directly.
- No 80 GB GPUs in quota. bf16 weights (54 GB) would need `a2-highgpu-2g` with
  `--tensor-parallel-size 2`; not tested.
