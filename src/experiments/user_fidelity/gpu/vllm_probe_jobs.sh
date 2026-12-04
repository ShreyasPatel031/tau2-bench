set -x
# vLLM probe: can vLLM serve Qwen3.8-27B (+ our LoRA) on one A100-40GB, and how fast?
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
[ "$SHARD" = usersim-vllm ] || { echo SKIP; exit 0; }
grep -q '^VLLM_PROBE_DONE' /opt/p3/run.log && exit 0
mkdir -p /opt/p3/vp /opt/p3/ad/humc && cd /opt/p3/vp
export HF_HOME=/opt/hf PATH=/root/.local/bin:$PATH
gsutil -q cp $G3/vllm_bench.py . && gsutil -q -m cp "$G3/out_usersim-c3-a/adapters/humanizer_c/*" /opt/p3/ad/humc/
uv venv /opt/vllm --python 3.12 2>&1 | tail -1
uv pip install --python /opt/vllm/bin/python -U vllm --torch-backend auto 2>&1 | tail -2
uv pip install --python /opt/vllm/bin/python -U "transformers>=5.8.0" 2>&1 | tail -1
/opt/vllm/bin/python -c "import vllm, torch, transformers; print('[ver] vllm', vllm.__version__, 'torch', torch.__version__, 'tf', transformers.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
try() { # tag model extra-args...
  local tag=$1 model=$2; shift 2
  pkill -f "vllm serve" ; sleep 8
  nohup /opt/vllm/bin/vllm serve $model --port 8001 --served-model-name base --tensor-parallel-size 1 \
     --max-model-len 16384 --gpu-memory-utilization 0.93 --limit-mm-per-prompt '{"image":0,"video":0}' \
     --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder "$@" > serve_$tag.log 2>&1 &
  local pid=$! t=0
  until grep -q "Application startup complete" serve_$tag.log; do
    sleep 20; t=$((t+20))
    kill -0 $pid 2>/dev/null || { echo "[probe] $tag: server exited"; break; }
    [ $t -gt 2400 ] && { echo "[probe] $tag: startup timeout"; break; }
  done
  grep -E "Error|error|Traceback|not supported|LoRA|lora|quant|kernel|KV cache|Maximum concurrency|GiB" serve_$tag.log | tail -25 | cut -c1-260
  if grep -q "Application startup complete" serve_$tag.log; then
    echo "[probe] $tag: UP after ${t}s"; nvidia-smi --query-gpu=memory.used --format=csv,noheader
    /opt/vllm/bin/python vllm_bench.py http://127.0.0.1:8001/v1 "$BENCH_MODELS" 32 2>&1 | grep -E "^\[(bench|adapter)\]" | cut -c1-330
    return 0
  fi
  tail -15 serve_$tag.log | cut -c1-260; return 1
}
LORA="--enable-lora --max-lora-rank 16 --lora-modules humc=/opt/p3/ad/humc"
BENCH_MODELS=base,humc try int4_lora RedHatAI/Qwen3.8-27B-INT4 $LORA || BENCH_MODELS=base try int4 RedHatAI/Qwen3.8-27B-INT4
BENCH_MODELS=base,humc try fp8_lora Qwen/Qwen3.8-27B-FP8 $LORA || BENCH_MODELS=base try fp8 Qwen/Qwen3.8-27B-FP8
pkill -f "vllm serve"
mkdir -p /opt/p3/out/vllm && cp serve_*.log /opt/p3/out/vllm/ && gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
echo VLLM_PROBE_DONE; date -u
