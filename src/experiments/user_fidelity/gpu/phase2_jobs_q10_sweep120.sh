set -x
# Gate 2 phase A (after the ledger token-limit fix): steering sweep on 500
# 3-domain dev contexts (one alpha per GPU), then the TAU-USI full arm at alpha=0.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
SHARD=${SHARD:-0}
cd /opt/p2
gsutil -q cp $G/repo.tgz . && tar xzf repo.tgz -C repo
[ -f out/vectors.pt ] || gsutil -q cp $G/out/vectors.pt out/vectors.pt
pkill -f qwen_server.py; sleep 5; cp repo/src/experiments/user_fidelity/gpu/qwen_server.py .
# triton tries to compile a CUDA helper with gcc and fails on this image (no
# Python headers); the model runs fine without it.
/usr/bin/python3 -m pip uninstall -y -q triton flash-linear-attention 2>&1 | tail -1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
for try in 1 2 3; do
  nohup /usr/bin/python3 qwen_server.py --port 8000 --vectors out/vectors.pt --layer 16 --max-batch 12 --window-ms 250 > server.log 2>&1 &
  sleep 30
  until grep -q "ready on" server.log || ! pgrep -f "python3 qwen_server.py" >/dev/null; do sleep 10; done
  grep -q "ready on" server.log && break
  echo "SERVER_START_FAILED try=$try"; tail -15 server.log | cut -c1-300; sleep 20
done
tail -2 server.log | cut -c1-300
R=$(curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"q","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0,"steer":{"behavior":"terse_ack","alpha":0.1}}')
echo "PROBE $R" | cut -c1-400; curl -s http://127.0.0.1:8000/ | cut -c1-90; echo
echo "$R" | grep -q '"choices"' || { echo "Q10_SERVER_BROKEN shard=$SHARD"; exit 1; }
case "$SHARD" in 0) A=0.0;; 1) A=0.05;; 2) A=0.1;; 3) A=0.2;; esac
cd /opt/p2/repo/src
GD=experiments/user_fidelity/results/gate_rulers/generations
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
run() { UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 48 --gen-only --no-behavior "$@" 2>&1 | grep --line-buffered -E "^\[|Traceback|Ledger parse" | while read l; do echo "$(date -u +%H:%M:%S) $l" | cut -c1-200; done; rm -rf /opt/p2/out/gen6; mkdir -p /opt/p2/out/gen6 && cp -r $GD/* /opt/p2/out/gen6/; curl -s http://127.0.0.1:8000/ | cut -c1-90; echo; }
( while true; do sleep 240; rm -rf /opt/p2/out/gen6; mkdir -p /opt/p2/out/gen6; cp -r $GD/* /opt/p2/out/gen6/ 2>/dev/null; done ) &
date -u
run --ruler bank3d --splits tune --limit 120 --arms full --tag steer2_a$A --calibration "{\"steer_alpha\":$A,\"aux_llm_args\":{\"max_tokens\":500}}"
echo Q10_SWEEP_DONE shard=$SHARD alpha=$A; date -u
[ "$SHARD" = "0" ] && run --ruler bank3d --splits tune --limit 120 --arms stock --tag steer2_stock
run --ruler tauusi --arms full --shard $SHARD/4 --calibration '{"aux_llm_args":{"max_tokens":500}}'
date -u
echo Q10_DONE shard=$SHARD
