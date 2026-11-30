set -x
# Gate 2 steering sweep: 500 3-domain dev contexts (never TAU-USI), one alpha per GPU.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
SHARD=${SHARD:-0}
cd /opt/p2
mkdir -p out/gen4 && cp -r repo/src/experiments/user_fidelity/results/gate_rulers/generations/tauusi out/gen4/ 2>/dev/null
gsutil -q cp $G/repo.tgz . && tar xzf repo.tgz -C repo
pkill -f qwen_server.py; sleep 5; cp repo/src/experiments/user_fidelity/gpu/qwen_server.py .
nohup /usr/bin/python3 qwen_server.py --port 8000 --vectors out/vectors.pt --layer 16 --max-batch 12 --window-ms 250 > server.log 2>&1 &
until grep -q "ready on" server.log || ! pgrep -f qwen_server.py >/dev/null; do sleep 10; done; tail -1 server.log
case "$SHARD" in 0) A=0.0;; 1) A=0.05;; 2) A=0.1;; 3) A=0.2;; esac
cd /opt/p2/repo/src
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
run() { UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler bank3d --splits tune --limit 500 --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 48 --gen-only --no-behavior "$@" 2>&1 | grep --line-buffered -E "^\[|Traceback" | while read l; do echo "$(date -u +%H:%M:%S) $l"; done; mkdir -p /opt/p2/out/gen5 && cp -r experiments/user_fidelity/results/gate_rulers/generations/bank3d_steer* /opt/p2/out/gen5/; }
date -u
run --arms full --tag steer_a$A --calibration "{\"steer_alpha\":$A,\"aux_llm_args\":{\"max_tokens\":500}}"
[ "$SHARD" = "0" ] && run --arms stock --tag steer_stock
curl -s http://127.0.0.1:8000/; echo
date -u
echo Q5_DONE shard=$SHARD alpha=$A
