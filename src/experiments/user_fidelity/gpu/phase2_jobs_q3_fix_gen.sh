set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo && mkdir repo && tar xzf repo.tgz -C repo
[ -d ext/tau_usi ] || (mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/)
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
SHARD=${SHARD:-0}; mkdir -p out
[ -f out/vectors.pt ] || gsutil -q cp $G/out/vectors.pt out/vectors.pt
ls -l out/vectors.pt
probe() { curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 600; echo; }
start() {
  pkill -f qwen_server.py; sleep 5; cp repo/src/experiments/user_fidelity/gpu/qwen_server.py .
  nohup /usr/bin/python3 qwen_server.py --port 8000 --vectors out/vectors.pt --layer 16 --max-batch 12 > server.log 2>&1 &
  until grep -q "ready on" server.log || ! pgrep -f qwen_server.py >/dev/null; do sleep 10; done; tail -2 server.log
}
curl -s -m 3 http://127.0.0.1:8000/ | grep -q answer_exact || start
R=$(probe); echo "PROBE1 $R" | cut -c1-900
if ! echo "$R" | grep -q '"choices"'; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q 2>&1 | tail -1; apt-get install -y -q python3-dev build-essential 2>&1 | tail -2; grep -m1 -B2 -A12 "cuda_utils" server.log | tail -20 | cut -c1-300
  start; R=$(probe); echo "PROBE2 $R" | cut -c1-900
fi
if ! echo "$R" | grep -q '"choices"'; then
  /usr/bin/python3 -m pip uninstall -y -q triton flash-linear-attention 2>&1 | tail -1
  start; R=$(probe); echo "PROBE3 $R" | cut -c1-900
fi
echo "$R" | grep -q '"choices"' || { echo "Q3_FAILED shard=$SHARD"; exit 1; }
cd /opt/p2/repo/src
rm -rf experiments/user_fidelity/results/gate_rulers/generations/tauusi/qwen* /opt/p2/out/gen
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
QCAL='{"aux_llm_args":{"max_tokens":1400}}'
run() { UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler tauusi --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 12 --gen-only --no-behavior --shard $SHARD/4 "$@" 2>&1 | grep -E "^\[|Traceback" | tail -4; mkdir -p /opt/p2/out/gen && cp -r experiments/user_fidelity/results/gate_rulers/generations/* /opt/p2/out/gen/; }
run --arms stock
run --arms full --calibration "$QCAL"
curl -s http://127.0.0.1:8000/ ; echo
echo Q3_DONE shard=$SHARD
