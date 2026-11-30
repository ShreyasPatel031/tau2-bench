set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo && mkdir repo && tar xzf repo.tgz -C repo
[ -d ext/tau_usi ] || (mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/)
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
if [ "$SHARD" = "0" ] && [ -f out/vectors.pt ]; then gsutil -q cp out/vectors.pt $G/vectors.pt; gsutil -q cp out/vectors.json $G/vectors.json; fi
NEW=repo/src/experiments/user_fidelity/gpu/qwen_server.py
if ! cmp -s $NEW qwen_server.py || ! curl -s -m 3 http://127.0.0.1:8000/ >/dev/null; then
  pkill -f qwen_server.py; sleep 5; cp $NEW qwen_server.py
  VEC=""; [ -f out/vectors.pt ] && VEC="--vectors out/vectors.pt"
  nohup /usr/bin/python3 qwen_server.py --port 8000 $VEC --layer 16 --max-batch 12 > server.log 2>&1 &
  until grep -q "ready on" server.log || ! pgrep -f qwen_server.py >/dev/null; do sleep 10; done
fi
tail -1 server.log
cd /opt/p2/repo/src
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
QCAL='{"aux_llm_args":{"max_tokens":1400}}'
run() { UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler tauusi --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 12 --gen-only --no-behavior "$@" 2>&1 | grep -E "^\[|Traceback|Error" | tail -6; }
case "$SHARD" in
  1) run --arms stock --shard 0/4; run --arms full --calibration "$QCAL" --shard 0/4; run --arms full --calibration "$QCAL" --shard 1/4 ;;
  2) run --arms full --calibration "$QCAL" --shard 2/4 ;;
  3) run --arms full --calibration "$QCAL" --shard 3/4 ;;
esac
mkdir -p /opt/p2/out/gen && cp -r experiments/user_fidelity/results/gate_rulers/generations/* /opt/p2/out/gen/ 2>/dev/null
curl -s http://127.0.0.1:8000/ ; echo
echo Q2_DONE shard=$SHARD
