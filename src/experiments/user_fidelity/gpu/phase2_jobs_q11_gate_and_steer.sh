set -x
# Gate 2 phase B: 45-task gate with Qwen as the user (stock and full, one domain
# per GPU), then the TAU-USI full arm with steering alpha=0.1.
SHARD=${SHARD:-0}
cd /opt/p2/repo/src
curl -s -m 5 http://127.0.0.1:8000/ | cut -c1-90; echo
GD=experiments/user_fidelity/results/gate_rulers/generations
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
sync() { rm -rf /opt/p2/out/gen6; mkdir -p /opt/p2/out/gen6 /opt/p2/out/gate45q; cp -r $GD/* /opt/p2/out/gen6/; cp -r experiments/user_fidelity/results/gate45/* /opt/p2/out/gate45q/ 2>/dev/null; }
sync
case "$SHARD" in 0) DOM=airline;; 1) DOM=retail;; 2) DOM=telecom;; *) DOM="";; esac
if [ -n "$DOM" ]; then
  for arm in stock full; do
    CAL='{}'; [ "$arm" = full ] && CAL='{"aux_llm_args":{"max_tokens":500}}'
    UV_FROZEN=1 PYTHONUNBUFFERED=1 timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --arms $arm+q --tag q_${arm}_$DOM --domains $DOM --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --calibration "$CAL" --max-concurrency 15 --budget-cap-usd 100 2>&1 | grep --line-buffered -E "^\[gate\]|^\[run\]|Traceback" | cut -c1-300
    sync; date -u
  done
fi
echo Q11_GATE_DONE shard=$SHARD
UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 48 --gen-only --no-behavior --ruler tauusi --tag a010 --arms full --shard $SHARD/4 --calibration '{"steer_alpha":0.1,"aux_llm_args":{"max_tokens":500}}' 2>&1 | grep --line-buffered -E "^\[|Traceback|Ledger parse" | while read l; do echo "$(date -u +%H:%M:%S) $l" | cut -c1-200; done
sync; curl -s http://127.0.0.1:8000/ | cut -c1-90; echo
date -u
echo Q11_DONE shard=$SHARD
