set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo && mkdir repo && tar xzf repo.tgz -C repo
mkdir -p ext && [ -d ext/tau_usi ] || gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
cp repo/src/experiments/user_fidelity/gpu/qwen_server.py repo/src/experiments/user_fidelity/gpu/build_behavior_vectors.py .
if [ "$SHARD" = "0" ] && [ -f out/vectors.pt ]; then gsutil -q cp out/vectors.pt $G/vectors.pt; gsutil -q cp out/vectors.json $G/vectors.json; fi
# the optional flash-linear-attention kernels fail to compile on this image: remove
if /usr/bin/python3 -m pip show flash-linear-attention >/dev/null 2>&1; then
  /usr/bin/python3 -m pip uninstall -y -q flash-linear-attention; pkill -f qwen_server.py; sleep 5
fi
if ! curl -s -m 3 http://127.0.0.1:8000/ >/dev/null; then
  VEC=""; [ -f out/vectors.pt ] && VEC="--vectors out/vectors.pt"
  nohup /usr/bin/python3 qwen_server.py --port 8000 $VEC --layer 16 --max-batch 12 > server.log 2>&1 &
  until grep -q "ready on" server.log || ! pgrep -f qwen_server.py >/dev/null; do sleep 10; done
fi
tail -2 server.log
cd /opt/p2/repo/src
UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler tauusi --arms stock --user-llm openai/qwen3.8-27b --user-llm-args '{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":200}' --workers 12 --gen-only --no-behavior --shard $SHARD/4 2>&1 | grep -E "^\[|Traceback|Error" | tail -20
mkdir -p /opt/p2/out/gen && cp -r experiments/user_fidelity/results/gate_rulers/generations/* /opt/p2/out/gen/ 2>/dev/null
curl -s http://127.0.0.1:8000/ ; echo
echo Q1b_DONE shard=$SHARD
