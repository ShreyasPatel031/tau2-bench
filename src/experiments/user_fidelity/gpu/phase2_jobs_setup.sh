set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo && mkdir repo && tar xzf repo.tgz -C repo
mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
cp repo/src/experiments/user_fidelity/gpu/qwen_server.py repo/src/experiments/user_fidelity/gpu/build_behavior_vectors.py .
gsutil -q cp $G/vector_inputs.jsonl .
if [ "$SHARD" = "0" ]; then
  [ -f out/vectors.pt ] || /usr/bin/python3 build_behavior_vectors.py --inputs vector_inputs.jsonl --out out/vectors.pt
  gsutil -q cp out/vectors.pt $G/vectors.pt; gsutil -q cp out/vectors.json $G/vectors.json
else
  until gsutil -q stat $G/vectors.pt; do sleep 30; done
  mkdir -p out && gsutil -q cp $G/vectors.pt out/vectors.pt
fi
if ! curl -s -m 3 http://127.0.0.1:8000/ >/dev/null; then
  nohup /usr/bin/python3 qwen_server.py --port 8000 --vectors out/vectors.pt --layer 16 --max-batch 12 > server.log 2>&1 &
  until grep -q "ready on" server.log || ! pgrep -f qwen_server.py >/dev/null; do sleep 10; done
fi
tail -3 server.log
curl -s -m 120 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | head -c 400; echo
echo SETUP_DONE shard=$SHARD
