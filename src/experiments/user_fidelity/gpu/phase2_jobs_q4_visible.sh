set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
SHARD=${SHARD:-0}
cd /opt/p2
gsutil -q cp $G/repo.tgz . && tar xzf repo.tgz -C repo
curl -s -m 5 http://127.0.0.1:8000/ || { cp repo/src/experiments/user_fidelity/gpu/qwen_server.py .; nohup /usr/bin/python3 qwen_server.py --port 8000 --vectors out/vectors.pt --layer 16 --max-batch 12 > server.log 2>&1 & until grep -q "ready on" server.log; do sleep 10; done; }
echo; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
# speed probe: one long generation, then 12 concurrent short ones
/usr/bin/python3 - <<'PY'
import json,time,urllib.request,concurrent.futures as cf
def call(mt,msg):
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",data=json.dumps({"model":"q","messages":[{"role":"user","content":msg}],"max_tokens":mt,"temperature":0}).encode(),headers={"Content-Type":"application/json"}),timeout=900))
    return time.time()-t, r["usage"]["completion_tokens"]
d,n=call(600,"Write a 400 word story about a lost suitcase."); print(f"PROBE single: {n} tok in {d:.1f}s = {n/d:.1f} tok/s",flush=True)
t=time.time()
with cf.ThreadPoolExecutor(12) as p: rs=list(p.map(lambda i: call(60,f"Reply with a one sentence complaint about flight {i}."),range(12)))
print(f"PROBE batch12: {sum(r[1] for r in rs)} tok in {time.time()-t:.1f}s",flush=True)
PY
cd /opt/p2/repo/src
ls -l experiments/user_fidelity/results/gate_rulers/generations/tauusi/ ; wc -l experiments/user_fidelity/results/gate_rulers/generations/tauusi/*
QARGS='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
QCAL='{"aux_llm_args":{"max_tokens":500}}'
date -u
UV_FROZEN=1 PYTHONUNBUFFERED=1 uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler tauusi --user-llm openai/qwen3.8-27b --user-llm-args "$QARGS" --workers 12 --gen-only --no-behavior --shard $SHARD/4 --arms full --calibration "$QCAL" 2>&1 | grep --line-buffered -E "^\[|Traceback" | while read l; do echo "$(date -u +%H:%M:%S) $l"; done
mkdir -p /opt/p2/out/gen4 && cp -r experiments/user_fidelity/results/gate_rulers/generations/tauusi /opt/p2/out/gen4/
curl -s http://127.0.0.1:8000/; echo
echo Q4_DONE shard=$SHARD
