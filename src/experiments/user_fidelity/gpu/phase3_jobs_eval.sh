set -x
# Phase 3, Step 3.2: evaluate the single-pass Qwen LoRA-DPO user.
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
ADAPTER=${ADAPTER:-/opt/p3/out/adapters/dpo_r2}
cd /opt/p3
gsutil -q cp $G3/lora_train.py $G3/qwen_server.py $G3/train_roberta_pairs.py . && gsutil -q -m cp "$G3/data/*.jsonl" data/
gsutil -q cp $G3/repo.tgz . && mkdir -p repo && tar xzf repo.tgz -C repo
[ -d ext/tau_usi ] || (mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/)
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
export HF_HOME=/opt/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_FROZEN=1 PYTHONUNBUFFERED=1
PY=/usr/bin/python3
O=/opt/p3/out/eval; mkdir -p $O
date -u
# 1. Replies on 5,000 fresh ABCD-train contexts for the fair RoBERTa detector
pkill -f qwen_server.py; sleep 3
if [ ! -f $O/fair_train_gen.jsonl ]; then
  cat data/dpo_r2.jsonl data/dpo_r1.jsonl | head -5000 > data/fair_train_ctx.jsonl
  $PY lora_train.py gen --data data/fair_train_ctx.jsonl --out $O/fair_train_gen.jsonl --adapter $ADAPTER --temp 0.7 --bs 12 2>&1 | grep -E "\[|Error|Traceback" | cut -c1-200
fi
date -u
# 2. Server with the adapter; {"adapter": false} requests use the base model
nohup $PY qwen_server.py --port 8000 --adapter $ADAPTER --max-batch 12 --window-ms 250 > server.log 2>&1 &
sleep 30; until grep -q "ready on" server.log || ! pgrep -f "python3 qwen_server.py" >/dev/null; do sleep 10; done; tail -2 server.log | cut -c1-200
R=$(curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"q","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}')
echo "PROBE $R" | cut -c1-300
echo "$R" | grep -q '"choices"' || { echo P3_EVAL_SERVER_BROKEN; exit 1; }
cd /opt/p3/repo/src
RES=experiments/user_fidelity/results
sync() { mkdir -p $O/results; cp -r $RES/gate_rulers $RES/gate45 $O/results/ 2>/dev/null; }
LORA='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
BASE='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220,"extra_body":{"adapter":false}}'
RG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/qwen3.8-27b --workers 48"
flt() { grep --line-buffered -E "^\[(score|gen-only|gate|data)|Traceback" | grep --line-buffered -v "isn't mapped" | while read l; do echo "$(date -u +%H:%M:%S) $l" | cut -c1-420; done; }
# 3. Locked TAU-USI ruler and ABCD held-out ruler
$RG --ruler tauusi --tag p3 --arms lora --user-llm-args "$LORA" 2>&1 | flt; sync
$RG --ruler tauusi --tag p3base --arms stock --user-llm-args "$BASE" 2>&1 | flt; sync
$RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcd --arms lora --user-llm-args "$LORA" 2>&1 | flt; sync
$RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcdbase --arms stock --user-llm-args "$BASE" 2>&1 | flt; sync
echo P3_RULERS_DONE; date -u
# 4. Rollouts: 164 airline+retail tasks and the 45-task gate, Gemini 2.5 Flash agent
GT="timeout 9000 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/qwen3.8-27b --budget-cap-usd 150 --max-concurrency 32"
$GT --arms lora+p3 --tag p3_lora_164 --domains airline retail --per-domain 500 --user-llm-args "$LORA" 2>&1 | flt; sync
$GT --arms lora+p3g --tag p3_lora_gate --user-llm-args "$LORA" 2>&1 | flt; sync
$GT --arms stock+p3 --tag p3_base_164 --domains airline retail --per-domain 500 --user-llm-args "$BASE" 2>&1 | flt; sync
$GT --arms stock+p3g --tag p3_base_gate --user-llm-args "$BASE" 2>&1 | flt; sync
curl -s http://127.0.0.1:8000/ | cut -c1-120; echo
echo P3_ROLLOUTS_DONE; date -u
# 5. Fair RoBERTa: train on ABCD-train human vs LoRA-DPO, test zero-shot
pkill -f qwen_server.py; sleep 5
cd /opt/p3
$PY - <<'PY'
import json, glob
out = "/opt/p3/out/eval/"
with open(out + "fair_train_pairs.jsonl", "w") as f:
    n = 0
    for l in open(out + "fair_train_gen.jsonl"):
        r = json.loads(l)
        if r.get("sim") and r.get("human") and r["sim"].strip() != r["human"].strip():
            f.write(json.dumps({"agent": r["agent"], "human": r["human"], "sim": r["sim"], "cluster": r["id"].rsplit("_u", 1)[0]}) + "\n"); n += 1
print("fair train pairs", n)
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/"
for name, src in (("tauusi_lora", "tauusi_p3/pairs__qwen3.8-27b__lora.jsonl"), ("tauusi_floor", "tauusi_p3/pairs__humanfloor.jsonl"), ("tauusi_qwenstock", "tauusi_p3base/pairs__qwen3.8-27b__stock.jsonl"), ("abcd_lora", "ctxfile_p3abcd/pairs__qwen3.8-27b__lora.jsonl"), ("abcd_floor", "ctxfile_p3abcd/pairs__humanfloor.jsonl"), ("abcd_qwenstock", "ctxfile_p3abcdbase/pairs__qwen3.8-27b__stock.jsonl")):
    try:
        rows = [json.loads(l) for l in open(g + src)]
    except FileNotFoundError:
        print("missing", src); continue
    rows = [r for r in rows if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print(name, len(rows))
PY
T=""; for n in tauusi_floor tauusi_qwenstock tauusi_lora abcd_floor abcd_qwenstock abcd_lora; do [ -f $O/test_$n.jsonl ] && T="$T $n=$O/test_$n.jsonl"; done
$PY train_roberta_pairs.py --train $O/fair_train_pairs.jsonl --test $T --out $O/roberta6k_fair_lora.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
date -u
echo P3_EVAL_DONE
