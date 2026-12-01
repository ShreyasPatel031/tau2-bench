set -x
# Phase 3 on two A100s. SFT is stopped at its last checkpoint (the loss had been
# flat at 1.56 from 1.4k to 3.2k rows), DPO rounds are 1.5 h each, and base-model
# evaluation runs on the second GPU while the first one trains.
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
MAIN=$G3/out_usersim-p3-gpu
cd /opt/p3
gsutil -q cp $G3/lora_train.py $G3/dpo_pairs.py $G3/qwen_server.py $G3/train_roberta_pairs.py . && gsutil -q -m cp "$G3/data/*.jsonl" data/
export HF_HOME=/opt/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_FROZEN=1 PYTHONUNBUFFERED=1
PY=/usr/bin/python3
A=/opt/p3/out/adapters; O=/opt/p3/out/eval; mkdir -p $A /opt/p3/out/dpo $O
F='\[|Error|Traceback|trainable'
lb() { grep --line-buffered -E "$F" | while read l; do echo "$l" | cut -c1-250; done; }
setup_repo() {
  gsutil -q cp $G3/repo.tgz . && mkdir -p repo && tar xzf repo.tgz -C repo
  [ -d ext/tau_usi ] || (mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/)
  (cd repo && uv sync --extra dev --extra experiments 2>&1 | tail -1)
}
serve() { # optional adapter dir
  pkill -f qwen_server.py; sleep 5
  nohup $PY qwen_server.py --port 8000 ${1:+--adapter $1} --max-batch 12 --window-ms 250 > server.log 2>&1 &
  sleep 30; until grep -q "ready on" server.log || ! pgrep -f "python3 qwen_server.py" >/dev/null; do sleep 10; done; tail -2 server.log | cut -c1-200
  curl -s -m 300 http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"q","messages":[{"role":"user","content":"Reply with exactly: ok"}],"max_tokens":8,"temperature":0}' | grep -q '"choices"' || { echo P3_SERVER_BROKEN; exit 1; }
}
LLM='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220}'
RES=experiments/user_fidelity/results
sync() { mkdir -p $O/results; cp -r $RES/gate_rulers $RES/gate45 $O/results/ 2>/dev/null; }
flt() { grep --line-buffered -E "^\[(score|gen-only|gate|data)|Traceback" | grep --line-buffered -v "isn't mapped" | while read l; do echo "$(date -u +%H:%M:%S) $l" | cut -c1-420; done; }
RG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/qwen3.8-27b --workers 48"
GT="timeout 9000 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/qwen3.8-27b --budget-cap-usd 150 --max-concurrency 32"
date -u
if [ "$SHARD" = "usersim-p3-gpu" ]; then
  # ---- training GPU -------------------------------------------------------
  [ -f $A/sft/adapter_config.json ] && touch $A/sft/DONE
  [ -f $A/sft/DONE ] || { echo P3_NO_SFT_ADAPTER; exit 1; }
  cat $A/sft/state.json; echo; echo P3_SFT_DONE
  [ -f /opt/p3/out/dev_gen_sft.jsonl ] || $PY lora_train.py gen --data data/dev.jsonl --out /opt/p3/out/dev_gen_sft.jsonl --adapter $A/sft 2>&1 | lb
  round() { local n=$1 data=$2 ain=$3
    [ -f /opt/p3/out/dpo/cands_$n.jsonl.DONE ] || { $PY lora_train.py sample --data $data --out /opt/p3/out/dpo/cands_$n.jsonl --adapter $ain --limit 1000 --k 3 --temp 0.8 --max-hours 0.75 2>&1 | lb; touch /opt/p3/out/dpo/cands_$n.jsonl.DONE; }
    $PY dpo_pairs.py --cands /opt/p3/out/dpo/cands_$n.jsonl --out /opt/p3/out/dpo/pairs_$n.jsonl --roberta 2>&1 | grep -E "\[pairs\]|Error|Traceback" | cut -c1-600
    [ -f $A/dpo_$n/adapter_config.json ] || $PY lora_train.py dpo --data $data --pairs /opt/p3/out/dpo/pairs_$n.jsonl --adapter-in $ain --out $A/dpo_$n --max-hours 1.5 2>&1 | lb
    gsutil -q -m rsync -r /opt/p3/out $MAIN
    echo P3_DPO_${n}_DONE; date -u; }
  round r1 data/dpo_r1.jsonl $A/sft
  round r2 data/dpo_r2.jsonl $A/dpo_r1
  [ -f $A/dpo_r2/adapter_config.json ] || { echo P3_NO_FINAL_ADAPTER; exit 1; }
  touch $A/dpo_r2/DONE; gsutil -q -m rsync -r /opt/p3/out $MAIN
  echo P3_TRAIN_DONE; date -u
  # fair-detector replies, rulers, fair RoBERTa (rollouts run on the other GPU)
  if [ ! -f $O/fair_train_gen.jsonl ]; then
    cat data/dpo_r2.jsonl data/dpo_r1.jsonl | tail -5000 > data/fair_train_ctx.jsonl
    $PY lora_train.py gen --data data/fair_train_ctx.jsonl --out $O/fair_train_gen.jsonl --adapter $A/dpo_r2 --temp 0.7 --bs 12 2>&1 | lb
  fi
  setup_repo; serve $A/dpo_r2
  cd /opt/p3/repo/src
  $RG --ruler tauusi --tag p3 --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  $RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcd --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  echo P3_RULERS_DONE; date -u
  pkill -f qwen_server.py; sleep 5; cd /opt/p3
  # base-model ABCD pairs come from the other GPU
  mkdir -p /opt/p3/base && gsutil -q -m cp "$G3/out_usersim-p3-b/eval/results/gate_rulers/generations/ctxfile_p3abcdbase/pairs__*" /opt/p3/base/ 2>/dev/null
  $PY - <<'PY'
import json
out = "/opt/p3/out/eval/"
n = 0
with open(out + "fair_train_pairs.jsonl", "w") as f:
    for l in open(out + "fair_train_gen.jsonl"):
        r = json.loads(l)
        if r.get("sim") and r.get("human") and r["sim"].strip() != r["human"].strip():
            f.write(json.dumps({"agent": r["agent"], "human": r["human"], "sim": r["sim"], "cluster": r["id"].rsplit("_u", 1)[0]}) + "\n"); n += 1
print("fair train pairs", n)
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/"
for name, src in (("tauusi_lora", g + "tauusi_p3/pairs__qwen3.8-27b__lora.jsonl"), ("tauusi_floor", g + "tauusi_p3/pairs__humanfloor.jsonl"), ("abcd_lora", g + "ctxfile_p3abcd/pairs__qwen3.8-27b__lora.jsonl"), ("abcd_floor", g + "ctxfile_p3abcd/pairs__humanfloor.jsonl"), ("abcd_qwenstock", "/opt/p3/base/pairs__qwen3.8-27b__stock.jsonl")):
    try:
        rows = [json.loads(l) for l in open(src)]
    except FileNotFoundError:
        print("missing", src); continue
    rows = [r for r in rows if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print(name, len(rows))
PY
  T=""; for n in tauusi_floor tauusi_lora abcd_floor abcd_qwenstock abcd_lora; do [ -f $O/test_$n.jsonl ] && T="$T $n=$O/test_$n.jsonl"; done
  $PY train_roberta_pairs.py --train $O/fair_train_pairs.jsonl --test $T --out $O/roberta6k_fair_lora.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
  gsutil -q -m rsync -r /opt/p3/out $MAIN
  echo P3_MAIN_DONE; date -u
else
  # ---- second GPU: base model now, fine-tuned rollouts when the adapter lands
  setup_repo; serve
  cd /opt/p3/repo/src
  $RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcdbase --arms stock --user-llm-args "$LLM" 2>&1 | flt; sync
  $GT --arms stock+p3 --tag p3_base_164 --domains airline retail --per-domain 500 --user-llm-args "$LLM" 2>&1 | flt; sync
  $GT --arms stock+p3g --tag p3_base_gate --user-llm-args "$LLM" 2>&1 | flt; sync
  echo P3_BASE_DONE; date -u
  until gsutil -q stat $MAIN/adapters/dpo_r2/DONE; do sleep 60; done
  mkdir -p $A/dpo_r2 && gsutil -q -m cp "$MAIN/adapters/dpo_r2/*" $A/dpo_r2/
  cd /opt/p3; serve $A/dpo_r2; cd /opt/p3/repo/src
  $GT --arms lora+p3 --tag p3_lora_164 --domains airline retail --per-domain 500 --user-llm-args "$LLM" 2>&1 | flt; sync
  $GT --arms lora+p3g --tag p3_lora_gate --user-llm-args "$LLM" 2>&1 | flt; sync
  gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
  echo P3_B_DONE; date -u
fi
