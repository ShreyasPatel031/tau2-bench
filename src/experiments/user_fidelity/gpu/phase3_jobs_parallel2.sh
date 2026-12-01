set -x
# Phase 3 on two A100s (v2). After DPO round 1 the train-only detector found the
# model MORE detectable than after SFT (AUC 0.69 -> 0.83), so the SFT-only
# adapter is evaluated in full on the second GPU as its own arm.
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
fair_roberta() { # tag adapter rulertag abcdtag
  local tag=$1 ad=$2 rt=$3 at=$4
  cd /opt/p3
  $PY - "$tag" "$rt" "$at" <<'PY'
import json, sys
tag, rt, at = sys.argv[1:4]
out = "/opt/p3/out/eval/"
n = 0
with open(out + f"fair_train_pairs_{tag}.jsonl", "w") as f:
    for l in open(out + f"fair_train_gen_{tag}.jsonl"):
        r = json.loads(l)
        if r.get("sim") and r.get("human") and r["sim"].strip() != r["human"].strip():
            f.write(json.dumps({"agent": r["agent"], "human": r["human"], "sim": r["sim"], "cluster": r["id"].rsplit("_u", 1)[0]}) + "\n"); n += 1
print("fair train pairs", tag, n)
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/"
for name, src in ((f"tauusi_{tag}", g + f"tauusi_{rt}/pairs__qwen3.8-27b__lora.jsonl"), ("tauusi_floor", g + f"tauusi_{rt}/pairs__humanfloor.jsonl"), (f"abcd_{tag}", g + f"ctxfile_{at}/pairs__qwen3.8-27b__lora.jsonl"), ("abcd_floor", g + f"ctxfile_{at}/pairs__humanfloor.jsonl")):
    try:
        rows = [json.loads(l) for l in open(src)]
    except FileNotFoundError:
        print("missing", src); continue
    rows = [r for r in rows if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print(name, len(rows))
PY
  T=""; for n in tauusi_floor tauusi_$tag abcd_floor abcd_$tag; do [ -f $O/test_$n.jsonl ] && T="$T $n=$O/test_$n.jsonl"; done
  $PY train_roberta_pairs.py --train $O/fair_train_pairs_$tag.jsonl --test $T --out $O/roberta6k_fair_$tag.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
}
evaluate() { # tag adapter : fair-detector replies, rulers, rollouts, fair RoBERTa
  local tag=$1 ad=$2
  cd /opt/p3; pkill -f qwen_server.py; sleep 5
  if [ ! -f $O/fair_train_gen_$tag.jsonl ]; then
    # contexts no training stage used: DPO rounds took the first <=1000 rows of each file
    (tail -n +1001 data/dpo_r1.jsonl; sed -n '1001,3400p' data/dpo_r2.jsonl) | head -5000 > data/fair_train_ctx.jsonl
    $PY lora_train.py gen --data data/fair_train_ctx.jsonl --out $O/fair_train_gen_$tag.jsonl --adapter $ad --temp 0.7 --bs 12 2>&1 | lb
  fi
  serve $ad; cd /opt/p3/repo/src
  $RG --ruler tauusi --tag p3$tag --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  $RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcd$tag --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  echo P3_RULERS_DONE_$tag; date -u
  $GT --arms lora+$tag --tag p3_${tag}_164 --domains airline retail --per-domain 500 --user-llm-args "$LLM" 2>&1 | flt; sync
  $GT --arms lora+${tag}g --tag p3_${tag}_gate --user-llm-args "$LLM" 2>&1 | flt; sync
  echo P3_ROLLOUTS_DONE_$tag; date -u
  pkill -f qwen_server.py; sleep 5
  fair_roberta $tag $ad p3$tag p3abcd$tag
  gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
  echo P3_EVAL_DONE_$tag; date -u
}
if [ "$SHARD" = "usersim-p3-gpu" ]; then
  [ -f $O/roberta6k_fair_dpo.json ] && { echo P3_MAIN_ALREADY_DONE; exit 0; }
  [ -f $A/sft/adapter_config.json ] && touch $A/sft/DONE
  round() { local n=$1 data=$2 ain=$3
    [ -f /opt/p3/out/dpo/cands_$n.jsonl.DONE ] || { $PY lora_train.py sample --data $data --out /opt/p3/out/dpo/cands_$n.jsonl --adapter $ain --limit 1000 --k 3 --temp 0.8 --max-hours 0.75 2>&1 | lb; touch /opt/p3/out/dpo/cands_$n.jsonl.DONE; }
    [ -f /opt/p3/out/dpo/pairs_$n.jsonl ] || $PY dpo_pairs.py --cands /opt/p3/out/dpo/cands_$n.jsonl --out /opt/p3/out/dpo/pairs_$n.jsonl --roberta 2>&1 | grep -E "\[pairs\]|Error|Traceback" | cut -c1-600
    [ -f $A/dpo_$n/adapter_config.json ] || $PY lora_train.py dpo --data $data --pairs /opt/p3/out/dpo/pairs_$n.jsonl --adapter-in $ain --out $A/dpo_$n --max-hours 1.5 2>&1 | lb
    gsutil -q -m rsync -r /opt/p3/out $MAIN
    echo P3_DPO_${n}_DONE; date -u; }
  round r1 data/dpo_r1.jsonl $A/sft
  round r2 data/dpo_r2.jsonl $A/dpo_r1
  [ -f $A/dpo_r2/adapter_config.json ] || { echo P3_NO_FINAL_ADAPTER; exit 1; }
  # how detectable is the final model on fresh train contexts (same measure as the rounds)
  tail -600 data/dpo_r2.jsonl > data/final_ctx.jsonl  # unused by any stage
  [ -f /opt/p3/out/dpo/cands_final.jsonl ] || $PY lora_train.py sample --data data/final_ctx.jsonl --out /opt/p3/out/dpo/cands_final.jsonl --adapter $A/dpo_r2 --k 3 --temp 0.8 --max-hours 0.35 2>&1 | lb
  $PY dpo_pairs.py --cands /opt/p3/out/dpo/cands_final.jsonl --out /opt/p3/out/dpo/pairs_final.jsonl --roberta 2>&1 | grep -E "\[pairs\]|Error|Traceback" | cut -c1-600
  echo P3_TRAIN_DONE; date -u
  setup_repo
  evaluate dpo $A/dpo_r2
  echo P3_MAIN_DONE; date -u
else
  [ -f $O/roberta6k_fair_sft.json ] && { echo P3_B_ALREADY_DONE; exit 0; }
  setup_repo
  mkdir -p $A/sft && gsutil -q -m cp "$MAIN/adapters/sft/*" $A/sft/
  ls -la $A/sft | head -5
  evaluate sft $A/sft
  echo P3_B_DONE; date -u
fi
