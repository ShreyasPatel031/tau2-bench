set -x
# c8p: clone3 at temperature 1.0 with top_p 0.95 (trims the tail that produced a few invented ids).
# c7t: every clone rollout so far sampled the user at temperature 0 (run_tau2_gate default);
# the clone is a distribution model, so this run samples at 1.0 with nothing else changed.
# c7a: no training. Clone adapter + repeat guard keeping the lowest-overlap resample (4 tries)
# + dash-only surface edit, three Haiku trials (adapter named in phase3/c7_adapter, default clone3).
# c6b: clone2 overshot (shorter, fewer periods, more lowercase), so clone3 is retrained from the
# clone on 144 length-balanced pairs (phase3/c6_fix3/); c5-a evaluates it after the clone2 trials.
# c6 v2: the first pair build copied no rollouts (cp without -r), so it had 0 live pairs.
# c6: failure-harvest + real-prefix preference pairs, length-normalised DPO from the clone
# (AUDIT_RESPONSE_C5_MID.md); pairs and evaluation on c5-a, training on c6-t when it exists.
# c5: ledger (Gemini) + clone (Qwen LoRA) hybrid.
# c4 v3: clone with guards (resample repeats and stops while the agent is waiting).
# v2: c4-c trains a shorter tau2-format-only variant; arm tags carry the VM letter.
# Checkpoint 4: single-pass cloned user trained on the TAU-USI calibration half
# (permission: TAU_USI_PERMISSION.md), served with vLLM for evaluation.
# Checkpoint 3: compressive humanizer (padded LLM draft -> real turn), atomic guard.
# v12: second-pass guards anchored (the unanchored grep matched its own set -x trace).
# v11: the first humanizer rollout hit its 9000 s limit with 27 retail tasks left and
# the rollouts were queued on one GPU. When p3-e / p3-f finish their v10 work they
# pick this file up: e runs the Qwen ledger + humanizer rollout, f resumes the
# unfinished rollout and runs the 45-task gate.
# v10: the 4,000-context fair-RoBERTa generation is split over two extra GPUs
# (usersim-p3-e/f); p3-e also runs the Haiku-agent rollout. p3-c/p3-d keep the
# v9 queue they already started and do nothing if they see this file.
# v9: humanizer arms. Brain = base Qwen (adapter off) or Gemini slot ledger;
# voice = LoRA humanizer; facts guarded by the entity check.
# v5: same as v4 plus repair of interpreter / package files truncated by resets.
# v4: DPO collapsed reply length (unnormalized log-prob margin), so rollouts
# are run for the SFT arm only; one GPU tests the fast Gated-DeltaNet kernels
# and, if they work, trains the full 15,000-example SFT.
# Phase 3 on five machines (v3): rulers + fair RoBERTa and rollouts run on
# separate GPUs per arm, and a 2-GPU machine trains the full-size SFT.
# Phase 3 on two A100s (v2). After DPO round 1 the train-only detector found the
# model MORE detectable than after SFT (AUC 0.69 -> 0.83), so the SFT-only
# adapter is evaluated in full on the second GPU as its own arm.
# Phase 3 on two A100s. SFT is stopped at its last checkpoint (the loss had been
# flat at 1.56 from 1.4k to 3.2k rows), DPO rounds are 1.5 h each, and base-model
# evaluation runs on the second GPU while the first one trains.
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
MAIN=$G3/out_usersim-p3-gpu
cd /opt/p3
gsutil -q cp $G3/lora_train_v2.py lora_train.py; gsutil -q cp $G3/dpo_pairs.py $G3/qwen_server.py $G3/train_roberta_pairs.py . && gsutil -q -m cp "$G3/data/*.jsonl" data/
export HF_HOME=/opt/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True UV_FROZEN=1 PYTHONUNBUFFERED=1
PY=/usr/bin/python3
# A reset during the first model download can leave truncated files in the cache.
$PY - <<'PYCHK' || rm -rf /opt/hf/hub/models--Qwen--Qwen3.8-27B
import glob, json, sys
fs = glob.glob("/opt/hf/hub/models--Qwen--Qwen3.8-27B/snapshots/*/*.json")
for f in fs:
    json.load(open(f))
sys.exit(0)
PYCHK
find /opt/hf -name "*.incomplete" -delete 2>/dev/null
$PY -c "import regex, jinja2, transformers, peft, sklearn; regex.compile('a')" 2>/dev/null || $PY -m pip install -q --force-reinstall --no-deps regex jinja2 markupsafe tokenizers transformers peft 2>&1 | tail -1
$PY -c "import regex, transformers, peft; regex.compile('a'); print('python env ok')" 2>&1 | tail -1
A=/opt/p3/out/adapters; O=/opt/p3/out/eval; mkdir -p $A /opt/p3/out/dpo $O
F='\[|Error|Traceback|trainable'
lb() { grep --line-buffered -E "$F" | while read l; do echo "$l" | cut -c1-250; done; }
setup_repo() {
  # a VM reset during setup can leave a truncated interpreter or packages behind
  repo/.venv/bin/python -c "import tau2" 2>/dev/null || rm -rf repo/.venv /root/.local/share/uv/python /root/.cache/uv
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
fetch() { mkdir -p $A/$1 && gsutil -q -m cp "$MAIN/adapters/$1/*" $A/$1/ && ls $A/$1 | head -3; }
fairgen() { # tag adapter
  [ -f $O/fair_train_gen_$1.jsonl ] && return
  (tail -n +1001 data/dpo_r1.jsonl; sed -n '1001,3400p' data/dpo_r2.jsonl) | head -5000 > data/fair_train_ctx.jsonl
  $PY lora_train.py gen --data data/fair_train_ctx.jsonl --out $O/fair_train_gen_$1.jsonl --adapter $2 --temp 0.7 --bs 12 2>&1 | lb
}
rulers() { # tag adapter
  cd /opt/p3; serve $2; cd /opt/p3/repo/src
  $RG --ruler tauusi --tag p3$1 --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  $RG --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcd$1 --arms lora --user-llm-args "$LLM" 2>&1 | flt; sync
  echo P3_RULERS_DONE_$1; date -u
  pkill -f qwen_server.py; sleep 5; cd /opt/p3
}
rollouts() { # tag adapter
  cd /opt/p3; serve $2; cd /opt/p3/repo/src
  $GT --arms lora+$1 --tag p3_${1}_164 --domains airline retail --per-domain 500 --user-llm-args "$LLM" > /opt/p3/gate_$1.log 2>&1; grep -E "^\[gate\]" /opt/p3/gate_$1.log | cut -c1-300; grep -v "isn't mapped" /opt/p3/gate_$1.log | tail -6 | cut -c1-300; sync
  gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
  $GT --arms lora+${1}g --tag p3_${1}_gate --user-llm-args "$LLM" > /opt/p3/gate_${1}g.log 2>&1; grep -E "^\[gate\]" /opt/p3/gate_${1}g.log | cut -c1-300; grep -v "isn't mapped" /opt/p3/gate_${1}g.log | tail -4 | cut -c1-300; sync
  echo P3_ROLLOUTS_DONE_$1; date -u
  pkill -f qwen_server.py; sleep 5; cd /opt/p3
}
finish() { gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD; echo P3_VM_DONE $SHARD; date -u; }
fast_kernels() {
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q 2>&1 | tail -1; apt-get install -y -q python3-dev build-essential 2>&1 | tail -1
  $PY -m pip install -q triton flash-linear-attention 2>&1 | tail -1
  $PY -m pip install -q causal-conv1d 2>&1 | tail -2
  $PY -c "import fla; print('fla ok')" 2>&1 | tail -1; $PY -c "import causal_conv1d; print('causal_conv1d ok')" 2>&1 | tail -1
}
HUM=$G3/out_usersim-p3-d/adapters/humanizer
BRAIN='{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":220,"extra_body":{"adapter":false}}'
HCAL='{"humanizer_llm":"openai/qwen3.8-27b","humanizer_llm_args":{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":120}}'
GCAL='{"aux_llm_args":{"thinking_budget":0},"humanizer_llm":"openai/qwen3.8-27b","humanizer_llm_args":{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":120}}'
QLCAL='{"aux_llm_args":{"max_tokens":500},"humanizer_llm":"openai/qwen3.8-27b","humanizer_llm_args":{"api_base":"http://127.0.0.1:8000/v1","api_key":"x","max_tokens":120}}'
RGQ="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/qwen3.8-27b --workers 48"
RGG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm vbridge/gemini-2.5-flash --workers 48"
GTG="timeout 9000 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm vbridge/gemini-2.5-flash --budget-cap-usd 150 --max-concurrency 32"
gate() { # logname then run_tau2_gate args
  local n=$1; shift
  "$@" > /opt/p3/gate_$n.log 2>&1; grep -E "^\[gate\]" /opt/p3/gate_$n.log | cut -c1-300; grep -v "isn't mapped" /opt/p3/gate_$n.log | tail -3 | cut -c1-300; sync
  gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
}
get_humanizer() {
  until gsutil -q stat $HUM/DONE; do sleep 60; done
  mkdir -p $A/humanizer && gsutil -q -m cp "$HUM/*" $A/humanizer/ && ls $A/humanizer | head -4
}


VL='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
vllm_install() {
  /opt/vllm/bin/python -c "import torch, torchaudio, vllm" 2>/dev/null && return 0
  [ -x /opt/vllm/bin/python ] || uv venv /opt/vllm --python 3.12 2>&1 | tail -1
  uv pip install --python /opt/vllm/bin/python vllm "transformers>=5.8.0" --torch-backend auto 2>&1 | tail -1
  HF_HOME=/opt/hf /opt/vllm/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.8-27B-FP8')" 2>&1 | tail -1
}
serve_vllm() { # name=adapter_dir ...
  pkill -f qwen_server.py; pkill -f "vllm serve"; sleep 10
  CUDA_VISIBLE_DEVICES=0 HF_HOME=/opt/hf nohup /opt/vllm/bin/vllm serve Qwen/Qwen3.8-27B-FP8 --port 8001 --served-model-name base \
    --tensor-parallel-size 1 --max-model-len ${MAXLEN:-16384} --max-num-seqs 96 --gpu-memory-utilization 0.93 \
    --limit-mm-per-prompt '{"image":0,"video":0}' --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --enable-lora --max-lora-rank 16 --lora-modules "$@" > /opt/p3/vllm.log 2>&1 &
  local pid=$! t=0
  until grep -q "Application startup complete" /opt/p3/vllm.log; do
    sleep 20; t=$((t+20)); kill -0 $pid 2>/dev/null || { echo C4_VLLM_EXITED; tail -5 /opt/p3/vllm.log | cut -c1-250; return 1; }
    [ $t -gt 3000 ] && { echo C4_VLLM_TIMEOUT; return 1; }
  done
  echo "C4_VLLM_UP ${t}s"
}
case "$SHARD" in
  usersim-c5-a)
    grep -q '^C9C_DONE' /opt/p3/run.log && { finish; exit 0; }
    if grep -q '^C9B_DONE' /opt/p3/run.log; then
      # C9c: C9b's in-domain detector never left chance loss (761 pairs, 6 epochs) -> train harder so the test means something
      cd /opt/p3
      T="tauusi_floor=$O/test_tauusi_floor.jsonl tauusi_c9=$O/test_tauusi_c9.jsonl"
      for m in raw delex; do
        F=""; [ $m = delex ] && F="--delex"
        for sd in 0 1; do
          $PY train_roberta_pairs.py $F --epochs 20 --lr 3e-5 --bs 16 --seed $sd --train $O/train_c9b_sim.jsonl --test $T --out $O/roberta_c9c_${m}_s$sd.json 2>&1 | grep -E "^\[(train\] epoch (0|9|19)|test)|Error|Traceback" | cut -c1-200
        done
      done
      $PY train_roberta_pairs.py --delex --epochs 20 --lr 3e-5 --bs 16 --train $O/train_c9b_floor.jsonl --test tauusi_floor=$O/test_tauusi_floor.jsonl --out $O/roberta_c9c_floorctl.json 2>&1 | grep -E "^\[(train\] epoch (0|9|19)|test)|Error|Traceback" | cut -c1-200
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C9C_DONE; date -u
      finish; exit 0
    fi
    if grep -q '^C9_DONE' /opt/p3/run.log; then
      # C9b: in-domain stress test - train on TAU-USI calibration-half (tune) ruler pairs, test on held-out. Stays on the VM/GCS.
      cd /opt/p3; gsutil -q cp $G3/train_roberta_pairs.py .
      $PY - <<'PY'
import json
out = "/opt/p3/out/eval/"
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/tauusi_c8clone3p95/"
for name, src in (("c9b_sim", g + "pairs__clone3__lora.jsonl"), ("c9b_floor", g + "pairs__humanfloor.jsonl")):
    rows = [r for r in map(json.loads, open(src)) if r["split"] == "tune" and r["sim"].strip() != r["human"].strip()]
    with open(out + f"train_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print("C9b train", name, len(rows))
PY
      T="tauusi_floor=$O/test_tauusi_floor.jsonl tauusi_c9=$O/test_tauusi_c9.jsonl"
      for m in raw delex; do
        F=""; [ $m = delex ] && F="--delex"
        $PY train_roberta_pairs.py $F --epochs 6 --train $O/train_c9b_sim.jsonl --test $T --out $O/roberta_c9b_$m.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
        echo "C9B_$m $(cat $O/roberta_c9b_$m.json | tr -d '\n' | cut -c1-600)"
      done
      # floor control: same recipe trained on human-vs-human tune pairs, tested on held-out floor (must be ~0.50)
      $PY train_roberta_pairs.py --delex --epochs 6 --train $O/train_c9b_floor.jsonl --test tauusi_floor=$O/test_tauusi_floor.jsonl --out $O/roberta_c9b_floorctl.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
      echo "C9B_floorctl $(cat $O/roberta_c9b_floorctl.json | tr -d '\n' | cut -c1-400)"
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C9B_DONE; date -u
      finish; exit 0
    fi
    if grep -q '^C8P_DONE' /opt/p3/run.log; then
      # C9: delex + raw RoBERTa pair detector on clone3 @ T=1.0 top_p 0.95 (GPU only, no API spend)
      cd /opt/p3; gsutil -q cp $G3/vllm_gen.py $G3/train_roberta_pairs.py .
      (tail -n +1001 data/dpo_r1.jsonl; sed -n '1001,3400p' data/dpo_r2.jsonl) | head -5000 > data/fair_train_ctx.jsonl
      serve_vllm clone=$A/clone clone3=$A/clone_v3 || { finish; exit 1; }
      cd /opt/p3
      $PY vllm_gen.py --data data/fair_train_ctx.jsonl --out $O/fair_train_gen_c9.jsonl --model clone3 --temp 1.0 --top-p 0.95 2>&1 | tail -5 | cut -c1-200
      pkill -f "vllm serve"; sleep 20
      $PY - <<'PY'
import json
out = "/opt/p3/out/eval/"
n = 0
with open(out + "fair_train_pairs_c9.jsonl", "w") as f:
    for l in open(out + "fair_train_gen_c9.jsonl"):
        r = json.loads(l)
        if r.get("sim") and r.get("human") and r["sim"].strip() != r["human"].strip():
            f.write(json.dumps({"agent": r["agent"], "human": r["human"], "sim": r["sim"], "cluster": r["id"].rsplit("_u", 1)[0]}) + "\n"); n += 1
print("C9 fair train pairs", n)
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/tauusi_c8clone3p95/"
for name, src in (("tauusi_c9", g + "pairs__clone3__lora.jsonl"), ("tauusi_floor", g + "pairs__humanfloor.jsonl")):
    rows = [r for r in map(json.loads, open(src)) if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print("C9 test", name, len(rows))
PY
      T="tauusi_floor=$O/test_tauusi_floor.jsonl tauusi_c9=$O/test_tauusi_c9.jsonl"
      $PY train_roberta_pairs.py --train $O/fair_train_pairs_c9.jsonl --test $T --out $O/roberta6k_c9_raw.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
      $PY train_roberta_pairs.py --delex --train $O/fair_train_pairs_c9.jsonl --test $T --out $O/roberta6k_c9_delex.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
      echo "C9_RAW $(cat $O/roberta6k_c9_raw.json | tr -d '\n' | cut -c1-600)"; echo "C9_DELEX $(cat $O/roberta6k_c9_delex.json | tr -d '\n' | cut -c1-600)"
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C9_DONE; date -u
      finish; exit 0
    fi
    if grep -q '^C7T_DONE' /opt/p3/run.log; then
      serve_vllm clone=$A/clone clone3=$A/clone_v3 || { finish; exit 1; }
      cd /opt/p3/repo/src
      VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
      GTC="timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 10 --max-concurrency 32 --domains airline retail --per-domain 500"
      PIDS=""
      for t in 1 2 3; do
        ( gate c8pH$t $GTC --seed 30$t --arms lora+c8pHt$t --tag c8p_clone3_t1_p95_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
        PIDS="$PIDS $!"
      done
      uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone3 --workers 48 --ruler tauusi --tag c8clone3p95 --arms lora --user-llm-args "$VP" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      wait $PIDS
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      pkill -f "vllm serve"
      echo C8P_DONE; date -u
      finish; exit 0
    fi
    grep -q '^C7T_DONE' /opt/p3/run.log && { finish; exit 0; }
    if grep -q '^C6B_DONE' /opt/p3/run.log; then
      setup_repo
      AD=$(gsutil cat $G3/c7_adapter 2>/dev/null || echo clone3); echo "C7T adapter $AD"
      mkdir -p $A/clone_v3 && gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
      serve_vllm clone=$A/clone clone3=$A/clone_v3 || { finish; exit 1; }
      cd /opt/p3/repo/src
      VT='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
      GTC="timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/$AD --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 10 --max-concurrency 32 --domains airline retail --per-domain 500"
      PIDS=""
      for t in 1 2 3; do
        ( gate c7tH$t $GTC --seed 30$t --arms lora+c7tHt$t --tag c7t_${AD}_temp1_t$t --user-llm-args "$VT" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
        PIDS="$PIDS $!"
      done
      uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/$AD --workers 48 --ruler tauusi --tag c7${AD}t10 --arms lora --user-llm-args "$VT" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      wait $PIDS
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      pkill -f "vllm serve"
      echo C7T_DONE; date -u
      finish; exit 0
    fi
    if grep -q '^C6_DONE' /opt/p3/run.log; then
      t=0; until gsutil -q stat $G3/out_usersim-c6-u/adapters/clone_v3/DONE || [ $t -gt 10800 ]; do sleep 60; t=$((t+60)); done
      mkdir -p $A/clone_v3 && gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
      [ -f $A/clone_v3/DONE ] || { echo C6B_NO_ADAPTER; finish; exit 1; }
      serve_vllm clone=$A/clone clone3=$A/clone_v3 || { finish; exit 1; }
      cd /opt/p3/repo/src
      RGC="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone3 --workers 64"
      GTC="timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 10 --max-concurrency 32 --domains airline retail --per-domain 500"
      $RGC --ruler tauusi --tag c6clone3 --arms lora --user-llm-args "$VL" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      PIDS=""
      for t in 1 2 3; do
        ( gate c6bH$t $GTC --seed 30$t --arms lora+c6bHt$t --tag c6_clone3_haiku_t$t --user-llm-args "$VL" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
        PIDS="$PIDS $!"
      done
      wait $PIDS
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      pkill -f "vllm serve"
      echo C6B_DONE; date -u
      finish; exit 0
    fi
    setup_repo; vllm_install
    gsutil -q cp $G3/data/train_task_keys_tau2.json $G3/data/clone_mix_train.jsonl data/
    mkdir -p $A/clone /opt/p3/c4runs /opt/p3/out/fix2 && gsutil -q -m cp "$G3/out_usersim-c4-b/adapters/clone/*" $A/clone/
    gsutil -q -m cp -r "$G3/out_usersim-c4-b/eval/results/gate45/runs/gate_lora+c4Ht*" /opt/p3/c4runs/; ls /opt/p3/c4runs | head -3
    if [ ! -f /opt/p3/out/fix2/DONE ]; then
      pgrep -f "vllm serve" >/dev/null || serve_vllm clone=$A/clone || { finish; exit 1; }
      cd /opt/p3/repo/src
      uv run python -m experiments.user_fidelity.build_clone_fix_pairs --runs "/opt/p3/c4runs/gate_lora+c4Ht*" \
        --train-keys /opt/p3/data/train_task_keys_tau2.json --api-base http://127.0.0.1:8001/v1 --model clone \
        --out-dir /opt/p3/out/fix2 --max-live 300 --real-rows /opt/p3/data/clone_mix_train.jsonl --real-per-tell 70 2>&1 | grep -E "^\[fix\]|Traceback|Error" | cut -c1-600
      cd /opt/p3
      $PY - <<'PYR'
import json, random, re
rows = [json.loads(x) for x in open("/opt/p3/data/clone_mix_train.jsonl")]
push = re.compile(r"\?|\b(no|not|but|actually|still|only|instead|wait|sorry)\b", re.I)
out = []
for r in rows:
    if r["kind"] == "tauusi_clone":
        out.append(r)
        if push.search(r["target"]["content"]):
            out.append(r)
    elif r["kind"] in ("tauusi_stop", "stop") and random.Random(r["id"]).random() < 0.3:
        out.append(r)
random.Random(0).shuffle(out)
with open("/opt/p3/out/fix2/replay.jsonl", "w") as f:
    for r in out[:800]:
        f.write(json.dumps(r) + "\n")
print("[fix] replay rows", min(800, len(out)))
PYR
      [ -s /opt/p3/out/fix2/fix_pairs.jsonl ] && touch /opt/p3/out/fix2/DONE
      gsutil -q -m rsync -r /opt/p3/out/fix2 $G3/c6_fix2
    fi
    echo C6_PAIRS_DONE; date -u
    DPO="--data /opt/p3/out/fix2/fix_ctx.jsonl --pairs /opt/p3/out/fix2/fix_pairs.jsonl --adapter-in $A/clone --out $A/clone_v2 --norm --beta 0.5 --lr 2e-5 --replay /opt/p3/out/fix2/replay.jsonl --max-len 3072"
    if [ ! -f $A/clone_v2/DONE ]; then
      if gsutil -q stat $G3/c6_trainer; then
        t=0; until gsutil -q stat $G3/out_usersim-c6-t/adapters/clone_v2/DONE || [ $t -gt 18000 ] || ! gsutil -q stat $G3/c6_trainer; do sleep 60; t=$((t+60)); done
        gsutil -q stat $G3/out_usersim-c6-t/adapters/clone_v2/DONE && mkdir -p $A/clone_v2 && gsutil -q -m cp "$G3/out_usersim-c6-t/adapters/clone_v2/*" $A/clone_v2/
      fi
      if [ ! -f $A/clone_v2/DONE ]; then
        pkill -f "vllm serve"; sleep 10
        $PY lora_train.py dpo $DPO --limit 220 --max-hours 3 2>&1 | lb
        [ -f $A/clone_v2/adapter_config.json ] && touch $A/clone_v2/DONE
      fi
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    fi
    echo C6_TRAIN_DONE; date -u
    serve_vllm clone=$A/clone clone2=$A/clone_v2 || { finish; exit 1; }
    cd /opt/p3/repo/src
    RGC="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone2 --workers 64"
    GTC="timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone2 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 10 --max-concurrency 32 --domains airline retail --per-domain 500"
    $RGC --ruler tauusi --tag c6clone2 --arms lora --user-llm-args "$VL" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    PIDS=""
    for t in 1 2 3; do
      ( gate c6H$t $GTC --seed 30$t --arms lora+c6Ht$t --tag c6_clone2_haiku_t$t --user-llm-args "$VL" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
      PIDS="$PIDS $!"
    done
    wait $PIDS
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    pkill -f "vllm serve"
    echo C6_DONE; date -u
    finish ;;
  usersim-c6-t)
    grep -q '^C6T_DONE' /opt/p3/run.log && { finish; exit 0; }
    fast_kernels
    mkdir -p $A/clone /opt/p3/out/fix2 && gsutil -q -m cp "$G3/out_usersim-c4-b/adapters/clone/*" $A/clone/
    until gsutil -q stat $G3/c6_fix2/DONE; do sleep 30; done
    gsutil -q -m cp "$G3/c6_fix2/*" /opt/p3/out/fix2/
    $PY lora_train.py dpo --data /opt/p3/out/fix2/fix_ctx.jsonl --pairs /opt/p3/out/fix2/fix_pairs.jsonl --adapter-in $A/clone --out $A/clone_v2 --norm --beta 0.5 --lr 2e-5 --replay /opt/p3/out/fix2/replay.jsonl --max-len 3072 --max-hours 3 2>&1 | lb
    [ -f $A/clone_v2/adapter_config.json ] && touch $A/clone_v2/DONE
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo C6T_DONE; date -u
    finish ;;
  usersim-c6-u)
    grep -q '^C6U_DONE' /opt/p3/run.log && { finish; exit 0; }
    fast_kernels
    mkdir -p $A/clone /opt/p3/out/fix3 && gsutil -q -m cp "$G3/out_usersim-c4-b/adapters/clone/*" $A/clone/
    gsutil -q -m cp "$G3/c6_fix3/*" /opt/p3/out/fix3/
    $PY lora_train.py dpo --data /opt/p3/out/fix3/fix_ctx.jsonl --pairs /opt/p3/out/fix3/fix_pairs.jsonl --adapter-in $A/clone --out $A/clone_v3 --norm --beta 0.5 --lr 2e-5 --replay /opt/p3/out/fix3/replay.jsonl --max-len 3072 --max-hours 2 2>&1 | lb
    [ -f $A/clone_v3/adapter_config.json ] && touch $A/clone_v3/DONE
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo C6U_DONE; date -u
    finish ;;
  usersim-c10-a)
    # (telecom stages already done on the first c10 VM; skipped on a fresh VM)
    # C10: settled clone3 (T=1.0, top_p 0.95) on telecom (Haiku agent) and with a matched GPT-5.2 agent.
    cd /opt/p3; setup_repo; vllm_install
    mkdir -p $A/clone $A/clone_v3; [ -f $A/clone/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c4-b/adapters/clone/*" $A/clone/
    [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    if true && ! true; then
      # same-agent baseline for the telecom pass rate: stock Gemini user, Haiku agent, same 40 tasks (no GPU)
      cd /opt/p3/repo/src
      gate c10telbase timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm vbridge/gemini-2.5-flash --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 6 --max-concurrency 24 --domains telecom --per-domain 40 --seed 311 --arms stock+c10telH --tag c10_telecom_stock
      echo C10B_DONE; date -u
      cd /opt/p3
    fi
    NEED=0
    true || NEED=1
    set +x
    OAI=$(gcloud secrets versions access latest --secret usersim-openai-key 2>/dev/null)
    [ -n "$OAI" ] && echo C10_KEY_PRESENT || echo C10_KEY_ABSENT
    GO=$(gsutil cat $G3/c10_go 2>/dev/null | head -1)
    [ -n "$OAI" ] && ! grep -q '^C10P_DONE' /opt/p3/run.log && NEED=1
    [ -n "$OAI" ] && [ "$GO" = full ] && ! grep -q '^C10G_DONE' /opt/p3/run.log && NEED=1
    [ $NEED = 0 ] && { echo C10_NOTHING_TO_DO; finish; exit 0; }
    serve_vllm clone=$A/clone clone3=$A/clone_v3 || { finish; exit 1; }
    cd /opt/p3/repo/src
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    GD=experiments/user_fidelity/gpu
    if ! true; then
      gate c10tel timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 6 --max-concurrency 24 --domains telecom --per-domain 40 --seed 311 --arms lora+c10telH --tag c10_telecom --user-llm-args "$VP" --calibration '{"lookup_mask":false,"seed":1}'
      echo C10T_DONE; date -u
    fi
    AG='{"extra_body":{"prompt_cache_key":"tau2-usersim-c10","prompt_cache_retention":"24h"}}'
    GPT="uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm openai/gpt-5.2 --agent-llm-args $AG --budget-cap-usd 5 --max-concurrency 8 --domains airline retail --per-domain 500"
    if [ -n "$OAI" ] && ! grep -q '^C10P_DONE' /opt/p3/run.log; then
      OPENAI_API_KEY="$OAI" gate c10gpilot timeout 2400 $GPT --seed 321 --arms lora+c10gGt1 --tag c10_gpt52_pilot --task-keys-file $GD/gpt_pilot_keys.json --user-llm-args "$VP" --calibration '{"lookup_mask":false,"seed":1}'
      grep -i -m3 -E "error|invalid|unsupported" /opt/p3/gate_c10gpilot.log | cut -c1-300
      uv run python $GD/openai_cost.py "experiments/user_fidelity/results/gate45/runs/gate_lora+c10gGt1_*" 2>&1 | grep OPENAI_COST
      echo C10P_DONE; date -u
    fi
    if [ -n "$OAI" ] && [ "$GO" = full ] && ! grep -q '^C10G_DONE' /opt/p3/run.log; then
      CAP=$(gsutil cat $G3/c10_cap_usd 2>/dev/null | head -1); CAP=${CAP:-40}
      for t in 1 2 3; do
        OPENAI_API_KEY="$OAI" gate c10gG$t timeout 7200 $GPT --seed 32$t --arms lora+c10gGt$t --tag c10_gpt52_t$t --task-keys-file $GD/heldout_task_keys_tau2.json --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}"
        C=$(uv run python $GD/openai_cost.py "experiments/user_fidelity/results/gate45/runs/gate_lora+c10gGt*" 2>&1 | grep OPENAI_COST); echo "trial $t $C"
        U=$(echo "$C" | sed 's/.*"usd": \([0-9.]*\).*/\1/')
        awk -v u="$U" -v c="$CAP" 'BEGIN{exit !(u>c)}' && { echo "C10G_CAP_HIT $U > $CAP"; break; }
      done
      echo C10G_DONE; date -u
    fi
    set -x
    pkill -f "vllm serve"
    finish; exit 0
    ;;
  usersim-c11-a)
    # C11: one DPO round against over-disclosure, starting from clone3. Gate = ruler + 1 GPT-5.2 trial.
    grep -q '^C11_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install; fast_kernels
    gsutil -q cp $G3/data/train_task_keys_tau2.json $G3/data/clone_mix_train.jsonl data/
    mkdir -p $A/clone_v3 /opt/p3/out/fix4 /opt/p3/fix3
    [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    gsutil -q cp $G3/c6_fix3/replay.jsonl /opt/p3/fix3/
    if [ ! -f $A/clone_v4/DONE ]; then
      if [ ! -s /opt/p3/out/fix4/fix_pairs.jsonl ]; then
        serve_vllm clone3=$A/clone_v3 || { finish; exit 1; }
        cd /opt/p3/repo/src
        uv run python -m experiments.user_fidelity.build_disclosure_pairs --rows /opt/p3/data/clone_mix_train.jsonl \
          --train-keys /opt/p3/data/train_task_keys_tau2.json --api-base http://127.0.0.1:8001/v1 --model clone3 \
          --out-dir /opt/p3/out/fix4 2>&1 | grep -E "^\[disc\]|Traceback|Error" | cut -c1-900
        cd /opt/p3; pkill -f "vllm serve"; sleep 20
        gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      fi
      [ -s /opt/p3/out/fix4/fix_pairs.jsonl ] || { echo C11_NO_PAIRS; finish; exit 1; }
      cp /opt/p3/repo/src/experiments/user_fidelity/gpu/lora_train.py lora_train.py
      $PY lora_train.py dpo --data /opt/p3/out/fix4/fix_ctx.jsonl --pairs /opt/p3/out/fix4/fix_pairs.jsonl --adapter-in $A/clone_v3 --out $A/clone_v4 --norm --norm-min 10 --beta 0.5 --lr 2e-5 --replay /opt/p3/fix3/replay.jsonl --max-len 3072 --max-hours 2 2>&1 | lb
      [ -f $A/clone_v4/adapter_config.json ] && touch $A/clone_v4/DONE
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C11_TRAINED; date -u
    fi
    [ -f $A/clone_v4/DONE ] || { echo C11_NO_ADAPTER; finish; exit 1; }
    serve_vllm clone4=$A/clone_v4 || { finish; exit 1; }
    cd /opt/p3/repo/src
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    GD=experiments/user_fidelity/gpu
    uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone4 --workers 48 --ruler tauusi --tag c11clone4p95 --arms lora --user-llm-args "$VP" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo C11_RULER_DONE; date -u
    set +x
    OAI=$(gcloud secrets versions access latest --secret usersim-openai-key 2>/dev/null)
    AG='{"extra_body":{"prompt_cache_key":"tau2-usersim-c10","prompt_cache_retention":"24h"}}'
    if [ -n "$OAI" ]; then
      OPENAI_API_KEY="$OAI" gate c11gG1 timeout 7200 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone4 --agent-llm openai/gpt-5.2 --agent-llm-args $AG --budget-cap-usd 5 --max-concurrency 8 --domains airline retail --per-domain 500 --seed 321 --arms lora+c11gGt1 --tag c11_gpt52_t1 --task-keys-file $GD/heldout_task_keys_tau2.json --user-llm-args "$VP" --calibration '{"lookup_mask":false,"seed":1}'
      uv run python $GD/openai_cost.py "experiments/user_fidelity/results/gate45/runs/gate_lora+c11gGt*" 2>&1 | grep OPENAI_COST
    else echo C11_KEY_ABSENT; fi
    unset OAI; set -x
    pkill -f "vllm serve"
    echo C11_DONE; date -u
    finish; exit 0
    ;;
  usersim-c12-a)
    # C12: one DPO round for stop calibration, starting from clone3. Gate = ruler (stop hazard) + Haiku x3 held-out.
    grep -q '^C12_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install; fast_kernels
    gsutil -q cp $G3/data/train_task_keys_tau2.json $G3/data/clone_mix_train.jsonl data/
    mkdir -p $A/clone_v3 /opt/p3/out/fix5 /opt/p3/fix3
    [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    gsutil -q cp $G3/c6_fix3/replay.jsonl /opt/p3/fix3/
    if [ ! -f $A/clone_v5/DONE ]; then
      if [ ! -s /opt/p3/out/fix5/fix_pairs.jsonl ]; then
        serve_vllm clone3=$A/clone_v3 || { finish; exit 1; }
        cd /opt/p3/repo/src
        uv run python -m experiments.user_fidelity.build_stop_pairs --rows /opt/p3/data/clone_mix_train.jsonl \
          --train-keys /opt/p3/data/train_task_keys_tau2.json --api-base http://127.0.0.1:8001/v1 --model clone3 \
          --out-dir /opt/p3/out/fix5 2>&1 | grep -E "^\[stopfix\]|Traceback|Error" | cut -c1-900
        cd /opt/p3; pkill -f "vllm serve"; sleep 20
        gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      fi
      [ -s /opt/p3/out/fix5/fix_pairs.jsonl ] || { echo C12_NO_PAIRS; finish; exit 1; }
      cp /opt/p3/repo/src/experiments/user_fidelity/gpu/lora_train.py lora_train.py
      $PY lora_train.py dpo --data /opt/p3/out/fix5/fix_ctx.jsonl --pairs /opt/p3/out/fix5/fix_pairs.jsonl --adapter-in $A/clone_v3 --out $A/clone_v5 --norm --norm-min 10 --beta 0.5 --lr 2e-5 --replay /opt/p3/fix3/replay.jsonl --max-len 3072 --max-hours 2 2>&1 | lb
      [ -f $A/clone_v5/adapter_config.json ] && touch $A/clone_v5/DONE
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C12_TRAINED; date -u
    fi
    [ -f $A/clone_v5/DONE ] || { echo C12_NO_ADAPTER; finish; exit 1; }
    serve_vllm clone5=$A/clone_v5 || { finish; exit 1; }
    cd /opt/p3/repo/src
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    GD=experiments/user_fidelity/gpu
    uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone5 --workers 48 --ruler tauusi --tag c12clone5p95 --arms lora --user-llm-args "$VP" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo C12_RULER_DONE; date -u
    PIDS=""
    for t in 1 2 3; do
      ( gate c12H$t timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone5 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 6 --max-concurrency 32 --domains airline retail --per-domain 500 --task-keys-file $GD/heldout_task_keys_tau2.json --seed 34$t --arms lora+c12Ht$t --tag c12_haiku_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
      PIDS="$PIDS $!"
    done
    wait $PIDS
    pkill -f "vllm serve"
    echo C12_DONE; date -u
    finish; exit 0
    ;;
  usersim-zt-eval)
    # Held-out Haiku x3 for the zero-TAU-USI adapter (trained on usersim-zt1 by the audit agent).
    grep -q '^ZTE_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install
    t=0; until gsutil -q stat $G3/out_usersim-zt1/adapters/zero_tau_v1/DONE || [ $t -gt 21600 ]; do sleep 120; t=$((t+120)); done
    mkdir -p $A/zero_tau_v1 && gsutil -q -m cp "$G3/out_usersim-zt1/adapters/zero_tau_v1/*" $A/zero_tau_v1/
    [ -f $A/zero_tau_v1/adapter_config.json ] || { echo ZTE_NO_ADAPTER; finish; exit 1; }
    serve_vllm zt1=$A/zero_tau_v1 || { finish; exit 1; }
    cd /opt/p3/repo/src
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    GD=experiments/user_fidelity/gpu
    PIDS=""
    for t in 1 2 3; do
      ( gate zteH$t timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/zt1 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 10 --max-concurrency 32 --domains airline retail --per-domain 500 --task-keys-file $GD/heldout_task_keys_tau2.json --seed 33$t --arms lora+zteHt$t --tag zt1_haiku_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
      PIDS="$PIDS $!"
    done
    wait $PIDS
    pkill -f "vllm serve"
    echo ZTE_DONE; date -u
    finish; exit 0
    ;;
  usersim-c13-a)
    # C13: sampling sweep on frozen clone3 (no training). Does a lower temperature make outcomes more task-determined
    # without losing the style match? Ruler + held-out Haiku x3 per setting.
    grep -q '^C13_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install
    mkdir -p $A/clone_v3; [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    serve_vllm clone3=$A/clone_v3 || { finish; exit 1; }
    cd /opt/p3/repo/src
    GD=experiments/user_fidelity/gpu
    for cfg in "t70 0.7 0.9" "t85 0.85 0.9"; do
      set -- $cfg; N=$1; T=$2; P=$3
      grep -q "^C13_${N}_DONE" /opt/p3/run.log && continue
      VP="{\"api_base\":\"http://127.0.0.1:8001/v1\",\"api_key\":\"x\",\"max_tokens\":220,\"temperature\":$T,\"top_p\":$P,\"extra_body\":{\"chat_template_kwargs\":{\"enable_thinking\":false}}}"
      uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/clone3 --workers 48 --ruler tauusi --tag c13clone3$N --arms lora --user-llm-args "$VP" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync
      PIDS=""
      for t in 1 2 3; do
        ( gate c13${N}H$t timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm vbridge/claude-haiku-4-5@20251001 --budget-cap-usd 6 --max-concurrency 32 --domains airline retail --per-domain 500 --task-keys-file $GD/heldout_task_keys_tau2.json --seed 35$t --arms lora+c13${N}Ht$t --tag c13_${N}_haiku_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
        PIDS="$PIDS $!"
      done
      wait $PIDS
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo "C13_${N}_DONE"; date -u
    done
    pkill -f "vllm serve"
    echo C13_DONE; date -u
    finish; exit 0
    ;;
  usersim-c15-a)
    # C15: clone3 with the matched GPT-5.2 agent on the 37 unseen tasks not covered by C10 (owner go, 6 Dec).
    grep -q '^C15_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install
    mkdir -p $A/clone_v3; [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    serve_vllm clone3=$A/clone_v3 || { finish; exit 1; }
    cd /opt/p3/repo/src
    GD=experiments/user_fidelity/gpu
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    set +x
    OAI=$(gcloud secrets versions access latest --secret usersim-openai-key 2>/dev/null)
    AG='{"extra_body":{"prompt_cache_key":"tau2-usersim-c10","prompt_cache_retention":"24h"}}'
    if [ -n "$OAI" ]; then
      for t in 1 2 3; do
        ( OPENAI_API_KEY="$OAI" gate c15gG$t timeout 5400 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/clone3 --agent-llm openai/gpt-5.2 --agent-llm-args $AG --budget-cap-usd 5 --max-concurrency 8 --domains airline retail --per-domain 500 --seed 32$t --arms lora+c15gGt$t --tag c15_gpt52_t$t --task-keys-file $GD/heldout_task_keys_tau2_rest37.json --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
      done; wait
      uv run python $GD/openai_cost.py "experiments/user_fidelity/results/gate45/runs/gate_lora+c15gGt*" 2>&1 | grep OPENAI_COST
    else echo C15_KEY_ABSENT; fi
    unset OAI; set -x
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo C15_DONE; date -u
    finish; exit 0
    ;;
  usersim-c16-a)
    # C16: finish the C14 gate. Retail half of the 88 unseen tasks, clone6 vs clone3, local base agent (no API spend).
    grep -q '^C16_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3; setup_repo; vllm_install
    mkdir -p $A/clone_v3 $A/clone6
    [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    [ -f $A/clone6/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c14-4g/adapters/clone6/*" $A/clone6/
    MAXLEN=32768 serve_vllm clone3=$A/clone_v3 clone6=$A/clone6 || { finish; exit 1; }
    cd /opt/p3/repo/src
    GD=experiments/user_fidelity/gpu
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    AP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":1024,"temperature":0.0,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    for t in 1 2 3; do
      grep -q "^C16_T${t}_DONE" /opt/p3/run.log && continue
      for M in clone6 clone3; do
        ( gate c16${M}R$t timeout 10800 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/$M --agent-llm openai/base --agent-llm-args "$AP" --budget-cap-usd 1 --max-concurrency 16 --domains retail --per-domain 500 --task-keys-file $GD/heldout_task_keys_tau2_v2_retail.json --seed 36$t --arms lora+c16${M}Rt$t --tag c16_${M}_qwenagent_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
      done; wait
      echo C16_T${t}_DONE; date -u
      [ "$(gsutil cat $G3/c16_stop 2>/dev/null | head -1)" = stop ] && break
    done
    echo C16_DONE; date -u
    finish; exit 0
    ;;
  usersim-c14-a)
    # C14: SFT on the combined mix (non-TAU-USI scenario-conditioned rows + TAU-USI calibration half), then the
    # same 144-pair preference round as clone3. Tests whether broader scenario coverage lifts outcome alignment.
    grep -q '^C14_DONE' /opt/p3/run.log && { finish; exit 0; }
    cd /opt/p3
    t=0; until gsutil -q stat $G3/data/c14_mix_train.jsonl || [ $t -gt 7200 ]; do sleep 60; t=$((t+60)); done
    gsutil -q cp $G3/data/c14_mix_train.jsonl data/ || { echo C14_NO_DATA; finish; exit 1; }
    ( setup_repo; vllm_install ) > /opt/p3/c14_setup.log 2>&1 &
    PID_SETUP=$!
    fast_kernels
    mkdir -p /opt/p3/fix3 && gsutil -q -m cp "$G3/c6_fix3/*" /opt/p3/fix3/
    if [ ! -f $A/clone6s/DONE ]; then
      $PY lora_train.py sft --data data/c14_mix_train.jsonl --out $A/clone6s --token-weighted --max-tools 6 --max-len 4096 --max-hours 7 2>&1 | lb
      [ -f $A/clone6s/adapter_config.json ] && touch $A/clone6s/DONE
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C14_SFT_DONE; date -u
    fi
    [ -f $A/clone6s/DONE ] || { echo C14_SFT_FAILED; finish; exit 1; }
    if [ ! -f $A/clone6/DONE ]; then
      $PY lora_train.py dpo --data /opt/p3/fix3/fix_ctx.jsonl --pairs /opt/p3/fix3/fix_pairs.jsonl --adapter-in $A/clone6s --out $A/clone6 --norm --beta 0.5 --lr 2e-5 --replay /opt/p3/fix3/replay.jsonl --max-len 3072 --max-hours 2 2>&1 | lb
      [ -f $A/clone6/adapter_config.json ] && touch $A/clone6/DONE
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo C14_DPO_DONE; date -u
    fi
    wait $PID_SETUP
    # Owner rule (2026-12-06): Haiku and GPT only in final runs. Gates use the local base model as the agent (no API spend),
    # with clone3 run under the same agent as the baseline.
    mkdir -p $A/clone_v3; [ -f $A/clone_v3/adapter_config.json ] || gsutil -q -m cp "$G3/out_usersim-c6-u/adapters/clone_v3/*" $A/clone_v3/
    MODS="clone3=$A/clone_v3 clone6s=$A/clone6s"; [ -f $A/clone6/DONE ] && MODS="$MODS clone6=$A/clone6"
    MAXLEN=32768 serve_vllm $MODS || { finish; exit 1; }
    cd /opt/p3/repo/src
    VP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":220,"temperature":1.0,"top_p":0.95,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    AP='{"api_base":"http://127.0.0.1:8001/v1","api_key":"x","max_tokens":1024,"temperature":0.0,"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
    GD=experiments/user_fidelity/gpu
    for M in clone6 clone6s clone3; do
      [ -d $A/$M ] || [ $M = clone3 ] || continue
      [ $M = clone3 ] || [ -f $A/$M/DONE ] || continue
      [ $M = clone3 ] || { uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p3/ext --user-llm openai/$M --workers 48 --ruler tauusi --tag c14${M}p95 --arms lora --user-llm-args "$VP" --calibration '{"lookup_mask":false}' 2>&1 | flt; sync; }
      PIDS=""
      for t in 1 2 3; do
        ( gate c14${M}Q$t timeout 7200 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/$M --agent-llm openai/base --agent-llm-args "$AP" --budget-cap-usd 1 --max-concurrency 24 --domains airline retail --per-domain 500 --task-keys-file $GD/heldout_task_keys_tau2_v2.json --seed 36$t --arms lora+c14${M}Qt$t --tag c14_${M}_qwenagent_t$t --user-llm-args "$VP" --calibration "{\"lookup_mask\":false,\"seed\":$t}" ) &
        PIDS="$PIDS $!"
      done
      wait $PIDS
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
      echo "C14_${M}_EVAL_DONE"; date -u
    done
    pkill -f "vllm serve"
    echo C14_DONE; date -u
    finish; exit 0
    ;;
esac
# c10 full run: pilot 0.076 USD/sim, cache hit 0.84
