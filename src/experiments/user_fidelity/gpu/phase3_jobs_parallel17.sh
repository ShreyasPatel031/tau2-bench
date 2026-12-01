set -x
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
GD=$G3/out_usersim-p3-d/eval/results/gate_rulers/generations
fair_shard() { # k
  $RGQ --ruler ctxfile --ctx-file /opt/p3/data/fair_train_ctx_abcd.jsonl --tag p3fairhum --arms humanize --gen-only --no-behavior --shard $1/2 --user-llm-args "$BRAIN" --calibration "$HCAL" 2>&1 | flt; sync
  gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD; echo ok | gsutil -q cp - $G3/out_$SHARD/FAIR_SHARD_DONE
}
case "$SHARD" in
  usersim-p3-e)
    grep -q '^P3_E2_DONE' /opt/p3/run.log && { finish; exit 0; }
    if true; then  # v13: first pass is finished (its `wait` also waited on the server and hung)
      fast_kernels; cd /opt/p3; serve $A/humanizer; cd /opt/p3/repo/src
      GT="timeout 14000 uv run python -m experiments.user_fidelity.run_tau2_gate --user-llm openai/qwen3.8-27b --budget-cap-usd 150 --max-concurrency 32"
      gate qledhum164 $GT --arms full+qledhum --tag p3_qledhum_164 --domains airline retail --per-domain 500 --user-llm-args "$BRAIN" --calibration "$QLCAL"
      echo P3_E2_DONE; date -u; finish; exit 0
    fi
    fast_kernels; setup_repo; get_humanizer; cd /opt/p3; serve $A/humanizer; cd /opt/p3/repo/src
    # Gemini ledger + humanizer against Claude Haiku 4.5 (pass rate near the
    # humans' GPT-5.2 agent) runs beside the generation: it only needs the humanizer
    ( gate gemhum_haiku $GTG --agent-llm vbridge/claude-haiku-4-5@20251001 --arms full+gemhumH --tag p3_gemhum_haiku_164 --domains airline retail --per-domain 500 --calibration "$GCAL" ) &
    fair_shard 0
    wait; echo P3_E_DONE; date -u
    finish ;;
  usersim-p3-f)
    grep -q '^P3_F2_DONE' /opt/p3/run.log && { finish; exit 0; }
    if grep -q '^P3_F_DONE' /opt/p3/run.log; then
      serve $A/humanizer; cd /opt/p3/repo/src
      mkdir -p $RES/gate45/runs; gsutil -q -m cp -r "$G3/out_usersim-p3-c/eval/results/gate45/runs/gate_humanize+hum_*" $RES/gate45/runs/; ls $RES/gate45/runs
      gate hum164 $GT --arms humanize+hum --tag p3_hum_164 --domains airline retail --per-domain 500 --user-llm-args "$BRAIN" --calibration "$HCAL"
      echo P3_F2_DONE; date -u; finish; exit 0
    fi
    fast_kernels; setup_repo; get_humanizer; cd /opt/p3; serve $A/humanizer; cd /opt/p3/repo/src
    fair_shard 1
    pkill -f qwen_server.py; sleep 5; cd /opt/p3
    until gsutil -q stat $G3/out_usersim-p3-e/FAIR_SHARD_DONE; do sleep 60; done
    until gsutil -q stat "$GD/tauusi_p3gemhum/pairs__humanfloor.jsonl"; do sleep 60; done
    g=/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations
    gsutil -q -m cp "$G3/out_usersim-p3-e/eval/results/gate_rulers/generations/ctxfile_p3fairhum/*" $g/ctxfile_p3fairhum/
    for t in tauusi_p3hum ctxfile_p3abcdhum tauusi_p3gemhum; do mkdir -p $g/$t; gsutil -q -m cp "$GD/$t/pairs__*" $g/$t/; done
    ls $g/ctxfile_p3fairhum $g/tauusi_p3gemhum
    $PY - <<'PY'
import glob, json
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/"
out = "/opt/p3/out/eval/"
ctx = {json.loads(l)["id"]: json.loads(l) for l in open("/opt/p3/data/fair_train_ctx_abcd.jsonl")}
n = 0
with open(out + "fair_train_pairs_hum.jsonl", "w") as f:
    for p in glob.glob(g + "ctxfile_p3fairhum/qwen3.8-27b__humanize*.jsonl"):
        for l in open(p):
            r = json.loads(l); c = ctx.get(r.get("id"))
            if c and r.get("text") and r["text"].strip() != c["human"].strip():
                f.write(json.dumps({"agent": c["agent"], "human": c["human"], "sim": r["text"], "cluster": c["conv_id"]}) + "\n"); n += 1
print("fair train pairs hum", n)
for name, src in (("tauusi_hum", "tauusi_p3hum/pairs__qwen3.8-27b__humanize.jsonl"), ("tauusi_floor", "tauusi_p3hum/pairs__humanfloor.jsonl"), ("abcd_hum", "ctxfile_p3abcdhum/pairs__qwen3.8-27b__humanize.jsonl"), ("abcd_floor", "ctxfile_p3abcdhum/pairs__humanfloor.jsonl"), ("tauusi_gemhum", "tauusi_p3gemhum/pairs__gemini-2.5-flash__full.jsonl")):
    try:
        rows = [json.loads(l) for l in open(g + src)]
    except FileNotFoundError:
        print("missing", src); continue
    rows = [r for r in rows if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print(name, len(rows))
PY
    T=""; for n in tauusi_floor tauusi_hum tauusi_gemhum abcd_floor abcd_hum; do [ -f $O/test_$n.jsonl ] && T="$T $n=$O/test_$n.jsonl"; done
    $PY train_roberta_pairs.py --train $O/fair_train_pairs_hum.jsonl --test $T --out $O/roberta6k_fair_hum.json 2>&1 | grep -E "^\[|Error|Traceback|fair train|missing" | cut -c1-200
    echo P3_F_DONE; date -u
    finish ;;
  usersim-p3-d)
    grep -q P3_HUMANIZER_DONE /opt/p3/run.log && { echo P3_D_ALREADY_RAN; finish; exit 0; }
    if [ -f $O/roberta6k_fair_hum.json ]; then
      # rulers and fair RoBERTa are done; only the Haiku-agent rollout may be missing
      if ! ls /opt/p3/repo/src/experiments/user_fidelity/results/gate45/ 2>/dev/null | grep -q p3_gemhum_haiku; then
        setup_repo; serve $A/humanizer; cd /opt/p3/repo/src
        gate gemhum_haiku $GTG --agent-llm vbridge/claude-haiku-4-5@20251001 --arms full+gemhumH --tag p3_gemhum_haiku_164 --domains airline retail --per-domain 500 --calibration "$GCAL"
        cd /opt/p3
      fi
      finish; exit 0
    fi
    fast_kernels
    if [ ! -f $A/humanizer/DONE ]; then
      until gsutil -q stat $G3/data/humanizer_train.jsonl; do sleep 30; done
      gsutil -q cp $G3/data/humanizer_train.jsonl $G3/data/humanizer_dev.jsonl data/
      # real batches (starts at 8, halves on out-of-memory): at ~150 tokens per example the per-step overhead dominates
      rm -rf $A/humanizer
      $PY lora_train.py sft --data data/humanizer_train.jsonl --out $A/humanizer --bs 8 --max-len 512 --max-hours 3 2>&1 | lb
      [ -f $A/humanizer/adapter_config.json ] && touch $A/humanizer/DONE
      $PY lora_train.py gen --data data/humanizer_dev.jsonl --out /opt/p3/out/humanizer_dev_gen.jsonl --adapter $A/humanizer --temp 0.7 2>&1 | lb
      gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    fi
    echo P3_HUMANIZER_DONE; date -u
    # rulers for both humanizer arms, then the fair RoBERTa for the Qwen arm
    setup_repo; serve $A/humanizer; cd /opt/p3/repo/src
    $RGQ --ruler tauusi --tag p3hum --arms humanize --user-llm-args "$BRAIN" --calibration "$HCAL" 2>&1 | flt; sync
    $RGQ --ruler ctxfile --ctx-file /opt/p3/data/abcd_heldout_ctx.jsonl --tag p3abcdhum --arms humanize --user-llm-args "$BRAIN" --calibration "$HCAL" 2>&1 | flt; sync
    $RGG --ruler tauusi --tag p3gemhum --arms full --calibration "$GCAL" 2>&1 | flt; sync
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    echo P3_RULERS_DONE_hum; date -u
    $RGQ --ruler ctxfile --ctx-file /opt/p3/data/fair_train_ctx_abcd.jsonl --tag p3fairhum --arms humanize --gen-only --no-behavior --user-llm-args "$BRAIN" --calibration "$HCAL" 2>&1 | flt; sync
    pkill -f qwen_server.py; sleep 5; cd /opt/p3
    $PY - <<'PY'
import glob, json
g = "/opt/p3/repo/src/experiments/user_fidelity/results/gate_rulers/generations/"
out = "/opt/p3/out/eval/"
ctx = {json.loads(l)["id"]: json.loads(l) for l in open("/opt/p3/data/fair_train_ctx_abcd.jsonl")}
n = 0
with open(out + "fair_train_pairs_hum.jsonl", "w") as f:
    for p in glob.glob(g + "ctxfile_p3fairhum/qwen3.8-27b__humanize*.jsonl"):
        for l in open(p):
            r = json.loads(l); c = ctx.get(r.get("id"))
            if c and r.get("text") and r["text"].strip() != c["human"].strip():
                f.write(json.dumps({"agent": c["agent"], "human": c["human"], "sim": r["text"], "cluster": c["conv_id"]}) + "\n"); n += 1
print("fair train pairs hum", n)
for name, src in (("tauusi_hum", "tauusi_p3hum/pairs__qwen3.8-27b__humanize.jsonl"), ("tauusi_floor", "tauusi_p3hum/pairs__humanfloor.jsonl"), ("abcd_hum", "ctxfile_p3abcdhum/pairs__qwen3.8-27b__humanize.jsonl"), ("abcd_floor", "ctxfile_p3abcdhum/pairs__humanfloor.jsonl"), ("tauusi_gemhum", "tauusi_p3gemhum/pairs__gemini-2.5-flash__full.jsonl")):
    try:
        rows = [json.loads(l) for l in open(g + src)]
    except FileNotFoundError:
        print("missing", src); continue
    rows = [r for r in rows if r["split"] == "heldout"]
    with open(out + f"test_{name}.jsonl", "w") as f:
        for r in rows: f.write(json.dumps({k: r[k] for k in ("agent", "human", "sim", "cluster")}) + "\n")
    print(name, len(rows))
PY
    T=""; for n in tauusi_floor tauusi_hum tauusi_gemhum abcd_floor abcd_hum; do [ -f $O/test_$n.jsonl ] && T="$T $n=$O/test_$n.jsonl"; done
    $PY train_roberta_pairs.py --train $O/fair_train_pairs_hum.jsonl --test $T --out $O/roberta6k_fair_hum.json 2>&1 | grep -E "^\[|Error|Traceback" | cut -c1-200
    gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
    # Gemini ledger + humanizer against an agent whose pass rate is near the
    # humans' GPT-5.2 agent (Claude Haiku 4.5), for the calibration term of USI
    serve $A/humanizer; cd /opt/p3/repo/src
    gate gemhum_haiku $GTG --agent-llm vbridge/claude-haiku-4-5@20251001 --arms full+gemhumH --tag p3_gemhum_haiku_164 --domains airline retail --per-domain 500 --calibration "$GCAL"
    cd /opt/p3
    finish ;;
  usersim-p3-c)
    [ -f /opt/p3/gate_hum164.log ] && { echo P3_C_ALREADY_RAN; finish; exit 0; }
    fast_kernels
    # humanizer rollouts only (the SFT-only rollouts are finished and committed)
    setup_repo
    get_humanizer; cd /opt/p3; serve $A/humanizer; cd /opt/p3/repo/src
    gate hum164 $GT --arms humanize+hum --tag p3_hum_164 --domains airline retail --per-domain 500 --user-llm-args "$BRAIN" --calibration "$HCAL"
    gate humgate $GT --arms humanize+humg --tag p3_hum_gate --user-llm-args "$BRAIN" --calibration "$HCAL"
    gate gemhum164 $GTG --arms full+gemhum --tag p3_gemhum_164 --domains airline retail --per-domain 500 --calibration "$GCAL"
    # open arm with the slot ledger as the brain (base Qwen alone asks a question
    # in 46% of turns and writes 36 words per turn in rollouts)
    gate qledhum164 $GT --arms full+qledhum --tag p3_qledhum_164 --domains airline retail --per-domain 500 --user-llm-args "$BRAIN" --calibration "$QLCAL"
    echo P3_ROLLOUTS_DONE_hum; date -u
    finish ;;
esac
