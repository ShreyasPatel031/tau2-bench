set -x
# Phase 3, Step 3.1: LoRA SFT, then two rounds of adversarial DPO, on one 40 GB
# A100. Measured SFT speed is 0.31 rows/s, so the spec's sizes (15k SFT rows,
# 5k + 4k DPO contexts) do not fit; each stage is time-boxed and records how
# much data it actually used.
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
cd /opt/p3
gsutil -q cp $G3/lora_train.py $G3/dpo_pairs.py . && gsutil -q -m cp "$G3/data/*.jsonl" data/
export HF_HOME=/opt/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/usr/bin/python3
A=/opt/p3/out/adapters; mkdir -p $A /opt/p3/out/dpo
F='\[|Error|Traceback|trainable'
date -u
# Stage A: SFT
if [ ! -f $A/sft/DONE ]; then
  $PY lora_train.py sft --data data/sft.jsonl --out $A/sft --max-hours 4.5 2>&1 | grep --line-buffered -E "$F" | cut -c1-250
  [ -f $A/sft/adapter_config.json ] && touch $A/sft/DONE
fi
echo P3_SFT_DONE; date -u
# Stage-A sanity generations (ABCD dev + protocol turns from the SFT file tail)
[ -f /opt/p3/out/dev_gen_sft.jsonl ] || $PY lora_train.py gen --data data/dev.jsonl --out /opt/p3/out/dev_gen_sft.jsonl --adapter $A/sft 2>&1 | grep -E "$F" | cut -c1-200
round() { # name data adapter_in
  local n=$1 data=$2 ain=$3
  [ -f /opt/p3/out/dpo/cands_$n.jsonl.DONE ] || { $PY lora_train.py sample --data $data --out /opt/p3/out/dpo/cands_$n.jsonl --adapter $ain --limit 1500 --k 3 --temp 0.8 --max-hours 1.0 2>&1 | grep --line-buffered -E "$F" | cut -c1-200; touch /opt/p3/out/dpo/cands_$n.jsonl.DONE; }
  $PY dpo_pairs.py --cands /opt/p3/out/dpo/cands_$n.jsonl --out /opt/p3/out/dpo/pairs_$n.jsonl --roberta 2>&1 | grep -E "\[pairs\]|Error|Traceback" | cut -c1-600
  [ -f $A/dpo_$n/adapter_config.json ] || $PY lora_train.py dpo --data $data --pairs /opt/p3/out/dpo/pairs_$n.jsonl --adapter-in $ain --out $A/dpo_$n --max-hours 2.2 2>&1 | grep --line-buffered -E "$F" | cut -c1-250
  echo P3_DPO_${n}_DONE; date -u
}
round r1 data/dpo_r1.jsonl $A/sft
round r2 data/dpo_r2.jsonl $A/dpo_r1
[ -f /opt/p3/out/dev_gen_dpo.jsonl ] || $PY lora_train.py gen --data data/dev.jsonl --out /opt/p3/out/dev_gen_dpo.jsonl --adapter $A/dpo_r2 2>&1 | grep -E "$F" | cut -c1-200
gsutil -q -m rsync -r /opt/p3/out $G3/out_$SHARD
date -u
echo P3_TRAIN_DONE
