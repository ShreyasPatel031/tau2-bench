set -x
G3=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase3
cd /opt/p3
gsutil -q cp $G3/lora_train.py $G3/dpo_pairs.py $G3/qwen_server.py . && gsutil -q -m cp "$G3/data/*.jsonl" data/
export HF_HOME=/opt/hf
/usr/bin/python3 - <<'PY'
import json, sys
sys.path.insert(0, "/opt/p3")
import numpy as np
from transformers import AutoTokenizer
import lora_train as L
tok = AutoTokenizer.from_pretrained(L.MODEL)
rows = [json.loads(x) for x in open("data/sft.jsonl")]
lens = [L.encode(tok, r, 100000)[0].shape[1] for r in rows[:400]]
print("TOKENS mean", int(np.mean(lens)), "p95", int(np.percentile(lens, 95)), "max", max(lens), flush=True)
seen = set()
for r in rows:
    if r["kind"] in seen: continue
    seen.add(r["kind"])
    p = L.template(tok, r["messages"], r.get("tools"))
    print("KIND", r["kind"], "| PROMPT_TAIL", repr(p[-90:]), "| TARGET", repr(L.target_text(tok, r)), flush=True)
PY
date -u; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/usr/bin/python3 lora_train.py sft --data data/sft.jsonl --out /opt/p3/smoke_sft --limit 240 2>&1 | grep -E "\[|Error|Traceback|trainable" | cut -c1-250
/usr/bin/python3 lora_train.py gen --data data/dev.jsonl --out /opt/p3/out/smoke_gen.jsonl --adapter /opt/p3/smoke_sft --limit 24 2>&1 | grep -E "\[|Error|Traceback" | cut -c1-200
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
date -u; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo P3_SMOKE2_DONE
