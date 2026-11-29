#!/bin/bash
# GPU job runner: polls GCS for jobs.json, runs steer_qwen.py, syncs outputs back.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/steer
W=/opt/steer; mkdir -p $W/out; cd $W
exec > >(tee -a $W/run.log) 2>&1
until nvidia-smi >/dev/null; do sleep 10; done
PY=$(command -v python3)
$PY -m pip uninstall -y -q torchaudio torchvision || true
rm -rf /usr/local/lib/python3*/dist-packages/torchaudio* /opt/conda/lib/python3*/site-packages/torchaudio*
$PY -m pip install -q -U "transformers>=4.57" accelerate bitsandbytes sentencepiece protobuf "jinja2>=3.1"
export HF_HOME=/opt/hf
( while true; do gsutil -q cp $W/run.log $G/run.log; gsutil -q -m rsync -r $W/out $G/out; sleep 60; done ) &
LAST=""
while true; do
  gsutil -q cp $G/jobs.json $W/jobs.json 2>/dev/null
  gsutil -q cp $G/steer_qwen.py $W/steer_qwen.py
  [ -f inputs.jsonl ] || gsutil -q cp $G/inputs.jsonl $W/inputs.jsonl
  gsutil -q -m rsync -r $G/out $W/out 2>/dev/null
  CUR=$(md5sum jobs.json steer_qwen.py 2>/dev/null | md5sum)
  if [ "$CUR" != "$LAST" ]; then
    echo "=== run $(date -u) ==="
    $PY steer_qwen.py --jobs jobs.json --inputs inputs.jsonl --out-dir out && LAST=$CUR || echo "RUN FAILED"
    gsutil -q -m rsync -r $W/out $G/out; gsutil -q cp $W/run.log $G/run.log
  fi
  sleep 60
done
