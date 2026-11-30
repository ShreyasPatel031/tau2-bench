#!/bin/bash
# VM startup script: set up the repo (py3.12 via uv) next to the GPU python,
# then run whatever is in gs://.../phase2/jobs.sh each time it changes.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
W=/opt/p2; mkdir -p $W/out; cd $W
SHARD=$(curl -s -f -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/shard" || echo 0)
export SHARD
OUTG=$G/out; [ "$SHARD" != "0" ] && OUTG=$G/out_$SHARD
LOGG=$G/run.log; [ "$SHARD" != "0" ] && LOGG=$G/run_$SHARD.log
exec > >(tee -a $W/run.log) 2>&1
echo "=== boot $(date -u) ==="
export HOME=/root HF_HOME=/opt/hf PATH=/root/.local/bin:$PATH
gcloud config set project project-amer-scs-sandbox --quiet
JOBS=jobs.sh
if [[ "$SHARD" == cpu* ]]; then
  JOBS=jobs_cpu.sh   # CPU-only runner for API-bound jobs
  apt-get install -y -q curl git >/dev/null 2>&1
else
  until nvidia-smi >/dev/null; do sleep 10; done
  PY=/usr/bin/python3
  $PY -m pip install -q -U "transformers>=4.57" accelerate bitsandbytes sentencepiece protobuf "jinja2>=3.1" 2>&1 | tail -1
  rm -rf /usr/local/lib/python3*/dist-packages/torchaudio*
  # optional fast kernels for Qwen3.8 (best effort; reference implementations are used otherwise)
  $PY -m pip install -q flash-linear-attention 2>&1 | tail -1 || true
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
( while true; do gsutil -q cp $W/run.log $LOGG; gsutil -q -m rsync -r $W/out $OUTG 2>/dev/null; sleep 45; done ) &
LAST=""
while true; do
  gsutil -q cp $G/$JOBS $W/jobs.sh 2>/dev/null
  CUR=$(md5sum $W/jobs.sh 2>/dev/null | cut -d' ' -f1)
  if [ -n "$CUR" ] && [ "$CUR" != "$LAST" ]; then
    echo "=== jobs $(date -u) $CUR ==="
    bash $W/jobs.sh; echo "=== jobs exit $? $(date -u) ==="
    LAST=$CUR
    gsutil -q cp $W/run.log $LOGG; gsutil -q -m rsync -r $W/out $OUTG
  fi
  sleep 30
done
