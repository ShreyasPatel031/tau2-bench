#!/bin/bash
set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/detector/roberta6k
W=/opt/rb; mkdir -p $W; cd $W
exec > >(tee -a $W/run.log) 2>&1
until nvidia-smi; do sleep 10; done
PY=$(command -v python3)
rm -rf /usr/local/lib/python3*/dist-packages/torchaudio* /usr/lib/python3*/dist-packages/torchaudio* /opt/conda/lib/python3*/site-packages/torchaudio*
$PY -m pip install -q "transformers>=4.44" sentencepiece protobuf scikit-learn accelerate
gsutil -q -m cp $G/*.jsonl $G/train_roberta_pairs.py $W/
( while true; do gsutil -q cp $W/run.log $G/run.log; sleep 45; done ) &
for arm in stock full; do
  T=""; for r in tauusi bank3d; do for a in humanfloor stock style ledger full; do T="$T ${r}_$a=test_${r}_$a.jsonl"; done; done
  $PY train_roberta_pairs.py --train train_$arm.jsonl --test $T --out roberta6k_trained_on_$arm.json
  gsutil -q cp roberta6k_trained_on_$arm.json $G/
done
echo RB_DONE; gsutil -q cp $W/run.log $G/run.log
sleep 60; shutdown -h now
