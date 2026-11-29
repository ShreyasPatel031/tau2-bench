#!/bin/bash
set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/detector
W=/opt/det; mkdir -p $W; cd $W
exec > >(tee -a $W/run.log) 2>&1
until nvidia-smi; do sleep 10; done
PY=$(command -v python3)
$PY -m pip uninstall -y -q torchaudio torchvision || true
rm -rf /usr/local/lib/python3*/dist-packages/torchaudio* /usr/lib/python3*/dist-packages/torchaudio* /opt/conda/lib/python3*/site-packages/torchaudio*
$PY -c "import importlib.util as u; print(\"torchaudio left:\", u.find_spec(\"torchaudio\"))"
$PY -m pip install -q "transformers>=4.44" sentencepiece tiktoken protobuf scikit-learn accelerate
gsutil -q -m cp -r $G/detdata $G/train_detectors.py $W/
gsutil -q cp $G/variants.txt $W/ || echo "v0 v6 humanfloor" > $W/variants.txt
( while true; do gsutil -q cp $W/run.log $G/run.log; [ -f detector_results.json ] && gsutil -q cp detector_results.json $G/; sleep 60; done ) &
$PY train_detectors.py --data-dir detdata --variants $(cat variants.txt) --out detector_results.json
gsutil -q cp detector_results.json $G/; echo DONE; gsutil -q cp $W/run.log $G/run.log
