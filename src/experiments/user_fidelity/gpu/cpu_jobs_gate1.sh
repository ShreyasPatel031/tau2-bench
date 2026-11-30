set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo.old && mv repo repo.old; mkdir repo && tar xzf repo.tgz -C repo
[ -d ext/tau_usi ] || (mkdir -p ext && gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/)
[ -f detector_train_ctx.jsonl ] || gsutil -q cp $G/detector_train_ctx.jsonl .
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; mkdir -p $L
R=experiments/user_fidelity/results
sync_out() { mkdir -p /opt/p2/out/results; cp -r $R/gate_rulers $R/gate45 /opt/p2/out/results/ 2>/dev/null; }
RG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext"
# sharded generation (one process is CPU-bound), then one scoring pass
ruler() { # name nshards arms... -- extra args
  local name=$1 n=$2; shift 2; local arms=(); while [ "$1" != "--" ]; do arms+=("$1"); shift; done; shift
  for arm in "${arms[@]}"; do for k in $(seq 0 $((n-1))); do
    $RG "$@" --arms $arm --calibration "$CAL" --workers 24 --gen-only --no-behavior --shard $k/$n > $L/gen_${name}_${arm}_$k.log 2>&1 &
  done; done; wait
  $RG "$@" --arms "${arms[@]}" --calibration "$CAL" --workers 64 > $L/ruler_$name.log 2>&1
  grep -hE "^\[score\]|Traceback" $L/ruler_$name.log | cut -c1-400; sync_out
}
GT="uv run python -m experiments.user_fidelity.run_tau2_gate --calibration $CAL --budget-cap-usd 200"
date -u
( ruler dev5 10 ledger full -- --ruler tauusi --dev --tag v5 ) &
( ruler gate1 12 stock style ledger full -- --ruler tauusi --tag gate1 ) &
( ruler bank3d 8 stock style ledger full -- --ruler bank3d --tag gate1 ) &
for arm in style+v5 ledger+v5 full+v5 stock+rep3; do
  $GT --arms $arm --tag v5_${arm%%+*} --max-concurrency 45 > $L/gate_v5_${arm%%+*}.log 2>&1 &
done
for arm in stock+traj full+traj; do
  $GT --arms $arm --tag traj_${arm%%+*} --domains airline retail --per-domain 500 --max-concurrency 64 > $L/gate_traj_${arm%%+*}.log 2>&1 &
done
wait
date -u
grep -hE "^\[gate\]|Traceback" $L/gate_*.log | cut -c1-300; sync_out
# RoBERTa-6k training pairs: stock and full on 3-domain detector contexts (never TAU-USI)
ruler det 12 stock full -- --ruler ctxfile --ctx-file /opt/p2/detector_train_ctx.jsonl --tag det --no-behavior
date -u
echo GATE1_DONE
