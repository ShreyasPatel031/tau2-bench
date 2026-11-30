set -x
# Re-run the arms affected by the hand-off fix (v6). Code is refreshed in place
# so results already on disk are kept.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2 && gsutil -q cp $G/repo.tgz . && tar xzf repo.tgz -C repo
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; mkdir -p $L
R=experiments/user_fidelity/results
sync_out() { mkdir -p /opt/p2/out/results; cp -r $R/gate_rulers $R/gate45 /opt/p2/out/results/ 2>/dev/null; }
RG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext"
ruler() { local name=$1 n=$2; shift 2; local arms=(); while [ "$1" != "--" ]; do arms+=("$1"); shift; done; shift
  for arm in "${arms[@]}"; do for k in $(seq 0 $((n-1))); do
    $RG "$@" --arms $arm --calibration "$CAL" --workers 24 --gen-only --no-behavior --shard $k/$n > $L/gen_${name}_${arm}_$k.log 2>&1 &
  done; done; wait
  $RG "$@" --arms "${arms[@]}" --calibration "$CAL" --workers 64 > $L/ruler_$name.log 2>&1
  grep -hE "^\[score\]|Traceback" $L/ruler_$name.log | cut -c1-400; sync_out; }
GT="timeout 3000 uv run python -m experiments.user_fidelity.run_tau2_gate --calibration $CAL --budget-cap-usd 200"
date -u
( ruler gate1v6 12 ledger full -- --ruler tauusi --tag gate1v6 ) &
( ruler bank3dv6 8 ledger full -- --ruler bank3d --tag gate1v6 ) &
for arm in ledger+v6 full+v6 style+v6; do $GT --arms $arm --tag v6_${arm%%+*} --max-concurrency 45 > $L/gate_v6_${arm%%+*}.log 2>&1 & done
for arm in full+traj6 ledger+traj6; do $GT --arms $arm --tag traj6_${arm%%+*} --domains airline retail --per-domain 500 --max-concurrency 64 > $L/gate_traj6_${arm%%+*}.log 2>&1 & done
wait
grep -hE "^\[gate\]|Traceback" $L/gate_v6_*.log $L/gate_traj6_*.log | cut -c1-300; sync_out
date -u
echo GATE1C_DONE
