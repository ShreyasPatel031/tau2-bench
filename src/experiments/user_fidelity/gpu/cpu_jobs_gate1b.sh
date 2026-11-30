set -x
# Resume after a hung gate arm: keep /opt/p2/repo as is (results on disk).
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; mkdir -p $L
R=experiments/user_fidelity/results
sync_out() { mkdir -p /opt/p2/out/results; cp -r $R/gate_rulers $R/gate45 /opt/p2/out/results/ 2>/dev/null; }
sync_out
RG="uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext"
timeout 2400 uv run python -m experiments.user_fidelity.run_tau2_gate --calibration "$CAL" --budget-cap-usd 200 --arms full+v5 --tag v5_full --max-concurrency 45 > $L/gate_v5_full_b.log 2>&1 &
for arm in stock full; do for k in $(seq 0 11); do
  $RG --ruler ctxfile --ctx-file /opt/p2/detector_train_ctx.jsonl --tag det --arms $arm --calibration "$CAL" --workers 24 --gen-only --no-behavior --shard $k/12 > $L/gen_det_${arm}_$k.log 2>&1 &
done; done
wait
grep -hE "^\[gate\]|Traceback" $L/gate_v5_full_b.log | cut -c1-300
grep -h "gen-only" $L/gen_det_*.log | awk '{split($3,a,"/"); s+=a[1]; t+=a[2]} END {print "det generated", s, "/", t}'
sync_out
date -u
echo GATE1B_DONE
