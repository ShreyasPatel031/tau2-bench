set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2 && gsutil -q cp $G/repo_ma.tgz . && tar xzf repo_ma.tgz -C repo
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
L=/opt/p2/out/logs; R=experiments/user_fidelity/results
for try in 1 2 3; do
  timeout 2400 uv run python -m experiments.user_fidelity.run_tau2_gate --arms style+traj6 --tag traj6_style --domains airline retail --per-domain 500 --max-concurrency 48 --calibration '{"aux_llm_args":{"thinking_budget":0}}' --budget-cap-usd 150 > $L/gate_traj6_style_r$try.log 2>&1 && break
done
grep -hE "^\[gate\]" $L/gate_traj6_style_r*.log | cut -c1-300
mkdir -p /opt/p2/out/results; cp -r $R/gate45 /opt/p2/out/results/
date -u; echo STYLE164_DONE
