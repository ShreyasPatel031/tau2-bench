set -x
# Multi-agent check (paper Sec. 7): do pass rates and the agent ranking change
# when the stock user is replaced by the calibrated one? 164 airline + retail
# tasks, user = Gemini 2.5 Flash (stock vs full), agents = several families.
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2 && gsutil -q cp $G/repo_ma.tgz . && tar xzf repo_ma.tgz -C repo
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; mkdir -p $L
R=experiments/user_fidelity/results
sync_out() { mkdir -p /opt/p2/out/results; cp -r $R/gate45 /opt/p2/out/results/ 2>/dev/null; }
date -u
for agent in vbridge/gemini-2.5-pro vbridge/claude-sonnet-4-6 vbridge/claude-haiku-4-5@20251001; do
  a=$(echo $agent | sed 's|.*/||; s|@.*||')
  for arm in stock full; do
    timeout 7000 uv run python -m experiments.user_fidelity.run_tau2_gate --arms $arm+ma --tag ma_${arm}_$a --agent-llm $agent --domains airline retail --per-domain 500 --max-concurrency 40 --calibration "$CAL" --budget-cap-usd 150 > $L/ma_${arm}_$a.log 2>&1 &
  done
done
wait
grep -hE "^\[gate\]|Traceback" $L/ma_*.log | cut -c1-300; sync_out
date -u
echo MA_DONE
