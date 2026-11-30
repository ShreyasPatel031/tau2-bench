set -x
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
export TAU2_VBRIDGE_LOCATIONS=global,us-central1,us-east1,us-east4,us-east5,us-south1,us-west1,us-west4,europe-west1,europe-west4,europe-north1,europe-southwest1,europe-west8,europe-west9
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; R=experiments/user_fidelity/results
mkdir -p /opt/p2/out/results; cp -r $R/gate45 /opt/p2/out/results/
for try in 1 2 3; do
  timeout 2400 uv run python -m experiments.user_fidelity.run_tau2_gate --arms full+ma --tag ma_full_gemini-2.5-pro --agent-llm vbridge/gemini-2.5-pro --domains airline retail --per-domain 500 --max-concurrency 16 --calibration "$CAL" --budget-cap-usd 150 > $L/ma_full_gemini-2.5-pro_r$try.log 2>&1 && break
  echo "retry $try timed out"; date -u
done
grep -hE "^\[gate\]" $L/ma_full_gemini-2.5-pro_r*.log | cut -c1-300
cp -r $R/gate45 /opt/p2/out/results/
date -u
echo MA3_DONE
