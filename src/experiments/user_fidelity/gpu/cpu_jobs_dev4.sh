set -x
G=gs://usersim-trace-store-347838016394/tau2_calibrated_user/phase2
cd /opt/p2
gsutil -q cp $G/repo.tgz . && rm -rf repo && mkdir repo && tar xzf repo.tgz -C repo
mkdir -p ext && [ -d ext/tau_usi ] || gsutil -q -m cp -r gs://usersim-trace-store-347838016394/tau2_calibrated_user/external_human/tau_usi ext/
gsutil -q cp $G/detector_train_ctx.jsonl .
(cd repo && UV_FROZEN=1 uv sync --extra dev --extra experiments 2>&1 | tail -1)
cd /opt/p2/repo/src
export UV_FROZEN=1 PYTHONUNBUFFERED=1
CAL='{"aux_llm_args":{"thinking_budget":0}}'
L=/opt/p2/out/logs; mkdir -p $L
# throughput probe without the container proxy
uv run python - <<'PY' 2>&1 | grep -E "calls/s"
import time, collections
from concurrent.futures import ThreadPoolExecutor
from experiments.user_fidelity.vertex_llm_bridge import register_vertex_bridge
register_vertex_bridge()
from tau2.utils.llm_utils import generate
from tau2.data_model.message import SystemMessage, UserMessage
def f(_):
    try:
        generate(model="vbridge/gemini-2.5-flash", messages=[SystemMessage(role="system",content="You are a customer. "*300), UserMessage(role="user",content="Hi! How can I help you today?")], temperature=0.7, thinking_budget=0, max_tokens=40); return 200
    except Exception as e: return type(e).__name__
for w in (100, 300):
    t=time.time()
    with ThreadPoolExecutor(w) as p: res=list(p.map(f, range(w*3)))
    print(f"workers={w}: {w*3/(time.time()-t):.1f} calls/s {dict(collections.Counter(res))}", flush=True)
PY
# dev v4 (calib half only), then 45-task gate v4, in parallel
for arm in ledger full; do
  uv run python -m experiments.user_fidelity.run_gate_rulers --human-dir /opt/p2/ext --ruler tauusi --dev --tag v4$arm --arms $arm --workers 150 --calibration "$CAL" > $L/ruler_dev4_$arm.log 2>&1 &
  uv run python -m experiments.user_fidelity.run_tau2_gate --arms $arm+v4 --tag v4$arm --max-concurrency 45 --calibration "$CAL" > $L/gate_v4_$arm.log 2>&1 &
done
wait
grep -hE "^\[score\] (ledger|full)|^\[gate\]|Traceback" $L/*.log | cut -c1-300
R=experiments/user_fidelity/results
mkdir -p /opt/p2/out/results && rsync -a --exclude 'runs/*/' $R/gate_rulers $R/gate45 /opt/p2/out/results/ 2>/dev/null || cp -r $R/gate_rulers $R/gate45 /opt/p2/out/results/
echo CPU1_DONE
