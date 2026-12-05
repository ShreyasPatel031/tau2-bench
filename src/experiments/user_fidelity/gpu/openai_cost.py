"""Token and cost summary of the agent side of rollouts (GPT-5.2 list prices, USD per 1M)."""
import glob, json, os, sys

IN, CACHED, OUT = 1.75, 0.175, 14.0
tot = {"prompt": 0, "cached": 0, "completion": 0, "sims": 0, "calls": 0}
for pat in sys.argv[1:]:
    for p in glob.glob(pat):
        f = p if os.path.isfile(p) else os.path.join(p, "results.json")
        for s in json.load(open(f))["simulations"]:
            tot["sims"] += 1
            for m in s["messages"]:
                u = m.get("usage") if m.get("role") == "assistant" else None
                if u:
                    tot["calls"] += 1
                    tot["prompt"] += u.get("prompt_tokens", 0)
                    tot["cached"] += u.get("cached_tokens", 0)
                    tot["completion"] += u.get("completion_tokens", 0)
usd = ((tot["prompt"] - tot["cached"]) * IN + tot["cached"] * CACHED + tot["completion"] * OUT) / 1e6
tot["usd"] = round(usd, 2)
tot["usd_per_sim"] = round(usd / max(1, tot["sims"]), 4)
tot["cache_hit"] = round(tot["cached"] / max(1, tot["prompt"]), 3)
print("OPENAI_COST", json.dumps(tot))
