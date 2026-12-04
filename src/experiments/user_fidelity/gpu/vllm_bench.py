"""Throughput and correctness probe for a vLLM server (OpenAI API)."""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

base, models, conc = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3])
c = OpenAI(base_url=base, api_key="x", timeout=600)
POLICY = ("You are a customer contacting support. Follow the scenario. " + "Rule: answer only what is asked. " * 220)
NOTHINK = {"chat_template_kwargs": {"enable_thinking": False}}


def one(args):
    model, i = args
    t = time.time()
    r = c.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": POLICY + f" Scenario {i % 7}: you want to change order #W{1000+i} to a blue one."},
            {"role": "user", "content": "Hi! How can I help you today?"},
        ],
        max_tokens=48, temperature=0.7, extra_body=NOTHINK,
    )
    return time.time() - t, r.usage.prompt_tokens, r.usage.completion_tokens, r.choices[0].message.content


for m in models:
    try:
        one((m, 0))  # warm-up
        for n in (conc, conc * 2):
            t0 = time.time()
            with ThreadPoolExecutor(n) as ex:
                out = list(ex.map(one, [(m, i) for i in range(n * 3)]))
            wall = time.time() - t0
            print(f"[bench] model={m} conc={n} reqs={len(out)} wall={wall:.1f}s req/s={len(out)/wall:.2f} "
                  f"prompt_tok={out[0][1]} out_tok/s={sum(o[2] for o in out)/wall:.0f} sample={out[1][3]!r:.90}", flush=True)
    except Exception as e:
        print(f"[bench] model={m} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
# adapter sanity: the humanizer adapter should rewrite a stiff draft casually
for m in models:
    try:
        r = c.chat.completions.create(model=m, max_tokens=60, temperature=0.7, extra_body=NOTHINK, messages=[
            {"role": "system", "content": "Rewrite the customer's draft chat message the way a real customer would type it in a support chat: say only what matters, drop greetings, framing and explanations nobody asked for. Keep every number, ID, email and name the draft gives, keep yes or no, and keep a question a question. Output only the message."},
            {"role": "user", "content": "Agent: Can I have your order ID?\nDraft: Certainly! Thank you so much for your help. My order ID is #W4821093, and I would be grateful if you could look into it."}])
        print(f"[adapter] {m}: {r.choices[0].message.content!r}", flush=True)
    except Exception as e:
        print(f"[adapter] {m} FAILED {str(e)[:200]}", flush=True)
