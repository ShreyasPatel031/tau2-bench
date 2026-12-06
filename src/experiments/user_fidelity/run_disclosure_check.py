import json,glob,os,re,sys,collections
from experiments.user_fidelity.run_tau_usi_eval import half_of, visible_agent_text
S=sys.argv[1]
ASK=re.compile(r"\b(order (id|number)|user id|reservation (id|number)|confirmation|zip|email|first and last name|full name|payment method|item id|flight number|date of birth|address|last four|which (item|order|flight|card))",re.I)
VAL=re.compile(r"#?\b(?=\w*\d)[\w@.#-]{3,}\b|\b[\w.]+@[\w.]+\b")
HEDGE=re.compile(r"\b(i think|not sure|don'?t (remember|recall|know|have)|can'?t (remember|recall|find)|maybe|i believe|something like|let me (check|look)|hold on|one sec|forgot)\b",re.I)
def stats(convs):
    c=collections.Counter()
    for turns in convs:  # list of (agent,user)
        for a,u in turns:
            n_ask=len(set(m.group(0).lower() for m in ASK.finditer(a)))
            if n_ask==0: continue
            nv=len(VAL.findall(u)); c['asked']+=1
            c['gave_any']+=nv>0; c['hedged']+=bool(HEDGE.search(u)); c['words']+=len(u.split())
            if n_ask>=2:
                c['multi']+=1; c['multi_all']+=nv>=n_ask; c['multi_some']+=0<nv<n_ask; c['multi_none']+=nv==0
    r=lambda a,b: round(100*c[a]/max(1,c[b]),1)
    return {'agent asks for a detail':c['asked'],'reply has a value %':r('gave_any','asked'),'reply hedges %':r('hedged','asked'),'words/reply':round(c['words']/max(1,c['asked']),1),
            'asks 2+ details':c['multi'],'gives all %':r('multi_all','multi'),'gives some %':r('multi_some','multi'),'gives none %':r('multi_none','multi')}
def pairs(msgs):
    out=[];prev=None
    for m in msgs:
        t=m.get('content') or ''
        if m['role']=='assistant' and t.strip(): prev=t
        elif m['role']=='user' and prev is not None and t.strip(): out.append((prev,t)); prev=None
    return out
d=json.load(open(S+"/tau_usi/data/tau_bench_tasks_unified.json"))
hum=[]
for k,v in d.items():
    base=re.sub(r"_ann\d+$","",k); dom,idx=base.rsplit("_",1)
    if half_of(f"{dom}-{idx}")!="eval": continue
    hum.append(pairs([{'role':m['role'],'content':visible_agent_text(m.get('content') or '') if m['role']=='assistant' else (m.get('content') or '')} for m in v['conversation'][2:] if not (m['role']=='user' and (m.get('content') or '').lower().startswith('\tau'))]))
print('humans held-out',len(hum),stats(hum))
keep=set(json.load(open("experiments/user_fidelity/gpu/heldout_task_keys_tau2_v2.json")))
R='experiments/user_fidelity/results/gate45/runs/'
for name,g in (('clone3 settled','gate_lora+c8pHt[123]_*'),('clone3 gpt52','gate_lora+c10gGt[123]_*'),('zt1 haiku','gate_lora+zteHt[123]_*'),('c11 gpt52 t1','gate_lora+c11gGt1_*'),('clone3 gpt52 t1','gate_lora+c10gGt1_*'),('v3 gemini','gate_full+c3s3Ht[123]_*')):
    cv=[]
    for p in glob.glob(R+g):
        dom='airline' if 'airline' in p else 'retail'
        f=p if os.path.isfile(p) else os.path.join(p,'results.json')
        for s in json.load(open(f))['simulations']:
            if f"{dom}:{s['task_id']}" in keep: cv.append(pairs(s['messages']))
    print(name,len(cv),stats(cv))
