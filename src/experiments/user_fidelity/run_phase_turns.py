import json,glob,os,re,sys,collections,statistics as st
from pathlib import Path
from experiments.user_fidelity.tau_usi_join import tau_usi_to_tau2
S=sys.argv[1]
WR=re.compile(r"^(cancel|modify|exchange|return|book|update|send_certificate)")
keep=set(json.load(open("experiments/user_fidelity/gpu/heldout_task_keys_tau2_v2.json")))
def phases(seq):
    """seq: list of ('u',words) | ('call',[names]). user turns per phase + writes."""
    calls=[i for i,x in enumerate(seq) if x[0]=='call']
    writes=[i for i,x in enumerate(seq) if x[0]=='call' and any(WR.match(n) for n in x[1])]
    fc=calls[0] if calls else len(seq); fw=writes[0] if writes else len(seq); lw=writes[-1] if writes else len(seq)
    c=collections.Counter()
    for i,x in enumerate(seq):
        if x[0]!='u': continue
        p='1_before_first_lookup' if i<fc else '2_lookup_to_first_write' if i<fw else '3_between_writes' if i<lw else '4_after_last_write'
        c[p]+=1; c[p+'_words']+=x[1]
    c['n_write_calls']=sum(sum(1 for n in seq[i][1] if WR.match(n)) for i in writes); c['n_calls']=sum(len(seq[i][1]) for i in calls)
    c['transfer']=int(any('transfer_to_human_agents' in x[1] for x in seq if x[0]=='call'))
    return c
d=json.load(open(S+"/tau_usi/data/tau_bench_tasks_unified.json")); tmap=tau_usi_to_tau2(Path(S))
H={0:[],1:[]}
for rec in d.values():
    msgs=rec.get("conversation") or []
    m=re.search(r"task_index:(\S+)",str(msgs[0].get("content")) if msgs else "")
    if not m or rec.get("reward") is None: continue
    dom,tid=m.group(1).rsplit("-",1)
    if tmap.get(f"{dom}:{tid}") not in keep: continue
    seq=[]
    for x in msgs[2:]:
        c=x.get('content') or ''
        if x['role']=='user':
            if c.strip() and not c.lower().startswith('\\tau') and not c.strip().startswith('/'): seq.append(('u',len(c.split())))
        else:
            names=re.findall(r"<function=([A-Za-z_]+)",c)
            if names: seq.append(('call',names))
    H[int(rec['reward']>=1)].append(phases(seq))
def sims(g):
    C={0:[],1:[]}
    for p in glob.glob('experiments/user_fidelity/results/gate45/runs/'+g):
        dom='airline' if 'airline' in p else 'retail'
        f=p if os.path.isfile(p) else os.path.join(p,'results.json')
        for s in json.load(open(f))['simulations']:
            if f"{dom}:{s['task_id']}" not in keep: continue
            seq=[]
            for x in s['messages']:
                if x['role']=='user' and (x.get('content') or '').strip() and '###' not in x['content']: seq.append(('u',len(x['content'].split())))
                elif x['role']=='assistant' and x.get('tool_calls'): seq.append(('call',[t['name'] for t in x['tool_calls']]))
            C[int(s['reward_info']['reward']>=1)].append(phases(seq))
    return C
def show(lab,L):
    ks=['1_before_first_lookup','2_lookup_to_first_write','3_between_writes','4_after_last_write']
    print(lab,'n',len(L),{k[:1]+k[1:]:round(st.mean(c[k] for c in L),2) for k in ks},'| words',{k[:1]:round(st.mean(c[k+'_words'] for c in L)) for k in ks},'| writes',round(st.mean(c['n_write_calls'] for c in L),2),'calls',round(st.mean(c['n_calls'] for c in L),1),'transfer',round(st.mean(c['transfer'] for c in L),2))
arms={'clone3 gpt52':sims('gate_lora+c10gGt[123]_*'),'clone3 haiku':sims('gate_lora+c8pHt[123]_*'),'c12 haiku':sims('gate_lora+c12Ht[123]_*')}
for x,lab in ((1,'PASS'),(0,'FAIL')):
    show(lab+' humans',H[x])
    for n,C in arms.items(): show(lab+' '+n,C[x])
