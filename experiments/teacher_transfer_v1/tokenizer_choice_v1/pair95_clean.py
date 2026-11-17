import json,sys,numpy as np
import json as _j
_scan=_j.load(open('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/pretrain_scan.json'))
_hit=[i for v in _scan['families'].values() for i in v['protected_items_hit']]
_ex_e={int(i.split(':')[1]) for i in _hit if i.startswith('evalq95:')}
_ex_f={int(i.split(':')[1]) for i in _hit if i.startswith('fixed95:')}
_q=[_j.loads(l)['question'] for l in open('/Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/loop_eval_questions95.jsonl')]
d='/Volumes/NVM/AI_Agent_Runtime/tmp/t64-seeds'
def gen(arm,s):
    p=f'{d}/loop95-{arm}{s}/generations.jsonl'
    try: g=[json.loads(l) for l in open(p)]
    except FileNotFoundError:
        g=[r for r in map(json.loads,open(f'{d}/loop-{arm}{s}/generations.jsonl')) if r['kind']=='evalq']
    return g
def f95(arm,s):
    r=[json.loads(l) for l in open(f'{d}/f95-{arm}{s}/rows.jsonl')]
    r=[x for i,x in enumerate(r) if i not in _ex_f]
    return np.array([x['neutral_reference']['answer_nats']+x['neutral_reference']['eos_nats'] for x in r]),np.array([x['neutral_reference']['bytes'] for x in r])
seeds=[int(x) for x in sys.argv[1:]]; rng=np.random.default_rng(0)
G={(a,s):gen(a,s) for a in('sqqwen','sqnemo') for s in seeds}
prm=[r['prompt'] for r in G[('sqqwen',seeds[0])]]
assert len(prm)==95 and all(prm[i]==_q[i] for i in range(95)) or print('PROMPT ORDER MISMATCH')
ke=np.array([i not in _ex_e for i in range(95)]);kf=np.array([i not in _ex_f for i in range(95)]);print('kept evalq',ke.sum(),'kept fixed95',kf.sum())
G={k:[r for r,m in zip(g,ke) if m] for k,g in G.items()}
prm=[p for p,m in zip(prm,ke) if m]
for k,g in G.items(): assert [r['prompt'] for r in g]==prm,k
L={k:np.array([r['max_4gram']>=3 for r in g],float) for k,g in G.items()}
E={k:np.array([r['stop']=='eos' for r in g],float) for k,g in G.items()}
def boot(D):
    n=len(D);b=[D[rng.integers(0,n,n)].mean() for _ in range(10000)];return D.mean(),*np.percentile(b,[2.5,97.5])
for nm,M in(('loop_rate (lower better)',L),('eos_rate',E)):
    for a in('sqqwen','sqnemo'): print(nm,a,'mean %.3f'%np.mean([M[(a,s)].mean() for s in seeds]),[round(M[(a,s)].mean(),3) for s in seeds])
    D=np.mean([M[('sqnemo',s)]-M[('sqqwen',s)] for s in seeds],0);m,lo,hi=boot(D)
    print(f'  nemo-qwen {m:+.4f} CI[{lo:+.4f},{hi:+.4f}] (band +-0.05) seeds={seeds}')
for a in('sqqwen','sqnemo'):
    bpb=[];
    for s in seeds:
        n,b=f95(a,s);bpb.append(n.sum()/np.log(2)/b.sum())
    print('fixed95 neutral BPB',a,round(float(np.mean(bpb)),4),[round(float(x),4) for x in bpb])
Bm=f95('sqqwen',seeds[0])[1].mean()
Dn=np.mean([(f95('sqnemo',s)[0]-f95('sqqwen',s)[0])/np.log(2)/Bm for s in seeds],0);m,lo,hi=boot(Dn)
print(f'fixed95 pooled BPB nemo-qwen {m:+.4f} CI[{lo:+.4f},{hi:+.4f}] (bytes-weighted, paired over prompts)')
