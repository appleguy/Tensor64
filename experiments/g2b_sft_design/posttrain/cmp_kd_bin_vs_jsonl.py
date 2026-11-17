import json,sys,numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from kd_bin import read_bin
b=read_bin(sys.argv[2]);rec=[];mx=0;nd=0;ntok=0
for l in open(sys.argv[1]):
    j=json.loads(l);ids,ti,lp=b[j['id']];nd+=1
    ja=np.array(j['top_ids']);jl=np.array(j['top_lp'])
    assert (ids==np.array(j['ids'])).all()
    for x,y,u,v in zip(ja,ti,jl,lp):
        rec.append(len(set(x)&set(y))/32);ntok+=1
    # logprob diff on shared ids (same positions)
    m=(ja==ti);mx=max(mx,float(np.abs(jl-lp.astype(np.float32))[m].max()) if m.any() else 0)
print('docs',nd,'tokens',ntok,'recall',np.mean(rec),'min',min(rec),'max_dlp_same_rank',mx)
