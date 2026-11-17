import json,struct,sys,numpy as np
def rbin(p,k=32):
    d=open(p,'rb').read();o=0;r={}
    while o<len(d):
        li,n=struct.unpack_from('<II',d,o);o+=8
        i=d[o:o+li].decode();o+=li
        ids=np.frombuffer(d,np.int32,n,o);o+=4*n
        ti=np.frombuffer(d,np.int32,n*k,o).reshape(n,k);o+=4*n*k
        lp=np.frombuffer(d,np.float16,n*k,o).reshape(n,k);o+=2*n*k
        r[i]=(ids,ti,lp)
    return r
b=rbin(sys.argv[2]);rec=[];mx=0;nd=0;ntok=0
for l in open(sys.argv[1]):
    j=json.loads(l);ids,ti,lp=b[j['id']];nd+=1
    ja=np.array(j['top_ids']);jl=np.array(j['top_lp'])
    assert (ids==np.array(j['ids'])).all()
    for x,y,u,v in zip(ja,ti,jl,lp):
        rec.append(len(set(x)&set(y))/32);ntok+=1
    # logprob diff on shared ids (same positions)
    m=(ja==ti);mx=max(mx,float(np.abs(jl-lp.astype(np.float32))[m].max()) if m.any() else 0)
print('docs',nd,'tokens',ntok,'recall',np.mean(rec),'min',min(rec),'max_dlp_same_rank',mx)
