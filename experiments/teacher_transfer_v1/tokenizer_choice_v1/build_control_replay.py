#!/usr/bin/env python3
"""Byte-matched diagnostic replay of full documents selected by G2-B draws.

The G2-B sampler draws windows, not documents. We preserve its draw's document
order but expand each draw to its *whole* source document, so this is not the
original window exposure distribution. Duplicate draws remain duplicate.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from experiments.g2b_sft_design.record_production_windows import make_sampler
from experiments.g2b_sft_design.templates import load_tokenizer
from experiments.g2b_sft_design.g2b_window_replay_binding import create, sha
from experiments.t64_quality.kd_loss_v1 import micro_sha

B, S, ACC = 16, 256, 32

def pack(ids):
    ids = np.asarray(ids, dtype=np.uint16)
    n = len(ids)-1
    k = (n+S-1)//S
    x = np.full((k,S),3,dtype='<u2'); y=np.full((k,S),65535,dtype='<u2')
    left=np.full((k,2),3,dtype='<u2'); lens=np.empty(k,dtype='<u2')
    for i in range(k):
        start=i*S; end=min(n,start+S); count=end-start
        x[i,:count]=ids[start:end]; y[i,:count]=ids[start+1:end+1]
        left[i,2-min(start,2):]=ids[start-min(start,2):start]; lens[i]=count
    return x,y,left,lens

def main():
    p=argparse.ArgumentParser(); p.add_argument('--bundle',type=Path,required=True);p.add_argument('--p1',type=Path,required=True)
    p.add_argument('--t12',type=Path,required=True);p.add_argument('--arch',type=Path,required=True)
    p.add_argument('--store-local',type=Path,help='hash-verified local mirror of the bundle store');p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(1996,1997),required=True)
    p.add_argument('--positions',type=int,default=150_000_000); a=p.parse_args()
    if a.positions<1: raise ValueError('positive positions required')
    if a.store_local:
        # Keep the bundle itself untouched; open_production_p2 verifies the
        # replacement against the exact store SHA pinned by that bundle.
        import experiments.g2b_sft_design.production_replay as production
        original = production.open_production_p2
        def open_local(**kw):
            kw['store'] = a.store_local
            return original(**kw)
        production.open_production_p2 = open_local
    sampler,bundle_sha=make_sampler(a.bundle,a.p1,a.arch,a.seed)
    if not sampler.general_only_stable: raise ValueError('bundle is not general-only')
    a.out.mkdir(parents=True,exist_ok=False)
    arch12=json.loads(a.arch.read_text());arch12['vocab_size']=12288
    arch12path=a.out/'architecture-12k.json';arch12path.write_text(json.dumps(arch12,indent=2)+'\n')
    toks=[load_tokenizer(a.p1),load_tokenizer(a.t12)]; assert [t.get_vocab_size() for t in toks]==[16384,12288]
    roots=[a.out/'p1-16k',a.out/'refit-12k'];streams=[]
    for root in roots:
        root.mkdir(); streams.append([open(root/(name+'.raw'),'xb',buffering=4<<20) for name in ('x','y','left','y_len')])
    db=sampler.p2.store._connect();windows=[0,0];labels=[0,0];size=docs=0
    pending_valid=[[],[]]
    with (a.out/'order.jsonl').open('x') as order:
        while labels[0]<a.positions or windows[0]%(B*ACC):
            ordinal, doc, start, stop = sampler.p2.pool.draw()
            row=db.execute('SELECT doc_id,original_sha256,token_count,tokens FROM documents WHERE ordinal=?',(doc,)).fetchone()
            if row is None: raise ValueError('missing doc')
            orig=np.frombuffer(row[3],dtype='<u2')
            if len(orig)!=row[2] or orig[0]!=0 or orig[-1]!=1 or np.any(orig[1:-1]<9): raise ValueError('bad document tokens')
            text=toks[0].decode(orig[1:-1].tolist(),skip_special_tokens=False)
            raw=text.encode('utf-8'); digest=hashlib.sha256(raw).hexdigest()
            if digest!=row[1]: raise ValueError(f'lossy original text: {row[0]}')
            other=toks[1].encode(text,add_special_tokens=False).ids
            if any(x<9 for x in other) or toks[1].decode(other)!=text: raise ValueError('12K roundtrip/control violation')
            packed=[pack(orig),pack([0,*other,1])]
            aligned=max(len(packed[0][0]),len(packed[1][0]))
            for arm, arrays in enumerate(packed):
                count=len(arrays[0]); slots=np.floor(np.arange(count)*aligned/count).astype(int)
                shapes=[(aligned,S),(aligned,S),(aligned,2),(aligned,)]
                fills=(3,65535,3,0)
                expanded=[np.full(shape,fill,dtype='<u2') for shape,fill in zip(shapes,fills)]
                for dst,src in zip(expanded,arrays):dst[slots]=src
                pending_valid[arm].extend((expanded[3]>0).tolist())
                while len(pending_valid[arm])>=B:
                    if not any(pending_valid[arm][:B]):raise ValueError('alignment produced all-masked microbatch')
                    del pending_valid[arm][:B]
                for f,arr in zip(streams[arm],expanded):f.write(arr.tobytes())
                windows[arm]+=aligned;labels[arm]+=int(arrays[3].sum())
            order.write(json.dumps([ordinal,doc,start,stop,row[0],digest,len(raw)],separators=(',',':'))+'\n')
            size+=len(raw);docs+=1
            if docs%10000==0:print(a.seed,docs,labels,size,flush=True)
    db.close()
    for fs in streams:
        for f in fs:f.close()
    for arm,root in enumerate(roots):
        n=windows[arm]; n_micro=(n+B-1)//B; padded=n_micro*B
        shapes={'x':(n,S),'y':(n,S),'left':(n,2),'y_len':(n,)}
        for name,shape in shapes.items():
            src=np.memmap(root/(name+'.raw'),mode='r',dtype='<u2',shape=shape)
            dest=np.lib.format.open_memmap(root/(name+'.npy'),mode='w+',dtype='<u2',shape=(n_micro,B,*shape[1:]))
            flat=dest.reshape((padded,*shape[1:]));flat[:n]=src;flat[n:]=65535 if name=='y' else (0 if name=='y_len' else 3);dest.flush()
        shas=np.empty((n_micro,8),dtype='u1'); x=np.load(root/'x.npy',mmap_mode='r')
        for i in range(n_micro):shas[i]=np.frombuffer(micro_sha(x[i]),dtype='u1')
        np.save(root/'sha.npy',shas);np.savez(root/'val.npz')
        meta={'n_micro':n_micro,'start_step':0,'B':B,'S':S,'steps':n_micro//ACC,'grad_accum':ACC,'seed':a.seed,'production_bundle_sha256':bundle_sha,'mix':{'general':1.0},'v2_training_contract':None,'windows':n,'labels':labels[arm],'raw_bytes':size,'documents':docs,'order_sha256':sha(a.out/'order.jsonl'),'warning':'full-document expansion of original window draws; aligned masked windows; no validation data'}
        (root/'record_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        arch=a.arch if arm==0 else arch12path;tok=a.p1 if arm==0 else a.t12
        binding=create(root,tok,arch);meta['replay_manifest_sha256']=binding
        (root/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
        print(root,meta,flush=True)
    (a.out/'manifest.json').write_text(json.dumps({'seed':a.seed,'bytes':size,'documents':docs,'order_sha256':sha(a.out/'order.jsonl'),'arms':{r.name:json.loads((r/'summary.json').read_text()) for r in roots}},indent=2)+'\n')
if __name__=='__main__':main()
