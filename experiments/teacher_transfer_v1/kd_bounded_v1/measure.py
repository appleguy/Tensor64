"""Replay window tokenizer-only measurement; no model or accelerator calls."""
from __future__ import annotations
import argparse, hashlib, json, time
from collections import Counter
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from bounded import Trie, traverse
from planner import pieces_of, plan_window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--record', type=Path, required=True)
    ap.add_argument('--student', type=Path, required=True)
    ap.add_argument('--teacher', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sample-stride', type=int, default=200000)
    ap.add_argument('--rows', type=int, default=0, help='0: all rows')
    a = ap.parse_args()
    if a.sample_stride < 1 or a.rows < 0: ap.error('invalid stride or row limit')
    manifest = json.loads((a.record / 'g2b_replay_manifest.json').read_text())
    for name in ('x.npy','y.npy','y_len.npy'):
        digest=hashlib.sha256((a.record/name).read_bytes()).hexdigest()
        if digest != manifest['files'][name]: raise ValueError('replay digest mismatch '+name)
    if hashlib.sha256(a.student.read_bytes()).hexdigest() != manifest['tokenizer_sha256']:
        raise ValueError('student digest mismatch')
    teacher_hash=hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    if teacher_hash != '623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7':
        raise ValueError('teacher tokenizer does not match verified Base GGUF')
    st=Tokenizer.from_file(str(a.student)); te=Tokenizer.from_file(str(a.teacher))
    sp, tp = pieces_of(st), pieces_of(te)
    trie=Trie(sp)
    missing=[i for i in range(256) if bytes([i]) not in sp]
    x=np.load(a.record/'x.npy', mmap_mode='r').reshape(-1,256)
    y=np.load(a.record/'y.npy', mmap_mode='r').reshape(-1,256)
    lens=np.load(a.record/'y_len.npy').reshape(-1)
    count=Counter(); sample=[]; start=time.monotonic()
    for r in range(min(len(x), a.rows or len(x))):
        n=int(lens[r]); xx=x[r,:n]; yy=y[r,:n]
        if n == 0: continue
        plans=plan_window(xx, yy, sp, te, tp, 1)
        for j in range(n):
            label=int(yy[j])
            if label == 65535: continue
            count['labelled']+=1
            if label>=len(sp): raise ValueError('invalid label')
            if sp[label] is None:
                count['control']+=1; continue
            item=plans[j]
            if item is None:
                count['unplanned']+=1; continue
            count['covered']+=1
            _, heal, suffix = item
            count['healed']+=bool(heal)
            ident, complete=trie.longest(suffix)
            if complete:
                count['proxy_determined']+=1
                count['proxy_match']+=ident==label
            if count['covered'] % a.sample_stride == 1:
                sample.append((r,j,heal))
        if (r+1)%10000==0:
            print('rows',r+1,'covered',count['covered'],'seconds',round(time.monotonic()-start),flush=True)
    print('coverage complete', dict(count), 'samples',len(sample),flush=True)
    head=np.full(len(tp),1/len(tp),dtype=np.float64)
    metrics={str(b):[] for b in (1,2,4)}
    for k,(r,j,heal) in enumerate(sample):
        for budget in (1,2,4):
            z=traverse(trie,tp,lambda _:head,budget,heal)
            metrics[str(budget)].append(dict(row=r,position=j,heal=heal.hex(),
                 extra_heads=len(z['queried'])-1,unresolved=z['unresolved'],
                 special_mass=z['special_mass'][0]))
        if (k+1)%20==0: print('sample',k+1,'/',len(sample),flush=True)
    summary={}
    for budget,values in metrics.items():
        def stats(key):
            v=np.asarray([z[key] for z in values]); return dict(mean=float(v.mean()),p95=float(np.quantile(v,.95)),max=float(v.max())) if len(v) else None
        summary[budget]={key:stats(key) for key in ('extra_heads','unresolved','special_mass')}
        summary[budget]['nonzero_lower_coverage'] = (sum(z['unresolved'] < 1-1e-12 for z in values) / len(values)) if values else None
        summary[budget]['exact_coverage'] = (sum(z['unresolved'] < 1e-12 for z in values) / len(values)) if values else None
        summary[budget]['worst'] = max(values,key=lambda z:z['unresolved']) if values else None
    result=dict(schema='t64-bounded-uniform-v1',counts=dict(count), byte_missing=missing,
                sample_method=f'every {a.sample_stride}th covered label in replay order, starting at first',
                sample_size=len(sample),budgets=summary, sample=metrics, teacher_bos=1,
                teacher_eos_gguf=11, teacher_eos_hf_config=2,
                teacher_sha256=teacher_hash)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sample'},indent=2),flush=True)

if __name__=='__main__': main()
