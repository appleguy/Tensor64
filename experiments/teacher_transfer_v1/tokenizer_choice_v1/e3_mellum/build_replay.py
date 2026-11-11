#!/usr/bin/env python3
"""Paired 1:1 original CE and independently accepted final-answer SeqKD replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments.g2b_sft_design.templates import load_tokenizer, chat, text_ids
from experiments.g2b_sft_design.g2b_window_replay_binding import create, sha
from experiments.t64_quality.kd_loss_v1 import micro_sha
from experiments.teacher_transfer_v1.tokenizer_choice_v1.build_ce_replay import pack, B, S, ACC
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd import KEPT_SHA
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.review_seqkd import accepted, read, key

def records(kept, generated, reviews, prompt_builder=None):
    verified = {key(x):x for x in (accepted(kept, generated, reviews, prompt_builder) if prompt_builder else accepted(kept, generated, reviews))}
    result=[]
    for row in kept:
        k=key(row)
        if k not in verified: continue
        context=row['messages'][:-1]
        for kind, turns in [('ce',row['messages']), ('seqkd',context+[{'role':'assistant','content':verified[k]['answer']}])]:
            result.append((k, kind, [(m['role'],m['content']) for m in turns]))
    return result

def main():
    p=argparse.ArgumentParser()
    for name in ('kept','generated','reviews','p16','c16','p16_arch','c16_arch','out'): p.add_argument('--'+name.replace('_','-'), dest=name,type=Path,required=True)
    p.add_argument('--seed',type=int,choices=tuple(range(1996,2004)),required=True)
    p.add_argument('--reference-conditioned',action='store_true')
    p.add_argument('--ce-only',action='store_true', help='duplicate reviewed references; match the SeqKD schedule and padded geometry')
    p.add_argument('--positions',type=int,default=5_000_000)
    p.add_argument('--target-steps',type=int,help='stop at this exact paired update boundary')
    a=p.parse_args()
    if a.target_steps is not None and a.target_steps < 1: raise ValueError('target steps must be positive')
    if sha(a.kept)!=KEPT_SHA: raise ValueError('kept SHA mismatch')
    if json.loads(a.p16_arch.read_text()) != json.loads(a.c16_arch.read_text()) or json.loads(a.p16_arch.read_text())['vocab_size'] != 16384: raise ValueError('architectures must match 16K')
    if a.reference_conditioned:
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd_grounded import grounded_prompt
        prompt_builder=grounded_prompt
    else: prompt_builder=None
    source=records(read(a.kept),read(a.generated),read(a.reviews),prompt_builder)
    if not source: raise ValueError('no verified examples')
    toks=[load_tokenizer(a.p16),load_tokenizer(a.c16)]
    encoded=[]
    for k,kind,turns in source:
        arms=[]
        for t in toks:
            if any(any(v < 9 for v in text_ids(t, text)) for _, text in turns): raise ValueError('control token in content')
            x,y=chat(t,turns)
            if y[-1]!=1: raise ValueError('bad EOS')
            arms.append((pack(x,y),len(y),sum(v>=0 for v in y)))
        encoded.append((k,kind,arms,sum(len(text.encode('utf-8')) for _,text in turns)))
    if a.ce_only:
        for i in range(0,len(encoded),2):
            ce, kd = encoded[i], encoded[i+1]
            if max(len(x[0][0]) for x in ce[2]) != max(len(x[0][0]) for x in kd[2]):
                raise ValueError('CE-only control cannot preserve SeqKD per-document geometry')
            encoded[i+1]=(kd[0], 'ce-control', ce[2], ce[3], kd[2][0][1])
    a.out.mkdir(parents=True,exist_ok=False)
    roots=[a.out/'p16',a.out/'c16']; streams=[]
    for root in roots:
        root.mkdir(); streams.append([open(root/(n+'.raw'),'xb',buffering=4<<20) for n in ('x','y','left','y_len')])
    rng=np.random.default_rng(a.seed); windows=positions=docs=size=0; labels=[0,0]; actual=[0,0]; pending=[[],[]]
    try:
        with (a.out/'order.jsonl').open('x',encoding='utf-8') as order:
            done=False
            for epoch in range(100000):
                for index in rng.permutation(len(encoded)//2):
                    for j in (int(index)*2,int(index)*2+1):
                        item=encoded[j]
                        k,kind,arms,byte_count=item[:4]
                        schedule_positions=item[4] if len(item)>4 else arms[0][1]
                        aligned=max(len(x[0][0]) for x in arms)
                        for arm,(arrs,n,lab) in enumerate(arms):
                            count=len(arrs[0]); slots=np.floor(np.arange(count)*aligned/count).astype(int)
                            dst=[np.full(shape,fill,dtype='<u2') for shape,fill in zip(((aligned,S),(aligned,S),(aligned,2),(aligned,)),(3,65535,3,0))]
                            for d,s in zip(dst,arrs): d[slots]=s
                            pending[arm].extend(np.any(dst[1]!=65535,axis=1).tolist())
                            while len(pending[arm])>=B:
                                if not any(pending[arm][:B]): raise ValueError('all-masked microbatch')
                                del pending[arm][:B]
                            for f,d in zip(streams[arm],dst): f.write(d.tobytes())
                            actual[arm]+=n; labels[arm]+=lab
                        windows+=aligned; positions+=schedule_positions; docs+=1; size+=byte_count
                        order.write(json.dumps([*k,kind],separators=(',',':'))+'\n')
                    if a.target_steps is not None:
                        if windows > a.target_steps*B*ACC: raise ValueError('target steps not reachable at document boundary')
                        if windows == a.target_steps*B*ACC: done=True; break
                    elif positions>=a.positions and windows%(B*ACC)==0:
                        done=True; break
                if done: break
            if not done: raise ValueError('cannot reach paired update boundary')
    finally:
        for fs in streams:
            for f in fs: f.close()
    for arm,root in enumerate(roots):
        micro=windows//B
        for name,shape in {'x':(windows,S),'y':(windows,S),'left':(windows,2),'y_len':(windows,)}.items():
            src=np.memmap(root/(name+'.raw'),mode='r',dtype='<u2',shape=shape)
            dest=np.lib.format.open_memmap(root/(name+'.npy'),mode='w+',dtype='<u2',shape=(micro,B,*shape[1:])); dest[:]=src.reshape(dest.shape); dest.flush()
        x=np.load(root/'x.npy',mmap_mode='r'); np.save(root/'sha.npy',np.stack([np.frombuffer(micro_sha(row),dtype='u1') for row in x])); np.savez(root/'val.npz')
        meta={'n_micro':micro,'B':B,'S':S,'grad_accum':ACC,'steps':micro//ACC,'seed':a.seed,'kept_sha256':sha(a.kept),'generated_sha256':sha(a.generated),'reviews_sha256':sha(a.reviews),'order_sha256':sha(a.out/'order.jsonl'),'documents':docs,'raw_bytes':size,'input_positions':actual[arm],'labels':labels[arm],'schedule':('CE-only reviewed references, paired and repeated; matched SeqKD geometry' if a.ce_only else '1:1 CE:verified SeqKD, paired and repeated'),'reference_conditioned':a.reference_conditioned,'ce_only':a.ce_only,'target_steps':a.target_steps,'verified_prompt_count':len(encoded)//2,'epoch_equivalents':docs/len(encoded),'warning':'UNCLEAN diagnostic; no validation data'}
        (root/'record_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        meta['replay_manifest_sha256']=create(root,[a.p16,a.c16][arm],[a.p16_arch,a.c16_arch][arm]); (root/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    (a.out/'manifest.json').write_text(json.dumps({'seed':a.seed,'arms':{r.name:json.loads((r/'summary.json').read_text()) for r in roots}},indent=2)+'\n')
if __name__=='__main__': main()
