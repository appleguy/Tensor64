#!/usr/bin/env python3
"""HOST GPU: pinned, train-only LFM target cache; atomic resumable chunks.

The caller owns fresh resource admission and an exclusive physical-4090 lease.
CUDA_VISIBLE_DEVICES must contain exactly the admitted GPU UUID. No lease,
clock, driver, service, GPU2, or host-lifecycle mutation is performed here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from t64_cache_hf import ChunkCollector, Fp32Head, Projector, teacher_logits, validate_request
from tt_common import sha256_file

RESIDUALS=["178 legacy train and 4 validation hits unresolved", "297 train and 2 selection lexical candidates excluded but not independently dispositioned",
           "No semantic/near-duplicate, source-family or SFT all-turn scan", "No clean-data claim; lockbox never scored"]
CUTOFF=dt.datetime(2026,10,29,18,tzinfo=dt.timezone.utc)
SHARD_CUTOFF=dt.datetime(2026,10,29,17,30,tzinfo=dt.timezone.utc)


def atomic_json(path, obj):
    tmp=path.with_name('.'+path.name+'.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def boundary(pause, *, new_chunk=False):
    if pause.exists():raise RuntimeError('pause file present: '+str(pause))
    now=dt.datetime.now(dt.timezone.utc)
    if now >= (SHARD_CUTOFF if new_chunk else CUTOFF):
        raise RuntimeError('17:30Z shard cutoff' if new_chunk else '18:00Z initiation cutoff')


class FastProjector(Projector):
    """FP64 CUDA projection, top-k without full sort; NumPy FP64 stride check."""
    @torch.no_grad()
    def rows(self, logits, sub=48):
        if logits.shape[-1]!=self.width:raise ValueError('projection width mismatch')
        ids_o=[];vals_o=[];mass_o=[]
        for i in range(0,len(logits),sub):
            p=torch.softmax(logits[i:i+sub].double(),dim=-1)
            tgt=torch.zeros((len(p),self.vs),dtype=torch.float64,device=p.device)
            tgt.index_add_(1,self.dest,p[:,self.keep]);mass=tgt.sum(-1)
            vals,ids=torch.topk(tgt,32,dim=-1,sorted=True)
            ids_o.append(ids.cpu());vals_o.append((vals/mass[:,None]).cpu());mass_o.append(mass.cpu())
        return torch.cat(ids_o).numpy(),torch.cat(vals_o).numpy(),torch.cat(mass_o).numpy()


@torch.inference_mode()
def parity16(model, head, packet, out, pause):
    request=packet/'parity16.json'; data=json.loads(request.read_text())
    if data.get('role')!='train' or len(data['samples'])!=16:raise ValueError('parity must contain 16 train documents')
    result=[]
    for sample in data['samples']:
        boundary(pause)
        ids=sample['prompt_ids'];rows=sample['logit_rows']
        model(input_ids=torch.tensor([ids],device='cuda'),use_cache=False)
        ref=head.logits(len(ids))[rows].cpu().numpy()
        got=teacher_logits(model,ids,rows,'cuda',head).cpu().numpy()
        diff=float(np.abs(ref-got).max());agree=float((ref.argmax(-1)==got.argmax(-1)).mean())
        if not np.allclose(ref,got,atol=2e-4,rtol=1e-5) or agree!=1.0:
            raise ValueError(f'16-document reference parity failed: {diff} {agree}')
        path=out/f"parity-doc-{sample['train_item_index']:06d}.npz"
        with path.open('wb') as f:np.savez(f,reference=ref,selected=got)
        result.append(dict(train_item_index=sample['train_item_index'],rows=len(rows),
                           max_abs_logit_diff=diff,top1_agreement=agree,artifact_sha256=sha256_file(path),
                           truncated=sample['truncated']))
    receipt=dict(evidence='HOST',label='UNCLEAN',residuals=RESIDUALS,documents=result,
                 request_sha256=sha256_file(request),
                 method='BF16 full-sequence native HF forward + FP32 head versus logits_to_keep forward + same FP32 head',
                 not_shown='Row-selection parity within one backend, not an independent engine or quantization-quality comparison.')
    atomic_json(out/'PARITY16.json',receipt)
    return receipt


def verify_completed(path, entry, pins):
    meta=json.loads(path.read_text())
    if any(meta.get(k)!=pins[k] for k in ['plan_sha256','projection_sha256','weights_receipt_sha256','source_bundle_sha256']):
        raise ValueError('resume pins mismatch')
    if meta['request_sha256']!=entry['request_sha256'] or sha256_file(path.with_name(meta['chunk_id']+'.npz'))!=meta['npz_sha256']:
        raise ValueError('resume request/chunk hash mismatch')
    return meta


@torch.inference_mode()
def score_chunk(model,head,pj,packet,spec,c,pins,out,pause):
    path=packet/'requests'/c['request']
    if sha256_file(path)!=c['request_sha256']:raise ValueError('request hash mismatch')
    req=json.loads(path.read_text());validate_request(req,spec,pj.width)
    entry=spec['cache']['chunks'][c['request_sha256']]
    col=ChunkCollector(entry,pj);start=time.perf_counter();tokens=0
    for n,s in enumerate(req['samples']):
        boundary(pause)
        rows=sorted(s['logit_rows']);positions=dict(zip(s['logit_rows'],s['student_positions']))
        logits=teacher_logits(model,s['prompt_ids'],rows,'cuda',head)
        if not torch.isfinite(logits).all():raise ValueError('nonfinite teacher logits')
        ids,vals,mass=pj.rows(logits)
        for j,r in enumerate(rows):
            # All rows must clear the mass floor. An unexpected low mass aborts
            # this atomic chunk instead of publishing overconfident targets.
            if mass[j]<1e-3:raise ValueError('low projectable mass; chunk withheld')
            check=logits[j].cpu().numpy() if len(col.micro)%col.stride==0 else None
            col.add(s['sample_id'],r,positions[r],ids[j],vals[j],float(mass[j]),check)
        tokens+=len(s['prompt_ids'])
        if (n+1)%200==0:print(f"{entry['chunk_id']} {n+1}/{len(req['samples'])} samples {tokens/(time.perf_counter()-start):.1f} teacher tok/s",flush=True)
    wall=time.perf_counter()-start
    topmass=np.asarray(col.vals).sum(-1); pm=np.asarray(col.mass)
    run=dict(wall_s=wall,teacher_tokens=tokens,tok_per_s=tokens/max(wall,1e-9),samples=len(req['samples']),
             attempted_positions=c['attempted_positions'],valid_positions=len(col.micro),
             dropped_structural_positions=c['dropped_structural_positions'],dropped_low_mass=0,
             drops_by_reason={**c['drops_by_reason'],'low_projectable_mass':0},
             topk_mass_percentiles={str(q):float(np.percentile(topmass,q)) for q in [0,1,5,50,95,99,100]},
             projectable_mass_percentiles={str(q):float(np.percentile(pm,q)) for q in [0,1,5,50,95,99,100]},
             peak_cuda_bytes=int(torch.cuda.max_memory_allocated()),peak_reserved_cuda_bytes=int(torch.cuda.max_memory_reserved()))
    return col.finalize(out,c['request_sha256'],pins,run)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['packet','model-dir','out','admission','weights-receipt','source-bundle']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--admission-sha256',required=True)
    p.add_argument('--admission-max-age-seconds',type=int,default=300)
    p.add_argument('--pause-file',type=Path,default=Path('E:/Tensor64/runs/PAUSE_ALL'))
    p.add_argument('--qualification-valid-positions',type=int,default=1000000)
    p.add_argument('--qualify-only',action='store_true')
    a=p.parse_args();boundary(a.pause_file)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if visible!='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9':
        raise RuntimeError('SCO-139 requires the single physical GPU1 UUID visibility')
    if sha256_file(a.admission)!=a.admission_sha256:raise ValueError('admission hash mismatch')
    adm=json.loads(a.admission.read_text())
    captured=dt.datetime.fromisoformat(adm['capturedAtUtc'].replace('Z','+00:00'))
    age=(dt.datetime.now(dt.timezone.utc)-captured).total_seconds()
    if not 0<=age<=a.admission_max_age_seconds:raise ValueError('resource admission is not fresh')
    if not all(str(v).startswith('PASS') for v in adm['checks'].values()):raise ValueError('admission has failed checks')
    weights=json.loads(a.weights_receipt.read_text())
    if weights['model']!='LiquidAI/LFM2.5-8B-A1B-Base' or weights['revision']!='6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8':
        raise ValueError('8B Base weights revision mismatch')
    a.out.mkdir(parents=True,exist_ok=True)
    for raw in a.source_bundle.read_text().splitlines():
        digest,name=raw.split('  ',1)
        if sha256_file(a.source_bundle.parent/name)!=digest:raise ValueError('source bundle mismatch: '+name)
    plan=json.loads((a.packet/'PLAN.json').read_text());spec=json.loads((a.packet/'SPEC_CANDIDATE_NOT_ADMITTED.json').read_text())
    for raw in (a.packet/'SHA256SUMS').read_text().splitlines():
        digest,name=raw.split('  ',1)
        if sha256_file(a.packet/name)!=digest:raise ValueError('packet bundle mismatch: '+name)
    if plan.get('role')!='train' or spec.get('role')!='train':raise ValueError('train role required')
    projection=a.packet/'lfm.P1_projection.npy'
    if sha256_file(projection)!=spec['projection_sha256']:raise ValueError('projection mismatch')
    if sha256_file(a.model_dir/'tokenizer.json')!=plan['teacher_tokenizer_sha256']:raise ValueError('teacher tokenizer mismatch')
    if shutil.disk_usage(a.out).free<20*(1<<30):raise RuntimeError('20 GiB E reserve')
    # The externally verified weight receipt binds the large immutable files;
    # size checks here avoid another 17GB hash scan inside the fresh-admission window.
    for f in weights['files']:
        if (a.model_dir/f['file']).stat().st_size!=f['bytes']:raise ValueError('weight size changed')
    torch.set_num_threads(8)
    model=transformers.AutoModelForCausalLM.from_pretrained(a.model_dir,dtype=torch.bfloat16,
            device_map={'':'cuda:0'},local_files_only=True,attn_implementation='sdpa').eval()
    head=Fp32Head(model);pj=FastProjector(np.load(projection),16384,'cuda')
    pins=dict(label='UNCLEAN',evidence='HOST',residuals=RESIDUALS,role='train',plan_sha256=sha256_file(a.packet/'PLAN.json'),
              projection_sha256=sha256_file(projection),projection_policy=spec['projection_policy'],
              weights_receipt_sha256=sha256_file(a.weights_receipt),source_bundle_sha256=sha256_file(a.source_bundle),
              admission_sha256=a.admission_sha256,engine=dict(torch=torch.__version__,transformers=transformers.__version__,
              model=weights['model'],revision=weights['revision'],dtype='BF16 body + FP32 head',projection='FP64 CUDA softmax/scatter with NumPy FP64 stride check',gpu_uuid=visible))
    atomic_json(a.out/'TEACHER.json',dict(weights_sha256=weights['files'][0]['sha256'],
        tokenizer_sha256=plan['teacher_tokenizer_sha256'],student_tokenizer_sha256=plan['student_tokenizer_sha256'],
        projection_sha256=pins['projection_sha256'],projection_policy=pins['projection_policy'],engine=pins['engine']))
    atomic_json(a.out/'RESIDUALS.json',RESIDUALS)
    parity=parity16(model,head,a.packet,a.out,a.pause_file)
    completed=[];qualified=False
    for c in plan['chunks']:
        meta_path=a.out/f"chunk-{c['chunk']:03d}.meta.json"
        if meta_path.exists():meta=verify_completed(meta_path,c,pins)
        else:
            boundary(a.pause_file,new_chunk=True)
            if shutil.disk_usage(a.out).free<20*(1<<30)+(512<<20):raise RuntimeError('reserve before next chunk')
            meta=score_chunk(model,head,pj,a.packet,spec,c,pins,a.out,a.pause_file)
        completed.append(dict(chunk_id=meta['chunk_id'],npz_sha256=meta['npz_sha256'],rows=meta['rows'],run=meta['run']))
        valid=sum(x['rows'] for x in completed);attempted=sum(x['run']['attempted_positions'] for x in completed)
        manifest=dict(**pins,chunks=completed,attempted_positions=attempted,valid_positions=valid,
                      complete=len(completed)==len(plan['chunks']),not_shown='No student training result, clean-data claim, or physical N64 evidence.')
        atomic_json(a.out/'MANIFEST.json',manifest)
        if not qualified and valid>=a.qualification_valid_positions:
            atomic_json(a.out/'QUALIFICATION.json',dict(**pins,attempted_positions=attempted,valid_positions=valid,
                parity16_sha256=sha256_file(a.out/'PARITY16.json'),chunks=completed,
                student_positions_per_second=attempted/sum(x['run']['wall_s'] for x in completed)))
            qualified=True
            print('QUALIFIED '+json.dumps(dict(attempted=attempted,valid=valid)),flush=True)
            if a.qualify_only:break
        print('COMMITTED '+json.dumps(dict(chunk=meta['chunk_id'],attempted=attempted,valid=valid)),flush=True)


if __name__=='__main__':main()
