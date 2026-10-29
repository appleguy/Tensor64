#!/usr/bin/env python3
"""HOST: prepare train-only LFM cache requests bound to the seed-1996 CE replay."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lfm25_distillation_host_v1 import RESIDUALS, ROLE_SHA, role_items
from teacher_cache_packet import build_plan, build_spec
from teacher_p1_map import build_p1, npy_bytes
from tt_common import sha256_file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['roles','record','student','teacher','out']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--n-micro',type=int,default=6104)
    p.add_argument('--chunk-micro',type=int,default=40)
    a=p.parse_args()
    if sha256_file(a.record/'record_meta.json')!='7f78eee88c108b91619db8f098d8bc64f9c88e6a92636d63a2f369bb9d635bcd':
        raise ValueError('not the pinned seed-1996 train replay receipt')
    if (a.out/'PLAN.json').exists():raise FileExistsError('packet already exists')
    a.out.mkdir(parents=True,exist_ok=True)
    if sha256_file(a.student)!='b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98':
        raise ValueError('matched CE tokenizer mismatch')
    student=Tokenizer.from_file(str(a.student));teacher=Tokenizer.from_file(str(a.teacher))
    proj,meta=build_p1(a.student,a.teacher,128000,{124900:0})
    pp=a.out/'lfm.P1_projection.npy';pp.write_bytes(npy_bytes(proj))
    (a.out/'lfm.P1_meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    plan=build_plan(a.record,student,teacher,124894,124900,a.out,n_micro=a.n_micro,chunk_micro=a.chunk_micro)
    # Binding: these are trainer replay windows, not the selection/confirmation roles.
    y=np.load(a.record/'y.npy',mmap_mode='r')
    valid=np.load(a.out/'valid.npy',mmap_mode='r')
    for c in plan['chunks']:
        lo,hi=c['micro_lo'],c['micro_hi']
        c['attempted_positions']=int((y[lo:hi]!=65535).sum())
        c['structurally_valid_positions']=int(valid[lo:hi].sum())
        c['dropped_structural_positions']=c['attempted_positions']-c['structurally_valid_positions']
        # These pinned replay rows have 256 labels each. Thus missing request
        # samples are whole-window rejections, separately from boundary drops.
        if not np.all(y[lo:hi]!=65535):raise ValueError('unexpected padding in pinned replay')
        rejected_windows=(hi-lo)*32-c['samples']
        c['drops_by_reason']={'partial_or_invalid_utf8_window':rejected_windows*256,
            'nonshared_boundary':c['dropped_structural_positions']-rejected_windows*256,
            'adjacency_mismatch':0}
    plan.update(evidence='HOST',label='UNCLEAN',residuals=RESIDUALS,role='train',
                train_receipt_sha256=ROLE_SHA['train'],student_tokenizer_sha256=sha256_file(a.student),
                teacher_tokenizer_sha256=sha256_file(a.teacher),
                replay_pins={n:sha256_file(a.record/n) for n in ['record_meta.json','x.npy','y.npy','y_len.npy','sha.npy']})
    (a.out/'PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    spec=build_spec(plan,teacher=teacher,projection_npy=pp,projection_meta=meta,
                    model_id='LiquidAI/LFM2.5-8B-A1B-Base',out_dir='E:\\Tensor64\\sco139\\cache8',
                    teacher_vocab=128000,student_vocab=16384)
    spec['cache']['min_free_bytes']=20*(1<<30)
    spec.update(label='UNCLEAN',residuals=RESIDUALS,role='train')
    (a.out/'SPEC_CANDIDATE_NOT_ADMITTED.json').write_text(json.dumps(spec,indent=2)+'\n')
    parity=[]
    for i,text in enumerate(role_items(a.roles,'train')):
        if len(parity)>=16:break
        ids=teacher.encode(text,add_special_tokens=False).ids
        if set(ids)&set(teacher.get_added_tokens_decoder()):continue
        prompt=[124894]+ids[:512]
        rows=np.linspace(0,len(prompt)-1,min(16,len(prompt)),dtype=int).tolist()
        parity.append(dict(train_item_index=i,prompt_ids=prompt,logit_rows=rows,
                           source_teacher_tokens=len(ids),truncated=len(ids)>512))
    (a.out/'parity16.json').write_text(json.dumps(dict(role='train',label='UNCLEAN',residuals=RESIDUALS,samples=parity))+'\n')
    sums=''.join(f'{sha256_file(f)}  {f.relative_to(a.out)}\n' for f in sorted(a.out.rglob('*')) if f.is_file() and f.name!='SHA256SUMS')
    (a.out/'SHA256SUMS').write_text(sums)
    print(json.dumps(dict(label='UNCLEAN',evidence='HOST',attempted_positions=sum(c['attempted_positions'] for c in plan['chunks']),
        structurally_valid_positions=int(valid.sum()),plan_sha256=sha256_file(a.out/'PLAN.json'),
        files_manifest_sha256=sha256_file(a.out/'SHA256SUMS'),chunks=len(plan['chunks']))),flush=True)


if __name__=='__main__':main()
