#!/usr/bin/env python3
"""HOST / UNCLEAN: prepare existing GGUF writer's 1M-position LFM24 inputs.

No model call. Reuses exactly the shared-boundary 8B train packet and P1 map.
Raw outputs are qualification inputs, never accepted as completed target shards.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lightning30b_package.prepare_cache_inputs import write_request
from lfm25_distillation_host_v1 import RESIDUALS
from tt_common import sha256_file, token_bytes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['packet','teacher','student','out']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--chunks',type=int,default=4)
    a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('refusing to overwrite native inputs')
    a.out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((a.packet/'PLAN.json').read_text())
    if plan['role']!='train' or sha256_file(a.teacher)!=plan['teacher_tokenizer_sha256'] or sha256_file(a.student)!=plan['student_tokenizer_sha256']:
        raise ValueError('train packet/tokenizer mismatch')
    projection_path=a.packet/'lfm.P1_projection.npy'
    spec=json.loads((a.packet/'SPEC_CANDIDATE_NOT_ADMITTED.json').read_text())
    if sha256_file(projection_path)!=spec['projection_sha256']:raise ValueError('projection hash mismatch')
    proj=np.load(projection_path,allow_pickle=False)
    if proj.shape!=(128000,) or proj.min() < -1 or proj.max()>=16384:raise ValueError('invalid LFM projection')
    teacher=Tokenizer.from_file(str(a.teacher));student=Tokenizer.from_file(str(a.student))
    added=teacher.get_added_tokens_decoder();vocab=teacher.get_vocab();svocab=student.get_vocab()
    flags=np.zeros(128000,dtype=np.uint8);drops=np.full(128000,5,dtype=np.uint8)
    exact=0
    for token,tid in vocab.items():
        raw=token_bytes(token) if tid not in added else None
        if (tid in added and added[tid].special) or (raw and raw[0] in (32,10,9)):flags[tid]|=2
        if tid==124900:flags[tid]|=8
        elif tid in added:flags[tid]|=4
        if raw and token in svocab and svocab[token] not in student.get_added_tokens_decoder():
            flags[tid]|=1;exact+=1
        if proj[tid]>=0:drops[tid]=0
        elif tid==124900:drops[tid]=2
        elif tid in added:drops[tid]=1
        elif not raw:drops[tid]=3
        else:drops[tid]=4
    (a.out/'projection.i32le').write_bytes(proj.astype('<i4').tobytes())
    (a.out/'teacher_flags.u8').write_bytes(flags.tobytes());(a.out/'drop_reasons.u8').write_bytes(drops.tobytes())
    samples=[];attempted=0
    for chunk in plan['chunks'][:a.chunks]:
        path=a.packet/'requests'/chunk['request']
        if sha256_file(path)!=chunk['request_sha256']:raise ValueError('canonical request hash mismatch')
        req=json.loads(path.read_text())
        if req['protocol']!='window-reset-v1_diagnostic-approved':raise ValueError('protocol mismatch')
        if any(not 0<=int(t)<128000 for s in req['samples'] for t in s['prompt_ids']+s['gold_teacher_ids']):
            raise ValueError('teacher ID outside actual LFM output vocabulary')
        samples.extend(req['samples']);attempted+=chunk['attempted_positions']
    merged=a.out/'canonical_requests.json'
    merged.write_text(json.dumps(dict(protocol='window-reset-v1_diagnostic-approved',samples=samples),separators=(',',':'))+'\n')
    rows,request_sha=write_request(merged,a.out/'requests.bin')
    if rows<1000000:raise ValueError('qualification input must have >=1M shared-boundary positions')
    manifest=dict(evidence='HOST',label='UNCLEAN',role='train',residuals=RESIDUALS,
        plan_sha256=sha256_file(a.packet/'PLAN.json'),source_projection_npy_sha256=sha256_file(projection_path),
        attempted_positions=attempted,selected_positions=rows,exact_text_token_overlap=exact,
        teacher_tokenizer_sha256=sha256_file(a.teacher),student_tokenizer_sha256=sha256_file(a.student),
        files={name:sha256_file(a.out/name) for name in ['projection.i32le','teacher_flags.u8','drop_reasons.u8','requests.bin','canonical_requests.json']},
        not_shown='Inputs only; no model load, conversion parity, quant loss, throughput, or completed target cache.')
    (a.out/'INPUTS.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
