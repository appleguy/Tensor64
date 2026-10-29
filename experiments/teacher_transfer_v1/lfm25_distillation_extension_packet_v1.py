#!/usr/bin/env python3
"""HOST / UNCLEAN: make a hash-pinned LFM extension packet from train replay.

The packet starts at micro 6120 (stream position 50,135,040) and covers at
least 100M further attempted positions. It writes only beneath the requested
output directory, requires the pinned seed-1996 replay and Lightning student
tokenizer, and keeps all tokenized text on the host where it runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lfm25_distillation_host_v1 import RESIDUALS
from teacher_cache_packet import PAD_LABEL, _body, build_plan, build_spec
from tt_common import sha256_file

REPLAY_PINS={
    'record_meta.json':'7f78eee88c108b91619db8f098d8bc64f9c88e6a92636d63a2f369bb9d635bcd',
    'left.npy':'d2d99d6b47a3d254cf05bb130d49dcfcca081764724c2158fba8be29cdc87173',
    'sha.npy':'cecc60f45e7e1ff1a2ff2a5f0f932790b5e2cda087ddbdab2f95c5e9f62ec789',
    'x.npy':'ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0',
    'y.npy':'27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6',
    'y_len.npy':'f7b9ed8c95859b4754b6acbfcddf47e01decb34b75a629f619a14ea63b35a04a',
}
STUDENT_TOKENIZER_SHA='b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98'
START_MICRO=6120
MICRO_ATTEMPTS=32*256
EVENT_RECORD_EXCLUSIONS=[1284608,1284691,1284957]
EVENT_EXCLUSION_AUTHORITY_COMMENT='3b98c8d6-6f2b-41ed-aaab-4c84de4db8a6'

def chunk_reindex_order(chunks):
    """Descending order avoids overwriting a local filename still to be read."""
    return sorted(chunks,key=lambda c:int(c['chunk']),reverse=True)

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=1,sort_keys=True)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replay',type=Path,required=True)
    ap.add_argument('--base-packet',type=Path,required=True)
    ap.add_argument('--student-tokenizer',type=Path,required=True)
    ap.add_argument('--teacher-tokenizer',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--start-micro',type=int,default=START_MICRO)
    ap.add_argument('--attempted-target',type=int,default=100_000_000)
    ap.add_argument('--chunk-micro',type=int,default=40)
    ap.add_argument('--shard-micro',type=int,default=640)
    a=ap.parse_args()
    if a.start_micro!=START_MICRO: raise ValueError('this extension is pinned to stream offset 50,135,040')
    if a.start_micro%a.chunk_micro: raise ValueError('extension start must align with chunk boundary')
    if a.attempted_target<100_000_000: raise ValueError('extension target must be at least 100M attempted positions')
    if a.out.exists(): raise FileExistsError('refusing to overwrite extension packet')
    if not a.replay.is_dir() or not a.base_packet.is_dir(): raise FileNotFoundError('replay or base packet missing')
    for name,want in REPLAY_PINS.items():
        got=sha256_file(a.replay/name)
        if got!=want: raise ValueError(f'replay pin mismatch: {name} {got}')
    if sha256_file(a.student_tokenizer)!=STUDENT_TOKENIZER_SHA: raise ValueError('matched Lightning tokenizer pin mismatch')
    base_plan=json.loads((a.base_packet/'PLAN.json').read_text())
    base_spec=json.loads((a.base_packet/'SPEC_CANDIDATE_NOT_ADMITTED.json').read_text())
    projection=a.base_packet/'lfm.P1_projection.npy';projection_meta=a.base_packet/'lfm.P1_meta.json'
    if sha256_file(projection)!=base_spec['projection_sha256']: raise ValueError('base P1 projection does not match its spec')
    if (base_plan.get('role')!='train' or base_plan.get('student_tokenizer_sha256')!=STUDENT_TOKENIZER_SHA
        or base_plan.get('teacher_tokenizer_sha256')!=sha256_file(a.teacher_tokenizer)):
        raise ValueError('base packet is not the pinned train-only Lightning packet')
    n_micro=int(np.load(a.replay/'x.npy',mmap_mode='r').shape[0])
    count=math.ceil(a.attempted_target/MICRO_ATTEMPTS)
    end=a.start_micro+count
    if end>n_micro: raise ValueError(f'extension range ends at micro {end}, beyond replay length {n_micro}')
    a.out.mkdir(parents=True,exist_ok=False)
    free=shutil.disk_usage(a.out).free
    if free<20*(1<<30)+(2<<30): raise RuntimeError('need 20 GiB reserve plus 2 GiB packet allowance')
    # Slice only the pinned train replay. The temporary copy and generated
    # requests remain under the host's E: task root; nothing is exported.
    student=Tokenizer.from_file(str(a.student_tokenizer));teacher=Tokenizer.from_file(str(a.teacher_tokenizer))
    with tempfile.TemporaryDirectory(prefix='_sco139_ext_replay_',dir=str(a.out)) as td:
        sliced=Path(td)
        for name in ['x.npy','y.npy','left.npy','y_len.npy','sha.npy']:
            arr=np.load(a.replay/name,mmap_mode='r')
            np.save(sliced/name,np.asarray(arr[a.start_micro:end]))
        shutil.copy2(a.replay/'record_meta.json',sliced/'record_meta.json')
        plan=build_plan(sliced,student,teacher,124894,124900,a.out,n_micro=count,
                        chunk_micro=a.chunk_micro,shard_micro=a.shard_micro)
    # Convert temporary local indexes into immutable full-replay coordinates.
    request_dir=a.out/'requests'
    for c in chunk_reindex_order(plan['chunks']):
        local_chunk=int(c['chunk']);global_chunk=a.start_micro//a.chunk_micro+local_chunk
        old=request_dir/c['request'];req=json.loads(old.read_text())
        for sample in req['samples']:
            micro,row=map(int,sample['sample_id'].split(':'))
            sample['sample_id']=f'{micro+a.start_micro}:{row}'
        name=f'chunk-{global_chunk:03d}.json';new=request_dir/name
        if new.exists(): raise FileExistsError(f'reindex target unexpectedly exists: {name}')
        body=_body(req['samples']);new.write_bytes(body)
        old.unlink();c.update(chunk=global_chunk,shard=(a.start_micro+local_chunk*a.chunk_micro)//a.shard_micro,
            micro_lo=a.start_micro+local_chunk*a.chunk_micro,
            micro_hi=min(end,a.start_micro+(local_chunk+1)*a.chunk_micro),request=name,
            request_bytes=len(body),request_sha256=hashlib.sha256(body).hexdigest())
        c['chunk_id']=f'chunk-{global_chunk:03d}'
        local_lo=local_chunk*a.chunk_micro;local_hi=min(count,(local_chunk+1)*a.chunk_micro)
        y=np.load(a.replay/'y.npy',mmap_mode='r')[a.start_micro+local_lo:a.start_micro+local_hi]
        valid=np.load(a.out/'valid.npy',mmap_mode='r')[local_lo:local_hi]
        attempted=int(np.count_nonzero(y!=PAD_LABEL));structural=int(valid.sum())
        rejected=(local_hi-local_lo)*32-c['samples']
        c.update(attempted_positions=attempted,structurally_valid_positions=structural,
            dropped_structural_positions=attempted-structural,
            drops_by_reason={'partial_or_invalid_utf8_window':rejected*256,
                'nonshared_boundary':attempted-structural-rejected*256,'adjacency_mismatch':0})
    sentinel_path=request_dir/'sentinel.json';sent=json.loads(sentinel_path.read_text())
    for sample in sent['samples']:
        micro,row=map(int,sample['sample_id'].split(':'));sample['sample_id']=f'{micro+a.start_micro}:{row}'
    sentinel_body=_body(sent['samples']);sentinel_path.write_bytes(sentinel_body)
    plan.update(schema='t64-cache-plan-extension-v1',n_micro=n_micro,start_micro=a.start_micro,end_micro=end,
        requested_attempted_positions=a.attempted_target,attempted_positions=sum(c['attempted_positions'] for c in plan['chunks']),
        role='train',label='UNCLEAN',residuals=RESIDUALS,evidence='HOST',
        stream_start_position=a.start_micro*MICRO_ATTEMPTS,
        event_record_exclusions=EVENT_RECORD_EXCLUSIONS,
        event_record_exclusion_authority_comment=EVENT_EXCLUSION_AUTHORITY_COMMENT,
        student_tokenizer_sha256=sha256_file(a.student_tokenizer),teacher_tokenizer_sha256=sha256_file(a.teacher_tokenizer),
        replay_pins={n:sha256_file(a.replay/n) for n in REPLAY_PINS})
    plan['sentinel'].update(request='sentinel.json',request_sha256=hashlib.sha256(sentinel_body).hexdigest())
    plan['sentinel']['chunk_id']='sentinel-extension'
    write_json(a.out/'PLAN.json',plan)
    meta=json.loads(projection_meta.read_text())
    spec=build_spec(plan,teacher=teacher,projection_npy=projection,projection_meta=meta,
        model_id='LiquidAI/LFM2.5-8B-A1B-Base',out_dir='E:\\Tensor64\\cache\\sco139\\lightning16k_seed1996_snapshot_v3',
        teacher_vocab=128000,student_vocab=16384)
    spec.update(label='UNCLEAN',residuals=RESIDUALS,role='train');spec['cache']['min_free_bytes']=20*(1<<30)
    spec['cache']['chunks'][plan['sentinel']['request_sha256']]['chunk_id']='sentinel-extension'
    write_json(a.out/'SPEC_CANDIDATE_NOT_ADMITTED.json',spec)
    shutil.copy2(a.base_packet/'parity16.json',a.out/'parity16.json')
    shutil.copy2(projection,a.out/projection.name);shutil.copy2(projection_meta,a.out/projection_meta.name)
    sums=''.join(f'{sha256_file(f)}  {f.relative_to(a.out)}\n' for f in sorted(a.out.rglob('*'))
                 if f.is_file() and f.name not in {'SHA256SUMS'} and '_sco139_ext_replay_' not in str(f))
    (a.out/'SHA256SUMS').write_text(sums,encoding='utf-8')
    print(json.dumps(dict(evidence='HOST',label='UNCLEAN',role='train',start_micro=a.start_micro,end_micro=end,
        stream_start_position=plan['stream_start_position'],attempted_positions=plan['attempted_positions'],
        valid_positions=plan['aligned_labelled_positions'],chunks=len(plan['chunks']),plan_sha256=sha256_file(a.out/'PLAN.json'),
        files_sha256=sha256_file(a.out/'SHA256SUMS'),not_shown='No teacher score, GPU admission, cache completion, clean-data, student-quality, or PHYS result.'),indent=2))

if __name__=='__main__': main()
