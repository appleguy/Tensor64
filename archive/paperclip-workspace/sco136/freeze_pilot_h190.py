"""HOST / UNCLEAN (Lead copy for the short-horizon KD pilot, chunks 000-075 only, H=190): verify qualified v2 targets and freeze one CPU-only snapshot.

Run --check to inspect readiness, or --freeze immediately before admitted launch.
No GPU/model invocation, lease action or producer file modification occurs here.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

ROOT=Path(r'E:\Tensor64\sco139')
CACHE=ROOT/'cache8_v2'
SOURCE=Path(r'E:\Tensor64\sco165\source_v1')
RECORD=ROOT/'reader_record'
OUT=Path(r'E:\Tensor64\cache\sco139\lightning16k_seed1996_pilotH190_snapshot_v1.json')
HORIZON=190
PILOT_CHUNKS=76
RECIPE_SHA='f4e4a8d1050f9b257e0af52cdc5e235b2717ae0aa41a9690b8db63758e4304e0'
PLAN_SHA='d38aeb5ded1d832db0344b87888272008bb0f3d0c48df2cd542866c8d1adc0ff'
BUNDLE_SHA='d2f8d00c96aebf8491ddb6334c4616c29b0e3bd2135ac53acc991e2a7ae1b443'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def pin(p):
    return {'path':os.path.relpath(p,OUT.parent),'sha256':sha(p)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--freeze',action='store_true')
    args=ap.parse_args()
    rp=SOURCE/'experiments/teacher_transfer_v1/sco140_kd_seed1996_recipe_v1.json'
    assert sha(rp)==RECIPE_SHA,'recipe changed'
    recipe=read(rp)
    receipt={'schema':'t64-sco165-qualified-snapshot-v1','label':'UNCLEAN','evidence':'HOST',
             'residuals':recipe['residuals'],'capturedAtUtc':dt.datetime.now(dt.timezone.utc).isoformat(),
             'target_root':str(CACHE),'recipe_sha256':RECIPE_SHA,'training_started':False,
             'gpu_context_created':False,'lease_acquired':False}
    metas=[m for m in sorted(CACHE.glob('chunk-*.meta.json')) if int(m.name[6:9])<PILOT_CHUNKS]
    if args.freeze and len(metas)!=PILOT_CHUNKS:
        raise SystemExit('pilot needs chunks 000-%03d complete, found %d'%(PILOT_CHUNKS-1,len(metas)))
    qualification=CACHE/'QUALIFICATION.json'
    receipt.update(qualification_exists=qualification.exists(),production_metadata_files=len(metas),
                   snapshot_exists=OUT.exists())
    if args.check or not qualification.exists():
        receipt['state']='QUALIFICATION_PRESENT' if qualification.exists() else 'QUALIFICATION_PENDING'
        print(json.dumps(receipt,sort_keys=True))
        return 0 if args.check else 2
    if OUT.exists():
        receipt.update(state='EXISTING_SNAPSHOT_PRESERVED',snapshot=pin(OUT))
        print(json.dumps(receipt,sort_keys=True))
        return 0
    import numpy as np
    from experiments.t64_quality.kd_shards_v1 import KDShardCache
    from experiments.t64_quality.train_t64cs import kd_lambda_at
    packet=ROOT/'packet';plan_path=packet/'PLAN.json';plan=read(plan_path)
    assert sha(plan_path)==PLAN_SHA and plan['role']=='train'
    assert plan['train_receipt_sha256']==recipe['roles']['train']['receipt_sha256']
    assert plan['student_tokenizer_sha256']==recipe['tokenizer']['sha256']
    original=Path(recipe['trainer_argv_template'][recipe['trainer_argv_template'].index('--window-replay')+1])
    for name,want in plan['replay_pins'].items():
        assert sha(original/name)==want,'producer replay differs: '+name
    for line in (packet/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert sha(packet/name)==expected,'native packet file changed: '+name
    bundle=ROOT/'source_bundle_v2'/'SHA256SUMS'
    assert sha(bundle)==BUNDLE_SHA
    for line in bundle.read_text().splitlines():
        expected,name=line.split('  ',1)
        assert sha(bundle.parent/name)==expected,'producer source changed: '+name
    q=read(qualification);teacher=read(CACHE/'TEACHER.json');parity=read(CACHE/'PARITY16.json')
    assert q['role']=='train' and q['label']=='UNCLEAN' and q['valid_positions']>=1000000
    assert q['plan_sha256']==PLAN_SHA and q['source_bundle_sha256']==BUNDLE_SHA
    assert sha(CACHE/'PARITY16.json')==q['parity16_sha256']
    assert sha(packet/'parity16.json')==parity['request_sha256']
    assert len(parity['documents'])==16
    for row in parity['documents']:
        assert row['rows']>0 and row['top1_agreement']==1.0 and math.isfinite(row['max_abs_logit_diff'])
        assert sha(CACHE/f"parity-doc-{row['train_item_index']:06d}.npz")==row['artifact_sha256']
    weights=ROOT/'models/LFM2.5-8B-A1B-Base/SCO139_WEIGHTS_VERIFIED.json'
    assert sha(weights)==q['weights_receipt_sha256']
    w=read(weights)
    assert w['revision']=='6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8'
    assert teacher['weights_sha256']==w['files'][0]['sha256']
    assert teacher['student_tokenizer_sha256']==recipe['tokenizer']['sha256']
    assert teacher['tokenizer_sha256']==plan['teacher_tokenizer_sha256']
    assert teacher['projection_sha256']==q['projection_sha256']==sha(packet/'lfm.P1_projection.npy')
    assert teacher['engine']==q['engine']
    rec=read(RECORD/'record_meta.json')
    assert (rec['B'],rec['S'],rec['n_micro'],rec['grad_accum'])==(32,256,24416,16)
    for key,value in read(original/'record_meta.json').items():
        assert rec[key]==value,'reader metadata changed original field: '+key
    assert sha(RECORD/'sha.npy')==recipe['data']['replay_arrays_sha256']['sha.npy']['sha256']
    expected_chunks={f"chunk-{c['chunk']:03d}":c for c in plan['chunks']}
    entries=[];attempted=0;drops={};selected_ids=set()
    for path in metas:
        meta=read(path);cid=meta['chunk_id'];expected=expected_chunks[cid]
        assert meta['role']=='train' and meta['label']=='UNCLEAN' and meta['kind']=='chunk'
        assert meta['plan_sha256']==PLAN_SHA and meta['source_bundle_sha256']==BUNDLE_SHA
        assert meta['weights_receipt_sha256']==q['weights_receipt_sha256']
        assert meta['request_sha256']==expected['request_sha256']
        assert sha(packet/'requests'/expected['request'])==meta['request_sha256']
        assert meta['engine']==teacher['engine']
        assert (meta['micro_lo'],meta['micro_hi'])==(expected['micro_lo'],expected['micro_hi'])
        payload=path.with_name(cid+'.npz')
        assert sha(payload)==meta['npz_sha256']
        entries.append({'micro_lo':meta['micro_lo'],'micro_hi':meta['micro_hi'],
                        'meta':pin(path),'payload':pin(payload)})
        selected_ids.add(cid);attempted+=meta['run']['attempted_positions']
        for reason,count in meta['run']['drops_by_reason'].items():drops[reason]=drops.get(reason,0)+count
    assert {x['chunk_id'] for x in q['chunks']}<=selected_ids
    residuals=list(dict.fromkeys(recipe['residuals']+read(CACHE/'RESIDUALS.json')))
    manifest={'schema':'t64-kd-shards-v1','label':'UNCLEAN','evidence':'HOST','role':'train',
              'residuals':residuals,'record_meta':rec,'B':32,'S':256,'n_micro':24416,'K':32,
              'student_vocab':16384,'mass_floor':0.001,'teacher':teacher,
              'record_meta_pin':pin(RECORD/'record_meta.json'),'replay_sha':pin(RECORD/'sha.npy'),
              'shards':sorted(entries,key=lambda e:e['micro_lo'])}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    candidate=OUT.with_suffix('.json.validating')
    with candidate.open('x') as f:f.write(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    try:
        cache=KDShardCache(candidate,32,256);stats=cache.validate_all()
        ys=np.load(original/'y.npy',mmap_mode='r',allow_pickle=False)
        dose_rows=labelled_valid=0;weighted_dose=0.0
        rows_by_step=np.zeros(1526,dtype=np.int64)
        lambda_by_step=np.array([kd_lambda_at(i,HORIZON,0.5,'ramp-10-90-v1') if i<HORIZON else 0.0 for i in range(1526)])
        for entry in cache.shards:
            cache._load(entry);a=cache._arrays
            labels=ys[a['micro'],a['b'],a['s']]!=65535
            valid=a['valid']&labels
            steps=a['micro']//16;lam=lambda_by_step[steps]
            labelled_valid+=int(valid.sum());dose_rows+=int((valid&(lam>0)).sum())
            weighted_dose+=float(lam[valid].sum())
            rows_by_step+=np.bincount(steps[valid],minlength=1526)
        assert dose_rows>0 and weighted_dose>0,'zero labelled KD dose'
        os.link(candidate,OUT)
    finally:
        candidate.unlink()
    receipt.update(state='FROZEN',snapshot=pin(OUT),residuals=residuals,
                   qualification=pin(qualification),teacher=pin(CACHE/'TEACHER.json'),parity=pin(CACHE/'PARITY16.json'),
                   producer_manifest=pin(CACHE/'MANIFEST.json'),plan=pin(plan_path),source_bundle=pin(bundle),
                   weights_receipt=pin(weights),native_packet_manifest=pin(packet/'SHA256SUMS'),
                   production_shards=len(entries),attempted_positions=attempted,drop_reasons=drops,
                   valid_labelled_rows=labelled_valid,nonzero_lambda_rows=dose_rows,lambda_weighted_rows=weighted_dose,
                   expected_dose_by_optimizer_step=[{'step_zero_based':int(i),'valid_labelled_rows':int(rows_by_step[i]),
                       'lambda':float(lambda_by_step[i]),'lambda_weighted_rows':float(rows_by_step[i]*lambda_by_step[i])}
                       for i in np.flatnonzero(rows_by_step)],
                   **stats)
    receipt['limitations']=['Frozen dose is expected exposure under the pinned replay/schedule, not observed optimizer execution.',
        'Parity is row selection within one HF backend; independent engine equivalence and clean-data independence are not established.']
    rp=OUT.with_name('PILOT_H190_TARGET_SNAPSHOT_UNCLEAN_v1.json')
    with rp.open('x') as f:f.write(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,sort_keys=True))
    return 0

if __name__=='__main__':raise SystemExit(main())
