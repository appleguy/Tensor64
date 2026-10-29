#!/usr/bin/env python3
"""HOST / UNCLEAN: train-only matched-byte panel for LFM24 quant loss vs BF16.

Prepares T64RQ002 inputs for the existing generic stagea_score executable.
No model invocation or GPU allocation. 'compare' consumes measured score rows.
"""
import argparse
import json
import math
import random
import struct
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lfm25_distillation_host_v1 import RESIDUALS, ROLE_SHA, role_items, roundtrip
from tt_common import sha256_file


def prepare(roles,teacher_path,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError('panel output is not empty')
    out.mkdir(parents=True,exist_ok=True)
    if sha256_file(teacher_path)!='c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689':
        raise ValueError('LFM Base tokenizer mismatch')
    tok=Tokenizer.from_file(str(teacher_path));docs=[]
    with (out/'requests.bin').open('wb') as f:
        f.write(b'T64RQ002'+struct.pack('<II',2,16))
        for i,text in enumerate(role_items(roles,'train')):
            prefix=[];size=0
            for c in text:
                if size+len(c.encode())>1024:break
                prefix.append(c);size+=len(c.encode())
            window=''.join(prefix)
            try:ids,_=roundtrip(tok,window)
            except ValueError:continue
            if not ids:continue
            name=f'train-prefix-{len(docs):02d}'.encode('ascii');prompt=[124894]+ids[:-1]
            f.write(struct.pack('<III',len(name),len(prompt),len(ids)));f.write(name)
            f.write(struct.pack(f'<{len(prompt)}i',*prompt))
            for pos,gold in enumerate(ids):f.write(struct.pack('<IIiI',pos,pos,gold,gold))
            docs.append(dict(sample_id=name.decode(),train_item_index=i,utf8_bytes=size,
                             teacher_tokens=len(ids),truncated=len(window)<len(text)))
            if len(docs)==16:break
    if len(docs)!=16:raise ValueError('could not prepare 16 valid train prefixes')
    meta=dict(evidence='HOST',label='UNCLEAN',role='train',residuals=RESIDUALS,documents=docs,
        train_receipt_sha256=ROLE_SHA['train'],tokenizer_sha256=sha256_file(teacher_path),
        requests_sha256=sha256_file(out/'requests.bin'),
        method='First 16 eligible train documents, one UTF-8 prefix of <=1024 bytes each; BOS124894; every native target token scored.',
        not_shown='Request preparation only; no quality, quant loss, GPU fit or throughput measured.')
    (out/'panel.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def score_rows(path, with_order=False):
    rows={}
    order=[]
    with path.open() as stream:
        for line in stream:
            row=json.loads(line);key=(row['window_id'],row['token_index'])
            if key in rows:raise ValueError('duplicate score row')
            if not math.isfinite(row['gold_nll_nats']):raise ValueError('nonfinite NLL')
            rows[key]=row
            order.append(key)
    return (rows,order) if with_order else rows


def compare(panel_path,reference,candidate,out):
    panel=json.loads(panel_path.read_text())
    if panel.get('role')!='train':raise ValueError('train panel required')
    ref,got=score_rows(reference),score_rows(candidate)
    expected={(d['sample_id'],i) for d in panel['documents'] for i in range(d['teacher_tokens'])}
    if set(ref)!=expected or set(got)!=expected:raise ValueError('score rows do not exactly cover panel')
    if any(ref[k]['gold_teacher_id']!=got[k]['gold_teacher_id'] for k in expected):raise ValueError('gold target mismatch')
    nbytes=sum(d['utf8_bytes'] for d in panel['documents'])
    rb=sum(ref[k]['gold_nll_nats'] for k in expected)/math.log(2)/nbytes
    cb=sum(got[k]['gold_nll_nats'] for k in expected)/math.log(2)/nbytes
    result=dict(evidence='HOST',label='UNCLEAN',residuals=RESIDUALS,bytes=nbytes,positions=len(expected),
        reference_bpb=rb,candidate_bpb=cb,delta_bpb=cb-rb,passes_0_01_bpb_on_this_panel=(cb-rb)<=0.01,
        panel_sha256=sha256_file(panel_path),reference_scores_sha256=sha256_file(reference),candidate_scores_sha256=sha256_file(candidate),
        per_document_delta_bpb=[sum(got[(d['sample_id'],i)]['gold_nll_nats']-ref[(d['sample_id'],i)]['gold_nll_nats'] for i in range(d['teacher_tokens']))/math.log(2)/d['utf8_bytes'] for d in panel['documents']],
        not_shown='16 train prefixes only; not a whole-corpus quantization bound, held-out teacher quality, or 1M-position throughput qualification.')
    kl=[r['kl_nats'] for r in got.values() if 'kl_nats' in r]
    if kl:result['reference_to_candidate_kl_nats_percentiles']={str(q):float(np.percentile(kl,q)) for q in [0,1,50,95,99,100]}
    if out.exists():raise FileExistsError('refusing to overwrite measured comparison')
    out.write_text(json.dumps(result,indent=2)+'\n')
    return result


def _percentile_summary(values):
    values=[float(x) for x in values]
    return {
        'mean':float(np.mean(values)),
        'p50':float(np.percentile(values,50)),
        'p95':float(np.percentile(values,95)),
        'max':max(values),
    }


def _logp_header(path):
    size=path.stat().st_size
    with path.open('rb') as f:
        header=f.read(20)
    if len(header)!=20 or header[:8]!=b'T64LP001':
        raise ValueError(f'bad or short T64LP001 log-probability header: {path}')
    vocab,rows=struct.unpack('<IQ',header[8:20])
    if vocab<=0 or rows<=0 or size!=20+vocab*4*rows:
        raise ValueError(f'log-probability payload size/header mismatch: {path}')
    return vocab,rows


def compare_logp(panel_path,reference_rows,candidate_rows,reference_logp,candidate_logp,out,
                 eos_id,reference_model_sha256,candidate_model_sha256,quant_type,llama_cpp_revision):
    """Compare full normalized log-probability rows saved by stagea_score reference mode."""
    if out.exists():raise FileExistsError('refusing to overwrite measured comparison')
    panel=json.loads(panel_path.read_text())
    if panel.get('role')!='train':raise ValueError('train panel required')
    ref,ref_order=score_rows(reference_rows,with_order=True)
    got,got_order=score_rows(candidate_rows,with_order=True)
    expected_order=[(d['sample_id'],i) for d in panel['documents'] for i in range(d['teacher_tokens'])]
    expected=set(expected_order)
    if set(ref)!=expected or set(got)!=expected:raise ValueError('score rows do not exactly cover panel')
    if ref_order!=expected_order or got_order!=expected_order:
        raise ValueError('score row order does not match panel/log-probability order')
    if any(ref[k]['gold_teacher_id']!=got[k]['gold_teacher_id'] for k in expected_order):
        raise ValueError('gold target mismatch')
    if any(int(ref[k]['gold_teacher_id'])<0 for k in expected_order):
        raise ValueError('negative gold target')

    ref_vocab,ref_count=_logp_header(reference_logp)
    cand_vocab,cand_count=_logp_header(candidate_logp)
    if (ref_vocab,ref_count)!=(cand_vocab,cand_count):
        raise ValueError('reference/candidate log-probability shape mismatch')
    if ref_count!=len(expected_order):raise ValueError('log-probability row count does not match panel')
    if not 0<=int(eos_id)<ref_vocab:raise ValueError('EOS ID outside model vocabulary')

    nbytes=sum(int(d['utf8_bytes']) for d in panel['documents'])
    if nbytes<=0:raise ValueError('panel must contain positive UTF-8 byte count')
    ln2=math.log(2.0)
    doc_bytes={d['sample_id']:int(d['utf8_bytes']) for d in panel['documents']}
    doc_nll={d['sample_id']:[0.0,0.0] for d in panel['documents']}
    doc_rows={d['sample_id']:0 for d in panel['documents']}
    row_bytes=ref_vocab*4
    kl_values=[]
    ref_mass32=[];ref_mass64=[];cand_mass32=[];cand_mass64=[]
    cand_on_ref32=[];cand_on_ref64=[]
    top1_retained=[];top32_retained=[];top64_retained=[]
    eos_ref=[];eos_cand=[];eos_delta=[]
    tail_ref=[];tail_cand=[]
    bands_ref=[];bands_cand=[]
    per_row=[]

    with reference_logp.open('rb') as rf,candidate_logp.open('rb') as cf:
        rf.seek(20);cf.seek(20)
        for i,key in enumerate(expected_order):
            rb=rf.read(row_bytes);cb=cf.read(row_bytes)
            if len(rb)!=row_bytes or len(cb)!=row_bytes:raise ValueError('short log-probability row')
            r=np.frombuffer(rb,dtype='<f4')
            c=np.frombuffer(cb,dtype='<f4')
            if not np.isfinite(r).all() or not np.isfinite(c).all():
                raise ValueError(f'non-finite log-probability at row {i}')
            r64=r.astype(np.float64);c64=c.astype(np.float64)
            rp=np.exp(r64);cp=np.exp(c64)
            rnorm=float(rp.sum());cnorm=float(cp.sum())
            if abs(rnorm-1.0)>1e-3 or abs(cnorm-1.0)>1e-3:
                raise ValueError(f'log-probability row is not normalized at row {i}')
            kl=float(np.dot(rp,r64-c64))
            if kl < -1e-5:raise ValueError(f'negative reference-to-candidate KL at row {i}: {kl}')
            kl=max(0.0,kl)
            k32=min(32,ref_vocab);k64=min(64,ref_vocab)
            ri32=np.argpartition(r,int(ref_vocab-k32))[-k32:]
            ci32=np.argpartition(c,int(ref_vocab-k32))[-k32:]
            ri64=np.argpartition(r,int(ref_vocab-k64))[-k64:]
            ci64=np.argpartition(c,int(ref_vocab-k64))[-k64:]
            r1=int(np.argmax(r));c1=int(np.argmax(c))
            rm32=float(rp[ri32].sum());rm64=float(rp[ri64].sum())
            cm32=float(cp[ci32].sum());cm64=float(cp[ci64].sum())
            cr32=float(cp[ri32].sum());cr64=float(cp[ri64].sum())
            overlap32=len(set(map(int,ri32)).intersection(map(int,ci32)))/k32
            overlap64=len(set(map(int,ri64)).intersection(map(int,ci64)))/k64
            er=float(rp[int(eos_id)]);ec=float(cp[int(eos_id)])
            ref_top1=float(rp[r1]);cand_top1=float(cp[c1])
            bands_ref.append([ref_top1,rm32-ref_top1,rm64-rm32,max(0.0,1.0-rm64)])
            bands_cand.append([cand_top1,cm32-cand_top1,cm64-cm32,max(0.0,1.0-cm64)])
            wid,tok=key
            rr=ref[key];cc=got[key]
            gold_id=int(rr['gold_teacher_id'])
            if not 0<=gold_id<ref_vocab:raise ValueError(f'gold target outside model vocabulary at row {i}')
            if abs(float(rr['gold_nll_nats'])+r64[gold_id])>2e-4:
                raise ValueError(f'reference JSONL NLL disagrees with log-probability at row {i}')
            if abs(float(cc['gold_nll_nats'])+c64[gold_id])>2e-4:
                raise ValueError(f'candidate JSONL NLL disagrees with log-probability at row {i}')
            doc_nll[wid][0]+=float(rr['gold_nll_nats'])
            doc_nll[wid][1]+=float(cc['gold_nll_nats'])
            doc_rows[wid]+=1
            kl_values.append(kl);ref_mass32.append(rm32);ref_mass64.append(rm64)
            cand_mass32.append(cm32);cand_mass64.append(cm64)
            cand_on_ref32.append(cr32);cand_on_ref64.append(cr64)
            top1_retained.append(r1==c1);top32_retained.append(overlap32);top64_retained.append(overlap64)
            eos_ref.append(er);eos_cand.append(ec);eos_delta.append(ec-er)
            tail_ref.append(max(0.0,1.0-rm64));tail_cand.append(max(0.0,1.0-cm64))
            per_row.append({
                'window_id':wid,'token_index':tok,'kl_bf16_to_quant_nats':kl,
                'reference_top32_mass':rm32,'reference_top64_mass':rm64,
                'candidate_top32_mass':cm32,'candidate_top64_mass':cm64,
                'candidate_mass_on_reference_top32':cr32,'candidate_mass_on_reference_top64':cr64,
                'top1_retained':bool(r1==c1),'top32_overlap_fraction':overlap32,
                'top64_overlap_fraction':overlap64,'reference_eos_mass':er,'candidate_eos_mass':ec,
                'reference_to_candidate_normalization_sum':[rnorm,cnorm],
            })

        if rf.read(1) or cf.read(1):raise ValueError('trailing log-probability data')
    per_doc=[]
    for d in panel['documents']:
        wid=d['sample_id'];rb,cb=doc_nll[wid]
        if doc_rows[wid]!=int(d['teacher_tokens']):raise ValueError(f'gold score row mismatch for {wid}')
        per_doc.append({'window_id':wid,'utf8_bytes':doc_bytes[wid],
            'reference_bpb':rb/ln2/doc_bytes[wid],'candidate_bpb':cb/ln2/doc_bytes[wid],
            'delta_bpb':(cb-rb)/ln2/doc_bytes[wid]})
    ref_nll=sum(x[0] for x in doc_nll.values());cand_nll=sum(x[1] for x in doc_nll.values())
    deltas=[x[1]-x[0] for x in doc_nll.values()]
    byte_weights=[doc_bytes[k] for k in doc_nll]
    rng=random.Random(265);boot=[];n=len(deltas)
    for _ in range(10000):
        sample=[rng.randrange(n) for _ in range(n)]
        denom=sum(byte_weights[i] for i in sample)
        boot.append(sum(deltas[i] for i in sample)/ln2/denom)
    boot.sort()
    result={
        'schema':'lfm25-quant-full-logp-panel-v1','evidence':'HOST','label':'UNCLEAN','residuals':RESIDUALS,
        'role':'train','panel_sha256':sha256_file(panel_path),'requests_sha256':panel.get('requests_sha256'),
        'reference_rows_sha256':sha256_file(reference_rows),'candidate_rows_sha256':sha256_file(candidate_rows),
        'reference_logp_sha256':sha256_file(reference_logp),'candidate_logp_sha256':sha256_file(candidate_logp),
        'reference_model_sha256':reference_model_sha256,'candidate_model_sha256':candidate_model_sha256,
        'candidate_quant_type':quant_type,'llama_cpp_revision':llama_cpp_revision,
        'vocabulary_size':ref_vocab,'eos_id':int(eos_id),'positions':len(expected_order),'utf8_bytes':nbytes,
        'reference_bpb':ref_nll/ln2/nbytes,'candidate_bpb':cand_nll/ln2/nbytes,
        'delta_bpb':(cand_nll-ref_nll)/ln2/nbytes,
        'passes_0_01_bpb_on_this_panel':((cand_nll-ref_nll)/ln2/nbytes)<=0.01,
        'paired_document_bootstrap':{'replicates':10000,'seed':265,'confidence':0.95,
            'unit':'document','method':'percentile pooled-BPB delta','delta_bpb_ci':[boot[249],boot[9749]]},
        'per_document_bpb':per_doc,
        'kl_bf16_to_quant_nats_per_position':_percentile_summary(kl_values),
        'teacher_mass':{
            'reference_own_top32':_percentile_summary(ref_mass32),
            'reference_own_top64':_percentile_summary(ref_mass64),
            'quant_own_top32':_percentile_summary(cand_mass32),
            'quant_own_top64':_percentile_summary(cand_mass64),
            'reference_tail_after64':_percentile_summary(tail_ref),
            'quant_tail_after64':_percentile_summary(tail_cand),
            'quant_mass_on_reference_top32':_percentile_summary(cand_on_ref32),
            'quant_mass_on_reference_top64':_percentile_summary(cand_on_ref64),
            'reference_rank_bands_mean_top1_2to32_33to64_tail':np.mean(bands_ref,axis=0).tolist(),
            'quant_rank_bands_mean_top1_2to32_33to64_tail':np.mean(bands_cand,axis=0).tolist(),
        },
        'retention':{
            'top1_match_rate':float(np.mean(top1_retained)),
            'top32_overlap_fraction':float(np.mean(top32_retained)),
            'top64_overlap_fraction':float(np.mean(top64_retained)),
        },
        'eos_mass':{'reference':_percentile_summary(eos_ref),'quant':_percentile_summary(eos_cand),
            'quant_minus_reference':_percentile_summary(eos_delta)},
        'per_position':per_row,
        'not_shown':'Sixteen train prefixes only; no source-disjoint extension, routed-expert statistics, projected cache write/serialization, matched-student ablation, clean-data claim, EMU/SIM result, or PHYS Nintendo 64 result.',
    }
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    prep=sub.add_parser('prepare')
    for name in ['roles','teacher','out']:prep.add_argument('--'+name,type=Path,required=True)
    comp=sub.add_parser('compare')
    for name in ['panel','reference','candidate','out']:comp.add_argument('--'+name,type=Path,required=True)
    full=sub.add_parser('compare-logp')
    for name in ['panel','reference-rows','candidate-rows','reference-logp','candidate-logp','out']:
        full.add_argument('--'+name,type=Path,required=True)
    full.add_argument('--eos-id',type=int,required=True)
    full.add_argument('--reference-model-sha256',required=True)
    full.add_argument('--candidate-model-sha256',required=True)
    full.add_argument('--quant-type',required=True)
    full.add_argument('--llama-cpp-revision',required=True)
    a=p.parse_args()
    if a.mode=='prepare':result=prepare(a.roles,a.teacher,a.out)
    elif a.mode=='compare':result=compare(a.panel,a.reference,a.candidate,a.out)
    else:
        result=compare_logp(a.panel,a.reference_rows,a.candidate_rows,a.reference_logp,a.candidate_logp,a.out,
            a.eos_id,a.reference_model_sha256,a.candidate_model_sha256,a.quant_type,a.llama_cpp_revision)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
