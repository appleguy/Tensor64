#!/usr/bin/env python3
"""HOST / UNCLEAN: train-only matched-byte panel for LFM24 quant loss vs BF16.

Prepares T64RQ002 inputs for the existing generic stagea_score executable.
No model invocation or GPU allocation. 'compare' consumes measured score rows.
"""
import argparse
import json
import math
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


def score_rows(path):
    rows={}
    with path.open() as stream:
        for line in stream:
            row=json.loads(line);key=(row['window_id'],row['token_index'])
            if key in rows:raise ValueError('duplicate score row')
            if not math.isfinite(row['gold_nll_nats']):raise ValueError('nonfinite NLL')
            rows[key]=row
    return rows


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


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    prep=sub.add_parser('prepare')
    for name in ['roles','teacher','out']:prep.add_argument('--'+name,type=Path,required=True)
    comp=sub.add_parser('compare')
    for name in ['panel','reference','candidate','out']:comp.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=prepare(a.roles,a.teacher,a.out) if a.mode=='prepare' else compare(a.panel,a.reference,a.candidate,a.out)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
