#!/usr/bin/env python3
"""Paired comparison of frozen candidate answer-likelihood result manifests."""
import argparse
import json
import math
from pathlib import Path


def compare(a, b):
    if a['eval_sha256'] != b['eval_sha256']:
        raise ValueError('evaluation dataset hashes differ')
    ar = {r['id']: r for r in a['rows']}
    br = {r['id']: r for r in b['rows']}
    if len(ar) != len(a['rows']) or len(br) != len(b['rows']):
        raise ValueError('duplicate row identifiers')
    if ar.keys() != br.keys():
        raise ValueError('evaluated row identifiers differ')
    pairs=[]
    for key in sorted(ar):
        x,y=ar[key],br[key]
        if 'error' in x or 'error' in y:
            raise ValueError(f'unscored row {key}')
        if x['answer_tokens'] != y['answer_tokens']:
            raise ValueError(f'token counts differ for {key}; tokenizer mismatch')
        pairs.append((key,x,y))
    n=sum(x['answer_tokens'] for _,x,_ in pairs)
    if not n: raise ValueError('empty comparison')
    delta=sum((y['answer_nll']-x['answer_nll'])*x['answer_tokens'] for _,x,y in pairs)/n
    return {'status':'CANDIDATE_NOT_GOLD','eval_sha256':a['eval_sha256'],'count':len(pairs),'answer_tokens':n,'a_checkpoint_sha256':a['checkpoint_sha256'],'b_checkpoint_sha256':b['checkpoint_sha256'],'b_minus_a_token_weighted_nll':delta,'b_lower_nll_rows':sum(y['answer_nll']<x['answer_nll'] for _,x,y in pairs),'a_lower_nll_rows':sum(x['answer_nll']<y['answer_nll'] for _,x,y in pairs),'ties':sum(x['answer_nll']==y['answer_nll'] for _,x,y in pairs)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('a',type=Path);p.add_argument('b',type=Path)
    args=p.parse_args()
    print(json.dumps(compare(json.loads(args.a.read_text()),json.loads(args.b.read_text())),indent=2,sort_keys=True))

if __name__=='__main__':main()
