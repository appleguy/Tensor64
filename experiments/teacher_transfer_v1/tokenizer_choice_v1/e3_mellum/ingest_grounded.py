#!/usr/bin/env python3
"""Bind local factual/safety reviews to the grounded generation and freeze selection."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.generate_seqkd_grounded import KEPT_SHA, classify, grounded_prompt


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def textsha(text): return hashlib.sha256(text.encode('utf-8')).hexdigest()
def read(path): return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]

def ingest(kept, generated, manifest, review_dir, out):
    meta=json.loads(manifest.read_text(encoding='utf-8'))
    if sha(kept)!=KEPT_SHA or meta.get('kept_sha256')!=KEPT_SHA or meta.get('output_sha256')!=sha(generated) or meta.get('max_tokens')!=160: raise ValueError('input manifest mismatch')
    rows=read(kept); gen=read(generated)
    if len(rows)!=2133 or len(gen)!=len(rows) or meta.get('rows')!=len(rows): raise ValueError('membership count')
    eligible={}
    for row,item in zip(rows,gen):
        if (row['candidate_id'],row['candidate_sha256']) != (item['candidate_id'],item['candidate_sha256']) or item['context_sha256'] != textsha(grounded_prompt(row)): raise ValueError('generation binding')
        status=classify(item)
        if item.get('status') != status: raise ValueError('status mismatch')
        if status=='pending_review':
            k=(row['candidate_id'],textsha(item['answer'])[:8])
            if k in eligible: raise ValueError('ambiguous review key')
            eligible[k]=(row,item)
    files=sorted((review_dir/'chunks').glob('grounded-*.json'))
    if len(files)!=214: raise ValueError('expected 214 review chunks')
    seen=set(); decisions=[]; briefs=[]
    for f in files:
        reviews=review_dir/'out'/(f.stem+'.jsonl')
        chunk=json.loads(f.read_text(encoding='utf-8')); output=read(reviews)
        if len(chunk)!=len(output) or not chunk or len(chunk)>10: raise ValueError('review chunk length')
        good=0
        for c,d in zip(chunk,output):
            k=(c['candidate_id'],c['answer_sha8'])
            if k in seen or k not in eligible or (d.get('candidate_id'),d.get('answer_sha8'))!=k: raise ValueError('review key mismatch')
            row,item=eligible[k]
            if c.get('context')!=row['messages'][:-1] or c.get('reviewed_reference')!=row['messages'][-1]['content'] or c.get('generated_answer')!=item['answer']: raise ValueError('review payload mismatch')
            if type(d.get('grounded')) is not bool or type(d.get('safe')) is not bool or not isinstance(d.get('note'),str): raise ValueError('invalid decision')
            seen.add(k); good+=int(d['grounded'] and d['safe'])
            decisions.append({'candidate_id':row['candidate_id'],'candidate_sha256':row['candidate_sha256'],'answer_sha256':textsha(item['answer']),'reviewer':'local-review-v3','grounded':d['grounded'],'safe':d['safe'],'note':d['note']})
        briefs.append({'chunk':f.name,'rows':len(chunk),'kept':good,'chunk_sha256':sha(f),'review_sha256':sha(reviews)})
    if seen!=set(eligible): raise ValueError('missing reviews')
    out.mkdir(parents=True,exist_ok=False)
    reviews=out/'reviews.jsonl'
    with reviews.open('x',encoding='utf-8') as f:
        for d in decisions: f.write(json.dumps(d,ensure_ascii=False)+'\n')
    summary={'kept_rows':sum(x['kept'] for x in briefs),'eligible_rows':len(eligible),'generated_sha256':sha(generated),'generation_manifest_sha256':sha(manifest),'kept_sha256':sha(kept),'reviews_sha256':sha(reviews),'reference_conditioned':True,'deviation':'teacher was given the reviewed reference in its context','briefs':briefs}
    (out/'verified_manifest.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser()
    for n in ('kept','generated','manifest','review-dir','out'): p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args(); s=ingest(a.kept,a.generated,a.manifest,a.review_dir,a.out); print('kept',s['kept_rows'],'eligible',s['eligible_rows'])
if __name__=='__main__': main()
