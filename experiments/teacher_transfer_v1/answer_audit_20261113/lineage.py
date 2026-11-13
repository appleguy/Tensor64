#!/usr/bin/env python3
"""Trace recovered panel without emitting questions, references or model outputs."""
import argparse, collections, hashlib, json, re
from pathlib import Path
from audit import sha

def check_seal(obj, key):
    data=json.dumps({k:v for k,v in obj.items() if k!=key}, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False).encode()
    if obj.get(key)!=hashlib.sha256(data).hexdigest(): raise ValueError('seal mismatch: '+key)

def legacy_f1(a,b):
    def words(t): return collections.Counter(re.findall(r"[a-z0-9']+",t.lower()))
    ca,cb=words(a),words(b); overlap=sum((ca&cb).values())
    if not overlap:return 0.0
    p,r=overlap/sum(ca.values()),overlap/sum(cb.values())
    return 2*p*r/(p+r)

def select(rows):
    seen=set(); result=[]; ids=set()
    for r in rows:
        if r['record_id'] in ids: raise ValueError('duplicate record ID')
        ids.add(r['record_id'])
        if r.get('accepted_for_training') is False: continue
        group=r.get('pair_id') or r['record_id']
        if int(hashlib.sha256(group.encode()).hexdigest(),16)%1000>=50:continue
        q=r['turns'][0][1]
        if q not in seen: seen.add(q);result.append(r)
    if len(result)<40: raise ValueError('not enough validation prompts')
    return result[:40]

def trace(admitted, directories, loop=None, training=None):
    admitted=Path(admitted); rows=[json.loads(l) for l in admitted.read_text().splitlines() if l.strip()]; held=select(rows)
    generator=collections.Counter(); reviewer=collections.Counter(); evidence=collections.Counter(); review_files={}
    for r in held:
        path=Path(r['review_path']); actual=sha(path)
        if actual!=r['review_sha256']: raise ValueError('review digest mismatch')
        bundle=json.loads(path.read_text());check_seal(bundle,'review_bundle_sha256')
        candidates=[c for c in bundle['drafts']['candidates'] if c['candidate_id']==r['candidate_id']]
        verdicts=[v for v in bundle['reviews'] if v['candidate_id']==r['candidate_id']]
        if len(candidates)!=1 or len(verdicts)!=1: raise ValueError('ambiguous candidate/review')
        c,v=candidates[0],verdicts[0]; check_seal(c,'candidate_sha256')
        if c['candidate_sha256']!=r['candidate_sha256'] or v['candidate_sha256']!=r['candidate_sha256'] or v['verdict']!='accept': raise ValueError('candidate/review mismatch')
        if [[m['role'],m['content']] for m in c['messages']]!=r['turns']: raise ValueError('reference text mismatch')
        generator[c['generator']]+=1; reviewer[bundle['reviewer']]+=1
        evidence[(bundle['evidence_class'],str(bundle['independent_human_verification']))]+=1
        review_files[str(path)]=actual
    runs=[]
    for directory in sorted(map(Path,directories)):
        p=directory/'generations.jsonl'; data=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]; sub=[r for r in data if r['kind']=='heldout']
        if len(sub)!=40 or any(x['prompt']!=r['turns'][0][1] for x,r in zip(sub,held)): raise ValueError('panel identity mismatch: '+directory.name)
        mismatch=sum(round(legacy_f1(x['gen'],r['turns'][-1][1]),3)!=x['f1'] for x,r in zip(sub,held))
        runs.append({'name':directory.name,'generation_sha256':sha(p),'legacy_f1_mismatches':mismatch})
    result={'admitted_sha256':sha(admitted),'heldout_count':len(held),'review_file_hashes':review_files,'generator_counts':dict(generator),'reviewer_counts':dict(reviewer),'evidence_counts':{str(k):v for k,v in evidence.items()},'runs':runs,'note':'Reference texts recovered and seals checked; actual executed sft_panel_x.py and checkpoints not authenticated. F1 replay is forensic, not human quality.'}
    if loop:
        outputs=[json.loads(l) for l in Path(loop).read_text().splitlines() if l.strip()]
        admitted_q={r['turns'][0][1] for r in rows}; train_q={r['turns'][0][1] for r in (json.loads(l) for l in Path(training).read_text().splitlines() if l.strip())} if training else set()
        result['loop_sha256']=sha(loop); result['training_sha256']=sha(training) if training else None; result['loop_joins']={}
        for kind in ('evalq','trainq'):
            group=[r for r in outputs if r['kind']==kind]; questions={r['prompt'] for r in group}
            if len(group)!=len(questions): raise ValueError('duplicate loop question')
            result['loop_joins'][kind]={'rows':len(group),'exact_admitted_matches':len(questions&admitted_q),'exact_training_matches':len(questions&train_q) if training else None,'missing_row_f1':sum(r.get('f1') is None for r in group)}
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('admitted');p.add_argument('directories',nargs='+');p.add_argument('--private-references',type=Path);p.add_argument('--loop');p.add_argument('--training');a=p.parse_args()
    result=trace(a.admitted,a.directories,a.loop,a.training)
    if a.private_references:
        if any(r['legacy_f1_mismatches'] for r in result['runs']): raise ValueError('legacy scorer mismatch')
        rows=select([json.loads(l) for l in Path(a.admitted).read_text().splitlines() if l.strip()])
        with a.private_references.open('x',encoding='utf8') as f:
            for r in rows:
                f.write(json.dumps({'id':r['record_id'],'question':r['turns'][0][1],'reference':r['turns'][-1][1],'review_sha256':r['review_sha256'],'reference_provenance':'MODEL_REVIEWED_SOURCE_BOUND_UNCLEAN'},ensure_ascii=False)+'\n')
        result['private_references_sha256']=sha(a.private_references)
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__': main()
