#!/usr/bin/env python3
"""Offline fixed-prompt scorer; inputs are private JSON, output contains aggregates only."""
import argparse, collections, hashlib, itertools, json, re, statistics
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(value): return isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) is not None
def unique(rows, key):
    d = {}
    for r in rows:
        k = r.get(key)
        if not isinstance(k, str) or not k.strip() or k in d: raise ValueError('missing or duplicate '+key)
        d[k] = r
    if not d: raise ValueError('empty input')
    return d

def f1(a,b):
    def tok(s): return re.findall(r'\w+', s.lower())
    a,b=tok(a),tok(b); common=sum((collections.Counter(a)&collections.Counter(b)).values())
    return 2*common/(len(a)+len(b)) if a and b else float(a==b)

def score(data):
    # Declared provenance is a gate, not independent verification of the declaration.
    if data.get('reference_provenance') != 'independent_human' or not digest(data.get('reference_source_sha256')) or not digest(data.get('exposure_source_sha256')):
        raise ValueError('independent human reference and exposure provenance required')
    refs=unique(data['references'],'id'); exposure=data['exposed_ids']
    if len(exposure)!=len(set(exposure)): raise ValueError('duplicate exposed id')
    if set(refs)&set(exposure): raise ValueError('heldout intersects exposure')
    for r in refs.values():
        if not isinstance(r.get('reference'),str) or not r['reference'].strip(): raise ValueError('absent reference')
    arms=data['arms']; seeds=data['seeds']
    if len(arms)!=2 or len(set(arms))!=2 or len(seeds)<2 or len(seeds)!=len(set(seeds)): raise ValueError('need two arms and distinct paired seeds')
    runs=data['runs']; expected={(a,s) for a in arms for s in seeds}; seen=set(); means={a:{} for a in arms}; checkpoints=set()
    for run in runs:
        key=(run['arm'],run['seed'])
        if key not in expected or key in seen: raise ValueError('unexpected or duplicate run')
        seen.add(key)
        if any(not digest(run.get(k)) for k in ('checkpoint_sha256','source_sha256','base_checkpoint_sha256','architecture_sha256','tokenizer_sha256')): raise ValueError('malformed run provenance')
        if run['checkpoint_sha256'] in checkpoints: raise ValueError('duplicate checkpoint across runs')
        checkpoints.add(run['checkpoint_sha256'])
        settings=run.get('generation_settings')
        if not isinstance(settings,dict) or settings.get('sampler') not in ('greedy','t75') or not all(type(settings.get(k)) is int and settings[k]>0 for k in ('context_tokens','max_new_tokens')) or not all(digest(settings.get(k)) for k in ('prompt_template_sha256','decode_impl_sha256')): raise ValueError('incomplete generation settings')
        rows=unique(run['outputs'],'id')
        if rows.keys()!=refs.keys(): raise ValueError('question key mismatch')
        if any(not isinstance(r.get('answer'),str) for r in rows.values()): raise ValueError('missing answer')
        means[key[0]][key[1]]=statistics.mean(f1(rows[k]['answer'],refs[k]['reference']) for k in refs)
    if seen!=expected: raise ValueError('missing run')
    if any(len({r[k] for r in runs})!=1 for k in ('base_checkpoint_sha256','architecture_sha256','tokenizer_sha256')): raise ValueError('incompatible checkpoint lineage')
    # Compare generation settings across all runs; no silent config selection.
    if len({json.dumps(r['generation_settings'],sort_keys=True) for r in runs})!=1: raise ValueError('generation settings mismatch')
    diffs=[means[arms[1]][s]-means[arms[0]][s] for s in seeds]
    # Exact seed-cluster percentile bootstrap; bounded to avoid accidental explosion.
    if len(seeds)**len(seeds)>1000000: raise ValueError('too many exact bootstrap combinations')
    boot=sorted(statistics.mean(x) for x in itertools.product(diffs,repeat=len(diffs)))
    def q(p):
        x=(len(boot)-1)*p; lo=int(x); return boot[lo]+(boot[min(lo+1,len(boot)-1)]-boot[lo])*(x-lo)
    return {'estimand':'fixed-prompt mean token F1; second arm minus first, paired training seeds', 'per_arm_seed':means,'difference':statistics.mean(diffs),'seed_cluster_percentile_95':[q(.025),q(.975)],'n_prompts':len(refs),'n_seeds':len(seeds),'uncertainty_note':'Very weak seed-cluster uncertainty with two seeds.' if len(seeds)==2 else 'Fixed prompts; intervals do not represent prompt-population uncertainty.'}

def inventory(root):
    root=Path(root); baseline=root/'loop-sqce11/generations.jsonl'; loop=[json.loads(l) for l in baseline.open()]; groups={k:{x['prompt'] for x in loop if x['kind']==k} for k in ('evalq','trainq')}; result=[]
    for folder in sorted(root.glob('panel-*'))+sorted(root.glob('loop-*')):
        p=folder/'generations.jsonl'; s=folder/'summary.json'
        if not p.is_file(): continue
        rows=[json.loads(l) for l in p.open()]; by={}
        for kind in sorted({x['kind'] for x in rows}):
            sub=[x for x in rows if x['kind']==kind]; ids=[x['prompt'] for x in sub]
            by[kind]={'rows':len(sub),'duplicate_prompt_ids':len(ids)-len(set(ids)),'missing_f1':sum(x.get('f1') is None for x in sub),'present_references':sum(bool(x.get('reference')) for x in sub),'exact_evalq_overlap':len(set(ids)&groups['evalq']),'exact_trainq_overlap':len(set(ids)&groups['trainq'])}
        sm=json.loads(s.read_text()) if s.is_file() else {}
        result.append({'directory':folder.name,'generation_sha256':sha(p),'summary_sha256':sha(s) if s.is_file() else None,'sampler':sm.get('sampler'),'groups':by})
    return {'identity':'exact UTF-8 prompt string; not semantic exposure','baseline_sha256':sha(baseline),'baseline_sizes':{k:len(v) for k,v in groups.items()},'runs':result}

def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['inventory','score']);p.add_argument('path');a=p.parse_args()
    print(json.dumps(inventory(a.path) if a.mode=='inventory' else score(json.loads(Path(a.path).read_text())),indent=2,sort_keys=True))
if __name__=='__main__': main()
