#!/usr/bin/env python3
"""Create private E0 SciQ dev candidate and evaluation payload; never reads lockbox rows into output."""
import argparse, hashlib, json
from pathlib import Path
from audit import sha
PIN='3ee795b7e13d83e42273042f49b86e613b2e1309a6a6e24750cc180c1e5c89fc'

def freeze(panel, admitted, baseline):
    if sha(panel)!=PIN: raise ValueError('frozen source hash mismatch')
    rows=[]
    with open(panel,encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            if row.get('split')=='dev' and row.get('kind')=='qa': rows.append(row)
    if len(rows)!=285 or any(r.get('provenance')!='human' or r.get('source_family')!='sciq' for r in rows): raise ValueError('unexpected candidate panel')
    if len({r['id'] for r in rows})!=len(rows) or len({r['prompt'] for r in rows})!=len(rows): raise ValueError('duplicate ID or prompt')
    if any(not isinstance(r.get(k),str) or not r[k].strip() for r in rows for k in ('id','prompt','reference')): raise ValueError('missing field')
    rows.sort(key=lambda r:r['id'])
    prompts={r['prompt'] for r in rows}
    training=[json.loads(l) for l in Path(admitted).read_text().splitlines() if l.strip()]
    output=[json.loads(l) for l in Path(baseline).read_text().splitlines() if l.strip()]
    overlap={'admitted':len(prompts&{r['turns'][0][1] for r in training}),'loop_baseline':len(prompts&{r['prompt'] for r in output})}
    if any(overlap.values()): raise ValueError('candidate exact overlap')
    refs=[{'id':r['id'],'question':r['prompt'],'reference':r['reference']} for r in rows]
    payload=[{'id':r['id'],'question':r['prompt'],'kind':'e0_sciq_dev'} for r in rows]
    return refs,payload,{'source_sha256':sha(panel),'admitted_sha256':sha(admitted),'loop_baseline_sha256':sha(baseline),'rows':len(rows),'exact_prompt_overlaps':overlap,'status':'candidate only; full checkpoint exposure and semantic audit pending'}

def encode(rows): return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('admitted');p.add_argument('baseline');p.add_argument('out',type=Path);a=p.parse_args();refs,payload,meta=freeze(a.panel,a.admitted,a.baseline)
    # New directory only: do not overwrite a previously frozen candidate.
    a.out.mkdir(parents=True,exist_ok=False)
    for name,data in [('references.jsonl',encode(refs)),('questions.jsonl',encode(payload))]:
        with (a.out/name).open('x',encoding='utf8') as f:f.write(data)
        meta[name+'_sha256']=hashlib.sha256(data.encode()).hexdigest()
    with (a.out/'manifest.json').open('x',encoding='utf8') as f:json.dump(meta,f,indent=2,sort_keys=True)
    print(json.dumps(meta,sort_keys=True))
if __name__=='__main__':main()
