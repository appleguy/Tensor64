#!/usr/bin/env python3
"""Pin filter-v1 kept reviewed turns; no new authoring or training admission."""
import argparse,csv,hashlib,json
from pathlib import Path
from experiments.g2b_sft_design.g2b_window_replay_binding import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--kept',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rows=list(csv.reader(a.kept.open(),delimiter='\t'));before=sha(a.kept);a.out.mkdir(parents=True,exist_ok=False)
 pins={};output=[];seen=set()
 for root,unit,bundle,cid,digest in rows:
  paths=sorted((Path(root)/'units'/unit/bundle).glob('reviewed-v*.json'))
  matches=[]
  for path in paths[-1:]:
   raw=path.read_bytes();item=json.loads(raw)
   for candidate in item['drafts']['candidates']:
    if candidate['candidate_id']==cid and candidate['candidate_sha256']==digest:
     reviews=[x for x in item['reviews'] if x['candidate_id']==cid and x['candidate_sha256']==digest and x['verdict']=='accept']
     if reviews: matches.append((path,hashlib.sha256(raw).hexdigest(),candidate))
  if len(matches)!=1:raise ValueError(f'{cid}: expected exactly one accepted matching source, found {len(matches)}')
  path,source_sha,c=matches[0];key=(cid,digest)
  if key in seen:raise ValueError('duplicate kept candidate')
  seen.add(key);pins[str(path)]=source_sha
  messages=c['messages']
  if not messages or messages[-1]['role']!='assistant' or any(m['role'] not in ('system','user','assistant') for m in messages):raise ValueError('bad turns')
  output.append({'candidate_id':cid,'candidate_sha256':digest,'unit':unit,'bundle':bundle,'messages':messages,'review_path':str(path),'review_sha256':source_sha})
 if sha(a.kept)!=before or any(sha(Path(p))!=h for p,h in pins.items()):raise ValueError('source changed')
 target=a.out/'kept.jsonl'
 with target.open('x') as f:
  for item in output:f.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+'\n')
 (a.out/'manifest.json').write_text(json.dumps({'status':'filter-v1 kept; not new independent admission','kept_tsv_sha256':before,'records':len(output),'kept_jsonl_sha256':sha(target),'review_files':pins},indent=2,sort_keys=True)+'\n')
 print(len(output),sha(target))
if __name__=='__main__':main()
