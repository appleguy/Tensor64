#!/usr/bin/env python3
"""Privacy-safe read-only indexing of explicit assistant messages in candidate JSONL.

Never persists message text. No arbitrary tool stdout or unscoped user data.
"""
import collections,hashlib,json,pathlib,re
ROOT=pathlib.Path(__file__).resolve().parent
items=json.loads((ROOT/'inventory.json').read_text())['native_session_candidates']['codex_jsonl']
PAT=re.compile(r'\b(tensor64|nintendo 64|n64|rsp|rdram|engram|summer.?cart|vr4300|moe|r4300|pi dma)\b',re.I)
result=[]
for item in items:
 p=pathlib.Path(item['path'])
 count=collections.Counter();matched=[];session=False
 with p.open('r',encoding='utf8',errors='replace') as f:
  for line_no,raw in enumerate(f,1):
   try:x=json.loads(raw)
   except Exception:count['invalid_json']+=1;continue
   event=x.get('type','');count[event]+=1
   payload=x.get('payload') or {}
   if event=='session_meta':
    session='tensor64' in str(payload.get('cwd','')).lower()
   if event!='response_item' or payload.get('type')!='message' or payload.get('role')!='assistant':continue
   segments=payload.get('content',[])
   parts=[s.get('text','') for s in segments if isinstance(s,dict) and s.get('type') in ('output_text','text')]
   body='\n'.join(parts).strip()
   if not body:continue
   count['assistant_text_messages']+=1
   keys=sorted(set(v.group(0).lower() for v in PAT.finditer(body)))
   if keys:
    matched.append({'line':line_no,'utf8Bytes':len(body.encode()),'sha256':hashlib.sha256(body.encode()).hexdigest(),
                    'keywords':keys,'sourceRole':'explicit_assistant','technicalFilter':True})
 result.append({'source':str(p),'source_sha256':item['sha256'],'session_header_tensor64':session,
                'counts':dict(count),'candidate_assistant_messages':matched})
out=ROOT/'codex_tech_index.json'
with out.open('x') as f:json.dump({'schema':'codex-assistant-text-metadata-v1','raw_text_exported':False,'transcript_coverage':result},f,indent=2)
print(json.dumps({'sessions':len(result),'candidate_assistant_messages':sum(len(r['candidate_assistant_messages']) for r in result),
                  'sourceByteSHA256':hashlib.sha256(out.read_bytes()).hexdigest(),
                  'per_session':[{'file':pathlib.Path(r['source']).name[:28],'header_tensor64':r['session_header_tensor64'],
                                  'assistant':r['counts'].get('assistant_text_messages',0),
                                  'technical':len(r['candidate_assistant_messages'])} for r in result]},indent=2))
