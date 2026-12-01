#!/usr/bin/env python3
"""Build verified metadata-only 128-issue before/after crosswalk; never edit Paperclip."""
import collections, datetime, hashlib, json, pathlib, subprocess
R=pathlib.Path(__file__).resolve().parent
P='3fc929dc-4663-41c9-b3b4-a5022901d135'
root=R.parent
before=json.loads((R/'before/tensor64_issues.json').read_text())
post=subprocess.check_output(['pc','issue','list','--project-id',P,'--json'],text=True)
(R/'after/tensor64_issues.json').write_text(post)
after=json.loads(post)
assert len(before)==128 and len(after)>=128, (len(before),len(after))
B={x['identifier']:x for x in before};A={x['identifier']:x for x in after}
orig=json.loads((root/'CROSSWALK_tensor64_restack_20261031.json').read_text())
H={x['id']:x for x in orig}
goals=json.loads(subprocess.check_output(['pc','project','get',P,'--json'],text=True))
G={x['id']:x['title'] for x in goals['goals']}
AN={
'3fc0de97-9b61-45ed-9ae0-bd1087cacbdc':'Evidence Reviewer',
'bddd515a-8353-4133-bd35-017c22b334f3':'Tensor64 Lead',
'a4222e05-4839-4fde-bf8a-fe2b3c8a6d17':'Tensor64 Runtime',
'4e5204a3-64e9-4ae6-8ee5-9358c08ce5cc':'Tensor64 Training',
'0e203cd5-d2fc-47c3-b162-0fc73d557513':'Tensor64 Data',
'e370d991-4991-482e-84d0-3cc106ccb8e6':'Model Research',
}
FIELDS=['status','priority','assigneeAgentId','goalId','projectId']

def state(x):
 if x is None: return None
 return {k:x.get(k) for k in FIELDS}

def nkey(id):return int(id.split('-')[-1])
rows=[]
for ident in sorted(set(B)|set(A),key=nkey):
 b=B.get(ident);a=A.get(ident)
 delta={k:{'before':b.get(k) if b else None,'after':a.get(k) if a else None} for k in FIELDS if not b or not a or b.get(k)!=a.get(k)}
 historic=H.get(ident)
 rows.append({'identifier':ident,'title':(a or b)['title'], 'url':f'https://Scotts-Mac-Pro.local/SCO/issues/{ident}', 'goal_name':G.get((a or b).get('goalId'),'unknown'), 'before':state(b),'after':state(a),'changes':delta,'original_v1_before':historic['before'] if historic else None,'original_v1_after':historic['after'] if historic else None,'historical_blocked_by_from_v1':(historic['after'].get('blockedBy') if historic else []),'dependency_freshness':'v1 historical only; live edges not independently verified','evidence_class':'Paperclip metadata snapshot'})
assert len(rows)==len(A)==128
(R/'CROSSWALK_tensor64_followup_128.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
now=datetime.datetime.now(datetime.timezone.utc).isoformat()

def counts(D):return dict(sorted(collections.Counter(x['status'] for x in D.values()).items()))
changes=[x for x in rows if x['changes']]
summary={'generated_at_utc':now,'project_id':P,'visibility':'private','all_ids_preserved':set(B)==set(A),'issue_count_before':len(B),'issue_count_after':len(A),'before_counts':counts(B),'after_counts':counts(A),'changed_issue_count':len(changes),'changed_ids':[x['identifier'] for x in changes], 'original_v1_crosswalk_ids':len(H), 'goals':[{'id':i,'title':v} for i,v in G.items()], 'company_issue_count_before':len(json.loads((R/'before/company_issues.json').read_text()))}
(R/'crosswalk_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
md=['# Tensor64 128-issue complete follow-up crosswalk', '',f'Generated UTC: `{now}`. Before snapshot precedes 2026-11-01 04:04Z recovery operations; after snapshot is current at generation. Source: authenticated `pc issue list --project-id` on Mac Pro.', '',f'**Coverage: {len(B)} before, {len(A)} after; no missing/added issue IDs during the follow-up.** Status counts before `{counts(B)}`, after `{counts(A)}`. Changed issue IDs: {", ".join(x["identifier"] for x in changes)}.', '', 'The original pre-restack 125→127 migration, and its blocker-edge inventory, remain in the unchanged SCO-335 `senior-restack-crosswalk-v1` and local `restack/CROSSWALK_tensor64_restack_20261031.json`. Historic blocker edges in the JSON are labeled **v1-derived, not a current live re-query**. This table compares the 128-issue live snapshot before the follow-up to the live snapshot after it. No issue was deleted or newly created.', '', '| Issue | Title | Goal | Status before → after | Priority before → after | Owner before → after |', '|---|---|---|---|---|---|']
for x in rows:
 b=x['before'];a=x['after'];s=lambda v:'—' if v is None else str(v)
 owner=lambda v: AN.get(v,v[:8] if v else 'unassigned')
 title=x['title'].replace('|','/').replace('\n',' ')[:62]
 md.append(f"| [{x['identifier']}]({x['url']}) | {title} | {x['goal_name']} | {s(b['status'])} → {s(a['status'])} | {s(b['priority'])} → {s(a['priority'])} | {owner(b['assigneeAgentId'])} → {owner(a['assigneeAgentId'])} |")
md+=['','## Modified rows and immutable source receipts','', '```json',json.dumps({'summary':summary,'changes':[{'identifier':x['identifier'],'changes':x['changes']} for x in changes]},indent=2),'```','',f'- Baseline metadata SHA-256: `{sha(R/"before/tensor64_issues.json")}`',f'- Follow-up metadata SHA-256: `{sha(R/"after/tensor64_issues.json")}`',f'- Full crosswalk SHA-256: `{sha(R/"CROSSWALK_tensor64_followup_128.json")}`','- Original v1 crosswalk remains unchanged; reviewer originals and credential-bearing logs were not copied into this publication.']
(R/'CROSSWALK_tensor64_followup_128.md').write_text('\n'.join(md)+'\n')
print(json.dumps(summary,indent=2))
print('crosswalk sha256',sha(R/'CROSSWALK_tensor64_followup_128.json'))
