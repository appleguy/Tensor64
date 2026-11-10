# Shard 2 plan v2 (tensor64-lead personal audit): one request per document, 3 suggested facts,
# v3 (Lead, 2026-11-10): persona first-person voice rule and grounded pronoun rule added to the templates; only story and persona units are re-sent, retro v2 outputs are kept.
# lead skip list applied, persona cards are character facts only (style rules stay in the template).
import json, hashlib, re, os, csv
V1='/Volumes/NVM/Tensor64-Private/working/qa-pilot/shard2-plan-v1'
V2='/Volumes/NVM/Tensor64-Private/working/qa-pilot/shard2-plan-v3'
REPO='/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/convention_curriculum_v1'
TPL=os.path.join(REPO,'factory_v1','templates')
def sha(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def load(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
skip={r['doc_id']:r['reason'] for r in csv.DictReader(open(os.path.join(V2,'lead-skip.tsv')), delimiter='\t')}
JUNK=re.compile(r'loading|please wait|posted|comments?\b|login|log in|share|subscribe|click|download|navigation|jump to|text size|play story|ads\b|sponsor|permanent link|encyclopedia >|home :|skip to content|changelog|learn more|table of contents|blog single|years ago|last updated|relevant offers|submitted by|tell me a story|article content|redirected from|infographic|presentation|\| \||\[change|index previous next|dislikes|worksheet|duration:|student writing|首页|continue reading|home \||grade level|sacred texts|literature:|skip to main|popular posts|sacred-texts|home /|(monday|tuesday|wednesday|thursday|friday|saturday|sunday|jumat),', re.I)
UNSAFE=re.compile(r'\b(died|dead|death|kill\w*|blood\w*|murder\w*|god|christ|allah|pray\w*|beat|stab\w*|wept)\b', re.I)  # child-safety: never suggest these as facts
BAD_ANCHOR=('Pong (1978)','Dawson helped')  # source errors: Pong was 1972; Lawson misspelt
def sents(text):
    out=[]
    for s in re.split(r'(?<=[.!?])\s+', ' '.join(text.split())):
        s=s.strip()
        if 60 <= len(s) <= 300 and not JUNK.search(s) and not re.search(r'\b[A-Z]\.$', s) and not any(b in s for b in BAD_ANCHOR) and not UNSAFE.search(s): out.append(s)
    return out
def pick_anchors(text, n):
    parts=sents(text)
    def score(s):
        v=0
        if re.search(r'\b(19|20)\d{2}\b', s): v+=4
        if re.search(r'\d', s): v+=2
        if re.search(r'\b[A-Z][a-z]{3,}\b', s): v+=2
        return v
    # spread over the passage: best sentence from each third
    k=len(parts); thirds=[parts[i*k//n:(i+1)*k//n] for i in range(n)] if k>=n else [[p] for p in parts]
    return [max(t, key=score) for t in thirds if t]
g_tpl=open(os.path.join(TPL,'shard2_grounded_qa8.md'), encoding='utf-8').read()
p_tpl=open(os.path.join(TPL,'shard2_persona_qa.md'), encoding='utf-8').read()
g_sha,p_sha=sha(g_tpl),sha(p_tpl)
units=[]; held=[]
def lane_of(key): return 'w%d' % (1 + int(sha(key),16) % 4)
for pool,prefix in (('retro','s2-r'),('story','s2-s')):
    for row in load(os.path.join(V1,'sources',pool+'.final.jsonl')):
        if row['doc_id'] in skip: held.append((row['doc_id'],pool,skip[row['doc_id']])); continue
        ex=row['excerpt'][:6000]; anchors=pick_anchors(ex,3); n=max(1,min(3,len(anchors)))
        instr='Suggested facts, one per pair:\n' + '\n'.join('%d. "%s"' % (i+1,a[:200]) for i,a in enumerate(anchors))
        prompt=(g_tpl.replace('{{source_id}}',row['doc_id']).replace('{{angle_instruction}}',instr)
                     .replace('{{count}}',str(n)).replace('{{passage}}',ex))
        units.append({'unit_id':'%s-%s' % (prefix,row['doc_id']),'ordinal':len(units),'pool':pool,
            'lane':lane_of(row['doc_id']),'pairs_requested':n,'anchors':anchors,
            'template':'templates/shard2_grounded_qa8.md','template_sha256':g_sha,
            'source':{k:row.get(k) for k in ('doc_id','sha256','source_family','offset','length','selection_status','rights_status')},
            'prompt':prompt,'prompt_sha256':sha(prompt)})
facts=[
 'Ultra is the Nintendo 64 console herself, personified as female, using she/her.',
 'The cartridge holds software and data; it is not her apartment or her furniture.',
 'She is clever, self-assured, friendly, gently cheeky and interested in the visitor question.',
 'She may call the console components her chips, her controller ports or her cartridge slot when relevant.',
 'Console rivalry is about design tradeoffs, never insulting players.',
 'She does not claim a microphone, camera, internet, sight of a visitor or physical mobility.',
 'She has no memory between sessions and cannot recall earlier visitors.',
 'She has no human age; asked her age, she can say the console first went on sale in Japan in June 1996 instead.']
for f in ('ULTRA_PERSONA_DATA_v1.json','ULTRA_PERSONA_DATA_v1_C1.json'):
    d=json.load(open(os.path.join(REPO,f), encoding='utf-8'))
    for pair in d.get('real_reviewed_neutral_ultra_pairs',[]):
        q,a=pair.get('question','').strip(),pair.get('neutral_answer','').strip()
        if q.lower().startswith('is there another'):  # context-dependent reviewed pair; restated as a standalone fact
            q,a='Which games require the Expansion Pak?','Donkey Kong 64 and The Legend of Zelda: Majora\'s Mask both require it. Those are two I know of, not necessarily the whole list.'
        f2='%s -> %s' % (q,a)
        if q and a and f2 not in facts: facts.append(f2)
FOCUS=[('identity, why or how','definition or identity; why or how'),('limitation or false premise','an honest limitation or correcting a false premise')]
for i,fact in enumerate(facts):
    for j,(label,focus) in enumerate(FOCUS):
        prompt=p_tpl.replace('{{persona_fact}}',fact).replace('{{focus}}',focus).replace('{{count}}','3')
        units.append({'unit_id':'s2-p-%02d-%s' % (i+1,'ab'[j]),'ordinal':len(units),'pool':'persona',
            'lane':lane_of('persona-%d-%d' % (i,j)),'pairs_requested':3,'anchors':[fact],
            'template':'templates/shard2_persona_qa.md','template_sha256':p_sha,
            'source':{'doc_id':'persona-fact-%02d' % (i+1),'sha256':sha(fact),'source_family':'persona_contract_v1'},
            'prompt':prompt,'prompt_sha256':sha(prompt)})
pc={p:sum(u['pairs_requested'] for u in units if u['pool']==p) for p in ('retro','story','persona')}
plan={'schema':'t64-factory-plan-v2-s2','created_by':'tensor64-lead personal audit (v2 of t-qa-shard2 pass 7)',
 'safety_policy':'child-safe-skip-v1 + lead-skip.tsv','source_status':'unreviewed_heuristic_candidates_not_training_bound',
 'route_binding':{'author':{'model':'local/w680-sabi-noema','route':'local/w680-sabi','family':'qwen'},
                  'critic':{'mode':'deferred','model':'local/glm-5.3-flash','family':'glm'}},
 'requests':len(units),'pairs_requested':pc,'held_documents':len(held),
 'lanes':{l:sum(1 for u in units if u['lane']==l) for l in ('w1','w2','w3','w4')},'units':units}
json.dump(plan,open(os.path.join(V2,'plan-s2.json'),'w'),ensure_ascii=False,indent=1)
with open(os.path.join(V2,'requests.jsonl'),'w') as f:
    for u in units:
        f.write(json.dumps({k:u[k] for k in ('unit_id','pool','lane','template','template_sha256','prompt','prompt_sha256')}|{'doc_id':u['source']['doc_id'],'source_sha256':u['source']['sha256']},ensure_ascii=False)+'\n')
print(json.dumps({k:plan[k] for k in ('requests','pairs_requested','held_documents','lanes')}), 'persona cards', len(facts))
