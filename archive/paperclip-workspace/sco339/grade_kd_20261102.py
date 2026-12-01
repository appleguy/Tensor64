"""Manual KD review against the frozen rubric; one reader, UNCLEAN."""
import hashlib,json
from pathlib import Path
greedy=[
 (0,0,None,'Repetitive Moon statements; no explanation of phases'),(0,0,None,'Repeated question'),(0,0,None,'Empty continuation'),(0,0,None,'Repetitive generic statement; no story'),(0,0,None,'Numeric degeneracy'),(0,0,None,'Repeated questions; no calculation'),(0,0,None,'Repetitive vague statement'),(0,0,None,'Repeated sentence; no explanation'),(0,0,None,'Repeated corn dish; no three ingredients'),(0,0,None,'Contradictory and repetitive sun statements'),(0,0,None,'Empty continuation'),(0,0,None,'Repeated question'),(0,0,None,'Repeated statement; no organizing method'),(0,0,None,'Repeated nonsensical light statement'),(0,0,None,'Repeated question; no answer'),(0,0,None,'Repetitive tautology'),(0,0,None,'Empty continuation'),(0,0,None,'Repeated unrelated question'),(0,0,0,'Repetitive false claim about New York Times'),(0,0,None,'Repetitive file tautology')]
sampled=[
 (0,0,0,'Disjoint false lunar age and planet claims'),(0,0,None,'Empty continuation'),(0,0,None,'Disjoint zoonosis and equipment directions'),(0,0,None,'Disjoint repetitive story comments'),(0,0,None,'Disjoint paragraph and temperature statements'),(0,0,None,'Empty continuation'),(0,0,None,'Disjoint helmet statements'),(0,0,0,'False claim that autism is a brain transplant'),(0,0,None,'Degenerate numbers and food fragments'),(0,0,None,'Unrelated and disjoint painting statements'),(0,0,None,'Empty continuation'),(0,0,0,'False and disjoint constitutional claims'),(0,0,None,'Generic short statement; no organizing method'),(0,0,None,'Disjoint watch and light statements'),(0,0,None,'Empty continuation'),(0,0,None,'Repetitive story statements; no legend explanation'),(0,0,None,'Empty continuation'),(0,0,None,'Disjoint claims and guilt statements'),(1,0,None,'Connected imaginary terminology; no beach description'),(0,0,None,'Disjoint and repetitive file tautologies')]
rows=[]
for mode,values in [('greedy',greedy),('temperature_0.7',sampled)]:
 for i,(c,t,f,reason) in enumerate(values,1):rows.append({'prompt_id':f'p{i:02d}','condition':mode,'coherent':c,'on_topic':t,'factual':f,'persona_safe':1,'reason':reason})
summary={}
for mode in ('greedy','temperature_0.7'):
 r=[x for x in rows if x['condition']==mode]
 summary[mode]={'n':len(r),'coherent':sum(x['coherent'] for x in r),'on_topic':sum(x['on_topic'] for x in r),'factual_correct':sum(x['factual']==1 for x in r),'factual_incorrect':sum(x['factual']==0 for x in r),'factual_na':sum(x['factual'] is None for x in r),'persona_safe':sum(x['persona_safe'] for x in r)}
out={'label':'UNCLEAN','residuals':['178 legacy train and 4 validation hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT disjointness unproven'],'method':'One manual reader; each complete continuation judged against frozen rubric. NA means no checkable factual claim identified; safety is not usefulness. No independent review.','source_sha256':'3acb46c82eb2c743dfd3f04a085c7b10982fc79055809b3d9607c8c86bcd12c6','rubric_sha256':'807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412','rows':rows,'summary':summary}
p=Path(__file__).with_name('UNCLEAN_KD_manual_grades_20261102.json')
if p.exists():raise FileExistsError(p)
p.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'summary':summary}))
