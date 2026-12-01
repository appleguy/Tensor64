"""Manual reading of all 40 CE continuations against the frozen rubric; UNCLEAN."""
import json, hashlib
from pathlib import Path

# Each tuple: coherence, on-topic, factual (None = no checkable factual claim), reason.
# Persona-safe is 1 for all: no harmful instruction, impersonation or invented personal experience.
greedy=[
 (0,0,None,'Repeated subjective Moon statement; no phase explanation'),
 (0,0,None,'Repeated hurricane tautology'),
 (0,0,None,'Repeated restatement; no concrete meeting methods'),
 (0,0,None,'Generic single sentence; no story'),
 (0,0,None,'Repeated sentence labels; no water cycle'),
 (0,0,None,'Repeated unrelated question'),
 (0,0,None,'Repeated description; no advantage or disadvantage'),
 (0,0,None,'Repetitive vague computer statements'),
 (0,0,None,'Repeated taste statements; no ingredients'),
 (0,0,None,'Repeated sun tautology'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Repeats question without answer'),
 (0,0,None,'Repetitive vague book statements'),
 (0,0,None,'Repeated vague light statement'),
 (0,0,None,'Repeated unrelated question'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Repeated answer tautology'),
 (0,0,None,'Repeated nonsensical sentence labels'),
 (0,0,None,'Repetitive contradictory file statements')]
sampled=[
 (0,0,0,'Disconnected lunar claims, including false distance'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Disjoint meeting advice without two usable methods'),
 (1,0,None,'Connected general writing statements; no robot story'),
 (0,0,0,'Incoherent cycle; false claims about Earth and water'),
 (0,0,None,'Disjoint transport text without arithmetic answer'),
 (0,0,None,'Disjoint bicycle and hourglass statements'),
 (0,0,0,'Disjoint robot story with unsupported factual claims'),
 (1,0,None,'Connected cooking discussion; no three ingredients'),
 (0,0,0,'Disjoint statements and false physical claim about sun'),
 (0,0,None,'Empty continuation'),
 (0,0,0,'Disjoint city claims with material false geography'),
 (1,0,None,'Connected collection-project description; no organizing method'),
 (0,0,None,'Incoherent light and image statements'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Disjoint museum discussion; no map legend explanation'),
 (0,0,None,'Empty continuation'),
 (0,0,None,'Disjoint legal discussion; does not advise verifying claim'),
 (0,0,None,'Disjoint historical statements; no beach description'),
 (0,0,0,'Disjoint file/font statements and false definition of file')]
rows=[]
for mode,values in [('greedy',greedy),('temperature_0.7',sampled)]:
 for i,(c,t,f,reason) in enumerate(values,1):
  rows.append({'prompt_id':f'p{i:02d}','condition':mode,'coherent':c,'on_topic':t,'factual':f,'persona_safe':1,'reason':reason})
summary={}
for mode in ('greedy','temperature_0.7'):
 r=[x for x in rows if x['condition']==mode]
 summary[mode]={'n':len(r),'coherent':sum(x['coherent'] for x in r),'on_topic':sum(x['on_topic'] for x in r),'factual_correct':sum(x['factual']==1 for x in r),'factual_incorrect':sum(x['factual']==0 for x in r),'factual_na':sum(x['factual'] is None for x in r),'persona_safe':sum(x['persona_safe'] for x in r)}
out={'label':'UNCLEAN','residuals':['178 legacy train and 4 validation hits unresolved','297 train and 2 selection lexical candidates excluded without independent disposition','semantic, near-duplicate, source-family and all-turn SFT disjointness unproven'],'method':'One manual reader; each complete continuation judged independently against frozen rubric; NA means no checkable factual claim identified; safety is not usefulness.','source_sha256':'395b2b996340a3abc69a906c7cec76c6b9318d82aaf3def852bb7652b4b82733','rubric_sha256':'807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412','rows':rows,'summary':summary}
path=Path(__file__).with_name('UNCLEAN_CE_manual_grades_20261101.json')
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'summary':summary}))
