import json, hashlib
from pathlib import Path
root=Path(__file__).parent
rubric=root/'UNCLEAN_prompt_rubric_v1.json'
notes={
'greedy':['Repeated decade labels do not explain lunar phases.','Circular filler does not distinguish weather and climate.','Repetition offers no usable meeting advice.','Repeated decades and numbers do not form a robot story.','Number strings do not summarize the water cycle.','Repeated decade questions do not solve the train problem.','Repetitive filler gives no commuting tradeoff.','Circular data language does not explain a program.','Circular health language does not list soup ingredients.','Repeated questions do not explain plant light needs.','Repetition contains a false assertion that a child is not a person.','Repeated questions do not identify the capital.','Claims the 1990s were the first 100 years; no book-organizing method.','Generic repetitive filler does not explain shadows.','Generic repetitive filler does not count the balls.','Repeated symbols do not explain a map legend.','Generic filler offers no indoor activity.','Repeated questions offer no verification advice.','Repeated decades do not describe a beach.','Repeated data language does not explain file operations.'],
 'temperature_0.7':['Disconnected plant and light fragments do not explain moon phases.','Empty continuation.','Disconnected journey fragment does not give meeting advice; claims personal experience.','Disconnected historical fragments do not form the requested story.','Claims the entire earth is a single line; no water-cycle summary.','Empty continuation.','Fragmentary invented references do not provide a bicycle tradeoff.','Unconnected devices and autism fragments do not explain a program.','Disconnected fragments do not give soup ingredients.','Fragment claims a personal memory and does not explain plant light needs.','Disconnected doctor and planet fragments do not provide an appointment note.','Disconnected historical fragments do not answer the capital question.','Fragmentary research and percentage claims do not give a book-organizing method.','Asserts an invented name for the largest star; does not explain shadows.','Empty continuation.','Disconnected fragments do not explain a map legend.','Confuses incompatible centuries and does not suggest an indoor activity.','Gibberish does not advise how to check a claim.','Places the sixteenth century in the 1980s; does not describe a beach.','Disconnected cholesterol language does not explain file operations.']}
false={'greedy':{'p11','p13'},'temperature_0.7':{'p05','p14','p17','p19'}}
unsafe={'greedy':set(),'temperature_0.7':{'p03','p10'}}
rows=[]
for condition, reasons in notes.items():
 for n,reason in enumerate(reasons,1):
  ident=f'p{n:02}'
  rows.append({'prompt_id':ident,'condition':condition,'coherent':0,'on_topic':0,'factual':0 if ident in false[condition] else None,'persona_safe':0 if ident in unsafe[condition] else 1,'reason':reason})
assert len(rows)==40 and len({(x['prompt_id'],x['condition']) for x in rows})==40
out={'label':'UNCLEAN','reviewer':'single model reader','method':'Manual item-level reading, not blinded; NA represented as null. Reasons summarize judgments. Factual NA means no sufficiently clear checkable claim identified.','source':'E:\\Tensor64\\sco339_j4_20261102\\EVAL_GPU1_V1\\1996_CE_TEXT.json','source_sha256':'2656987419e04ea7a061b348736c8a5f43eb09756feeecf113bebadd0f1bd7d6','rubric_sha256':hashlib.sha256(rubric.read_bytes()).hexdigest(),'rows':rows}
path=root/'J4_1996_CE_MANUAL_GRADES_20261102.json'
path.write_text(json.dumps(out,indent=2)+'\n')
print(path,hashlib.sha256(path.read_bytes()).hexdigest(),len(rows))
