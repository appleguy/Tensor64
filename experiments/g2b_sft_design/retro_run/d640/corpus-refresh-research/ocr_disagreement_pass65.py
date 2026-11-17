import csv,random,re,subprocess,tempfile,os,statistics
from pathlib import Path
ROOT=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_full_pass62'); OUT=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_qa_pass65');OUT.mkdir(exist_ok=True)
rows=list(csv.DictReader((ROOT/'manifest.tsv').open(),delimiter='\t'))
rng=random.Random(65); groups={}
for r in rows:
 m=re.search(r'Volume (\d+), Number (\d+)',r['title'])
 if m: groups.setdefault(int(m.group(1)),[]).append((int(m.group(2)),r))
sample=[]
for vol,items in sorted(groups.items()):
 items.sort(key=lambda x:x[0]); k=min(2,len(items)); sample += [(vol,r) for _,r in rng.sample(items,k)]
def words(s):
 return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?",s.lower())
def wer(ref,hyp):
 a,b=words(ref),words(hyp)
 prev=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  cur=[i]+[0]*len(b)
  for j,y in enumerate(b,1):cur[j]=min(cur[j-1]+1,prev[j]+1,prev[j-1]+(x!=y))
  prev=cur
 return (prev[-1]/max(1,len(a)),len(a),len(b))
report=[]
for vol,r in sample:
 pdf=ROOT/(r['item_id']+'.pdf')
 pages=int(subprocess.check_output(['pdfinfo',str(pdf)],text=True).split('Pages:')[1].splitlines()[0].strip())
 page=rng.randint(1,pages)
 embedded=subprocess.check_output(['pdftotext','-layout','-f',str(page),'-l',str(page),str(pdf),'-'],text=True,errors='replace')
 with tempfile.TemporaryDirectory(dir=OUT) as td:
  prefix=str(Path(td)/'p')
  subprocess.run(['pdftoppm','-f',str(page),'-l',str(page),'-scale-to','1400','-png','-singlefile',str(pdf),prefix],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  image=prefix+'.png'
  tess=subprocess.check_output(['/opt/homebrew/bin/tesseract',image,'stdout','--psm','3'],text=True,stderr=subprocess.DEVNULL)
 score,refn,hypn=wer(embedded,tess)
 report.append({'volume':vol,'title':r['title'],'item_id':r['item_id'],'page':page,'pages':pages,'embedded_words':refn,'tesseract_words':hypn,'inter_engine_wer':round(score,4),'text_preview':re.sub(r'\s+',' ',embedded)[:150]})
 print(f"vol{vol} p{page}/{pages} WER={score:.3f} words={refn}/{hypn}",flush=True)
with (OUT/'report.tsv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=report[0].keys(),delimiter='\t');w.writeheader();w.writerows(report)
vals=[x['inter_engine_wer'] for x in report]
print('summary',len(report),'pages',round(statistics.median(vals),3),'median disagreement; max',round(max(vals),3),'min',round(min(vals),3),'report',OUT/'report.tsv')
