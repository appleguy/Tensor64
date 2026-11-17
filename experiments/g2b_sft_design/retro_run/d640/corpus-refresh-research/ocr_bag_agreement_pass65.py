import csv,re,subprocess,tempfile
from collections import Counter
from pathlib import Path
R=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_full_pass62');Q=Path('/Volumes/NVM/AI_Agent_Runtime/tmp/vghf_qa_pass65')
def words(s):return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)?",s.lower())
rows=list(csv.DictReader((Q/'report.tsv').open(),delimiter='\t'))
for x in rows:
 pdf=R/(x['item_id']+'.pdf');page=x['page']
 embedded=subprocess.check_output(['pdftotext','-layout','-f',page,'-l',page,str(pdf),'-'],text=True,errors='replace')
 with tempfile.TemporaryDirectory(dir=Q) as td:
  p=str(Path(td)/'img');subprocess.run(['pdftoppm','-f',page,'-l',page,'-scale-to','1400','-png','-singlefile',str(pdf),p],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  hyp=subprocess.check_output(['/opt/homebrew/bin/tesseract',p+'.png','stdout','--psm','3'],text=True,stderr=subprocess.DEVNULL)
 a,b=Counter(words(embedded)),Counter(words(hyp));inter=sum((a&b).values());precision=inter/max(1,sum(b.values()));recall=inter/max(1,sum(a.values()));x['bag_f1']=f'{2*precision*recall/max(1e-9,precision+recall):.4f}'
 print(x['volume'],x['page'],x['inter_engine_wer'],x['bag_f1'],flush=True)
with (Q/'report.tsv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
