import zipfile,xml.etree.ElementTree as ET
from pathlib import Path
from tokenizers import Tokenizer
t=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json'); ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
paths=[('/Volumes/NVM/AI_Agent_Runtime/tmp/gps-all-years-magazine-ads.xlsx',[6,7,8,9,10,11,12]),('/Volumes/NVM/AI_Agent_Runtime/tmp/gps-all-years-programs.xlsx',[0,1,2,3,4,5,6,7,8])]
for p,keep in paths:
 z=zipfile.ZipFile(p); ss=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)]; root=ET.fromstring(z.read('xl/worksheets/sheet1.xml')); rr=root.findall('.//m:row',ns); hdr=[]; vals=[]
 for n,row in enumerate(rr):
  arr=[]
  for c in row.findall('m:c',ns):
   v=c.find('m:v',ns); x=v.text if v is not None else ''
   if c.get('t')=='s' and x:x=ss[int(x)]
   arr.append(x or '')
  if n==0:hdr=arr;continue
  vals.append(tuple(arr[i] if i<len(arr) else '' for i in keep))
 unique=set(vals); docs=[' | '.join(s.strip() for s in r if s and s.strip()) for r in unique]
 total=sum(len(t.encode(s).ids) for s in docs)
 print(Path(p).name,'selected fields',[hdr[i] for i in keep],'rows',len(vals),'unique_filtered_rows',len(unique),'dup',len(vals)-len(unique),'D640 tokens',total)
