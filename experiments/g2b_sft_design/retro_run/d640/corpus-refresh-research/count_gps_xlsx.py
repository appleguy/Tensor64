import zipfile, xml.etree.ElementTree as ET, json, hashlib
from pathlib import Path
from tokenizers import Tokenizer
T=Tokenizer.from_file('/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json')
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
for p in [Path('/Volumes/NVM/AI_Agent_Runtime/tmp/gps-all-years-magazine-ads.xlsx'),Path('/Volumes/NVM/AI_Agent_Runtime/tmp/gps-all-years-programs.xlsx')]:
 z=zipfile.ZipFile(p)
 sr=ET.fromstring(z.read('xl/sharedStrings.xml'))
 ss=[''.join(x.itertext()) for x in sr.findall('m:si',ns)]
 ws=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
 rows=[]
 for ri,row in enumerate(ws.findall('.//m:row',ns)):
  vals=[]
  for c in row.findall('m:c',ns):
   v=c.find('m:v',ns); val=v.text if v is not None else ''
   if c.get('t')=='s' and val: val=ss[int(val)]
   vals.append(val or '')
  rows.append(vals)
 header=rows[0]
 data=rows[1:]
 unique={tuple(r) for r in data if any(r)}
 strings=[' | '.join(x.strip() for x in r if x and x.strip()) for r in data]
 uniq_strings=[' | '.join(x.strip() for x in r if x and x.strip()) for r in unique]
 print(json.dumps({'file':p.name,'rows_incl_header':len(rows),'records':len(data),'unique_exact_rows':len(unique),'duplicate_rows':len(data)-len(unique),'header':header,'all_row_tokens':sum(len(T.encode(s).ids) for s in strings),'unique_row_tokens':sum(len(T.encode(s).ids) for s in uniq_strings),'raw_cell_chars':sum(len(x) for r in data for x in r),'sample':data[:3]},ensure_ascii=False))
