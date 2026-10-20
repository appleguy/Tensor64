#!/usr/bin/env python3
"""Validate SOL5/SOL6 telemetry folders and summarize session medians."""
import argparse, re, statistics
from pathlib import Path
SHAPES=[(512,512),(128,512),(1024,512),(512,1024),(8192,128),(8192,512)]
PRED={(512,512):(114,135),(1024,512):(114,135),(512,1024):(112,134),(8192,128):(113,134)}
def parse(path):
 lines=path.read_text(errors='replace').splitlines(); rows=[]; done=[]
 for line in lines:
  if 'T64SHAPE,DONE,' in line: done.append(dict(re.findall(r'(\w+)=([^,\s]+)',line.split('T64SHAPE,DONE,',1)[1])))
  if 'T64SHAPE,GEMV,' in line:
   d=dict(re.findall(r'(\w+)=([^,\s]+)',line.split('T64SHAPE,GEMV,',1)[1])); rows.append(d)
 if len(done)!=1 or done[0].get('pass')!='1':raise ValueError(f'{path}: missing/nonpassing DONE')
 if len(rows)!=6:raise ValueError(f'{path}: expected six GEMV records')
 variants={r.get('variant') for r in rows}
 if len(variants)!=1 or not variants<= {'sol5','sol6'}:raise ValueError(f'{path}: inconsistent variant')
 if [(int(r['rows']),int(r['cols'])) for r in rows]!=SHAPES:raise ValueError(f'{path}: wrong/missing shape order')
 for r in rows:
  if r.get('mismatch_rows')!='0' or r.get('guards')!='1':raise ValueError(f'{path}: exactness/guard failure')
 rsp={(int(r['rows']),int(r['cols'])):int(r['rows'])*int(r['cols'])*46.875/int(r['ticks_rsp_med']) for r in rows if r.get('ticks_rsp_med')}
 edge=[l for l in lines if 'T64SHAPE,EDGE,' in l]
 return next(iter(variants)),{(int(r['rows']),int(r['cols'])):float(r['mmac_med']) for r in rows},rsp,edge
def main():
 ap=argparse.ArgumentParser();ap.add_argument('run_dir',nargs='+',type=Path);a=ap.parse_args();sessions=[];rsps=[]
 for folder in a.run_dir:
  log=folder/'usb_log.txt';v,d,rsp,edge=parse(log);sessions.append((v,d));rsps.append((v,rsp));print(folder.name,v,'EDGE',edge[0].split('T64SHAPE,EDGE,',1)[1].strip() if edge else 'missing')
 for v in ('sol5','sol6'):
  if not any(x[0]==v for x in sessions):raise SystemExit(f'missing {v} session')
 print('shape | SOL5 median [min,max] | SOL6 median [min,max] | delta | Sol range')
 for shape in SHAPES:
  vals={v:[d[shape] for vv,d in sessions if vv==v] for v in ('sol5','sol6')};m={v:statistics.median(vals[v]) for v in vals};delta=(m['sol6']/m['sol5']-1)*100;pred=PRED.get(shape);hit='n/a' if pred is None else ('HIT' if pred[0]<=m['sol6']<=pred[1] else 'MISS');predtext='—' if pred is None else f'{pred[0]}–{pred[1]} {hit}'
  print(f'{shape[0]}x{shape[1]} | {m["sol5"]:.3f} [{min(vals["sol5"]):.3f},{max(vals["sol5"]):.3f}] | {m["sol6"]:.3f} [{min(vals["sol6"]):.3f},{max(vals["sol6"]):.3f}] | {delta:+.2f}% | {predtext}')
 print('RSP-only window (rspq_write..rspq_wait; excludes cache ops + CPU unpack) MMAC/s median:')
 for shape in SHAPES:
  vals={v:[d[shape] for vv,d in rsps if vv==v and shape in d] for v in ('sol5','sol6')}
  if all(vals.values()):print(f'{shape[0]}x{shape[1]} | sol5 {statistics.median(vals["sol5"]):.3f} | sol6 {statistics.median(vals["sol6"]):.3f} | {(statistics.median(vals["sol6"])/statistics.median(vals["sol5"])-1)*100:+.2f}%')
if __name__=='__main__':main()
