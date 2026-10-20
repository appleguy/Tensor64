#!/usr/bin/env python3
"""Analytic in-order SU/VU issue estimator for the attached SOL6 inner block.

Not a hardware simulator or a verified dual-issue oracle. Uses SGI rev1.0
pp39,43 and a 4-cycle VPR result rule, ignores bank conflicts, DMA wait time
and implicit accumulator/control hazards, explicitly labelled ANALYTIC.
"""
from pathlib import Path
import re,csv,sys

src=Path(__file__).with_name('rsp_gemv_contiguous_scales.S').read_text()
m=re.search(r'\.macro unpack_preloaded\n(.*?)\.endm',src,re.S)
assert m
macro=[x.strip().split('#')[0].strip() for x in m.group(1).splitlines()]
macro=[x for x in macro if x]
chunk=src.split('.Lbatch_inner_block:',1)[1].split(' move t0, s3',1)[0]
lines=[]
for raw in chunk.splitlines():
    r=raw.strip().split('#')[0].strip()
    if not r or r.startswith('.'):continue
    if r=='unpack_preloaded':lines.extend(macro)
    else:lines.append(r)
# Stop at the branch delay slot. One 8x64 tile loop iteration.
assert lines[-2].startswith('bnez t6') and lines[-1].startswith('sqv ')
VOPS=('vand','vor','vxor','vmudl','vmudh','vmadm','vmadn','vmadh','vmulf',
      'vmacf','vsar','vaddc','vadd','vsubc','vsub','vlt','vmrg')
LOPS=('lqv','lhu','lw','lb','lbu','lh','mfc0','mfc2','cfc2')
MOPS=('mtc2','ctc2')
MEMOPS=('lqv','sqv','lpv','luv','ldv')
BRANCHES=('bnez','beq','bne','beqz','b')

def classify(raw):
 op=raw.split()[0]
 return ('VU' if op.startswith(VOPS) else 'SU')

def vr(r):return tuple(int(x) for x in re.findall(r'\$v(\d+)',r))

def sr(r):
  return [x for x in re.findall(r'\b(?:a[0-3]|t[0-9]|s[0-7]|v[01]|k[01]|zero|ra)\b',r)]

class Inst:
 def __init__(self,i,s):
  self.i=i;self.s=s;self.op=s.split()[0];self.kind=classify(s)
  regs=vr(s)
  if self.kind=='VU':
   self.writes_v={regs[0]} if regs else set()
   self.reads_v=set(regs[1:])
  elif self.op in ('lqv','lpv','luv','ldv','mtc2'):
   self.writes_v={regs[0]} if regs else set()
   self.reads_v=set()
  elif self.op=='sqv':self.writes_v=set();self.reads_v=set(regs)
  else:self.writes_v=set();self.reads_v=set()
  if self.kind=='SU':
   regs_s=sr(s)
   self.writes_s={regs_s[0]} if regs_s and self.op not in ('sqv','bnez','sw','b','beq','bne','beqz') else set()
   self.reads_s=set(regs_s[1:])
  else:self.writes_s=set();self.reads_s=set()
  self.v_latency=4
  self.s_latency=3 if self.op in LOPS or self.op in ('mfc0','mfc2') else 1

ins=[Inst(i,s) for i,s in enumerate(lines)]
last_v={};last_s={};cycles=[];n=0;pos=0;delay_slot_next=False
while pos<len(ins):
 first=ins[pos]
 # Critical dependency tracking: 4 cycles from any register-writing VU op
 # or vector load/move; 3 cycles SU load-use. Does not enforce WAW hazards.
 def ready(x):
  return all(last_v.get(v,-100)<=n for v in x.reads_v) and all(last_s.get(v,-100)<=n for v in x.reads_s)
 if not ready(first):
  cycles.append((n,'STALL','','dependency'))
  n+=1
  continue
 pair=None
 if pos+1<len(ins) and first.op not in ('bnez','sqv') and not delay_slot_next:
  nxt=ins[pos+1]
  if (nxt.kind!=first.kind and nxt.op not in BRANCHES and
       ready(nxt) and not (first.writes_v & nxt.reads_v) and
       not (first.writes_s & nxt.reads_s)):
   pair=nxt
 # If the branch is the next instruction and previous is VU, dual issue is
 # architecture-legal; for conservative schedule do not combine branch.
 for x in (first,pair):
  if not x:continue
  for v in x.writes_v:last_v[v]=n+4
  for v in x.writes_s:last_s[v]=n+x.s_latency
 cycles.append((n,first.s,pair.s if pair else '', 'SU+VU' if pair else first.kind))
 pos+=1+(1 if pair else 0)
 n+=1
# SGI rule: taken branch adds 1 bubble; delay-slot executes single-issued.
# The last bnez is taken on iterations 1-3 and not taken on the last.
# Some RSP models charge a different branch-target alignment penalty.
with open(Path(__file__).with_name('SOL6_INNER_ISSUE_ANALYTIC.csv'),'w',newline='') as f:
 writer=csv.writer(f)
 writer.writerow(('cycle','instruction_0','instruction_1','issue_class'))
 writer.writerows(cycles)
issued=sum(1+(bool(b)) for _,a,b,k in cycles if a!='STALL')
pairs=sum(bool(b) for _,a,b,k in cycles)
stalls=sum(a=='STALL' for _,a,b,k in cycles)
print('expanded_instructions',len(ins),'issue_cycles',len(cycles),'pairs',pairs,'stalls',stalls,'issued',issued)
print('approx 8x64 MAC / core cycles MMAC/s:',round(512*62.5/len(cycles),1))
print('branch bubbles not included. DMA wait not included. All timings are ANALYTIC.')
