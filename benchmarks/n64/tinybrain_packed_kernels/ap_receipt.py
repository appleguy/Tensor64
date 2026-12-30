"""Remove only the matched AP block. The existing Q6D decoder verifies all other rows."""
import re

FIELDS='i mode q v o tq tv to loads rep max joined'.split()
ROW=re.compile('TBDS,AP,'+','.join(name+'=(0|[1-9][0-9]{0,9})' for name in FIELDS))

def validate(lines,mode,steps):
    """Accept newline-stripped decimal rows or complete lines. Preserve all control text."""
    if type(mode) is not int or mode not in (0,1) or type(steps) is not int or not 0<=steps<=3:
        raise ValueError('bad expected AP arm or step count')
    if not isinstance(lines,(list,tuple)) or not all(isinstance(s,str) for s in lines):
        raise ValueError('expected text lines')
    src=[s.removesuffix('\n').removesuffix('\r') for s in lines]
    stops=[i for i,s in enumerate(src) if s.startswith('TBDS,IDS,')]
    if len(stops)!=1: raise ValueError('expected one IDS')
    last=stops[0]
    start=last-steps-1
    if start<1 or not src[start-1].startswith(f'TBDS,XPI,i={steps+1},'):
        raise ValueError('AP must immediately follow final XPI and precede IDS')
    if [i for i,s in enumerate(src) if s.startswith('TBDS,AP')]!=list(range(start,last)):
        raise ValueError('missing, misplaced or duplicate AP')
    rows=[]
    for i,line in enumerate(src[start:last],1):
        m=ROW.fullmatch(line)
        if not m: raise ValueError(f'malformed AP {i}')
        row=dict(zip(FIELDS,map(int,m.groups())))
        q,v,o=(276,276,254) if i==1 else (12,12,12)
        if any(n>0xffffffff for n in row.values()): raise ValueError('AP uint32')
        expected=dict(i=i,mode=mode,q=q,v=v,o=o,loads=mode*(q+v+o),joined=q+v+o)
        if any(row[k]!=n for k,n in expected.items()): raise ValueError(f'AP phase/role/load/join {i}')
        if any(row[k]==0 for k in ('tq','tv','to')): raise ValueError('missing elapsed Count')
        peak=row['max']
        if not (0<=peak<=96*mode and peak<=row['rep']<=peak*v):
            raise ValueError(f'invalid AP line repairs {i}')
        rows.append(row)
    return dict(clean_lines=list(lines[:start])+list(lines[last:]),rows=rows)
# Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
