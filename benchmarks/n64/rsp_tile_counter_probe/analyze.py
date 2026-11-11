"""Fit the added post-DMA RSP counter store; size 256 and run 1 held out."""
import hashlib
import json
from pathlib import Path
from statistics import median
HERE=Path(__file__).resolve().parent
ROM=HERE/'rsp_tile_counter_probe.z64'
ROOT=Path('/Volumes/NVM/Tensor64-Private/working/rsp_tile_counter_probe/t64-probe-console-20261110')
SIZES=(64,256,1024)

def parse(path):
    raw=path.read_bytes(); lines=raw.decode().splitlines(); sha=hashlib.sha256(ROM.read_bytes()).hexdigest()
    if lines.count('ROM_SHA256='+sha)!=1 or lines.count('T64RSP,DONE,ok=1')!=1 or any('T64BENCH,CRASH,' in l for l in lines):
        raise ValueError('bad digest, crash, or incomplete capture')
    rows=[]
    for line in lines:
        if not line.startswith('T64RSP,SAMPLE,'): continue
        d=dict(v.split('=',1) for v in line.split(',')[2:])
        shape,fixture,phase,trial,variant,n,ticks,errors,dmabad=(int(d[k]) for k in ('shape','fixture','phase','trial','variant','tiles','ticks','errors','dmabad'))
        if shape!=0 or variant not in range(4) or errors or dmabad or ticks<=0 or d['crc'] != ('712b11b0' if variant else '00000000'):
            raise ValueError('invalid sample, counter or CRC')
        rows.append((shape,fixture,phase,trial,variant,n,ticks,d['hash']))
    expected=[(0,f,a,i,v,n) for f in range(2) for a in (1,2,3) for n in SIZES for i,v in enumerate((0,a,a,0))]
    if [r[:6] for r in rows]!=expected: raise ValueError('missing, duplicate or out-of-order sample')
    for f in range(2):
        if len({r[7] for r in rows if r[1]==f})!=1: raise ValueError('arithmetic output changed')
    return rows,hashlib.sha256(raw).hexdigest()

def fit():
    captures=[parse(ROOT/f'guest-{i}.log') for i in range(2)]
    def value(rows,arm,n): return median(r[6] for r in rows if r[2]==arm and r[4]==arm and r[5]==n)
    def delta(rows,n): return value(rows,3,n)-value(rows,2,n)
    lo,hi=delta(captures[0][0],64),delta(captures[0][0],1024)
    slope=(hi-lo)/960; intercept=lo-64*slope
    held=[]
    for run,(rows,_) in enumerate(captures):
        for n in SIZES:
            if run==0 and n in (64,1024): continue
            measured=delta(rows,n); predicted=intercept+slope*n
            held.append({'run':run,'iterations':n,'measured_delta_ticks':measured,'predicted_delta_ticks':predicted,'absolute_error_ticks':abs(measured-predicted)})
    return {'schema':'tensor64-rsp-tile-counter-v1','evidence':'PHYSICAL-CONSOLE-CAPTURE','rom_sha256':hashlib.sha256(ROM.read_bytes()).hexdigest(),'log_sha256':[x[1] for x in captures],'capture_path':str(ROOT),'training_iterations':[64,1024],'heldout_iterations':256,'ticks_per_counter':slope,'intercept_ticks':intercept,'max_heldout_absolute_error_ticks':max(r['absolute_error_ticks'] for r in held),'heldout':held,'method':'Difference of production GEMV stopwatch with and without li/sw DMEM counter immediately after blocking input DMA. Tests isolated instruction cost and counter visibility; production uses blocking output DMA, and writes the completed tile count rather than the countdown.'}
if __name__=='__main__': print(json.dumps(fit(),indent=2,sort_keys=True))
