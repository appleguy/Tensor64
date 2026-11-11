"""Fit whole-kernel physical Count timings with size 768 and run 1 held out."""
import hashlib
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
ROM=HERE/'cpu_whole_numerics_probe.z64'
ROOT=Path('/Volumes/NVM/Tensor64-Private/working/cpu_whole_numerics_probe/t64-probe-console-20261110')
SIZES=(256,512,768,1024)
NAMES=('activation_quant','norm_quant','swiglu','residual_add')
# Generated from the same kernel sources on the host, with big-endian serialization.
CRCS = {(0, 256): '61cd499f', (0, 512): '93c75fc2', (0, 768): '0319a126', (0, 1024): 'b7470b38', (1, 256): 'eb0aa529', (1, 512): '33bd9452', (1, 768): 'd833a993', (1, 1024): 'edcfcf6a', (2, 256): 'fdd39e59', (2, 512): '6303f951', (2, 768): 'e1c74664', (2, 1024): 'bb4d2d5e', (3, 256): '994c380a', (3, 512): 'b9fcebd4', (3, 768): '93d32312', (3, 1024): '66ddb168'}

def parse(path):
    raw=path.read_bytes(); lines=raw.decode().splitlines(); sha=hashlib.sha256(ROM.read_bytes()).hexdigest()
    if lines.count('ROM_SHA256='+sha)!=1 or lines.count('T64NUM,DONE,ok=1')!=1 or any('T64BENCH,CRASH,' in l for l in lines):
        raise ValueError('bad digest or incomplete capture')
    rows=[]
    for line in lines:
        if not line.startswith('T64NUM,SAMPLE,'): continue
        row=dict(v.split('=',1) for v in line.split(',')[2:])
        op,n,rep,ticks,ok=(int(row[k]) for k in ('op','n','rep','ticks','ok'))
        if ok!=1 or ticks<=0 or row['crc'] != CRCS.get((op,n)): raise ValueError('bad sample or CRC')
        rows.append((op,n,rep,ticks))
    if [r[:3] for r in rows] != [(op,n,rep) for op in range(4) for n in SIZES for rep in range(8)]:
        raise ValueError('missing or duplicate samples')
    return rows,hashlib.sha256(raw).hexdigest()

def fit():
    captures=[parse(ROOT/f'guest-{i}.log') for i in range(2)]
    result={}
    for op,name in enumerate(NAMES):
        def value(rows,n): return median(r[3] for r in rows if r[0]==op and r[1]==n)
        lo,hi=value(captures[0][0],256),value(captures[0][0],1024)
        slope=(hi-lo)/768; intercept=lo-256*slope
        held=[]
        for run,(rows,_) in enumerate(captures):
            for n in SIZES:
                if run==0 and n in (256,1024): continue
                measured=value(rows,n); predicted=intercept+slope*n
                held.append({'run':run,'elements':n,'measured_ticks':measured,'predicted_ticks':predicted,'absolute_error_ticks':abs(measured-predicted)})
        result[name]={'ticks_per_element':slope,'intercept_ticks':intercept,'max_heldout_absolute_error_ticks':max(r['absolute_error_ticks'] for r in held),'heldout':held}
    return {'schema':'tensor64-whole-numerics-v1','evidence':'PHYSICAL-CONSOLE-CAPTURE','rom_sha256':hashlib.sha256(ROM.read_bytes()).hexdigest(),'log_sha256':[x[1] for x in captures],'capture_path':str(ROOT),'training_elements':[256,1024],'heldout_elements':[512,768],'method':'Whole production kernel, warm repeated deterministic inputs; CPU Count bracket includes call overhead; endpoint fit, unseen sizes and second capture held out.','cases':result}
if __name__=='__main__': print(json.dumps(fit(),indent=2,sort_keys=True))
