"""Validate CRCs and ABBA sequence, fit console Count ticks, hold 256 iterations out."""
import hashlib
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROM = HERE / 'rsp_strided_dma_probe.z64'
ROOT = Path('/Volumes/NVM/Tensor64-Private/working/rsp_strided_dma_probe/t64-probe-console-20261110')
SIZES = (64, 256, 1024)
CRCS = ('712b11b0', '6389f6b9', 'ed7895f5', '62a6f0b8', '01030530', '1b6cff2a')
SHAPES = ((8,8,256), (8,16,256), (8,8,512), (512,1,0), (1024,1,0), (8,12,256))

def parse(path):
    raw = path.read_bytes()
    lines = raw.decode().splitlines()
    sha = hashlib.sha256(ROM.read_bytes()).hexdigest()
    if lines.count('ROM_SHA256='+sha) != 1 or lines.count('T64RSP,DONE,ok=1') != 1 or any('T64BENCH,CRASH,' in l for l in lines):
        raise ValueError('digest mismatch, crash or incomplete capture')
    rows=[]
    for line in lines:
        if not line.startswith('T64RSP,SAMPLE,'): continue
        d=dict(x.split('=',1) for x in line.split(',')[2:])
        shape,fixture,phase,trial,variant,tiles,ticks,errors,dmabad=(int(d[k]) for k in ('shape','fixture','phase','trial','variant','tiles','ticks','errors','dmabad'))
        if shape not in range(6) or variant not in range(3) or errors or dmabad or ticks <= 0 or d['crc'] != (CRCS[shape] if variant else '00000000'):
            raise ValueError('invalid result or CRC')
        rows.append((shape,fixture,phase,trial,variant,tiles,ticks,d['hash']))
    expected=[(s,f,a,i,v,n) for s in range(6) for f in range(2) for a in (1,2) for n in SIZES for i,v in enumerate((0,a,a,0))]
    if [r[:6] for r in rows] != expected: raise ValueError('missing, duplicated or out-of-order samples')
    for fixture in range(2):
        if len({r[7] for r in rows if r[1]==fixture}) != 1: raise ValueError('inconsistent arithmetic result')
    return rows, hashlib.sha256(raw).hexdigest()

def fit():
    captures=[parse(ROOT / f'guest-{i}.log') for i in range(2)]
    results=[]
    for shape, (width,height,pitch) in enumerate(SHAPES):
        for arm in (1,2):
            def delta(rows,n):
                v=[r for r in rows if r[0]==shape and r[2]==arm and r[5]==n]
                return median(r[6] for r in v if r[4]==arm)-median(r[6] for r in v if r[4]==0)
            train=captures[0][0]
            lo,hi=delta(train,64),delta(train,1024)
            slope=(hi-lo)/960
            intercept=lo-64*slope
            held=[]
            for run,(rows,_) in enumerate(captures):
                for n in SIZES:
                    if run == 0 and n != 256: continue
                    measured=delta(rows,n); predicted=intercept+slope*n
                    held.append({'run':run,'iterations':n,'measured_delta_ticks':measured,'predicted_delta_ticks':predicted,'absolute_error_ticks':abs(measured-predicted)})
            results.append({'shape':shape,'width_bytes':width,'height':height,'rdram_pitch_bytes':pitch,'mode':('overlap' if arm==1 else 'blocking'),'ticks_per_iteration':slope,'intercept_ticks':intercept,'max_heldout_absolute_error_ticks':max(x['absolute_error_ticks'] for x in held),'heldout':held})
    return {'schema':'tensor64-strided-dma-v1','evidence':'PHYSICAL-CONSOLE-CAPTURE','rom_sha256':hashlib.sha256(ROM.read_bytes()).hexdigest(),'log_sha256':[x[1] for x in captures], 'capture_path':str(ROOT), 'training_iterations':[64,1024], 'heldout_iterations':256, 'method':'CPU Count wall-time difference against no-DMA production GEMV body; one DMA issued per group, then compute, or blocking wait before compute. Endpoints fit run 0; middle size and all of run 1 held out.', 'results':results}

if __name__ == '__main__':
    print(json.dumps(fit(),indent=2,sort_keys=True))
