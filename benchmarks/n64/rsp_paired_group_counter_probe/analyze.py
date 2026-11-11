"""Validate alternating PI traffic runs and compare Count-wall slopes."""
import hashlib
import json
from pathlib import Path
from statistics import median
import zlib
HERE=Path(__file__).resolve().parent
ROM=HERE/'rsp_paired_group_counter_probe.z64'
ROOT=Path('/Volumes/NVM/Tensor64-Private/working/rsp_paired_group_counter_probe/t64-probe-console-20261111-counter')
SIZES=(64,256,1024)
CRCS=('3f45aabf','deafc5e4','2d29806c','3540aa07')

def parse(path):
    raw=path.read_bytes(); lines=raw.decode().splitlines(); rom=ROM.read_bytes()
    if lines.count('ROM_SHA256='+hashlib.sha256(rom).hexdigest())!=1 or lines.count('T64PI,DONE,ok=1')!=1 or any('T64BENCH,CRASH,' in l for l in lines):
        raise ValueError('bad digest or incomplete capture')
    pi_crc=f'{zlib.crc32(rom[:65536]):08x}'
    if lines.count(f'T64PI,START,pi_reference={pi_crc},bytes=65536')!=1: raise ValueError('ROM reference CRC mismatch')
    rows=[]
    for line in lines:
        if not line.startswith('T64PI,SAMPLE,'): continue
        d=dict(v.split('=',1) for v in line.split(',')[2:])
        f,m,t,n,start,end,ticks,transfers,errors=(int(d[k]) for k in ('fixture','mode','trial','tiles','start','end','ticks','transfers','errors'))
        if f not in range(4) or m not in (0,1) or errors or ticks<=0 or (end-start)&0xffffffff!=ticks or int(d['groups'])!=n or d['crc']!=CRCS[f] or d['pi_crc']!=(pi_crc if m else '00000000') or (transfers==0)!=(m==0):
            raise ValueError('invalid sample, timing or CRC')
        rows.append((f,m,t,n,ticks,transfers,start,end))
    expected=[(f,m,t,n) for f in range(4) for n in SIZES for t,m in enumerate((0,1,1,0))]
    if [r[:4] for r in rows]!=expected: raise ValueError('missing, duplicate or out-of-order sample')
    return rows,hashlib.sha256(raw).hexdigest()

def verify_body():
    source=(HERE.parent/'g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S').read_text()
    probe=(HERE/'rsp_stopwatch_baseline.S').read_text()
    body=source.split(' # Paired-byte 32x64 body;',1)[1].split('\n move t0, s3',1)[0]
    source_words=[line.strip() for line in body.splitlines() if line.strip().startswith('.word ')]
    probe_words=[line.strip() for line in probe.splitlines() if line.strip().startswith('.word 0x')]
    if len(source_words)<200 or source_words!=probe_words:
        raise ValueError('paired probe body differs from G3 source')

def fit():
    verify_body()
    captures=[parse(ROOT/f'guest-{i}.log') for i in range(2)]
    def value(rows,mode,n): return median(r[4] for r in rows if r[1]==mode and r[3]==n)
    models={}
    for mode,name in enumerate(('idle','stream')):
        lo,hi=(value(captures[0][0],mode,n) for n in (64,1024))
        slope=(hi-lo)/960; intercept=lo-64*slope
        held=[]
        for run,(rows,_) in enumerate(captures):
            for n in SIZES:
                if run==0 and n in (64,1024): continue
                measured=value(rows,mode,n); predicted=intercept+slope*n
                held.append({'run':run,'iterations':n,'measured_ticks':measured,'predicted_ticks':predicted,'absolute_error_ticks':abs(measured-predicted)})
        models[name]={'ticks_per_group':slope,'intercept_ticks':intercept,'max_heldout_absolute_error_ticks':max(r['absolute_error_ticks'] for r in held),'heldout':held}
    return {'schema':'tensor64-rsp-pi-group-v1','evidence':'PHYSICAL-CONSOLE-CAPTURE','rom_sha256':hashlib.sha256(ROM.read_bytes()).hexdigest(),'log_sha256':[x[1] for x in captures],'capture_path':str(ROOT),'training_iterations':[64,1024],'heldout_iterations':256,'transfer_bytes':65536,'models':models,'stream_minus_idle_ticks_per_group':models['stream']['ticks_per_group']-models['idle']['ticks_per_group'],'kernel_source':'benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S','kernel_variant':'paired-byte with per-group RSP register counter; default G3 body','method':'Alternating idle/64 KiB cartridge-to-RDRAM PI reads during an isolated resident paired-byte group body with one RSP register increment per group; CPU polls RSP halt and PI busy, interrupts disabled. Count wall includes polling and observation, not a direct RSP cycle counter. This does not reproduce real G3 scheduling or SD issue cadence; s5 is a live weight pointer in the full G3 command, so this counter cannot be inserted there unchanged.'}
if __name__=='__main__': print(json.dumps(fit(),indent=2,sort_keys=True))
