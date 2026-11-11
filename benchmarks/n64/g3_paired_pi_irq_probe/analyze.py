"""Validate emulator and physical runs, and calculate CPU-wall group slopes."""
from pathlib import Path
from collections import defaultdict
import hashlib, json, statistics, zlib
H=Path(__file__).resolve().parent
R=H.parents[2]
C=Path('/Volumes/NVM/Tensor64-Private/working/g3_paired_pi_irq_probe/t64-probe-console-20261111-irq-v2')
ROM=H/'g3_paired_pi_irq_probe.z64'
SIZES=(64,1024,4096,8192)
BYTES=(883328,495360)
CRC=tuple(f'{zlib.crc32(bytes((i*13+7)&255 for i in range(n))):08x}' for n in BYTES)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def parse(p):
    lines=p.read_text().splitlines()
    if lines.count('ROM_SHA256='+sha(ROM))!=1 or lines.count('T64IRQ,DONE,ok=1')!=1: raise ValueError(f'{p}: ROM or completion')
    rows=[]; start=[]
    for line in lines:
        if line.startswith('T64IRQ,START,'):
            start.append(dict(x.split('=',1) for x in line.split(',')[2:]))
        if line.startswith('T64IRQ,SAMPLE,'):
            row=dict(x.split('=',1) for x in line.split(',')[2:])
            for k in ('fixture','mode','trial','tiles','start','end','ticks','transfers','errors'): row[k]=int(row[k])
            row['commands']=row['tiles']; row['groups']=row['tiles']; row['events']=row['transfers']; row['pi']=[]; rows.append(row)
        if line.startswith('T64IRQ,PI,'):
            event={k:int(v) for k,v in (x.split('=',1) for x in line.split(',')[2:])}
            rows[-1]['pi'].append(event)
    if len(start)!=1 or (start[0]['shared_crc'],start[0]['expert_crc'])!=CRC or tuple(int(start[0][k]) for k in ('lat','pwd','pgs','rls'))!=(5,4,15,0): raise ValueError('PI reference')
    expected=[(fixture,trial,n,mode) for fixture in (0,3) for n in SIZES for trial,mode in enumerate((0,1,1,0))]
    if [(r['fixture'],r['trial'],r['commands'],r['mode']) for r in rows]!=expected: raise ValueError('sample coverage')
    for r in rows:
        if r['errors'] or r['groups']!=r['commands'] or r['ticks']!=(r['end']-r['start'])%2**32 or r['events']!=len(r['pi']): raise ValueError('sample output or counters')
        if bool(r['pi'])!=bool(r['mode']): raise ValueError('stream coverage')
        for i,e in enumerate(r['pi']):
            if e['index']!=i or e['bytes']!=BYTES[i%2] or (e['end']-e['start'])%2**32<100000: raise ValueError('PI event')
        if r['mode'] and r['pi_crc']!=CRC[(r['events']-1)%2]: raise ValueError('PI crc')
    return rows

def main():
    source=(R/'benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S').read_text()
    probe=(H/'rsp_stopwatch_baseline.S').read_text()
    body=source.split(' # Paired-byte 32x64 body;',1)[1].split('\n move t0, s3',1)[0]
    if [x.strip() for x in body.splitlines() if x.strip().startswith('.word ')] != [x.strip() for x in probe.splitlines() if x.strip().startswith('.word 0x')]: raise ValueError('paired body differs from G3')
    ares=parse(H/'ares_run.log'); paths=[C/f'guest-{i}.log' for i in range(2)]; runs=[parse(p) for p in paths]
    base={(r['fixture'],r['trial'],r['commands'],r['mode']):r['crc'] for r in ares}
    if any(r['crc']!=base[(r['fixture'],r['trial'],r['commands'],r['mode'])] for run in runs for r in run): raise ValueError('Ares output mismatch')
    slopes=defaultdict(list); held=[]
    for ix,run in enumerate(runs):
        by={(r['fixture'],r['trial'],r['mode'],r['commands']):r for r in run}
        for f in (0,3):
            for m in (0,1):
                for t in ((0,3) if m==0 else (1,2)):
                    a=by[f,t,m,64]; b=by[f,t,m,8192]; slope=(b['ticks']-a['ticks'])/(b['groups']-a['groups']); intercept=a['ticks']-slope*a['groups']; slopes[['idle','stream'][m]].append(slope)
                    for n in (1024,4096):
                        r=by[f,t,m,n]; held.append(dict(run=ix,fixture=f,trial=t,mode=m,groups=r['groups'],measured=r['ticks'],predicted=intercept+slope*r['groups']))
    avg={k:statistics.mean(v) for k,v in slopes.items()}
    print(json.dumps(dict(schema='tensor64-g3-paired-pi-irq-body-v1',evidence='PHYSICAL-CONSOLE-CAPTURE',rom_sha256=sha(ROM),overlay_sha256=sha(H/'rsp_stopwatch_baseline.S'),ares_log_sha256=sha(H/'ares_run.log'),physical_log_sha256=[sha(p) for p in paths],capture_path=str(C),pi_bytes=BYTES,pi_crc32=CRC,pi_dom1=dict(lat=5,pwd=4,pgs=15,rls=0),sizes_commands=SIZES,mean_slope_ticks_per_group=avg,stream_minus_idle_ticks_per_group=avg['stream']-avg['idle'],individual_slopes=slopes,heldout=held,physical_samples=runs,scope='Standalone resident production paired group instruction body with interrupt-chained alternating G3-sized PI DMAs. CPU Count wall includes halt polling and PI interrupt overhead, excluding command DMA. This is not executed inside the real G3 runtime or its ring scheduler; comparison to the 607.45-tick legacy instruction body is across different kernels.'),indent=2,sort_keys=True))
if __name__=='__main__': main()
