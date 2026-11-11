"""Validate Ares and console captures and bound observed SP DMA busy time."""
from pathlib import Path
import hashlib, json, os, statistics, zlib
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
GEOMETRY=os.environ.get('G3_DMA_GEOMETRY')=='1'
ROM=Path(os.environ.get('G3_DMA_ROM',H/('g3_sp_dma_geometry_probe.z64' if GEOMETRY else 'g3_sp_dma_occupancy_probe.z64')))
CAP=Path('/Volumes/NVM/Tensor64-Private/working/g3_sp_dma_occupancy_probe')/('t64-probe-console-20261111-sp-geometry' if GEOMETRY else 't64-probe-console-20261111-sp-occupancy')
SHAPES=((8,1,8),(128,1,128),(256,1,256),(8,8,32),(8,8,128),(8,8,160),(8,8,176),(8,10,128),(8,11,128),(8,16,128)) if GEOMETRY else ((8,8,256),(8,16,256),(8,8,512),(512,1,512),(1024,1,1024),(8,12,256))
BYTES=(883328,495360)
CRC=tuple(f'{zlib.crc32(bytes((i*13+7)&255 for i in range(n))):08x}' for n in BYTES)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def delta(a,b): return (b-a)&0xffffffff
def parse(path):
    lines=path.read_text().splitlines()
    if lines.count('ROM_SHA256='+sha(ROM))!=1 or lines.count('T64OCC,DONE,ok=1')!=1: raise ValueError(f'{path}: incomplete or incorrect ROM')
    starts=[dict(x.split('=',1) for x in s.split(',')[2:]) for s in lines if s.startswith('T64OCC,START,')]
    if len(starts)!=1 or (starts[0]['shared_crc'],starts[0]['expert_crc'])!=CRC or tuple(int(starts[0][k]) for k in ('lat','pwd','pgs','rls'))!=(5,4,15,0): raise ValueError('PI payload or timing')
    samples=[]; nums=[]
    for line in lines:
        if line.startswith('T64OCC,SAMPLE,'):
            r=dict(x.split('=',1) for x in line.split(',')[2:])
            for k in ('shape','direction','mode','trial','width','height','pitch','transfers','rsp_halted','rsp_busy_end','dmabad','errors'): r[k]=int(r[k])
            r['sp']=[];r['pi']=[];samples.append(r)
        elif line.startswith('T64OCC,SP,') or line.startswith('T64OCC,PI,'):
            event={k:int(v) for k,v in (x.split('=',1) for x in line.split(',')[2:])}
            samples[-1]['sp' if line.startswith('T64OCC,SP,') else 'pi'].append(event)
        elif line.startswith('T64OCC,NUM,'):
            r=dict(x.split('=',1) for x in line.split(',')[2:])
            for k in ('op','n','mode','trial','start','end','ticks','pi_start','pi_end','rsp_end','errors'):r[k]=int(r[k])
            nums.append(r)
    expected=[(s,d,m,t) for s in range(len(SHAPES)) for d in range(2) for t,m in enumerate((0,1,1,0))]
    if [(r['shape'],r['direction'],r['mode'],r['trial']) for r in samples]!=expected: raise ValueError('sample order')
    for r in samples:
        if (r['width'],r['height'],r['pitch'])!=SHAPES[r['shape']] or r['errors'] or r['dmabad'] or r['rsp_halted'] or not r['rsp_busy_end'] or r['crc']!='3f45aabf': raise ValueError('DMA or RSP data mismatch')
        if len(r['sp'])!=32 or len(r['pi'])!=r['transfers'] or bool(r['pi'])!=bool(r['mode']): raise ValueError('DMA event counts')
        for i,p in enumerate(r['pi']):
            if p['index']!=i or p['bytes']!=BYTES[i%2] or delta(p['start'],p['end'])<100000: raise ValueError('PI event mismatch')
        if r['mode'] and r['pi_crc']!=CRC[(r['transfers']-1)%2]: raise ValueError('PI CRC mismatch')
        for i,e in enumerate(r['sp']):
            if e['index']!=i or delta(e['issue0'],e['done'])>100000 or delta(e['issue0'],e['issue1'])>delta(e['issue0'],e['done']): raise ValueError('SP event timing')
            e['upper_ticks']=delta(e['issue0'],e['done'])
            first=delta(e['issue0'],e['first']);last=delta(e['issue0'],e['last'])
            e['lower_ticks']=max(0,last-first) if e['seen'] else 0
            if e['lower_ticks']>e['upper_ticks']:raise ValueError('busy bounds')
            e['pi_continuous']=bool(e['pi0'] and e['pi1'] and e['pin0']==e['pin1'])
            if not r['mode'] and (e['pi0'] or e['pi1'] or e['pin0'] or e['pin1']): raise ValueError('unexpected PI activity')
    expected_num=[] if GEOMETRY else [(op,n,m,t) for op in range(4) for n in (512,1024) for t,m in enumerate((0,1,1,0))]
    if [(r['op'],r['n'],r['mode'],r['trial']) for r in nums]!=expected_num: raise ValueError('numerics order')
    for r in nums:
        if r['errors'] or not r['rsp_end'] or r['pi_start']!=r['mode'] or r['pi_end']!=r['mode'] or r['ticks']!=delta(r['start'],r['end']): raise ValueError('numerics output or overlap')
    return samples,nums

def main():
    ares_log=Path(os.environ.get('G3_DMA_ARES_LOG',H/('ares_geometry_run.log' if GEOMETRY else 'ares_run.log')))
    ares,anums=parse(ares_log); paths=[CAP/f'guest-{i}.log' for i in range(2)]; captures=[parse(p) for p in paths]
    base={(r['op'],r['n']):r['crc'] for r in anums}
    if any(r['crc']!=base[(r['op'],r['n'])] for _,nums in captures for r in nums): raise ValueError('physical numerics CRC differs from Ares')
    if any(r['crc']!=base[(r['op'],r['n'])] for r in anums): raise ValueError('Ares numerics CRC inconsistency')
    occupancy=[]
    for shape,(width,height,pitch) in enumerate(SHAPES):
        for direction in range(2):
            for mode in range(2):
                rows=[r for sam,_ in captures for r in sam if (r['shape'],r['direction'],r['mode'])==(shape,direction,mode)]
                ev=[e for r in rows for e in r['sp'] if not mode or e['pi_continuous']]
                if len(ev)<32: raise ValueError('insufficient same-PI-transfer overlap')
                occupancy.append(dict(shape=shape,direction=['read_to_sp','write_to_rdram'][direction],mode=['pi_idle','pi_stream'][mode],width=width,height=height,pitch=pitch,event_count=len(ev),seen_busy=sum(bool(e['seen']) for e in ev),median_busy_lower_ticks=statistics.median(e['lower_ticks'] for e in ev),median_issue_to_observed_idle_upper_ticks=statistics.median(e['upper_ticks'] for e in ev),heldout_half_median_lower_ticks=statistics.median(e['lower_ticks'] for r in rows for e in r['sp'][16:] if not mode or e['pi_continuous']),pi_transfer_indices=sorted({e['pin0'] for e in ev}) if mode else []))
    prior=json.loads((ROOT/'codesign/tick_e2e/cpu_whole_numerics_calibration.json').read_text())
    names=('activation_quant','norm_quant','swiglu','residual_add'); numeric=[]
    for op,name in enumerate(() if GEOMETRY else names):
        for n in (512,1024):
            old=[v['measured_ticks'] for v in prior['cases'][name]['heldout'] if v['elements']==n]
            for mode in range(2):
                measured=[r['ticks'] for _,num in captures for r in num if (r['op'],r['n'],r['mode'])==(op,n,mode)]
                numeric.append(dict(operation=name,elements=n,mode=['rsp_pi_idle','rsp_pi_stream'][mode],ticks_median=statistics.median(measured),prior_warm_median=statistics.median(old),ratio_to_prior_warm=statistics.median(measured)/statistics.median(old),raw_ticks=measured))
    ratios=[r['ratio_to_prior_warm'] for r in numeric]
    interpretation=('Numerics not measured in geometry probe.' if GEOMETRY else f'Synthetic concurrent numeric medians range from {min(ratios):.3f} to {max(ratios):.3f} times the earlier warm held-out medians; SwiGLU is lower and the other sampled operations are higher. Code placement and synthetic concurrency differ, so this does not establish whether warm prices overstate actual G3 in-situ numerics.')
    print(json.dumps(dict(cpu_numerics_interpretation=interpretation,schema='tensor64-sp-dma-occupancy-poll-v1',evidence='PHYSICAL-CONSOLE-CAPTURE',rom_sha256=sha(ROM),ares_log_sha256=sha(ares_log),physical_log_sha256=[sha(p) for p in paths],capture_path=str(CAP),pi_sizes=BYTES,pi_crc32=CRC,occupancy=occupancy,numerics=numeric,physical_samples=[s for s,n in captures],physical_numerics=[n for s,n in captures],scope='Synthetic resident paired G3 RSP compute with CPU-issued serialized SP DMAs, alternating PI idle and IRQ-chained synthetic G3-sized transfers. Busy high observations bound SP busy duration below; Count from before issue until observed idle bounds it above and includes CPU polling, bus access and interrupt latency. Narrow transfers can complete before the first busy observation. This is not an exact exclusive DMA cycle counter or the real G3 schedule. CPU numerics use the original warm input and concurrent synthetic RSP with optional PI; they do not establish real-runtime prices.'),indent=2,sort_keys=True))
if __name__=='__main__':main()
