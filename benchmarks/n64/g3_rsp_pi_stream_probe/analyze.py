"""Validate Ares and SC64 raw captures for the G3-sized PI stream probe."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import statistics
import zlib

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ROM=HERE/'g3_rsp_pi_stream_probe.z64'
CAPTURES=Path('/Volumes/NVM/Tensor64-Private/working/g3_rsp_pi_stream_probe/t64-probe-console-20261111-g3-stream')
SIZES=(1,8,64,256)
FIXTURES=(0,3)
PI_BYTES=(883328,495360)
PI_CRC=tuple(f'{zlib.crc32(bytes((i*13+7)&255 for i in range(n))):08x}' for n in PI_BYTES)

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def parse(path):
    text=path.read_text(); lines=text.splitlines(); digest=sha(ROM)
    if lines.count('ROM_SHA256='+digest)!=1 or lines.count('T64STREAM,DONE,ok=1')!=1:
        raise ValueError(f'{path}: incorrect ROM or incomplete capture')
    starts=[x for x in lines if x.startswith('T64STREAM,START,')]
    if len(starts)!=1: raise ValueError('missing initial PI reference')
    start=dict(x.split('=',1) for x in starts[0].split(',')[2:])
    if (start['shared_crc'],start['expert_crc'])!=PI_CRC or tuple(int(start[k]) for k in ('lat','pwd','pgs','rls'))!=(5,4,15,0):
        raise ValueError('PI payload CRC or timing mismatch')
    samples=[]
    for line in lines:
        if not line.startswith('T64STREAM,SAMPLE,'):continue
        row=dict(x.split('=',1) for x in line.split(',')[2:])
        for k in ('fixture','mode','trial','commands','groups','start','end','ticks','pi_bytes','pi_start','pi_end','pi_busy_end','errors'):
            row[k]=int(row[k])
        if row['errors'] or row['groups']!=8*row['commands'] or row['ticks']!=(row['end']-row['start'])%2**32:
            raise ValueError('output, counter, or timing failure')
        if row['mode']:
            if row['pi_bytes']!=PI_BYTES[row['trial']] or row['pi_crc']!=PI_CRC[row['trial']] or row['pi_busy_end']!=1:
                raise ValueError('PI transfer mismatch or missing overlap')
            if (row['end']-row['pi_start'])%2**32 >= (row['pi_end']-row['pi_start'])%2**32:
                raise ValueError('PI timing bounds inconsistent')
        elif any(row[k] for k in ('pi_bytes','pi_start','pi_end','pi_busy_end')) or row['pi_crc']!='00000000':
            raise ValueError('PI activity in idle sample')
        samples.append(row)
    expected=[]
    for fixture_index,fixture in enumerate(FIXTURES):
        for trial in range(2):
            for index,n in enumerate(SIZES):
                mode=(fixture_index+trial+index)&1
                expected.extend([(fixture,trial,n,mode),(fixture,trial,n,1-mode)])
    if [(r['fixture'],r['trial'],r['commands'],r['mode']) for r in samples]!=expected:
        raise ValueError('sample coverage/order mismatch')
    return samples

def main():
    if (HERE/'rsp_scaled_i4.S').read_bytes()!=(ROOT/'benchmarks/n64/g3_group_counter_probe/rsp_scaled_i4.S').read_bytes():
        raise ValueError('overlay differs from validated G3 counter overlay')
    ares=parse(HERE/'ares_run.log')
    paths=[CAPTURES/f'guest-{i}.log' for i in range(2)]
    captures=[parse(p) for p in paths]
    baseline={(x['fixture'],x['trial'],x['commands'],x['mode']):x['crc'] for x in ares}
    if any(any(x['crc']!=baseline[(x['fixture'],x['trial'],x['commands'],x['mode'])] for x in rows) for rows in captures):
        raise ValueError('physical output CRC differs from Ares')
    slopes=defaultdict(list); heldout=[]
    for run,rows in enumerate(captures):
        by={(r['fixture'],r['trial'],r['mode'],r['commands']):r for r in rows}
        for fixture in FIXTURES:
            for trial in range(2):
                for mode in range(2):
                    first=by[fixture,trial,mode,1]; last=by[fixture,trial,mode,256]
                    slope=(last['ticks']-first['ticks'])/(last['groups']-first['groups'])
                    intercept=first['ticks']-slope*first['groups']
                    slopes[('idle','stream')[mode]].append(slope)
                    for n in (8,64):
                        r=by[fixture,trial,mode,n]
                        heldout.append({'run':run,'fixture':fixture,'trial':trial,'mode':mode,'groups':r['groups'],'measured_ticks':r['ticks'],'predicted_ticks':intercept+slope*r['groups']})
    avg={k:statistics.mean(v) for k,v in slopes.items()}
    print(json.dumps({'schema':'tensor64-g3-pi-stream-command-v1','evidence':'PHYSICAL-CONSOLE-CAPTURE','rom_sha256':sha(ROM),
       'overlay_sha256':sha(HERE/'rsp_scaled_i4.S'),'ares_log_sha256':sha(HERE/'ares_run.log'),
       'physical_log_sha256':[sha(p) for p in paths],'capture_path':str(CAPTURES),'pi_bytes':PI_BYTES,'pi_crc32':PI_CRC,
       'pi_dom1':{'lat':5,'pwd':4,'pgs':15,'rls':0},'sizes_commands':SIZES,'groups_per_command':8,
       'mean_slope_ticks_per_group':avg,'stream_minus_idle_ticks_per_group':avg['stream']-avg['idle'],
       'heldout':heldout,'physical_samples':captures,
       'scope':'Synthetic 32-row repeated complete paired GEMV commands with SP DMAs and group counter, concurrent with a single synthetic PI transfer sized as a G3 shared or expert load. CPU Count enqueue-to-sync wall includes queue and observation overhead. All PI transfers remained busy at observed command completion. This does not reproduce the real G3 interrupt-chained streaming cadence, full row dimensions, or per-group execution boundaries.'},indent=2,sort_keys=True))

if __name__=='__main__': main()
