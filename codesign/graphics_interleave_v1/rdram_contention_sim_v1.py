#!/usr/bin/env python3
"""Tensor64 RDRAM contention SIM v1; ANALYTIC predictions, NOT measured token deltas.

Physical fit corpus: heldout_declaration_v1.json, split frozen separately before first
calibrate(). Hardware: four independently mapped 2 MiB dies, two 1 MiB banks/die,
2 KiB rows, one open row per bank. RI miss retry latency is fixed. No destructive
register programming or guest operations occur in this module.

CAUTION: absolute graphics/token output is a falsifiable engineering hypothesis.
The B-P2 640-width menu scanout is NOT the CDB3 256x240 VI mode; no physical
CDB3 VI-off control exists yet. Wide uncalibrated bounds are mandatory.
"""
from __future__ import annotations
import argparse
import hashlib
import heapq
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

HERE=Path(__file__).resolve().parent
COUNT_HZ=46_875_000
NS_PER_TICK=1e9/COUNT_HZ
RDRAM_BYTES=8*1024*1024
DIE_BYTES=2*1024*1024
BANK_BYTES=1024*1024
ROW_BYTES=2048
FRAME_HZ=60.0                    # nominal assumed for model; confirm region on physical run
BASE_CDB3_MS=950.990             # SOL11 real Engram g5l2 MEASURED-PHYS; VI already active at 256x240x16
CDB3_PI_BOUND_MS=933.0           # approximate p5_steady layer-load duration, report calls this ~933
CDB3_HIGHWATER=8_117_872
FB_BASE_BYTES=256*240*2
RI_LATENCY_REG=0x0F             # B-P1 MEASURED-PHYS; not a physical tuning authorization
RI_REFRESH_CLEAN=52
RI_REFRESH_DIRTY=54
# P3 reports no improvement from RAS tuning; not user-tunable inside ROM.
RI_ROW_MISS_WAIT_NS=79.0         # B-P2 s1 independent same-bank miss ~433 vs same-row ~354 ns
MASTER_PRIORITY={'refresh':0,'vi_scanout':1,'pi_dma_write':2,'sp_dma':3,'rdp_fb_write':4,
                 'cpu_cached_fill':5,'cpu_uncached':6,'cpu_fb_write':7}


def measurement_manifest(path: Optional[Path]=None) -> dict:
    data=json.loads((path or HERE/'heldout_declaration_v1.json').read_text())
    ids=[c['id'] for c in data['cases']]
    assert len(ids)==len(set(ids))
    held=[c for c in data['cases'] if c['partition']=='heldout']
    assert len(held)/len(ids)>=.30 and len(held)==data['counts']['heldout']
    return data


def _med(seq, default):
    return float(statistics.median(seq)) if seq else float(default)


def _is_local(c):
    # only the menu VI framebuffer in die 0/bank 0; other banks see shared arbitration tax
    return c['vi']=='active640' and c['device']==0 and c['bank']==0


def calibrate(manifest: Optional[dict]=None) -> dict:
    """FIT TRAIN ONLY. This function never inspects held-out observations."""
    d=manifest or measurement_manifest()
    training=[r for r in d['cases'] if r['partition']=='train']
    metrics=sorted({r['metric'] for r in training})
    baseline={}
    local={}
    for metric in metrics:
        rows=[r for r in training if r['metric']==metric]
        normal=[r['observed'] for r in rows if not _is_local(r) and r['vi']=='active640']
        blank=[r['observed'] for r in rows if r['vi']=='off']
        # Keep separate VI modes. For any unobserved off metric, divide active anchor
        # by median trained global VI ratio. No held-out data can enter these equations.
        baseline[metric]={'on':_med(normal,math.nan),'off':_med(blank,math.nan)}
    paired=[]
    for m in ('lw_ns','fill64_ns','sp1k_ticks'):
        b=baseline.get(m,{})
        if math.isfinite(b.get('on',math.nan)) and math.isfinite(b.get('off',math.nan)):
            paired.append(b['on']/b['off'])
    global_ratio=_med(paired,1.03)
    for metric, values in baseline.items():
        if not math.isfinite(values['on']) and not math.isfinite(values['off']):
            # Both modes absent for nonlocal row pairs. Row latency starts from
            # TRAINED CPU lw, plus P3/v2's predeclared fixed RI miss wait.
            lw=baseline['lw_ns']
            offset=RI_ROW_MISS_WAIT_NS if metric=='row_miss_ns' else 0.
            values['on']=lw['on']+offset
            values['off']=lw['off']+offset
        elif not math.isfinite(values['on']):
            values['on']=values['off']*global_ratio
        elif not math.isfinite(values['off']):
            values['off']=values['on']/global_ratio
        rows=[r for r in training if r['metric']==metric and _is_local(r)]
        local[metric]=(_med([r['observed'] for r in rows],values['on']) / values['on']) if rows else math.nan
    # Backstop local-effect inference from separate trained transfer modes (no held-out).
    tested=[local.get(m,math.nan) for m in ('ld_ns','fill64_ns','sp4k_ticks')]
    local_ratio=_med([x for x in tested if math.isfinite(x)],1.04)
    for m in local:
        if not math.isfinite(local[m]):
            local[m]=local_ratio
    # Two experiment ratios measured with B-P2 physical PI/SP overlap; not fitted to CDB3.
    return {
      'source':'B-P2 physical published aggregates, declared train partition only',
      'train_n':len(training),
      'heldout_n':len(d['cases'])-len(training),
      'ri_latency_reg':RI_LATENCY_REG,
      'ri_miss_wait_ns':RI_ROW_MISS_WAIT_NS,
      'refresh_clean_cycles':RI_REFRESH_CLEAN,
      'refresh_dirty_cycles':RI_REFRESH_DIRTY,
      'global_vi_ratio_median':round(global_ratio,9),
      'local_vi_ratio_fallback':round(local_ratio,9),
      'metrics':{k:{'on':round(v['on'],6),'off':round(v['off'],6),
                    'local_ratio':round(local[k],6)} for k,v in baseline.items()},
    }


def predict_measurement(row:dict, fit:dict) -> float:
    metric=row['metric']
    p=fit['metrics'][metric]
    base=p['off'] if row['vi']=='off' else p['on']
    return base * (p['local_ratio'] if _is_local(row) else 1)


def score_holdout(fit:dict, manifest:Optional[dict]=None)->dict:
    d=manifest or measurement_manifest()
    results=[]
    for r in d['cases']:
        if r['partition']!='heldout':
            continue
        prediction=predict_measurement(r,fit)
        observed=r['observed']
        results.append(dict(id=r['id'],metric=r['metric'],observed=observed,
                            predicted=round(prediction,6),
                            residual=round(prediction-observed,6),
                            residual_percent=round((prediction/observed-1)*100,4),
                            source=r['source']))
    errors=[abs(r['residual_percent']) for r in results]
    return {'evidence':'held-out MEASURED-PHYS aggregate values versus SIM (no retraining)',
            'n':len(results),'median_abs_pct':round(statistics.median(errors),4),
            'max_abs_pct':round(max(errors),4),'cases':results}


def address_geometry(addr:int)->tuple[int,int,int,int]:
    if not (0<=addr<RDRAM_BYTES):
        raise ValueError('RDRAM address outside 8 MiB')
    return addr//DIE_BYTES, (addr>>20)&1, (addr>>11)&511, addr&2047


@dataclass(frozen=True)
class Request:
    master:str
    address:int
    size:int
    release_ns:float=0
    source:str=''
    def __post_init__(self):
        if self.master not in MASTER_PRIORITY: raise ValueError('unknown master')
        if self.size<1 or self.address<0 or self.address+self.size>RDRAM_BYTES:
            raise ValueError('request outside RDRAM')


@dataclass
class VIConfig:
    enabled:bool=True
    width:int=256
    height:int=240
    bpp:int=16
    aa_mode:str='resample'
    active_lines:int=240
    origin:int=0x00100000          # hypothetical placement, not actual CDB3 heap address
    hz:float=FRAME_HZ
    duty:float=1.0
    def __post_init__(self):
        if self.width<=0 or self.height<=0 or self.active_lines<0: raise ValueError('invalid VI dimensions')
        if self.bpp not in (16,32): raise ValueError('bpp must be 16 or 32')
        if self.aa_mode not in ('off','resample','resample_fetch'): raise ValueError('unknown AA mode')
        if self.hz<=0 or not 0<=self.duty<=1: raise ValueError('invalid VI timing')


@dataclass
class RITiming:
    latency_reg:int=RI_LATENCY_REG
    refresh_clean_cycles:int=RI_REFRESH_CLEAN
    refresh_dirty_cycles:int=RI_REFRESH_DIRTY
    miss_wait_ns:float=RI_ROW_MISS_WAIT_NS
    refresh_period_ns:float=63_500.0     # R-P3 analytic estimate; not measured periodic waveform
    refresh_stall_ns:float=480.0         # SIM assumption, do not claim physical measurement
    def __post_init__(self):
        if not (0<=self.latency_reg<=255 and self.refresh_clean_cycles>=0
                and self.refresh_dirty_cycles>=0 and self.miss_wait_ns>=0):
            raise ValueError('invalid RI parameters')


class Arbiter:
    """A single RDRAM service queue with per-die/bank open rows and fixed RI misses.

    Discrete transactions are split at 2 KiB boundaries. Priority decides simultaneous
    arrivals; the service already in flight is nonpreemptible. Throughput values for
    PI/SP are independently anchored to aggregate transfer timings, not a cycle-exact
    arbiter reconstruction. This can TEST direction, not certify sub-ms token deltas.
    """
    def __init__(self,fit:dict,vi:Optional[VIConfig]=None,ri:Optional[RITiming]=None):
        self.fit=fit
        self.vi=vi or VIConfig()
        self.ri=ri or RITiming()
        self.open_rows={(die,bank):None for die in range(4) for bank in range(2)}
        self.bus_free_ns=0.
        self.last_owner=None
        self.busy_ns=0.
        self.wait_ns={k:0. for k in MASTER_PRIORITY}
        self.service_ns={k:0. for k in MASTER_PRIORITY}
        self.completed={k:0 for k in MASTER_PRIORITY}
        self.row_misses=0
    def _base(self,master,bytes_):
        m=self.fit['metrics']
        if master=='cpu_uncached': return m['lw_ns']['off']+max(0,bytes_-4)*0.22
        if master=='cpu_cached_fill': return m['fill64_ns']['off']*bytes_/16
        if master=='sp_dma':
            one=m['sp1k_ticks']['off']*NS_PER_TICK
            four=m['sp4k_ticks']['off']*NS_PER_TICK/4
            return (one if bytes_<=1024 else four*bytes_/1024)
        if master=='pi_dma_write':
            return m['pi256k_ticks']['off']*NS_PER_TICK*bytes_/(256*1024)
        if master=='vi_scanout': return bytes_/0.20  # 200 MB/s placeholder (SIM, not measured)
        if master=='refresh': return self.ri.refresh_stall_ns
        if master in ('cpu_fb_write','rdp_fb_write'): return bytes_/(0.012 if master=='cpu_fb_write' else 0.075)+200
        raise ValueError(master)
    def refresh_requests(self,duration_ms:float)->list[Request]:
        """Scheduled approximate periodic RI refresh; period and stall are hypotheses."""
        if duration_ms<0: raise ValueError('negative duration')
        n=int(duration_ms*1e6/self.ri.refresh_period_ns)
        return [Request('refresh',(i%4)*DIE_BYTES,1,(i+1)*self.ri.refresh_period_ns,'RI')
                for i in range(n)]

    def run(self,requests:list[Request])->dict:
        # Request bundles are prioritized at same timestamp. Not a CPU cycle trace.
        q=[]
        for i,r in enumerate(requests):
            offset=0
            while offset<r.size:
                addr=r.address+offset
                length=min(r.size-offset,ROW_BYTES-(addr%ROW_BYTES))
                heapq.heappush(q,(r.release_ns,MASTER_PRIORITY[r.master],i,offset,r.master,addr,length))
                offset+=length
        while q:
            release,_,i,offset,master,addr,n=heapq.heappop(q)
            start=max(release,self.bus_free_ns)
            die,bank,row,_=address_geometry(addr)
            key=(die,bank)
            miss=self.open_rows[key] not in (None,row)
            if miss:self.row_misses+=1
            # Costs of alternating open rows explicitly, including VI bank conflicts.
            row_cost=self.ri.miss_wait_ns if miss else 0.
            self.open_rows[key]=row
            service=self._base(master,n)+row_cost
            self.bus_free_ns=start+service
            self.wait_ns[master]+=start-release
            self.service_ns[master]+=service
            self.busy_ns+=service
            self.completed[master]+=1
            self.last_owner=master
        return {'completion_ns':self.bus_free_ns,'busy_ns':self.busy_ns,
                'wait_ns':{k:round(v,3) for k,v in self.wait_ns.items()},
                'service_ns':{k:round(v,3) for k,v in self.service_ns.items()},
                'transactions':self.completed,'row_misses':self.row_misses,
                'ri_latency_reg':self.ri.latency_reg}
    def vi_requests(self,duration_ms:float)->list[Request]:
        if not self.vi.enabled or not self.vi.duty:return []
        v=self.vi
        frames=max(1,math.ceil(duration_ms*v.hz/1000))
        lines=min(v.active_lines,v.height)
        frame_ns=1e9/v.hz
        out=[]
        for frame in range(frames):
            for line in range(lines):
                t=(frame+(line+.5)/max(1,lines))*frame_ns
                if t>duration_ms*1e6: break
                if (line+0.5)/max(1,lines)>v.duty: continue
                addr=v.origin+line*v.width*v.bpp//8
                if addr+v.width*v.bpp//8 <= RDRAM_BYTES:
                    out.append(Request('vi_scanout',addr,v.width*v.bpp//8,t,'VI'))
        return out


def _interference_intensity(v:VIConfig)->float:
    if not v.enabled or v.duty==0:return 0
    # 640x240 16bpp AA-resample menu in B-P2 = unit exposure. Height/region unmeasured.
    aa={'off':0.8,'resample':1.0,'resample_fetch':1.2}[v.aa_mode]
    return (v.width*min(v.height,v.active_lines)*v.bpp/(640*240*16))*v.duty*aa*(v.hz/60)


def _fb_work_ms(pixels:int,method:str,fit:dict)->float:
    if pixels<=0:return 0.
    # No measured RDP FB fill rates for this CDB3 workload. V1 prediction bands wide.
    # CPU uncached baseline is not bulk copy throughput, thus use explicit hypothetical
    # per-pixel rates plus fixed dispatch rather than pretending calibration exists.
    if method=='cpu':return 0.008+pixels*2/12_000_000*1000
    if method=='rdp':return 0.028+pixels*2/75_000_000*1000
    if method=='sp':return 0.035+pixels*2/25_000_000*1000
    if method=='none':return 0
    raise ValueError('unsupported writer')


def token_prediction(vi:VIConfig,write_pixels:int=0,writer:str='cpu',
                     fb_placement:str='onboard',write_during:str='pi',
                     ri:Optional[RITiming]=None,fit:Optional[dict]=None)->dict:
    fit=fit or calibrate()
    if fb_placement not in ('onboard','pak'):raise ValueError('invalid placement')
    if write_during not in ('pi','between_tokens','exposed_tail'): raise ValueError('invalid schedule')
    ri=ri or RITiming()
    base_vi=VIConfig()
    pressure=_interference_intensity(vi)
    base_pressure=_interference_intensity(base_vi)
    # There is no measured PI+VI slowdown. Sensitivity sweep [0,0.004] at
    # 640-width equivalent, with 0.001 central. Neither is called measured.
    pi_sens=0.001
    # B-P2 measured global VI cost at 640-width: CPU ~2%, fill ~3%, SP ~5%.
    # CDB3 exposed tail assumed half cache-fill/half SP work (unverified).
    tail_sens=0.5*(fit['global_vi_ratio_median']-1)+0.5*0.050
    if vi.enabled and vi.origin//BANK_BYTES==0:
        # Menu framebuffer location incurs row conflicts in die0/bank0;
        # the CDB3 hot-ring bank location is unknown. Keep this as uncertainty.
        local_pressure=0.0
    else:local_pressure=0.0
    load_delta=pressure-base_pressure
    pi_effect=CDB3_PI_BOUND_MS*pi_sens*load_delta
    tail_effect=(BASE_CDB3_MS-CDB3_PI_BOUND_MS)*tail_sens*load_delta
    write_cost=_fb_work_ms(write_pixels,writer,fit)
    # PI-bound schedule can overlap graphics work only if small enough to be
    # entirely absorbed by unverified slack; no unconditional 'free' claims.
    slack=3.0 if write_during=='pi' else 0.0
    exposed_write=max(0.,write_cost-slack) if write_during=='pi' else write_cost
    if write_during=='between_tokens':
        # Wall intertoken period includes writes even if decode window excludes them.
        pass
    center=BASE_CDB3_MS+pi_effect+tail_effect+exposed_write
    uncertainty=(
       CDB3_PI_BOUND_MS*0.004*abs(load_delta)
       +(BASE_CDB3_MS-CDB3_PI_BOUND_MS)*0.060*abs(load_delta)
       +write_cost*(2.0 if write_during=='pi' else 1.0)+0.8
    )
    return {
      'evidence':'SIM-V1 / UNVALIDATED extrapolation, base CDB3 950.990 ms MEASURED-PHYS',
      'base_ms':BASE_CDB3_MS,'sim_ms_token':round(center,4),
      'delta_ms_token':round(center-BASE_CDB3_MS,4),
      'uncertainty_interval_ms':[
         round(max(0.,center-uncertainty),4),
         round(center+uncertainty,4)],
      'vi_pressure_640_equiv':round(pressure,6),
      'vi_pi_sensitivity_640_assumed':pi_sens,
      'write_ms_unvalidated':round(write_cost,4),
      'graphics_hidden_under_pi_sim':write_during=='pi' and write_cost<=slack,
      'hidden_reason':'write service assumed overlappable under PI slack; PI DMA arbitration may defeat assumption'
          if write_during=='pi' else 'writes exposed outside PI-bound phase',
      'fb_placement':fb_placement,'fb_size_bytes':vi.width*vi.height*vi.bpp//8,
      'rdram_peak_bytes_if_realloc_in_place':CDB3_HIGHWATER-FB_BASE_BYTES+vi.width*vi.height*vi.bpp//8,
      'requires_expansion_pak':True,
      'ri_latency_reg':ri.latency_reg,'ri_refresh_clean_cycles':ri.refresh_clean_cycles,
      'ri_refresh_dirty_cycles':ri.refresh_dirty_cycles,
      'ri_timing_unvalidated_override':ri!=RITiming(),
    }


def graphics_interleave(fit:Optional[dict]=None)->list[dict]:
    """Four owner loads, 3 configs each, both onboard/Pak target placements."""
    fit=fit or calibrate()
    configs=[
      ('token_text','glyph_8x8',VIConfig(),64,'cpu','pi'),
      ('token_text','two_lines',VIConfig(),2*256*8,'cpu','pi'),
      ('token_text','compact_160x120',VIConfig(width=160,height=120,active_lines=120),400,'cpu','pi'),
      ('vi_windows','vi_off_decode',VIConfig(enabled=False),0,'none','pi'),
      ('vi_windows','vi_on_12pct',VIConfig(duty=0.12),64,'cpu','between_tokens'),
      ('vi_windows','vi_off_low_res',VIConfig(enabled=False,width=160,height=120,active_lines=120),384,'cpu','between_tokens'),
      ('small_animation','anim_128x96',VIConfig(width=128,height=96,active_lines=96),512,'cpu','pi'),
      ('small_animation','anim_160x120',VIConfig(width=160,height=120,active_lines=120),1536,'rdp','pi'),
      ('small_animation','anim_256x240',VIConfig(),2048,'sp','pi'),
      ('fade_indicator','dot_8x8',VIConfig(),64,'cpu','between_tokens'),
      ('fade_indicator','fade_128px',VIConfig(),128,'rdp','pi'),
      ('fade_indicator','fade_16x16',VIConfig(width=160,height=120,active_lines=120),256,'cpu','pi'),
    ]
    result=[]
    for family,name,vi,pixels,writer,timing in configs:
        for loc in ('onboard','pak'):
            # Hypothetical fb target address; never claim actual runtime placement.
            v=VIConfig(**{**asdict(vi),'origin':0x00100000 if loc=='onboard' else 0x00500000})
            p=token_prediction(v,pixels,writer,loc,timing,fit=fit)
            result.append({'load':family,'variant':name,'placement':loc,
                           'vi':asdict(v),'writer':writer,'write_pixels':pixels,
                           'write_timing':timing,**p})
    return result


def frozen_predictions(fit:Optional[dict]=None)->dict:
    fit=fit or calibrate()
    sc=graphics_interleave(fit)
    # Up to 20 predetermined ROM cases. Four owner loads each both placements +
    # VI-off reference and stress mode parameters, all prediction-before-probe.
    targets={('token_text','glyph_8x8'),('vi_windows','vi_off_decode'),
      ('small_animation','anim_128x96'),('fade_indicator','dot_8x8'),
      ('token_text','two_lines'),('vi_windows','vi_on_12pct'),
      ('small_animation','anim_160x120'),('fade_indicator','fade_128px'),
      ('vi_windows','vi_off_low_res')}
    cases=[s for s in sc if (s['load'],s['variant']) in targets]
    assert len(cases)==18
    ref=token_prediction(VIConfig(enabled=False))
    return {'schema':'t64-graphics-freeze-v1','evidence':'SIM-V1 PREDICTIONS ONLY, NO PHYSICAL GRAPHICS PROBE',
      'frozen_for':'future physical probe; no console sessions have been attempted',
      'source_read_only':['2026-10-20_rdram_physical_answers_v1.md',
         '2026-10-21_rdram_ras_physical_results_v1.md',
         '2026-10-21_sol11_engram_real_physical_results_v1.md',
         '2026-10-21_cdb3_rdram_map_v1.md'],
      'calibration':fit,'heldout':score_holdout(fit),
      'cdb3_vi_blank_prediction':ref,'all_graphics_configurations':sc,
      'probe_cases':cases,'notes':[
        'Framebuffers in onboard and Pak are hypothetical placement parameters; actual in-place FB relocation not yet implemented.',
        'Calibrated VI state is B-P2 menu 640-width, not CDB3 256x240; physical test mandatory.',
        'No RAS register speedup predicted; RI/refresh knobs are SIM scenario parameters and not changed in the ROM.',
        'Active lines, refresh stall, VI interference and FB write rates need independent physical identification.',
        'Token baseline already includes single 256x240x16 FB and 1Hz 8x8 indicator.',
        'Unchanged baseline bytes account for 8 MiB; 4 MiB on-board-only decode cannot fit CDB3.'
      ]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--json',type=Path,help='write frozen predictions JSON')
    parser.add_argument('--test-calibration',action='store_true')
    args=parser.parse_args()
    fit=calibrate()
    doc=frozen_predictions(fit)
    if args.json:
        args.json.write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
        print('PREDICTIONS',args.json,hashlib.sha256(args.json.read_bytes()).hexdigest())
    else:
        print(json.dumps(doc if not args.test_calibration else doc['heldout'],indent=2))


if __name__=='__main__':main()
