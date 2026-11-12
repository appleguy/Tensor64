"""Opt-in, measured-source-only G3 service bounds and conditional PI/RDRAM overlap.

No generic auto-price fallback. Unmatched geometry stays explicitly unpriced.
Upper/lower DMA samples are observed CPU-poll envelopes of sample medians, NOT
exact exclusive occupancy or guaranteed per-call bounds. RSP vector operations
are isolated physical per-iteration point-estimates, NOT in-situ work.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

from codesign.event_sim import g3_sim as g3
from .inventory import Quantity

ROOT = Path(__file__).resolve().parent
TICKS_PER_MS = 46875
GEOMETRY = json.loads((ROOT / 'g3_sp_dma_geometry_calibration.json').read_text())
OCCUPANCY = json.loads((ROOT / 'g3_sp_dma_occupancy_calibration.json').read_text())
CHAIN = json.loads((ROOT / 'g3_rsp_pi_chain_calibration.json').read_text())
ATTENTION = json.loads((ROOT / 'attention_service_calibration.json').read_text())

def _idx(record):
    return {
        (r['direction'], r['width'], r['height'], r['pitch'], r['mode']): r
        for r in record['occupancy']
    }

_GEO = _idx(GEOMETRY)
_OCC = _idx(OCCUPANCY)
MATRIX_ROWS = {name: rows for name, rows, cols in g3.MATRICES}
MATRIX_ROWS.update({'wg': g3.F, 'wu': g3.F, 'eg': g3.EXPERT_F, 'eu': g3.EXPERT_F})
EXTRA_ROWS = {'token.engram_projection': 1024, 'token.rank_a': 128, 'token.rank_b': 16384}

def dma_shape(e):
    """Exact source geometry; do not assume bytes imply a 1D transfer for scales."""
    if e.resources != ('sp_dma',) or e.size is None:
        return None
    n = e.size.value
    if e.operation == 'sp_input_dma_scales_2d':
        if n % 8:
            return None
        match = re.match(r'p\d{2}\.([a-z]+)\.', e.id)
        if match:
            rows = MATRIX_ROWS.get(match.group(1))
        else:
            rows = next((r for stem,r in EXTRA_ROWS.items()
                         if e.id.startswith(stem + '.')), None)
        if rows is None or rows % 4:
            return None
        # rsp_scaled_i4.S:517 reads rows/4 byte pitch (SDK DMA length width 8).
        return ('read_to_sp', 8, n // 8, rows // 4)
    if e.operation in ('sp_input_dma_weight','sp_input_dma_activation',
                       'sp_input_dma_attention_bank','sp_input_dma_attention_vector',
                       'sp_input_dma_sums'):
        return ('read_to_sp', n, 1, n)
    if e.operation == 'sp_output_dma':
        return ('write_to_rdram', n, 1, n)
    return None

def measured_dma(e, mode='pi_idle'):
    """Find exact matching *observed* DMA geometry, or None (no extrapolation)."""
    shape=dma_shape(e)
    if not shape:
        return None
    key=(*shape,mode)
    if key in _GEO:
        return ('g3_sp_dma_geometry_calibration.json', _GEO[key],shape)
    if key in _OCC:
        return ('g3_sp_dma_occupancy_calibration.json', _OCC[key],shape)
    return None

def sample_ticks(row, side):
    if side=='upper':
        # Issue-to-observed-idle includes RSP/CPU software and observation.
        return math.ceil(row['median_issue_to_observed_idle_upper_ticks'])
    if side=='lower':
        # A zero lower means busy was not captured, not a zero-duration DMA.
        return math.ceil(row['median_busy_lower_ticks'])
    raise ValueError('side must be lower or upper')

def price_new_services(single, baseline, side='upper'):
    """Return event-priced candidates and per-class evidence; defaults unchanged.

    Baseline prices from service_catalog remain authoritative; attention compute
    chunks are not priced: there is no measured exclusive KeyDot/ValueDot chunk.
    """
    if side not in ('upper','lower'):
        raise ValueError(side)
    result=dict(baseline)
    records=[]
    skipped=Counter()
    for e in single.events:
        if e.service_ref is None or e.id in result:
            continue
        if e.resources == ('sp_dma',):
            obs=measured_dma(e,'pi_idle')
            if not obs:
                skipped[(e.operation, e.size.value if e.size else None, 'no_exact_geometry')]+=1
                continue
            source,row,shape=obs
            ticks=sample_ticks(row,side)
            q=Quantity(ticks,'cp0_tick','OBSERVED-PHYS-CONDITIONAL-'+side.upper(),
                       source, 'synthetic CPU-polled occupancy/observation; not exact in-situ')
            result[e.id]=q
            records.append(dict(id=e.id,operation=e.operation,price_kind='conditional_observed_'+side,
                                ticks=ticks,source=source,shape=list(shape),
                                busy_lower_ticks=row['median_busy_lower_ticks'],
                                observed_upper_ticks=row['median_issue_to_observed_idle_upper_ticks'],
                                split_half_lower_absdiff_ticks=abs(
                                    row['median_busy_lower_ticks']-row['heldout_half_median_lower_ticks']),
                                source_event_count=row['event_count'],
                                seen_busy=row['seen_busy']))
        elif e.operation in ('rsp_attention_vector_load','rsp_attention_result_init') and e.resources==('rsp',):
            arm='ka_vector_load' if e.operation=='rsp_attention_vector_load' else 'ko_init'
            r=ATTENTION['arms'][arm]
            # Fit is slope of repeated one-body invocations; intercept is run
            # setup/observation, not per invocation.
            ticks=math.ceil(r['ticks_per_iteration'])
            result[e.id]=Quantity(ticks,'cp0_tick','ANALYTIC-from-MEASURED-PHYS',
                                  'attention_service_calibration.json',
                                  'isolated body, incremental slope; NOT live exclusive service')
            records.append(dict(id=e.id,operation=e.operation,price_kind='isolated_point',
                                ticks=ticks,source='attention_service_calibration.json',
                                arm=arm,heldout_max_abs_run_error_ticks=r['max_heldout_absolute_error_ticks'],
                                run_error_not_per_event=True))
        elif e.operation=='rsp_attention_chunk' and e.resources==('rsp',) and 'rsp_attention_chunk_in_situ' in ATTENTION:
            insitu=ATTENTION['rsp_attention_chunk_in_situ']
            m=re.search(r'\.attention\.(key|value)\d+\..*\.compute(\d+)$',e.id)
            if not m:
                skipped[(e.operation, None, 'unparsed_chunk_id')]+=1
                continue
            arm=insitu['arms']['K' if m.group(1)=='key' else 'V']
            fit=arm['affine_fit']
            dp=fit['intercept_dp_clocks']+fit['slope_dp_clocks_per_chunk_index']*int(m.group(2))
            ticks=math.ceil(dp*46875000.0/insitu['dp_clock_hz'])
            result[e.id]=Quantity(ticks,'cp0_tick','MEASURED-PHYS-INSITU-CANDIDATE',
                                  'attention_service_calibration.json',
                                  'RSP body incl. stalls, DP clock bridged to Count; null-bracket/perturbation pending')
            records.append(dict(id=e.id,operation=e.operation,price_kind='insitu_affine_'+arm['shape'],
                                ticks=ticks,source='attention_service_calibration.json',arm=arm['shape'],
                                heldout_max_abs_run_error_ticks=arm['heldout']['max_abs_dp_clocks']*46875000.0/insitu['dp_clock_hz']))
        else:
            skipped[(e.operation, e.size.value if e.size else None, 'no_exclusive_calibration')]+=1
    return result,records,skipped

def evidence_summary(records):
    grouped=defaultdict(list)
    for r in records:
        grouped[(r['operation'],r['source'],r['price_kind'],
                 tuple(r.get('shape',())) or r.get('arm',''))].append(r)
    return [
        dict(operation=op, source=source, price_kind=kind,
             shape=shape if isinstance(shape,str) else list(shape),
             count=len(rows), ticks=rows[0]['ticks'],
             busylower=rows[0].get('busy_lower_ticks'),
             observedupper=rows[0].get('observed_upper_ticks'),
             heldout_lower_split_half_absdiff_ticks=rows[0].get('split_half_lower_absdiff_ticks'),
             heldout_max_abs_run_error_ticks=rows[0].get('heldout_max_abs_run_error_ticks'),
             seen_busy=rows[0].get('seen_busy'))
        for (op,source,kind,shape),rows in sorted(grouped.items())
    ]

def overlap_ticks(intervals, start, end):
    """Exclusive modeled overlap within a priced replay, not a physical trace."""
    if end <= start: return 0
    total=0
    for a,b in intervals:
        if b <= start:continue
        if a >= end:break
        total+=max(0,min(b,end)-max(a,start))
    return total

def contention_prices(graph, prices, spans):
    """One-pass, optional replay sensitivity, *not* a calibrated RDRAM arbiter.

    Measured: pi_stream vs pi_idle occupancy medians, +6.024 group COMMAND WALL
    ticks from synthetic paired-command experiment. Assumed: overlapping live
    event inherits that positive delta, linear in PI time overlap for a group.
    Paired-command wall INCLUDES DMA/queue/poll; stacking with DMA penalties may
    double count. Never use the held-out physical token total as a parameter.
    """
    events={e.id:e for e in graph.events}
    pi=sorted((s.start,s.end) for s in spans if 'pi' in s.resources and s.end>s.start)
    total=Counter(); hit=Counter(); changes={}
    per_group=float(CHAIN['stream_minus_idle_ticks_per_group'])
    if per_group < 0:raise ValueError('negative captured group overhead')
    for s in spans:
        if s.end<=s.start or not overlap_ticks(pi,s.start,s.end):
            continue
        e=events.get(s.event_id)
        if e is None or e.id not in prices:continue
        extra=0
        if e.operation=='rsp_scaled_i4_group' and e.resources==('rsp',):
            frac=overlap_ticks(pi,s.start,s.end)/(s.end-s.start)
            extra=math.ceil(per_group*frac)
        elif e.resources==('sp_dma',):
            idle=measured_dma(e,'pi_idle')
            streaming=measured_dma(e,'pi_stream')
            if idle and streaming:
                a=idle[1];b=streaming[1]
                # Match the side of the source price, never mix idle lower
                # with stream upper as if both were occupancy.
                side='upper' if prices[e.id].evidence_class.startswith('OBSERVED-PHYS-CONDITIONAL-UPPER') else 'lower'
                delta=sample_ticks(b,side)-sample_ticks(a,side)
                extra=max(0,delta)
        if extra:
            changes[e.id]=extra
            total[e.operation]+=extra
            hit[e.operation]+=1
    adjusted={k: Quantity(v.value+changes.get(k,0),'cp0_tick','OPTIONAL-ASSUMED-CONTENTION',
                              'g3_sp_dma_occupancy_calibration.json + g3_sp_dma_geometry_calibration.json + g3_rsp_pi_chain_calibration.json')
              if k in changes else v for k,v in prices.items()}
    return adjusted,dict(changes),dict(total),dict(hit)
