"""Diagnostic bracket: price unpriced sp_dma events by byte-linear fit of the 1-row occupancy rows.

All added prices are DIAGNOSTIC-ASSUMPTION (SIM-UNVALIDATED). rsp_attention_chunk and other
non-DMA events stay at zero, so results are a bracket, not a bound.
"""
import json
from dataclasses import replace
from pathlib import Path

from . import analyze_ring_prefetch as ring
from .inventory import Quantity

CAL = json.loads((Path(__file__).with_name('g3_sp_dma_occupancy_calibration.json')).read_text())['occupancy']
CACHE = json.loads((Path(__file__).with_name('attention_cache_calibration.json')).read_text())['models']
KEYS = {'lower': 'median_busy_lower_ticks', 'upper': 'median_issue_to_observed_idle_upper_ticks'}


def fit(direction, edge):
    """Line through the 512 B and 1024 B single-row pi_idle rows: ticks = a + b * bytes."""
    pts = {x['width']: x[KEYS[edge]] for x in CAL if x['direction'] == direction and x['mode'] == 'pi_idle'
           and x['height'] == 1 and x['width'] in (512, 1024)}
    b = (pts[1024] - pts[512]) / 512
    return pts[512] - 512 * b, b


# model keys are mode:cache-state; 0=invalidate, 1=writeback; second digit 1=dirty/traced
CACHE_OPS = {'cache_invalidate': ('0:0',), 'cache_writeback': ('1:1',), 'cache_writeback_invalidate': ('1:1', '0:0')}


def make_pricer(edge, chunk_ticks=0, cache_ops=False):
    orig = ring.price_graph
    lines = {d: fit(d, edge) for d in ('read_to_sp', 'write_to_rdram')}

    def priced(graph, **kw):
        res = orig(graph, **kw)
        extra, still = {}, []
        for e in graph.events:
            if chunk_ticks and e.operation == 'rsp_attention_chunk' and e.id not in res.prices:
                extra[e.id] = Quantity(chunk_ticks, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION',
                                       'ring_dma_bracket.py swept rsp_attention_chunk ticks (no probe)')
                continue
            if (cache_ops and e.id not in res.prices and e.operation in CACHE_OPS and e.size is not None
                    and e.size.unit == 'byte'):
                ticks = sum(CACHE[k]['intercept_ticks'] + e.size.value * CACHE[k]['slope_ticks_per_byte']
                            for k in CACHE_OPS[e.operation])
                extra[e.id] = Quantity(max(1, round(ticks)), 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION',
                                       'ring_dma_bracket.py size-affine attention_cache_calibration, models ' +
                                       '+'.join(CACHE_OPS[e.operation]))
                continue
            if e.id in res.prices or e.resources != ('sp_dma',) or e.size is None or e.size.unit != 'byte':
                continue
            a, b = lines['write_to_rdram' if e.operation == 'sp_output_dma' else 'read_to_sp']
            extra[e.id] = Quantity(max(1, round(a + b * e.size.value)), 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION',
                                   'ring_dma_bracket.py byte-linear fit of 512/1024 B pi_idle rows, ' + edge)
        return replace(res, prices={**res.prices, **extra})
    return priced


if __name__ == '__main__':
    import sys
    edge = sys.argv[1] if len(sys.argv) > 1 else 'lower'
    chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ring.price_graph = make_pricer(edge, chunk, len(sys.argv) > 3 and sys.argv[3] == 'cache')
    print(json.dumps({'edge': edge, 'chunk_ticks': chunk, 'label': 'DIAGNOSTIC-ASSUMPTION/SIM-UNVALIDATED'}))
    ring.main()
