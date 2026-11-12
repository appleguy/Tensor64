"""Sensitivity-only G3 Tick lookahead sweep, with explicitly unpriced service.

No new console calibration exists for the full K/V half commands. The sweep
holds all *other* Tick prices and graph dependencies fixed, prices only the
missing attention CPU softmax and RSP chunks by bounded hypothetical service,
and replays the complete expanded G3 graph. It is NOT a physical forecast.
"""
from dataclasses import replace
import json
from pathlib import Path
import re

from codesign.tick_e2e.full_expansion import expand_all
from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.tick import CONSERVATIVE_PROFILES
from codesign.tick_e2e.token_triage import TICKS_PER_MS

SCENARIOS = {
    # Softmax cost per head, RSP service per 128-token K or V half; these are
    # scenarios, not measured exclusive CPU/RSP times. The current physical
    # 419.3ms/token GEMV gaps are NOT exclusively attention service.
    'cpu_dominant': (0.40, 0.05),
    'balanced': (0.80, 0.20),
    'rsp_dominant': (0.40, 0.40),
}
DEPTHS = (2, 3, 4, 8)
REFERENCE_MS = 783.779


def _prices(graph, base, soft_ms, half_ms):
    prices = dict(base.prices)
    synthetic = 0
    for e in graph.events:
        if e.operation == 'ordered_softmax_quant' and re.search(r'\.attention\.softmax[0-7]$', e.id):
            ticks = round(soft_ms * TICKS_PER_MS)
        elif e.operation == 'rsp_attention_chunk' and '.attention.' in e.id:
            # Key half = 16 ordered chunks; Value half = 8 chunks.
            ticks = round(half_ms * TICKS_PER_MS / (16 if '.key' in e.id else 8))
        else:
            continue
        prices[e.id] = Quantity(ticks, 'cp0_tick', 'SENSITIVITY-NOT-PHYSICAL',
                                'codesign/binding_chain_750/lever4/tick_sweep.py')
        synthetic += 1
    if synthetic != 20 * (8 + 8 * (2 * 16 + 2 * 8)):
        raise AssertionError(f'attention event count changed: {synthetic}')
    unpriced = [e for e in graph.events if e.service_ref is not None and e.id not in prices]
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-UNKNOWN-NOT-ZERO',
                    'unpriced remainder omitted, NOT an upper/lower bound')
    for e in unpriced:
        prices[e.id] = zero
    return prices, len(unpriced), synthetic


def _replay(graph, prices):
    spans = replay(replace(graph, complete=True, omissions=()), {}, event_prices=prices)
    ends = {s.event_id: s.end for s in spans}
    events = {e.id: e for e in graph.events}
    key_wait, val_wait = 0, 0
    for e in graph.events:
        if e.operation != 'rsp_syncpoint_wait':
            continue
        match = re.search(r'\.attention\.key([0-7])\.wait$', e.id)
        if match:
            cpu_predecessor = e.prerequisites[0]
            key_done = e.prerequisites[-1]
            key_wait += max(0, ends[key_done] - ends[cpu_predecessor])
        elif e.id.endswith('.attention.value.wait'):
            cpu_predecessor, val_done = e.prerequisites
            val_wait += max(0, ends[val_done] - ends[cpu_predecessor])
    total = max(s.end for s in spans)
    resources = {r: sum(s.end - s.start for s in spans if r in s.resources)
                 for r in ('cpu', 'rsp', 'sp_dma', 'pi')}
    return {
        'priced_plus_assumptions_ms': total / TICKS_PER_MS,
        'key_sync_wait_ms': key_wait / TICKS_PER_MS,
        'final_value_wait_ms': val_wait / TICKS_PER_MS,
        'utilization_priced_plus_assumptions_pct':
            {r: round(100 * ticks / total, 3) for r, ticks in resources.items()},
    }


def sweep():
    results = {'schema': 'g3-runahead-tick-sensitivity-v1',
               'physical_baseline_ms': REFERENCE_MS,
               'depths': list(DEPTHS),
               'assumptions': {k: {'cpu_softmax_ms_per_head': v[0],
                                   'rsp_service_ms_per_half_command': v[1]}
                               for k,v in SCENARIOS.items()},
               'warning': 'uncertified: unpriced attention SP DMAs and other operations are omitted; synthetic CPU/RSP sensitivity, not a physical prediction',
               'scenarios': {}}
    for depth in (0,) + DEPTHS:
        graph = expand_all(compile_g3_reference(attention_depth=2 if depth == 0 else depth), overlap=True)
        base = price_graph(graph, **CONSERVATIVE_PROFILES)
        print('depth',depth,'events',len(graph.events),'originally unpriced',len(base.unpriced),flush=True)
        for name,(soft,half) in SCENARIOS.items():
            prices, unknown, synthetic = _prices(graph,base,soft,half)
            row = _replay(graph,prices)
            row.update(original_unpriced=len(base.unpriced), still_unpriced=unknown,
                       synthetic_attention_events=synthetic, graph_complete=graph.complete,
                       certified=False)
            results['scenarios'].setdefault(name,{})[str(depth)] = row
            print(name,'depth',depth,'ms',round(row['priced_plus_assumptions_ms'],3),
                  'keywait',round(row['key_sync_wait_ms'],3),
                  'vwait',round(row['final_value_wait_ms'],3),flush=True)
    for name, rows in results['scenarios'].items():
        baseline = rows['0']
        for depth in DEPTHS:
            row=rows[str(depth)]
            row['delta_to_legacy_ms'] = round(row['priced_plus_assumptions_ms'] - baseline['priced_plus_assumptions_ms'],3)
            row['conditional_phys_anchor_ms'] = round(REFERENCE_MS + row['delta_to_legacy_ms'], 3)
            row['key_wait_shrink_ms'] = round(baseline['key_sync_wait_ms'] - row['key_sync_wait_ms'],3)
            row['value_wait_shrink_ms'] = round(baseline['final_value_wait_ms'] - row['final_value_wait_ms'],3)
    return results


if __name__ == '__main__':
    out=Path(__file__).with_name('TICK_SWEEP.json')
    result=sweep()
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print('WROTE',out)
