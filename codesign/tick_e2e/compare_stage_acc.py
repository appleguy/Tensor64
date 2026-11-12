"""Compare Tick's per-stage and RSP-busy prediction with the console stage split.

Console side: stage_acc.json from edge_stage_acc.py (ms/token per tagged stage,
RSP-outstanding vs CPU-only). Tick side: the complete G3 reference graph priced
(a) as certified (priced-only), (b) plus the in-situ attention chunk and DMA
overlay, (c) plus console-fitted CPU prices for the stages Tick leaves unpriced.
Step (c) uses the console split as input, so its makespan is a fit to that run,
not a held-out prediction; (a) and (b) are untouched by it.

    python3 -m codesign.tick_e2e.compare_stage_acc STAGE_ACC.json OUT.json
"""
from dataclasses import replace
import json
import re
import sys
from types import SimpleNamespace

from .full_expansion import expand_all
from .g3_recipe import compile_g3_reference
from .inventory import Quantity
from .replay import replay
from .service_catalog import price_graph
from .study_unpriced_pricing import price_new_services
from .tick import CONSERVATIVE_PROFILES
from .token_triage import TICKS_PER_MS

CONSOLE_MS = 783.779
# Tick op -> console stage (stage_acc.json keys); CPU stages Tick leaves unpriced
# take their price from the console ms/token divided over the event count.
CPU_FIT = {
    'ordered_softmax_quant': 'attn_softmax_wcodes',
    'attention_finish': 'attn_V_unpack_sum',
    'q6_to_float': 'expert_ffn_backend',
}


def _stages(stage_acc):
    return {r['stage']: dict(ms=r['ms_per_token'], rsp=r['rsp_busy_ms'], cpu=r['cpu_only_ms'])
            for r in stage_acc['stages']}


def _span_report(spans, graph):
    ops = {e.id: e for e in graph.events}
    total = max(s.end for s in spans)
    res = {}
    for r in ('cpu', 'rsp', 'sp_dma', 'pi'):
        iv = sorted((s.start, s.end) for s in spans if r in s.resources and s.end > s.start)
        busy, cur_s, cur_e = 0, None, None
        for a, b in iv:
            if cur_e is None or a > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        if cur_e is not None:
            busy += cur_e - cur_s
        res[r] = dict(busy_ms=round(busy / TICKS_PER_MS, 3), pct=round(100 * busy / total, 2))
    by_op = {}
    for s in spans:
        e = ops.get(s.event_id)
        if e is not None and s.end > s.start:
            by_op[e.operation] = by_op.get(e.operation, 0) + s.end - s.start
    return dict(makespan_ms=round(total / TICKS_PER_MS, 3), resources=res,
                by_operation_ms={k: round(v / TICKS_PER_MS, 3) for k, v in sorted(by_op.items(), key=lambda x: -x[1])})


def run(stage_acc, softmax_scale=1.0):
    stages = _stages(stage_acc)
    graph = expand_all(compile_g3_reference(attention_depth=2), overlap=True)
    base = price_graph(graph, **CONSERVATIVE_PROFILES)
    full = replace(graph, complete=True, omissions=())

    def rep(prices):
        spans = replay(full, {}, event_prices=prices)
        return _span_report(spans, graph)

    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-UNKNOWN-NOT-ZERO', 'unpriced remainder omitted')
    out = {'console_ms': CONSOLE_MS}
    p_a = dict(base.prices)
    for e in graph.events:
        if e.service_ref is not None and e.id not in p_a:
            p_a[e.id] = zero
    out['a_priced_only'] = rep(p_a)

    # price_new_services expects the single-token view (ids without the t0 prefix).
    single = SimpleNamespace(events=tuple(graph.events), complete=False, omissions=())
    new, records, skipped = price_new_services(single, base.prices, 'upper')
    p_b = dict(p_a)
    p_b.update(new)
    out['b_plus_attention_dma_overlay'] = rep(p_b)
    out['b_priced_new'] = len(new)

    p_c = dict(p_b)
    fitted = {}
    for op, key in CPU_FIT.items():
        ids = [e.id for e in graph.events if e.operation == op and p_c.get(e.id) is not None
               and p_c[e.id].value == 0]
        ms = stages.get(key, {}).get('ms')
        if not ids or ms is None:
            continue
        ticks = round(ms * (softmax_scale if op == 'ordered_softmax_quant' else 1.0) * TICKS_PER_MS / len(ids))
        for i in ids:
            p_c[i] = Quantity(ticks, 'cp0_tick', 'FIT-TO-CONSOLE-STAGE-ACC', key)
        fitted[op] = dict(events=len(ids), console_stage=key, console_ms=ms, ticks_each=ticks)
    out['c_plus_console_cpu_fit'] = rep(p_c)
    out['c_fitted'] = fitted
    return out


if __name__ == '__main__':
    acc = json.load(open(sys.argv[1]))
    scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    result = run(acc, scale)
    json.dump(result, open(sys.argv[2], 'w'), indent=2, sort_keys=True)
    for k in ('a_priced_only', 'b_plus_attention_dma_overlay', 'c_plus_console_cpu_fit'):
        r = result[k]
        print(k, r['makespan_ms'], {n: v['pct'] for n, v in r['resources'].items()})
