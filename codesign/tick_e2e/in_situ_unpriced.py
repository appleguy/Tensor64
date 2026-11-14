"""Conditional in-situ prices for still-unpriced CPU classes (sensitivity only).

Source: lever8 six-capture merged evidence (software-observed spans, possible
IRQ preemption, not exclusive device time; call geometry is NOT segmented per
callsite). Rule: per-call classes (cache, checked_ordered_add) price each
unpriced event at the measured ms/call; classes whose graph event count differs
from the physical call count (rsp_submit, syncpoint, flush, q6) spread the
measured ms per token over the graph's unpriced events of that class so the
per-token total is preserved. Never certifies the graph.
"""
import json
from collections import Counter
from pathlib import Path

from .inventory import Quantity
from .token_triage import TICKS_PER_MS

EVIDENCE = Path('/Volumes/NVM/Tensor64-Private/working/b-7bk-lever8-v2-20261112-174528/MERGED_TICK_PRICE_INPUTS.json')
PER_CALL = {'cache_invalidate': 'cache_cpu', 'cache_writeback': 'cache_cpu',
            'cache_writeback_invalidate': 'cache_cpu', 'checked_ordered_add': 'value_ordered_reduce_cpu'}
PER_TOKEN = {'rsp_submit': 'rsp_submit_cpu', 'rsp_syncpoint_issue': 'rsp_syncpoint_issue_cpu',
             'rsp_flush': 'rsp_flush_cpu', 'q6_to_float': 'expert_q6_convert_cpu'}


def price_in_situ(graph, prices: dict, evidence: Path = EVIDENCE):
    """Return (prices + conditional in-situ unpriced CPU prices, per-operation note)."""
    classes = json.loads(evidence.read_text())['cpu_class_candidates']
    todo = [e for e in graph.events if e.service_ref is not None and e.id not in prices
            and e.operation in PER_CALL.keys() | PER_TOKEN.keys()]
    count = Counter(e.operation for e in todo)
    out, note = dict(prices), {}
    for op, n in count.items():
        agg = classes[(PER_CALL | PER_TOKEN)[op]]['service_aggregate']
        ms = agg['ms_per_call'] if op in PER_CALL else agg['ms_per_timed_token'] / n
        ticks = round(ms * TICKS_PER_MS)
        basis = 'per call' if op in PER_CALL else 'per-token total spread over graph events'
        for e in todo:
            if e.operation == op:
                out[e.id] = Quantity(ticks, 'cp0_tick', 'PHYSICAL-CONSOLE-CAPTURE-CONDITIONAL', str(evidence),
                                     'in-situ software span, %s, not exclusive, not per-callsite' % basis)
        note[op] = {'events': n, 'ticks_each': ticks, 'ms_total': ticks * n / TICKS_PER_MS}
    return out, note
