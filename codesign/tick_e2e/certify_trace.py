"""Evidence ledger for the *physical G3 trace*, not a fabricated full-token certificate.

There are three distinct statements: catalog-priced, measured-source candidate,
and unsupported. A conditional CPU-polled SP-DMA wall is not exclusive DMA bus
occupancy. The console's inclusive stage split is not per-operation service.
Neither of these can legitimately discharge Tick's completeness obligations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path

from .inventory import Quantity
from .replay import replay
from .service_catalog import price_graph
from .service_triage import _unpriced_reason
from .study_unpriced_pricing import price_new_services
from .tick import CONSERVATIVE_PROFILES
from .token_triage import TICKS_PER_MS

# The physical instrumented trace has a different wall time from the untraced
# SFT-A reference. Never replace one by the other to "close" a residual.
UNTRACED_CONSOLE_MS = 783.779
PROFILES = dict(CONSERVATIVE_PROFILES, dma_profile='pi_idle_lower',
                numerics_profile='synthetic-warm')

REASONS = {
    'sp_input_dma_sums': 'Sub-512-byte/strided shape lacks exclusive physical SP-DMA busy measurement; a CPU poll wall is not a service price',
    'rsp_submit': 'CPU launch/setup instructions are not separately timed; RSP stage wall includes command lifetime',
    'rsp_syncpoint_issue': 'CPU fence/syncpoint issue not separately timed; wait must not be charged again as CPU execution',
    'rsp_flush': 'RSP wait/poll is an inclusive observed wall, not exclusive CPU service',
    'rsp_command_done': 'RSP completion edge is a synchronization milestone, not a measured RSP execution service',
    'counter_init_complete': 'RSP counter initialization has no exclusive cycle/clock measurement',
    'counter_init_issue': 'CPU counter initialization and IRQ dispatch are not individually measured',
    'ordered_softmax_quant': '138.371-ms attn_softmax_wcodes is RSP-outstanding stage wall, not 160 exclusive CPU softmax prices',
    'checked_ordered_add': '7.402-ms V unpack+sum stage includes already-priced cache/unpack and must be reduced before assigning ordered adds',
    'q6_to_float': '52.712-ms expert backend is inclusive of unpack, dequantization and SiLU; no exclusive conversion cycles',
    'attention_finish': 'Finish marker is an edge, not a second charge for observed head work',
    'route_publish': 'Trace lacks route-publication-to-issue/retirement edge; wakeup cost and exposed waiting unknown',
    'input_pi': '272-byte input is outside measured PI fit and can cross 64-KiB page boundary',
    'sd_usb': 'SD/USB transfer shares PI/USB; no separately measured device occupancy',
}


def source_reasons(operation: str, resources: tuple[str, ...], source: str) -> str:
    """The evidence gap, *not* a guessed duration, for an unsupported service."""
    if operation in REASONS:
        return REASONS[operation]
    candidate, reason, _, _ = _unpriced_reason(operation, resources, source)
    return f'{reason} (candidate: {candidate})'


def grouped_events(graph, prices: dict) -> list[dict]:
    """Count every concrete service event once, preserving source and geometry."""
    groups: dict[tuple, list] = defaultdict(list)
    for e in graph.events:
        if e.service_ref is None or e.id in prices:
            continue
        key = (e.operation, e.resources, e.source,
               e.size.value if e.size else None,
               e.size.unit if e.size else None)
        groups[key].append(e.id)
    rows = []
    for (op, res, src, size, unit), ids in groups.items():
        rows.append(dict(operation=op, resources=list(res), source=src, size=size,
                         unit=unit, count=len(ids), example_id=ids[0],
                         reason=source_reasons(op, res, src)))
    return sorted(rows, key=lambda r: (-r['count'], r['operation'], r['source'], str(r['size'])))


def audit_coverage(graph, base_prices, candidate_prices=None, records=None) -> dict:
    """Disjoint, exhaustively counted ledger; candidate prices cannot self-certify."""
    if candidate_prices is None:
        candidate_prices, records, _ = price_new_services(graph, base_prices, 'upper')
    base_ids = set(base_prices)
    candidate_ids = set(candidate_prices) - base_ids
    service_ids = {e.id for e in graph.events if e.service_ref is not None}
    missing = service_ids - set(candidate_prices)
    if not base_ids <= service_ids or not set(candidate_prices) <= service_ids:
        raise ValueError('price ledger contains unknown event IDs')
    if base_ids | candidate_ids | missing != service_ids:
        raise ValueError('service ledger does not partition all events')
    by_class = Counter(candidate_prices[i].evidence_class for i in candidate_ids)
    # Every candidate service must retain a named source. Aggregate fits,
    # missing physical hardware edges and source-only counterfactuals remain
    # visible blocking obligations regardless of numerically filled coverage.
    missing_rows = grouped_events(graph, candidate_prices)
    candidate_rows = []
    classified = defaultdict(list)
    for e in graph.events:
        if e.id not in candidate_ids:
            continue
        q = candidate_prices[e.id]
        classified[(e.operation, e.resources, e.source, q.evidence_class, q.source)].append(q.value)
    for (op, resources, src, evidence, cal), values in classified.items():
        candidate_rows.append(dict(operation=op, resources=list(resources),
                                   source=src, evidence_class=evidence,
                                   calibration=cal, count=len(values),
                                   min_ticks=min(values), max_ticks=max(values),
                                   sum_ms=sum(values) / TICKS_PER_MS))
    candidate_rows.sort(key=lambda r: (-r['count'], r['operation']))
    obligations = []
    if not graph.complete:
        obligations.extend(f'GRAPH: {x}' for x in graph.omissions)
    if missing:
        obligations.append(f'UNPRICED: {len(missing)} event services without exclusive service prices')
    if candidate_ids:
        obligations.append(f'CONDITIONAL: {len(candidate_ids)} measured-source candidates are not verified exclusive in-situ service prices')
    return {
        'status': 'UNCERTIFIED' if obligations else 'ELIGIBLE_FOR_INDEPENDENT_VALIDATION',
        'graph_complete': graph.complete,
        'graph_omissions': list(graph.omissions),
        'total_events': len(graph.events),
        'zero_service_events': len(graph.events) - len(service_ids),
        'service_events': len(service_ids),
        'catalog_priced': len(base_ids),
        'catalog_unpriced': len(service_ids - base_ids),
        'catalog_unpriced_groups': grouped_events(graph, base_prices),
        'candidate_priced': len(candidate_ids),
        'remaining_unpriced': len(missing),
        'remaining_event_ids': sorted(missing),
        'remaining_groups': missing_rows,
        'candidate_groups': candidate_rows,
        'candidate_evidence_classes': dict(sorted(by_class.items())),
        'obligations': obligations,
        'coverage_sum_verified': len(base_ids) + len(candidate_ids) + len(missing) == len(service_ids),
        'certificate_valid': not obligations,
        'warning': ('Measured-source candidate != exclusive service. Console stage totals are inclusive; '
                    'RSP-outstanding != RSP busy. A zero-priced diagnostic event is not a real zero.'),
    }


def diagnostic_replay(graph, prices) -> dict:
    """Explicit zero-unpriced sensitivity; never uses this replay to certify."""
    zero = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-UNKNOWN-NOT-ZERO',
                    'certify_trace:unpriced_disabled')
    expanded = dict(prices)
    for e in graph.events:
        if e.service_ref is not None:
            expanded.setdefault(e.id, zero)
    # Only the diagnostic copy clears completeness; graph itself remains fail-closed.
    diagnostic = replace(graph, complete=True, omissions=())
    spans = replay(diagnostic, {}, event_prices=expanded)
    elapsed = max((s.end for s in spans), default=0)
    units = {}
    for res in ('cpu', 'rsp', 'sp_dma', 'pi'):
        intervals = sorted((s.start, s.end) for s in spans if res in s.resources and s.end > s.start)
        busy = 0
        start = end = None
        for a, b in intervals:
            if end is None or a > end:
                if end is not None:
                    busy += end - start
                start, end = a, b
            else:
                end = max(end, b)
        if end is not None:
            busy += end - start
        units[res] = {'busy_ms': round(busy / TICKS_PER_MS, 6),
                      'busy_percent': round(100 * busy / elapsed, 4) if elapsed else None}
    ms = elapsed / TICKS_PER_MS
    return {'diagnostic_only': True, 'makespan_ms': ms,
            'residual_to_untraced_console_ms': ms - UNTRACED_CONSOLE_MS,
            'residual_uncertainty_ms': None,
            'uncertainty': 'No statistical interval: unpriced services, poll envelopes and omitted runtime semantics',
            'unit_busy': units}


def run_audit(graph, profiles=PROFILES, *, cpu_evidence: Path | None = None,
              rsp_command_evidence: Path | None = None) -> dict:
    catalog = price_graph(graph, **profiles)
    candidate, records, _ = price_new_services(graph, catalog.prices, 'upper')
    measured_cpu = None
    if cpu_evidence is not None:
        from .physical_cpu_pricing import price_measured_cpu
        candidate, measured_cpu = price_measured_cpu(graph, candidate, cpu_evidence)
    rsp_envelope = None
    if rsp_command_evidence is not None:
        from .physical_rsp_command_pricing import apply_rsp_command_envelope
        candidate,rsp_envelope=apply_rsp_command_envelope(graph,candidate,rsp_command_evidence)
    report = audit_coverage(graph, catalog.prices, candidate, records)
    if measured_cpu is not None:
        report['physical_cpu_evidence'] = measured_cpu
    if rsp_envelope is not None:
        report['physical_rsp_command_evidence'] = rsp_envelope
    report['profiles'] = profiles
    report['untraced_console_ms'] = UNTRACED_CONSOLE_MS
    report['catalog_replay'] = diagnostic_replay(graph, catalog.prices)
    report['candidate_replay'] = diagnostic_replay(graph, candidate)
    report['candidate_delta_ms'] = (report['candidate_replay']['makespan_ms'] -
                                    report['catalog_replay']['makespan_ms'])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage-acc', type=Path)
    parser.add_argument('--pi-timeline', type=Path)
    parser.add_argument('--cpu-evidence', type=Path,
                        help='verified six-capture lever8 merged physical CPU/route inputs')
    parser.add_argument('--rsp-command-evidence', type=Path,
                        help='verified physical inclusive KeyDot/ValueDot command envelopes')
    args = parser.parse_args()
    from .g3_recipe import compile_g3_reference
    from .full_expansion import expand_all
    graph = expand_all(compile_g3_reference(), overlap=True)
    report = run_audit(graph, cpu_evidence=args.cpu_evidence,
                       rsp_command_evidence=args.rsp_command_evidence)
    if args.stage_acc:
        acc = json.loads(args.stage_acc.read_text())
        report['instrumented_stage_acc'] = {
            'source': str(args.stage_acc),
            'wall_ms_per_token': acc['total']['ms_per_token'],
            'scope': 'inclusive instrumented console trace, not untraced reference or exclusive service'}
    if args.pi_timeline:
        pi = json.loads(args.pi_timeline.read_text())
        report['instrumented_pi_timeline'] = {
            'source': str(args.pi_timeline), 'stable_mean': pi['stable_mean'],
            'scope': 'CPU software issue/completion ring intervals; not physical PI occupancy'}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('status','total_events','catalog_priced',
                                             'candidate_priced','remaining_unpriced',
                                             'coverage_sum_verified','candidate_delta_ms')}, sort_keys=True))
    for key in ('catalog_replay', 'candidate_replay'):
        print(key, json.dumps(report[key], sort_keys=True))


if __name__ == '__main__':
    main()
