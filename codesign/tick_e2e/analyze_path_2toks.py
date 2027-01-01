"""Add-only, priced-only Tick sensitivities for the 2 tok/s study.

This is not a complete model, bound, new calibration, or a trained-model claim.
Every scenario preserves the canonical event dependencies and logical decoded
work unless a named service sensitivity says otherwise. Unknown work remains
explicitly counted. No console, training, model server, or private data is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from codesign.event_sim.g3_runtime import GROUP_BYTES, RING_SLOTS
from .inventory import Quantity
from .replay import replay
from codesign import pwd0
from .service_catalog import price_graph, pi_v2_ticks
from .spec import Spec
from .test_compiler import supported
from .token_sequence import compile_sequence

TICKS_PER_MS = 46875
# b-2lec console ABBA (4acd65c7): production-route paired Q4 body, ticks per 32-row-stripe tile-group.
PAIRED_BODY_TICKS = 524
# Legacy standalone paired probe (IRQ chain, 434.2 rounds to 435); NOT reproduced by the production-route ROM. Kept for comparison only.
LEGACY_PAIRED_BODY_TICKS = 435
PI_SETUP, PI_SLOPE = pwd0.count_law("pwd4", "57.967", "2.407765")
PROFILES = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                scaled_group_profile='synthetic-resident',
                numerics_profile='synthetic-warm', dma_profile='pi_idle_lower')
ROOT = Path(__file__).resolve().parents[2]
ZERO = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'unpriced_zero')
FREE_BYTES = 16016 + 3584
COMPONENTS = {k: v // 2 for k, v in GROUP_BYTES.items()}


def ceil(value):
    value = Fraction(value)
    return -(-value.numerator // value.denominator)


def align(value, quantum=16):
    return quantum * ceil(Fraction(value) / quantum)


def ratio(text):
    value = Fraction(str(text))
    if value < 0:
        raise ValueError('negative factor')
    return value


@dataclass(frozen=True)
class Scenario:
    name: str
    mechanism: str
    pi_slope: str = '1'
    pi_setup: str = '1'
    traffic_factor: str = '1'
    attention_bits: int = 4
    shared_bits: int = 4
    expert_bits: int = 4
    pi_zero: bool = False
    group_ticks: int | None = None
    decode_extra_group_ticks: int = 0
    cpu_factor: str = '1'
    sp_dma_factor: str = '1'
    resident_budget_bytes: int = 0
    resident_policy: str = 'distributed'
    encoded_ring: bool = False
    decode_scratch_bytes: int = 0
    shape_a_traffic_only: bool = False
    encoded_transfer_bytes: tuple[tuple[str, int], ...] = ()

    def validate(self):
        for field in ('pi_slope', 'pi_setup', 'traffic_factor', 'cpu_factor', 'sp_dma_factor'):
            ratio(getattr(self, field))
        if not 0 < ratio(self.traffic_factor) <= 1:
            raise ValueError('traffic factor must be in (0, 1]')
        if any(x not in (2, 3, 4) for x in
               (self.attention_bits, self.shared_bits, self.expert_bits)):
            raise ValueError('supported bit sensitivities are 2, 3, 4')
        if self.resident_policy not in ('distributed', 'early'):
            raise ValueError('unknown resident policy')
        for field in ('decode_extra_group_ticks', 'resident_budget_bytes', 'decode_scratch_bytes'):
            if type(getattr(self, field)) is not int or getattr(self, field) < 0:
                raise ValueError('nonnegative integral byte/tick budget required')
        if self.group_ticks is not None and (type(self.group_ticks) is not int or self.group_ticks <= 0):
            raise ValueError('positive group price required')
        if self.shape_a_traffic_only and (ratio(self.traffic_factor) != 1 or
                                        (self.attention_bits, self.shared_bits, self.expert_bits) != (4, 4, 4)):
            raise ValueError('shape and quantization must not silently compound')
        if self.encoded_transfer_bytes:
            expected = {f'load{i:02d}.{phase}' for i in range(10) for phase in ('shared', 'expert')}
            pairs = self.encoded_transfer_bytes
            if (len(pairs) != len(expected) or set(k for k, v in pairs) != expected or
                    any(type(v) is not int or v <= 0 or v % 16 for k, v in pairs)):
                raise ValueError('encoded trace needs exactly 20 positive, 16-byte-aligned transfers')
            if (ratio(self.traffic_factor) != 1 or self.shape_a_traffic_only or
                    (self.attention_bits, self.shared_bits, self.expert_bits) != (4, 4, 4)):
                raise ValueError('encoded trace already accounts for encoding; no double compression')
            maximum = {'shared': 883328, 'expert': 495360}
            if any(v > maximum[k.rsplit('.', 1)[1]] for k, v in pairs):
                raise ValueError('encoded trace expands beyond original phase capacity')


def tensor_bytes(original, bits):
    """One 2-byte scale / 8x64 tile; retain metadata when changing code bits.

    Source: export_real_G3_group_int4_v1.py:pack_int4_f16_tiles and
    validate_export.py:shared_bytes. Original tile = 256 code + 2 scale bytes.
    """
    if original % 258:
        raise ValueError('tensor is not an integral 8x64 tile inventory')
    tiles = original // 258
    return tiles * (512 * bits // 8 + 2)


def encoded_phase_bytes(scenario):
    scenario.validate()
    if scenario.shape_a_traffic_only:
        shared = COMPONENTS['attention'] + 3 * 448 * 258 + COMPONENTS['norm_step']
        expert = 3 * 384 * 258
    else:
        shared = (tensor_bytes(COMPONENTS['attention'], scenario.attention_bits)
                  + tensor_bytes(COMPONENTS['shared_ffn'], scenario.shared_bits)
                  + COMPONENTS['norm_step'])
        expert = tensor_bytes(COMPONENTS['selected_expert'], scenario.expert_bits)
    factor = ratio(scenario.traffic_factor)
    return {'shared': align(shared * factor), 'expert': align(expert * factor)}


def traffic_plan(scenario):
    """Cache stable shared prefixes; don't assume routed experts hit a cache."""
    sizes = encoded_phase_bytes(scenario)
    encoded = (dict(scenario.encoded_transfer_bytes) if scenario.encoded_transfer_bytes else
               {f'load{i:02d}.{phase}': size for i in range(10) for phase, size in sizes.items()})
    # A common ring layout needs room for the largest shared prefix AND the
    # largest expert suffix, even when they occur in different layers.
    sizes = {phase: max(v for k, v in encoded.items() if k.endswith('.' + phase))
             for phase in ('shared', 'expert')}
    original = sum(COMPONENTS.values())
    freed = RING_SLOTS * (original - sum(sizes.values())) if scenario.encoded_ring else 0
    available = FREE_BYTES + freed - scenario.decode_scratch_bytes
    if available < 0 or scenario.resident_budget_bytes > available:
        raise ValueError('resident cache exceeds explicitly available RDRAM')
    if scenario.resident_budget_bytes and scenario.pi_zero:
        raise ValueError('PI-zero diagnostic must not claim a resident cache')
    budget = scenario.resident_budget_bytes // 64 * 64
    per_load = [0] * 10
    if scenario.resident_policy == 'distributed':
        each = min((budget // 10) // 64 * 64,
                   min(encoded[f'load{i:02d}.shared'] // 64 * 64 for i in range(10)))
        per_load = [each] * 10
    else:
        for i in range(10):
            per_load[i] = min(budget, encoded[f'load{i:02d}.shared'] // 64 * 64)
            budget -= per_load[i]
    transfers = {}
    for i in range(10):
        for phase in ('shared', 'expert'):
            key = f'load{i:02d}.{phase}'
            transfers[key] = encoded[key] - (per_load[i] if phase == 'shared' else 0)
    return dict(phase_encoded_bytes=sizes, transfer_bytes=transfers,
                cached_bytes=sum(per_load), ring_freed_bytes=freed,
                rdram_available_for_cache_bytes=available,
                decode_scratch_bytes=scenario.decode_scratch_bytes,
                original_logical_bytes=10 * original,
                encoded_before_cache_bytes=sum(encoded.values()),
                transferred_bytes=sum(transfers.values()),
                actual_requests=sum(v > 0 for v in transfers.values()))


def make_context(tokens=2):
    if type(tokens) is not int or tokens < 2:
        raise ValueError('at least two tokens required for cadence')
    graph = compile_sequence(Spec.from_dict(supported()), tokens, first_token=False,
                             expanded_g3=True, cross_token_prefetch=True)
    single = SimpleNamespace(
        events=tuple(replace(e, id=e.id.split('.', 1)[1]) for e in graph.events if e.id.startswith('t0.')),
        complete=False, omissions=())
    pricing = price_graph(single, **PROFILES)
    prices = {e.id: pricing.prices.get(e.id.split('.', 1)[1], ZERO)
              for e in graph.events if e.service_ref is not None}
    # Explicit diagnostic closure only. Original incompleteness is retained
    # in context/report; this is the same priced-only convention as the
    # existing analyze_ring_prefetch, never a complete-model assertion.
    replay_graph = replace(graph, complete=True, omissions=())
    return SimpleNamespace(graph=graph, single=single, pricing=pricing,
                           prices=prices, replay_graph=replay_graph, tokens=tokens)


def scenario_prices(context, scenario):
    if not sweeps_old_bus() and ratio(scenario.pi_slope) < 1:
        raise ValueError(f'{scenario.name}: a bus faster than PWD0 is not a real setting; '
                         'set T64_BUS_REPLAY=pwd4 to replay the old PWD4 sweep')
    plan = traffic_plan(scenario)
    prices = dict(context.prices)
    for event in context.graph.events:
        if event.service_ref is None:
            continue
        local = event.id.split('.', 1)[1]
        if event.operation == 'pi_weight':
            size = plan['transfer_bytes'][local]
            ticks = (0 if scenario.pi_zero or not size else
                     ceil(PI_SETUP * ratio(scenario.pi_setup) +
                          PI_SLOPE * ratio(scenario.pi_slope) * size))
            prices[event.id] = Quantity(ticks, 'cp0_tick', 'MODELED-SENSITIVITY',
                                        'analyze_path_2toks:PI law, setup separate')
        elif local in context.pricing.prices:
            ticks = prices[event.id].value
            if event.operation == 'rsp_scaled_i4_group':
                if scenario.group_ticks is not None:
                    ticks = scenario.group_ticks
                # Only streamed layer groups decode compressed chain weights;
                # resident rank head/Engram groups retain their original work.
                if local.startswith('p'):
                    ticks += scenario.decode_extra_group_ticks
            if event.resources == ('cpu',):
                ticks = ceil(ticks * ratio(scenario.cpu_factor))
            if event.resources == ('sp_dma',):
                ticks = ceil(ticks * ratio(scenario.sp_dma_factor))
            prices[event.id] = replace(prices[event.id], value=ticks)
    return prices, plan


def run_scenario(context, scenario):
    prices, plan = scenario_prices(context, scenario)
    spans = replay(context.replay_graph, {}, event_prices=prices)
    ends = {s.event_id: s.end for s in spans if s.event_id.endswith('token.bookkeeping_and_sync')}
    boundaries = [ends[f't{i}.token.bookkeeping_and_sync'] for i in range(context.tokens)]
    start, end = boundaries[-2:]
    resources = defaultdict(int)
    window = defaultdict(int)
    for event in context.single.events:
        full_id = 't0.' + event.id
        if full_id in prices:
            for resource in event.resources:
                resources[resource] += prices[full_id].value
    for span in spans:
        clipped = max(0, min(end, span.end) - max(start, span.start))
        for resource in span.resources:
            window[resource] += clipped
    ms = lambda ticks: round(ticks / TICKS_PER_MS, 6)
    return dict(name=scenario.name, evidence_class='MODELED, priced-only sensitivity',
                inputs=asdict(scenario), traffic=plan,
                first_token_ms=ms(boundaries[0]),
                cadence_ms=ms(end - start),
                token_intervals_ms=[ms(b-a) for a,b in zip(boundaries, boundaries[1:])],
                sequence_ms=ms(max(s.end for s in spans)),
                resource_load_ms_per_token={k:ms(v) for k,v in sorted(resources.items())},
                load_divided_by_cadence_percent={k:round(100*v/(end-start),6) for k,v in sorted(resources.items())},
                resource_busy_in_last_interval_ms={k:ms(v) for k,v in sorted(window.items())},
                interval_utilization_percent={k:round(100*v/(end-start),6) for k,v in sorted(window.items())},
                remaining_to_500_ms=round(ms(end-start)-500,6))


def sweeps_old_bus():
    """The 5/6 slope is PWD3 or so against the recorded PWD4 law. It means nothing against PWD0."""
    return pwd0.replaying('pwd4')


def scenarios():
    base = [
        Scenario('baseline', 'Current priced-only cross-token FIFO ring sensitivity'),
        Scenario('pi_zero', 'Counterfactual: all logical chain PI prices zero; decoded work unchanged', pi_zero=True),
        Scenario('setup_zero', 'Impossible best case: remove every fitted request intercept', pi_setup='0'),
        Scenario('fast_pi', 'Five vs six PI cycles/word; data slope 5/6, setup retained', pi_slope='5/6'),
        Scenario('resident_19600', 'Current free plus scratch cut; stable shared prefixes only', resident_budget_bytes=19600),
        Scenario('paired_body', 'Different resident paired-kernel body calibration, not in-situ replacement', group_ticks=PAIRED_BODY_TICKS),
        Scenario('cpu_half', 'Sensitivity: halve only currently priced CPU services', cpu_factor='1/2'),
        Scenario('sp_dma_zero', 'Diagnostic: remove only currently priced SP DMA service', sp_dma_factor='0'),
        Scenario('q3_expert', 'Three-bit routed expert codes, preserve scale metadata', expert_bits=3),
        Scenario('q3_ffn', 'Three-bit shared and routed FFN codes, preserve attention and metadata', shared_bits=3, expert_bits=3),
        Scenario('q3_all', 'Three-bit streamed matrix codes; metadata/norms unchanged', attention_bits=3, shared_bits=3, expert_bits=3),
        Scenario('q2_all', 'Two-bit streamed matrix codes; metadata/norms unchanged', attention_bits=2, shared_bits=2, expert_bits=2),
        Scenario('fast_q3_all', 'Five-cycle PI plus three-bit matrix codes', pi_slope='5/6', attention_bits=3, shared_bits=3, expert_bits=3),
        Scenario('fast_q2_all', 'Five-cycle PI plus two-bit matrix codes', pi_slope='5/6', attention_bits=2, shared_bits=2, expert_bits=2),
        Scenario('shape_a_traffic', 'Shared448/expert384 bytes only; old compute retained, not a new architecture graph', shape_a_traffic_only=True),
        Scenario('fast_shape_a_traffic', 'Shape-A traffic-only plus five-cycle PI', pi_slope='5/6', shape_a_traffic_only=True),
        Scenario('fast_paired', 'Five-cycle PI plus separate paired-body sensitivity', pi_slope='5/6', group_ticks=PAIRED_BODY_TICKS),
        Scenario('fast_q3_paired', 'Five-cycle PI, Q3 payload, paired-body sensitivity', pi_slope='5/6', attention_bits=3, shared_bits=3, expert_bits=3, group_ticks=PAIRED_BODY_TICKS),
    ]
    for factor in ('0.95', '0.9', '0.875', '0.8', '0.75', '2/3', '0.5'):
        suffix = factor.replace('.', 'p').replace('/', 'of')
        base.append(Scenario('bytes_' + suffix, 'Hypothetical lossless encoded chain; unchanged decoded work', traffic_factor=factor))
    for factor in ('0.8', '0.75', '2/3', '0.5'):
        suffix = factor.replace('.', 'p').replace('/', 'of')
        base.append(Scenario('fast_bytes_' + suffix, 'Five-cycle PI plus hypothetical lossless encoded chain', pi_slope='5/6', traffic_factor=factor))
    for budget in (16384, 524288, 1048576):
        base.append(Scenario(f'fast_bytes_2of3_cache{budget}', 'Compressed ring retained; stable shared prefix cache; 8KiB decode scratch',
                             pi_slope='5/6', traffic_factor='2/3', encoded_ring=True,
                             resident_budget_bytes=budget, decode_scratch_bytes=8192))
    base.append(Scenario('fast_bytes_2of3_cache524288_early', 'Same capacity, cache earliest shared prefix',
                         pi_slope='5/6', traffic_factor='2/3', encoded_ring=True,
                         resident_budget_bytes=524288, resident_policy='early', decode_scratch_bytes=8192))
    # b-2lec console ABBA (12 sessions): paired Q4 body 524/tile-group; serial RSP decode +51,200 lossless, +40,800 Q3 (non-overlapped)
    base.append(Scenario('fast_paired_legacy435', 'Legacy 435-tick standalone paired body, five-cycle PI', pi_slope='5/6', group_ticks=LEGACY_PAIRED_BODY_TICKS))
    base.append(Scenario('fast_paired_measured524', 'Five-cycle PI plus b-2lec measured paired Q4 body 524', pi_slope='5/6', group_ticks=524))
    base.append(Scenario('fast_q3_measured_decode', 'Q3 + measured 524 body + measured serial decode +40800/group',
                         pi_slope='5/6', attention_bits=3, shared_bits=3, expert_bits=3, group_ticks=524, decode_extra_group_ticks=40800))
    base.append(Scenario('fast_ll_measured_decode', 'Lossless 2/3 ring + measured 524 body + measured serial decode +51200/group',
                         pi_slope='5/6', traffic_factor='2/3', encoded_ring=True, resident_budget_bytes=524288,
                         decode_scratch_bytes=8192, group_ticks=524, decode_extra_group_ticks=51200))
    for extra in (32, 64, 128):
        base.append(Scenario(f'fast_q3_paired_decode{extra}', 'Q3 paired-body sensitivity plus explicit extra decode ticks per streamed RSP group',
                             pi_slope='5/6', attention_bits=3, shared_bits=3, expert_bits=3,
                             group_ticks=PAIRED_BODY_TICKS, decode_extra_group_ticks=extra))
        base.append(Scenario(f'fast_bytes_2of3_cache524288_decode{extra}', 'Lossless compressed ring/cache with explicit unvalidated decode overhead',
                             pi_slope='5/6', traffic_factor='2/3', encoded_ring=True,
                             resident_budget_bytes=524288, decode_scratch_bytes=8192,
                             decode_extra_group_ticks=extra))
    return {s.name:s for s in base if sweeps_old_bus() or ratio(s.pi_slope) >= 1}


def load_scenario_file(path):
    document = json.loads(Path(path).read_text())
    rows = document['scenarios']
    result = {}
    for row in rows:
        row = dict(row)
        if 'encoded_transfer_bytes' in row:
            value = row['encoded_transfer_bytes']
            row['encoded_transfer_bytes'] = tuple(sorted(value.items())) if isinstance(value, dict) else tuple(tuple(p) for p in value)
        scenario = Scenario(**row)
        traffic_plan(scenario)
        if scenario.name in result:
            raise ValueError('duplicate scenario name')
        result[scenario.name] = scenario
    return result


def fingerprints():
    paths = {Path(__file__).resolve()}
    for name, module in tuple(sys.modules.items()):
        if name.startswith('codesign.') and getattr(module, '__file__', None):
            path = Path(module.__file__).resolve()
            if path.suffix == '.py' and path.is_relative_to(ROOT):
                paths.add(path)
    paths.update(Path(__file__).parent.glob('*calibration*.json'))
    paths.update(ROOT / p for p in
                 ('codesign/tick_e2e/spec.schema.json',
                  'experiments/t64_quality/export_real_G3_group_int4_v1.py',
                  'benchmarks/n64/g3_champ16k_runtime_v1/validate_export.py'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if p.is_file()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario', action='append', help='Repeat to select named scenarios; default all')
    ap.add_argument('--tokens', type=int, default=2)
    ap.add_argument('--scenario-file', action='append', type=Path,
                    help='Additional JSON scenarios with explicit encoded transfer sizes')
    ap.add_argument('--output', type=Path, help='Write complete report JSON; parent directory must exist')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    choices = scenarios()
    for path in args.scenario_file or ():
        extra = load_scenario_file(path)
        if choices.keys() & extra.keys():
            ap.error('scenario-file duplicates an existing name')
        choices.update(extra)
    if args.list:
        for name in choices:
            print(name)
        return
    selected = list(choices) if args.scenario is None else args.scenario
    if any(name not in choices for name in selected):
        ap.error('unknown scenario; use --list')
    context = make_context(args.tokens)
    before = fingerprints()
    results = []
    for name in selected:
        result = run_scenario(context, choices[name])
        results.append(result)
        print(json.dumps({k:result[k] for k in ('name','cadence_ms','resource_load_ms_per_token')}),
              flush=True)
    after = fingerprints()
    changes = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    report = dict(schema='tensor64-path-2toks-v1',
        evidence_class='MODELED, priced-only parameter sensitivity; not a bound',
        command=' '.join(sys.argv), profiles=PROFILES, tokens=args.tokens,
        source_sha256=before, source_changed_during_run=changes,
        scenario_file_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in args.scenario_file or ()},
        calibration_mutation=False,
        priced_events_per_token=len(context.pricing.prices),
        unpriced_events_per_token=len(context.pricing.unpriced),
        unpriced_by_operation=dict(sorted(Counter(x['operation'] for x in context.pricing.unpriced).items())),
        original_graph_omissions=list(context.graph.omissions),
        sp_dma_inventory_bytes=sum(e.size.value for e in context.single.events
                                  if e.resources == ('sp_dma',) and e.size),
        caveats=[
            'Unknown events are explicit diagnostic-zero prices, never measured zero.',
            'RDRAM contention, SD/input handoff and UI/tokenizer work remain incomplete.',
            'Canonical graph is a synthetic source-geometry reference, not a trained trace.',
            'Compression is hypothetical: ratio and decode cost must be measured on current export.',
            'Encoded ring/cache scenarios require a new decoder, layout and verified memory leases.',
            'Q3/Q2/shape-A change model quality; this tool says nothing about equal quality.',
            'Paired body 524 ticks/tile-group is the b-2lec production-route measurement (legacy 435 was a different-kernel standalone probe); in-situ chain not measured.',
            'Head/router/Engram projection are already resident: no per-token PI byte reduction is credited.',
            'SP DMA sizes stay decoded; traffic savings never silently reduce compute or SP DMA.',
            'No graph for MTP/causal speculative verification or new architecture is implemented; no latency is claimed for them.',
        ], scenarios=results)
    if args.output:
        if changes:
            raise RuntimeError('source changed during run; refusing stable report: ' + ', '.join(changes))
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
        print('wrote ' + str(args.output), flush=True)


if __name__ == '__main__':
    main()
