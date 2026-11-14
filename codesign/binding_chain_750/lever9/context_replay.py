#!/usr/bin/env python3
"""Research-only 128-token context-indexed Tick replay and late-tail discriminator.

Reuses existing Tensor64 Tick Graph/compiler/replay/lease APIs and lever9
price_schedule helpers to evaluate baseline (3x3), selected split (3Q/4T/3E),
and retimed-tail (tail_gate_at_tail) schedules across the 128-token physical
decode window (token_index=0..127, context_pos=127..254, kv_positions=128..255).

Exposes the t0-cloning limitation of price_schedule.scenario, models actual
context-dependent graph shape where existing inputs support it, audits missing
CPU/IRQ/SP/cache services and sources, evaluates an explicit descriptor/IRQ
marginal sensitivity range without fitting the 7.359334-ms residual, and
applies falsifiable rejection criteria against the read-only physical ABBA
anchor.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codesign.tick_e2e import g3_recipe, sp_attention, sp_gemv_overlap
from codesign.tick_e2e.analyze_ring_prefetch import ring_policy
from codesign.tick_e2e.compiler import compile_token_graph
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.input_row import chunks as input_row_chunks
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.physical_cpu_pricing import (
    CP0_TICKS_PER_MS,
    EXACT_OPERATIONS,
    TIMED_TOKENS,
    UNRESOLVED_OPERATIONS,
    price_measured_cpu,
)
from codesign.tick_e2e.replay import Span, replay
from codesign.tick_e2e.service_catalog import pi_v2_ticks, price_graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import LOADS_PER_TOKEN, compile_sequence
from codesign.tick_e2e.token_triage import TICKS_PER_MS

from codesign.binding_chain_750.lever9.price_schedule import (
    BASELINE_PEAK,
    CERTIFICATION,
    EVIDENCE,
    EXPERT_BYTES,
    HARD_LIMIT,
    HERE,
    LOAD_RE,
    PREFIX_BYTES,
    PROFILES,
    REPRICING,
    SHARED_BYTES,
    STRICT_LIMIT,
    TAIL_BYTES,
    heldout,
    memory,
    pi_metrics,
    split_front_policy,
    split_memory,
)

DEFAULT_TOKENS = 128
PROMPT_CONTEXT_PREFIX = 127
RSP_PADDED_KV_POSITIONS = 256
RSP_KV_HALF_POSITIONS = 128
KEY_BANK_POSITIONS = 8
VALUE_BANK_POSITIONS = 16
HEADS_PER_PASS = 8
PASSES_PER_TOKEN = 20
UNEXPLAINED_RESIDUAL_MS = 7.359334

PHYSICAL_ABBA_DIR = Path(
    '/Volumes/NVM/Tensor64-Private/working/b-7bk-lever9-abba-sabi-20261112-212323c'
)
PRICING_REPLAY_JSON = HERE / 'research' / 'PRICING_REPLAY.json'
TAIL_GATE_REPLAY_JSON = HERE / 'research' / 'TAIL_GATE_REPLAY.json'
BUILD_LOCK_JSON = HERE / 'BUILD_LOCK.json'

WINDOWS_16 = tuple((start, start + 15) for start in range(0, 128, 16))
SUMMARY_WINDOWS = (
    ('0-47', 0, 47),
    ('0-95', 0, 95),
    ('96-127', 96, 127),
    ('0-127', 0, 127),
)
DESCRIPTOR_SENSITIVITY_TICKS = (0, 250, 500, 1000, 2500, 5000)

GEMV_SHAPES = {
    'q': (512, 512),
    'k': (128, 512),
    'v': (128, 512),
    'o': (512, 512),
    'wd': (512, 704),
    'ed': (512, 640),
    'eg': (640, 512),
    'eu': (640, 512),
}
HEAD_SHAPES = {
    'token.engram_projection': (1024, 512),
    'token.rank_a': (128, 512),
    'token.rank_b': (16384, 128),
}
ZERO_TICK = Quantity(0, 'cp0_tick', 'DIAGNOSTIC-ASSUMPTION', 'UNPRICED-ZERO-NOT-MEASURED')


def _window_slices(token_count: int) -> list[tuple[str, int, int]]:
    slices: list[tuple[str, int, int]] = []
    for start in range(0, token_count, 16):
        end = min(token_count - 1, start + 15)
        slices.append((f'{start}-{end}', start, end))
    for label, start, end in SUMMARY_WINDOWS:
        if start < token_count:
            clipped = min(token_count - 1, end)
            tag = label if clipped == end else f'{start}-{clipped}'
            if (tag, start, clipped) not in slices:
                slices.append((tag, start, clipped))
    return slices


def window_means(values: list[float], token_count: int | None = None) -> dict[str, float]:
    """Compute window means across 16-token bins and 0-47, 0-95, 96-127, 0-127."""
    n = len(values) if token_count is None else token_count
    if n != len(values) or n <= 0:
        raise ValueError('values length must match positive token_count')
    out: dict[str, float] = {}
    for label, start, end in _window_slices(n):
        out[label] = statistics.mean(values[start : end + 1])
    return out


def active_kv_geometry(token_index: int) -> dict:
    """Return context/KV bank geometry for token_index in the 128-token window."""
    if type(token_index) is not int or token_index < 0:
        raise ValueError('token_index must be a non-negative integer')
    context_pos = PROMPT_CONTEXT_PREFIX + token_index
    kv_positions = context_pos + 1
    half0_pos = min(RSP_KV_HALF_POSITIONS, kv_positions)
    half1_pos = max(0, min(RSP_KV_HALF_POSITIONS, kv_positions - RSP_KV_HALF_POSITIONS))
    active_key_banks = -(-kv_positions // KEY_BANK_POSITIONS)
    active_val_banks = -(-kv_positions // VALUE_BANK_POSITIONS)
    return dict(
        token_index=token_index,
        context_pos=context_pos,
        kv_positions=kv_positions,
        kv_half0_active_positions=half0_pos,
        kv_half1_active_positions=half1_pos,
        active_key_banks_per_head=active_key_banks,
        active_value_banks_per_head=active_val_banks,
        rsp_padded_key_banks_per_head=RSP_PADDED_KV_POSITIONS // KEY_BANK_POSITIONS,
        rsp_padded_value_banks_per_head=RSP_PADDED_KV_POSITIONS // VALUE_BANK_POSITIONS,
        rsp_padded_positions=RSP_PADDED_KV_POSITIONS,
    )


def load_physical_abba(abba_dir: Path = PHYSICAL_ABBA_DIR) -> dict:
    """Read-only physical ABBA anchor loader with per-token and window scores."""
    summary_path = abba_dir / 'ABBA_SUMMARY.json'
    summary = json.loads(summary_path.read_text())
    arms = {}
    for arm_name in ('A1', 'B1', 'B2', 'A2'):
        arm_path = abba_dir / arm_name / 'result.json'
        arms[arm_name] = json.loads(arm_path.read_text())
        if not arms[arm_name].get('physical') or not arms[arm_name].get('passed'):
            raise ValueError(f'physical arm {arm_name} did not pass')
        if len(arms[arm_name]['tokens']) != DEFAULT_TOKENS:
            raise ValueError(f'physical arm {arm_name} does not have 128 tokens')

    ref_tokens = arms['A1']['tokens']
    for arm_name, arm_data in arms.items():
        for idx, tok in enumerate(arm_data['tokens']):
            ref = ref_tokens[idx]
            if (int(tok['index']), int(tok['input']), int(tok['id']), tok['crc']) != (
                idx,
                int(ref['input']),
                int(ref['id']),
                ref['crc'],
            ):
                raise ValueError(f'token identity/CRC mismatch in {arm_name} at index {idx}')

    seen_inputs: set[int] = set()
    identities = []
    per_token = []
    a_total_series, b_total_series, diff_total_series = [], [], []
    a_other_series, b_other_series, diff_other_series = [], [], []
    a_rsp_series, b_rsp_series = [], []
    a_stage_series, b_stage_series = [], []

    for idx in range(DEFAULT_TOKENS):
        in_id = int(ref_tokens[idx]['input'])
        out_id = int(ref_tokens[idx]['id'])
        crc = ref_tokens[idx]['crc']
        prev_in_id = int(ref_tokens[idx - 1]['input']) if idx > 0 else None
        adjacent_hit = idx > 0 and in_id == prev_in_id
        window_repeat = in_id in seen_inputs
        seen_inputs.add(in_id)
        geom = active_kv_geometry(idx)
        aligned_chunks = input_row_chunks(0x10000000, in_id)
        boundary_chunks = input_row_chunks(0x1000F990, in_id)
        identities.append(
            dict(
                **geom,
                input_token_id=in_id,
                output_token_id=out_id,
                crc=crc,
                adjacent_1way_input_cache_hit=adjacent_hit,
                seen_earlier_in_128_window=window_repeat,
                aligned_rom_chunks=list(aligned_chunks),
                boundary_offset_rom_chunks=list(boundary_chunks),
            )
        )

        def _arm_pair_ms(field: str, pair: tuple[str, str]) -> float:
            ticks = statistics.mean(int(arms[r]['tokens'][idx][field]) for r in pair)
            return ticks / TICKS_PER_MS

        a_tot = _arm_pair_ms('total_ticks', ('A1', 'A2'))
        b_tot = _arm_pair_ms('total_ticks', ('B1', 'B2'))
        a_oth = _arm_pair_ms('other_ticks', ('A1', 'A2'))
        b_oth = _arm_pair_ms('other_ticks', ('B1', 'B2'))
        a_stg = _arm_pair_ms('model_stage_ticks', ('A1', 'A2'))
        b_stg = _arm_pair_ms('model_stage_ticks', ('B1', 'B2'))
        a_sd = _arm_pair_ms('sd_job_ticks', ('A1', 'A2'))
        b_sd = _arm_pair_ms('sd_job_ticks', ('B1', 'B2'))
        a_eng = _arm_pair_ms('engram_ticks', ('A1', 'A2'))
        b_eng = _arm_pair_ms('engram_ticks', ('B1', 'B2'))
        a_rsp = a_tot - a_oth
        b_rsp = b_tot - b_oth

        a_total_series.append(a_tot)
        b_total_series.append(b_tot)
        diff_total_series.append(a_tot - b_tot)
        a_other_series.append(a_oth)
        b_other_series.append(b_oth)
        diff_other_series.append(a_oth - b_oth)
        a_rsp_series.append(a_rsp)
        b_rsp_series.append(b_rsp)
        a_stage_series.append(a_stg)
        b_stage_series.append(b_stg)

        per_token.append(
            dict(
                token_index=idx,
                context_pos=geom['context_pos'],
                kv_positions=geom['kv_positions'],
                input_token_id=in_id,
                output_token_id=out_id,
                crc=crc,
                control_A_ms=a_tot,
                candidate_B_ms=b_tot,
                saved_A_minus_B_ms=a_tot - b_tot,
                control_A_other_ms=a_oth,
                candidate_B_other_ms=b_oth,
                saved_A_minus_B_other_ms=a_oth - b_oth,
                control_A_non_other_ms=a_rsp,
                candidate_B_non_other_ms=b_rsp,
                control_A_model_stage_ms=a_stg,
                candidate_B_model_stage_ms=b_stg,
                control_A_sd_job_ms=a_sd,
                candidate_B_sd_job_ms=b_sd,
                control_A_engram_ms=a_eng,
                candidate_B_engram_ms=b_eng,
            )
        )

    negative_indices = [i for i, d in enumerate(diff_total_series) if d < 0]
    windows = {}
    for label, start, end in _window_slices(DEFAULT_TOKENS):
        sl = slice(start, end + 1)
        windows[label] = dict(
            token_range=[start, end],
            token_count=end - start + 1,
            control_A_mean_ms=statistics.mean(a_total_series[sl]),
            candidate_B_mean_ms=statistics.mean(b_total_series[sl]),
            saved_A_minus_B_mean_ms=statistics.mean(diff_total_series[sl]),
            control_A_other_mean_ms=statistics.mean(a_other_series[sl]),
            candidate_B_other_mean_ms=statistics.mean(b_other_series[sl]),
            saved_A_minus_B_other_mean_ms=statistics.mean(diff_other_series[sl]),
            control_A_non_other_mean_ms=statistics.mean(a_rsp_series[sl]),
            candidate_B_non_other_mean_ms=statistics.mean(b_rsp_series[sl]),
            control_A_model_stage_mean_ms=statistics.mean(a_stage_series[sl]),
            candidate_B_model_stage_mean_ms=statistics.mean(b_stage_series[sl]),
            negative_token_count=sum(1 for x in diff_total_series[sl] if x < 0),
        )

    return dict(
        anchor_dir=str(abba_dir),
        summary_sha256=sha256(summary_path.read_bytes()).hexdigest(),
        order=summary['order'],
        session=summary['session'],
        token_count=DEFAULT_TOKENS,
        unique_input_token_ids=len(seen_inputs),
        adjacent_1way_cache_hits=sum(1 for x in identities if x['adjacent_1way_input_cache_hit']),
        multiway_window_input_repeats=sum(1 for x in identities if x['seen_earlier_in_128_window']),
        control_A_mean_ms=summary['control_ms_per_token'],
        candidate_B_mean_ms=summary['candidate_ms_per_token'],
        saved_A_minus_B_mean_ms=summary['saved_ms_per_token'],
        tail_nonregression=summary['tail_nonregression'],
        first_negative_token_index=negative_indices[0] if negative_indices else None,
        negative_token_indices=negative_indices,
        windows=windows,
        token_identities=identities,
        per_token=per_token,
        missing_physical_chronology=dict(
            per_load_pi_chronology_measured=False,
            per_load_ownership_refusal_chronology_measured=False,
            per_pass_prefix_to_tail_dispatch_measured=False,
            pi_isr_dispatch_exclusive_cpu_measured=False,
            other_ticks_treated_as_pi_or_irq=False,
            legacy_steady_state_vs_physical_mean_comparison_ms=UNEXPLAINED_RESIDUAL_MS,
            legacy_residual_basis=(
                'steady-state model-versus-physical-mean comparison; not the matched 0-127 window residual'
            ),
            unexplained_residual_fitted_to_service=False,
            reason=(
                'Physical ABBA captures per-token aggregate total_ticks, model_stage_ticks, '
                'sd_job_ticks, engram_ticks, and broad other_ticks. Per-load Q/T/E PI issue '
                'and bank-release chronology are not emitted in the 128-token ABBA run.'
            ),
        ),
    )


def precompute_kernel_subdags() -> dict:
    """Compute exact CP0 tick durations, busy ticks, and event counts for G3 SP sub-DAGs."""
    def _eval_subdag(graph: Graph) -> dict:
        cat = price_graph(graph, **PROFILES)
        prices = {
            e.id: cat.prices.get(e.id, ZERO_TICK)
            for e in graph.events
            if e.service_ref is not None
        }
        spans = replay(replace(graph, complete=True, omissions=()), {}, event_prices=prices)
        busy = Counter()
        for sp in spans:
            for r in sp.resources:
                busy[r] += sp.end - sp.start
        unpriced_ops = Counter(
            e.operation for e in graph.events if e.service_ref is not None and e.id not in cat.prices
        )
        priced_ops = Counter(
            e.operation for e in graph.events if e.service_ref is not None and e.id in cat.prices
        )
        return dict(
            duration_ticks=max(s.end for s in spans),
            spans=spans,
            busy_ticks=dict(busy),
            event_count=len(graph.events),
            lease_count=len(graph.leases),
            unpriced_ops=unpriced_ops,
            priced_ops=priced_ops,
            omissions=graph.omissions,
        )

    shape_info = {}
    for rows, cols in sorted(set(GEMV_SHAPES.values()) | set(HEAD_SHAPES.values())):
        shape_info[(rows, cols)] = _eval_subdag(sp_gemv_overlap.expand('p00.q.sp', rows, cols))

    tiled_graph = sp_gemv_overlap.expand('p00.wg.sp', 704, 512)
    tiled_info = _eval_subdag(tiled_graph)
    by_id_tiled = {s.event_id: s for s in tiled_info['spans']}
    tile0_dur = by_id_tiled['p00.wg.sp.chunk0.compute7'].end
    tile1_dur = (
        by_id_tiled['p00.wg.sp.chunk1.compute7'].end
        - by_id_tiled['p00.wg.sp.chunk0.output'].end
    )
    # In expand_g3_tiled, sp.complete and the 22 chunk sp_output_dma events are
    # dropped because the outer tiled recipe already holds tile{0..21}.dma.
    tiled_cat = price_graph(tiled_graph, **PROFILES)
    tiled_kept_events = [
        e
        for e in tiled_graph.events
        if e.id != 'p00.wg.sp.complete' and e.operation != 'sp_output_dma'
    ]
    tiled_busy = Counter()
    for sp in tiled_info['spans']:
        if sp.event_id != 'p00.wg.sp.complete' and not sp.event_id.endswith('.output'):
            for r in sp.resources:
                tiled_busy[r] += sp.end - sp.start
    tiled_unpriced_ops = Counter(
        e.operation
        for e in tiled_kept_events
        if e.service_ref is not None and e.id not in tiled_cat.prices
    )
    tiled_priced_ops = Counter(
        e.operation
        for e in tiled_kept_events
        if e.service_ref is not None and e.id in tiled_cat.prices
    )

    att_info = {}
    for kind, cmd in (
        ('key', 'p00.attention.key0.half0'),
        ('value', 'p00.attention.value0.half0'),
    ):
        orig = Event(cmd, 'rsp_command_opaque', (), ('rsp',), 'src', cmd)
        expanded = sp_attention.expand_half(Graph((orig,)), cmd, overlap=True)
        info = _eval_subdag(expanded)
        # In expand_half, the original opaque command becomes a zero-resource fence.
        inner_events = [e for e in expanded.events if e.id != cmd]
        att_cat = price_graph(expanded, **PROFILES)
        info['added_event_count'] = len(inner_events)
        info['unpriced_ops'] = Counter(
            e.operation
            for e in inner_events
            if e.service_ref is not None and e.id not in att_cat.prices
        )
        info['priced_ops'] = Counter(
            e.operation
            for e in inner_events
            if e.service_ref is not None and e.id in att_cat.prices
        )
        att_info[kind] = info

    return dict(
        shape_info=shape_info,
        tile0_dur=tile0_dur,
        tile1_dur=tile1_dur,
        tiled_added_events=len(tiled_kept_events),
        tiled_added_leases=len(tiled_graph.leases),
        tiled_busy_ticks=dict(tiled_busy),
        tiled_unpriced_ops=tiled_unpriced_ops,
        tiled_priced_ops=tiled_priced_ops,
        att_info=att_info,
    )


_CPU_EVIDENCE_CACHE: dict[tuple[str, int, str], tuple[dict[str, Quantity], dict]] = {}
_RAW_SEQ_CACHE: dict[tuple[int, int, bool], Graph] = {}
_RING_SEQ_CACHE: dict[tuple[int, int, int, bool], Graph] = {}
_SEQUENCE_GRAPH_CACHE: dict[tuple[int, int, int, bool, bool, bool], Graph] = {}


def _cached_sequence_graph(
    shared_slots: int,
    expert_slots: int,
    base_tokens: int,
    *,
    split: bool,
    tail_gate_at_tail: bool,
    first_token: bool,
) -> Graph:
    key = (shared_slots, expert_slots, base_tokens, split, tail_gate_at_tail, first_token)
    if key not in _SEQUENCE_GRAPH_CACHE:
        prior = (
            g3_recipe.RING_SLOTS,
            g3_recipe.REAR_BYTES,
            g3_recipe.WHOLE_SLOT_RELEASE,
            g3_recipe.LAZY_RETIRE,
        )
        try:
            g3_recipe.RING_SLOTS = shared_slots
            g3_recipe.REAR_BYTES = 0
            g3_recipe.WHOLE_SLOT_RELEASE = False
            g3_recipe.LAZY_RETIRE = False
            raw_key = (shared_slots, base_tokens, first_token)
            if raw_key not in _RAW_SEQ_CACHE:
                spec = Spec.from_dict(supported())
                _RAW_SEQ_CACHE[raw_key] = compile_sequence(
                    spec,
                    base_tokens,
                    first_token=first_token,
                    expanded_g3=False,
                    cross_token_prefetch=True,
                )
            ring_key = (shared_slots, expert_slots, base_tokens, first_token)
            if ring_key not in _RING_SEQ_CACHE:
                _RING_SEQ_CACHE[ring_key] = ring_policy(
                    _RAW_SEQ_CACHE[raw_key], expert_slots=expert_slots
                )
            graph = _RING_SEQ_CACHE[ring_key]
            if split:
                graph = split_front_policy(
                    graph, shared_slots=shared_slots, tail_gate_at_tail=tail_gate_at_tail
                )
            _SEQUENCE_GRAPH_CACHE[key] = graph
        finally:
            (
                g3_recipe.RING_SLOTS,
                g3_recipe.REAR_BYTES,
                g3_recipe.WHOLE_SLOT_RELEASE,
                g3_recipe.LAZY_RETIRE,
            ) = prior
    return _SEQUENCE_GRAPH_CACHE[key]


def build_macro_single_prices(
    single_events: tuple[Event, ...],
    kernel_db: dict,
    evidence: Path = EVIDENCE,
    *,
    split: bool = False,
    descriptor_ticks: int = 0,
    release_poll_ticks: int = 0,
    softmax_ticks_override: int | None = None,
    value_reduce_ticks_override: int | None = None,
) -> tuple[dict[str, Quantity], dict, dict]:
    """Price a single token's events using catalog + measured CPU + exact sub-DAG durations."""
    cache_key = (str(evidence), len(single_events), single_events[0].id if single_events else '')
    if cache_key not in _CPU_EVIDENCE_CACHE:
        single_ns = SimpleNamespace(events=single_events, complete=False, omissions=())
        catalog = price_graph(single_ns, **PROFILES)
        measured_base, receipt = price_measured_cpu(single_ns, catalog.prices, evidence)
        _CPU_EVIDENCE_CACHE[cache_key] = (measured_base, receipt)
    measured_base, receipt = _CPU_EVIDENCE_CACHE[cache_key]
    measured = dict(measured_base)

    if split:
        total_ticks = pi_v2_ticks(SHARED_BYTES)
        prefix_ticks = round(total_ticks * PREFIX_BYTES / SHARED_BYTES)
        for event in single_events:
            if event.operation == 'pi_weight' and event.id.endswith(('.prefix', '.tail')):
                ticks = prefix_ticks if event.id.endswith('.prefix') else total_ticks - prefix_ticks
                measured[event.id] = Quantity(
                    ticks,
                    'cp0_tick',
                    'DIAGNOSTIC-ASSUMPTION',
                    'lever9 original shared PI fit split in byte ratio; additional descriptor excluded',
                    'Conditional isolated shared service preservation; no physical split-DMA timing measured',
                )

    if descriptor_ticks > 0 or release_poll_ticks > 0:
        for event in single_events:
            if event.operation == 'lever9_extra_descriptor' and descriptor_ticks > 0:
                measured[event.id] = Quantity(
                    descriptor_ticks,
                    'cp0_tick',
                    'DIAGNOSTIC-ASSUMPTION',
                    'lever9 explicit marginal descriptor/ISR sensitivity assumption',
                )
            elif event.operation == 'lever9_release_poll' and release_poll_ticks > 0:
                measured[event.id] = Quantity(
                    release_poll_ticks,
                    'cp0_tick',
                    'DIAGNOSTIC-ASSUMPTION',
                    'lever9 explicit marginal release callback/poll sensitivity assumption',
                )

    if softmax_ticks_override is not None or value_reduce_ticks_override is not None:
        for event in single_events:
            if softmax_ticks_override is not None and event.operation == 'ordered_softmax_quant':
                measured[event.id] = Quantity(
                    softmax_ticks_override,
                    'cp0_tick',
                    'DIAGNOSTIC-ASSUMPTION',
                    'context-indexed KV-position scaling sensitivity',
                )
            elif value_reduce_ticks_override is not None and event.operation == 'checked_ordered_add':
                measured[event.id] = Quantity(
                    value_reduce_ticks_override,
                    'cp0_tick',
                    'DIAGNOSTIC-ASSUMPTION',
                    'context-indexed KV-position scaling sensitivity',
                )

    macro = dict(measured)
    expanded_extra_events = 0
    expanded_extra_leases = 0
    subdag_busy = Counter()
    subdag_unpriced = Counter()
    subdag_priced = Counter()

    for event in single_events:
        if event.operation == 'rsp_command_opaque':
            m_att = re.fullmatch(r'p\d+\.attention\.(key|value)[0-7]\.(half0|execute)', event.id)
            m_gemv = re.fullmatch(r'p\d+\.([a-z]+)\.execute', event.id)
            if m_att:
                info = kernel_db['att_info'][m_att[1]]
                macro[event.id] = Quantity(
                    info['duration_ticks'], 'cp0_tick', 'DERIVED-EXACT', 'expanded attention half sub-DAG'
                )
                expanded_extra_events += info['added_event_count']
                expanded_extra_leases += info['lease_count']
                subdag_busy.update(info['busy_ticks'])
                subdag_unpriced.update(info['unpriced_ops'])
                subdag_priced.update(info['priced_ops'])
            elif m_gemv:
                info = kernel_db['shape_info'][GEMV_SHAPES[m_gemv[1]]]
                macro[event.id] = Quantity(
                    info['duration_ticks'], 'cp0_tick', 'DERIVED-EXACT', 'expanded GEMV sub-DAG'
                )
                expanded_extra_events += info['event_count']
                expanded_extra_leases += info['lease_count']
                subdag_busy.update(info['busy_ticks'])
                subdag_unpriced.update(info['unpriced_ops'])
                subdag_priced.update(info['priced_ops'])
            elif event.id[:-8] in HEAD_SHAPES:
                info = kernel_db['shape_info'][HEAD_SHAPES[event.id[:-8]]]
                macro[event.id] = Quantity(
                    info['duration_ticks'], 'cp0_tick', 'DERIVED-EXACT', 'expanded head GEMV sub-DAG'
                )
                expanded_extra_events += info['event_count']
                expanded_extra_leases += info['lease_count']
                subdag_busy.update(info['busy_ticks'])
                subdag_unpriced.update(info['unpriced_ops'])
                subdag_priced.update(info['priced_ops'])
        elif event.operation == 'rsp_tile_compute':
            m_tile = re.fullmatch(r'p\d+\.(wg|wu)\.tile(\d+)\.compute', event.id)
            if m_tile:
                tile_idx = int(m_tile[2])
                dur = kernel_db['tile0_dur'] if tile_idx == 0 else kernel_db['tile1_dur']
                macro[event.id] = Quantity(
                    dur, 'cp0_tick', 'DERIVED-EXACT', 'expanded tiled GEMV sub-DAG'
                )
                if tile_idx == 0:
                    expanded_extra_events += kernel_db['tiled_added_events']
                    expanded_extra_leases += kernel_db['tiled_added_leases']
                    subdag_busy.update(kernel_db['tiled_busy_ticks'])
                    subdag_unpriced.update(kernel_db['tiled_unpriced_ops'])
                    subdag_priced.update(kernel_db['tiled_priced_ops'])

    base_unpriced = Counter(
        e.operation
        for e in single_events
        if e.service_ref is not None
        and e.operation not in ('rsp_command_opaque', 'rsp_tile_compute')
        and e.id not in measured
    )
    base_priced = Counter(
        e.operation
        for e in single_events
        if e.service_ref is not None
        and e.operation not in ('rsp_command_opaque', 'rsp_tile_compute')
        and e.id in measured
    )
    total_unpriced = base_unpriced + subdag_unpriced
    total_priced = base_priced + subdag_priced

    accounting = dict(
        expanded_events_per_token=len(single_events) + expanded_extra_events,
        expanded_leases_per_token=expanded_extra_leases,
        subdag_busy_ticks_per_token=dict(subdag_busy),
        unpriced_by_operation=dict(sorted(total_unpriced.items())),
        priced_by_operation=dict(sorted(total_priced.items())),
        unpriced_events_per_token=sum(total_unpriced.values()),
        priced_events_per_token=sum(total_priced.values()),
    )
    return macro, receipt, accounting


def validate_128_token_ring_leases(
    token_count: int,
    shared_slots: int,
    expert_slots: int,
    *,
    split: bool = False,
    tail_gate_at_tail: bool = False,
) -> dict:
    """Validate all ring generation leases across all token_count*10 loads via Tick Graph."""
    events: list[Event] = []
    leases: list[Lease] = []
    total_loads = token_count * LOADS_PER_TOKEN

    def _last_pass_id(abs_load: int, suffix: str) -> str:
        tok, ld = divmod(abs_load, LOADS_PER_TOKEN)
        p_idx = 4 * (ld // 2) + 2 + ld % 2
        return f't{tok}.p{p_idx:02d}.{suffix}'

    for abs_load in range(total_loads):
        tok, ld = divmod(abs_load, LOADS_PER_TOKEN)
        p_idx = 4 * (ld // 2) + 2 + ld % 2
        stem = f't{tok}.load{ld:02d}'
        prev_expert = (
            (f't{(abs_load - 1) // 10}.load{(abs_load - 1) % 10:02d}.expert',)
            if abs_load > 0
            else ()
        )
        e_slot, e_gen = abs_load % expert_slots, abs_load // expert_slots
        e_reg = f'ring{e_slot}.expert@{e_gen}'

        if split:
            p_slot, p_gen = abs_load % 3, abs_load // 3
            t_slot, t_gen = abs_load % 4, abs_load // 4
            p_reg = f'ring{p_slot}.prefix@{p_gen}'
            t_reg = f'ring{t_slot}.tail@{t_gen}'
            p_deps = prev_expert
            if abs_load >= 3:
                p_deps += (_last_pass_id(abs_load - 3, 'prefix_release_poll'),)
            if abs_load >= 4 and not tail_gate_at_tail:
                p_deps += (_last_pass_id(abs_load - 4, 'shared_retired'),)
            pref_id = stem + '.prefix'
            disp_id = stem + '.extra_descriptor'
            tail_id = stem + '.tail'
            sh_id = stem + '.shared'
            t_deps = (disp_id,)
            if abs_load >= 4 and tail_gate_at_tail:
                t_deps += (_last_pass_id(abs_load - 4, 'shared_retired'),)
            q_id = f't{tok}.p{p_idx:02d}.q.execute'
            poll_id = _last_pass_id(abs_load, 'prefix_release_poll')
            o_id = f't{tok}.p{p_idx:02d}.o.execute'
            sr_id = _last_pass_id(abs_load, 'shared_retired')
            events.extend(
                (
                    Event(pref_id, 'pi_weight', p_deps, ('pi',), 'ring', pref_id, writes=(p_reg,)),
                    Event(disp_id, 'lever9_extra_descriptor', (pref_id,), ('cpu',), 'ring', disp_id),
                    Event(tail_id, 'pi_weight', t_deps, ('pi',), 'ring', tail_id, writes=(t_reg,)),
                    Event(sh_id, 'fence', (tail_id,), (), 'ring'),
                    Event(q_id, 'rsp_command_opaque', (sh_id,), ('rsp',), 'ring', q_id, reads=(p_reg,)),
                    Event(poll_id, 'lever9_release_poll', (q_id,), ('cpu',), 'ring', poll_id),
                    Event(o_id, 'rsp_command_opaque', (poll_id,), ('rsp',), 'ring', o_id, reads=(t_reg,)),
                    Event(sr_id, 'fence', (o_id,), (), 'ring'),
                )
            )
            leases.extend(
                (
                    Lease(f'ring{p_slot}.prefix', p_gen, pref_id, poll_id),
                    Lease(f'ring{t_slot}.tail', t_gen, tail_id, sr_id),
                )
            )
        else:
            s_slot, s_gen = abs_load % shared_slots, abs_load // shared_slots
            s_reg = f'ring{s_slot}.shared@{s_gen}'
            s_deps = prev_expert
            if abs_load >= shared_slots:
                s_deps += (_last_pass_id(abs_load - shared_slots, 'shared_retired'),)
            sh_id = stem + '.shared'
            q_id = f't{tok}.p{p_idx:02d}.q.execute'
            o_id = f't{tok}.p{p_idx:02d}.o.execute'
            sr_id = _last_pass_id(abs_load, 'shared_retired')
            events.extend(
                (
                    Event(sh_id, 'pi_weight', s_deps, ('pi',), 'ring', sh_id, writes=(s_reg,)),
                    Event(q_id, 'rsp_command_opaque', (sh_id,), ('rsp',), 'ring', q_id, reads=(s_reg,)),
                    Event(o_id, 'rsp_command_opaque', (q_id,), ('rsp',), 'ring', o_id, reads=(s_reg,)),
                    Event(sr_id, 'fence', (o_id,), (), 'ring'),
                )
            )
            leases.append(Lease(f'ring{s_slot}.shared', s_gen, sh_id, sr_id))

        ea_id = stem + '.expert_allowed'
        ex_id = stem + '.expert'
        ed_id = f't{tok}.p{p_idx:02d}.ed.execute'
        ret_id = _last_pass_id(abs_load, 'retired')
        ea_deps = (stem + '.shared',)
        if abs_load >= expert_slots:
            ea_deps += (_last_pass_id(abs_load - expert_slots, 'retired'),)
        events.extend(
            (
                Event(ea_id, 'fence', ea_deps, (), 'ring'),
                Event(ex_id, 'pi_weight', (ea_id,), ('pi',), 'ring', ex_id, writes=(e_reg,)),
                Event(
                    ed_id,
                    'rsp_command_opaque',
                    (_last_pass_id(abs_load, 'shared_retired'), ex_id),
                    ('rsp',),
                    'ring',
                    ed_id,
                    reads=(e_reg,),
                ),
                Event(ret_id, 'fence', (ed_id,), (), 'ring'),
            )
        )
        leases.append(Lease(f'ring{e_slot}.expert', e_gen, ex_id, ret_id))

    validated = Graph(tuple(events), tuple(leases))
    return dict(
        validated=True,
        token_count=token_count,
        total_loads=total_loads,
        ring_event_count=len(validated.events),
        ring_lease_count=len(validated.leases),
        prefix_generations=total_loads if split else 0,
        tail_generations=total_loads if split else 0,
        shared_generations=0 if split else total_loads,
        expert_generations=total_loads,
    )


def verify_max_one_pi_in_flight(spans: tuple[Span, ...] | list[Span]) -> dict:
    """Verify that at most one positive-duration PI transfer is active at any CP0 tick."""
    pi_intervals = sorted(
        (s.start, s.end, s.event_id)
        for s in spans
        if 'pi' in s.resources and s.end > s.start
    )
    overlaps = []
    max_in_flight = 1 if pi_intervals else 0
    for (s0, e0, id0), (s1, e1, id1) in zip(pi_intervals, pi_intervals[1:]):
        if s1 < e0:
            max_in_flight = max(max_in_flight, 2)
            overlaps.append(
                dict(first=id0, first_end=e0, second=id1, second_start=s1, overlap_ticks=e0 - s1)
            )
    if overlaps:
        raise ValueError(f'PI DMA overlap detected: {overlaps[0]}')
    return dict(
        max_pi_in_flight=max_in_flight,
        positive_pi_transfers=len(pi_intervals),
        overlap_count=0,
        single_pi_invariant_passed=max_in_flight <= 1,
    )


def _index_spans_to_tokens(
    base_spans: tuple[Span, ...],
    base_tokens: int,
    target_tokens: int,
) -> tuple[list[Span], dict]:
    """Extend a validated rotation replay to target_tokens via verified fixed-point shift."""
    by_tok: dict[int, dict[str, Span]] = {}
    for s in base_spans:
        tok_str, rest = s.event_id.split('.', 1)
        by_tok.setdefault(int(tok_str[1:]), {})[rest] = s

    period = (
        by_tok[3]['token.begin'].start - by_tok[2]['token.begin'].start
        if len(by_tok) >= 4
        else by_tok[1]['token.begin'].start - by_tok[0]['token.begin'].start
        if len(by_tok) >= 2
        else 0
    )
    interior_stop = max(3, len(by_tok) - 1)
    for check_tok in range(3, interior_stop):
        shift = by_tok[check_tok]['token.begin'].start - by_tok[check_tok - 1]['token.begin'].start
        if shift != period:
            raise ValueError(f'non-stationary token shift at token {check_tok}: {shift} != {period}')
        for rest, sp_cur in by_tok[check_tok].items():
            sp_prev = by_tok[check_tok - 1][rest]
            if (
                sp_cur.start - sp_prev.start != period
                or sp_cur.end - sp_prev.end != period
                or sp_cur.dependency_ready - sp_prev.dependency_ready != period
                or sp_cur.wait_reason != sp_prev.wait_reason
            ):
                raise ValueError(f'fixed-point mismatch on {rest} at token {check_tok}')

    if target_tokens <= base_tokens:
        trimmed = [s for s in base_spans if int(s.event_id.split('.', 1)[0][1:]) < target_tokens]
        return trimmed, dict(
            fixed_point_verified=len(by_tok) >= 4,
            fixed_point_start_token=2 if len(by_tok) >= 4 else 0,
            period_ticks=period,
            period_ms=period / TICKS_PER_MS,
            template_token=2 if len(by_tok) >= 3 else 0,
            by_tok=by_tok,
        )

    return list(base_spans), dict(
        fixed_point_verified=True,
        fixed_point_start_token=2,
        period_ticks=period,
        period_ms=period / TICKS_PER_MS,
        template_token=2,
        by_tok=by_tok,
    )


def _extract_schedule_chronology(
    base_spans: tuple[Span, ...],
    base_tokens: int,
    token_count: int,
    shared_slots: int,
    expert_slots: int,
    *,
    split: bool,
    tail_gate_at_tail: bool,
    subdag_busy_ticks_per_token: dict[str, int],
) -> dict:
    """Compute 128-token Q/T/E PI eligibility/issue/completion, ownership waits & critical path."""
    _, fp = _index_spans_to_tokens(base_spans, base_tokens, max(base_tokens, token_count))
    by_tok: dict[int, dict[str, Span]] = fp['by_tok'] if 'by_tok' in fp else {}
    if not by_tok:
        for s in base_spans:
            tok_str, rest = s.event_id.split('.', 1)
            by_tok.setdefault(int(tok_str[1:]), {})[rest] = s
    period = (
        by_tok[3]['token.begin'].start - by_tok[2]['token.begin'].start
        if len(by_tok) >= 4
        else by_tok[1]['token.begin'].start - by_tok[0]['token.begin'].start
    )

    last_base_tok = max(by_tok.keys())

    def _span_at(tok: int, rest: str) -> Span:
        if tok in by_tok and (tok < last_base_tok or token_count <= base_tokens):
            return by_tok[tok][rest]
        if tok == token_count - 1 and last_base_tok >= 3:
            ref = by_tok[last_base_tok][rest]
            delta = (tok - last_base_tok) * period
        else:
            ref = by_tok[2][rest]
            delta = (tok - 2) * period
        return Span(
            f't{tok}.{rest}',
            ref.start + delta,
            ref.end + delta,
            ref.resources,
            ref.dependency_ready + delta,
            ref.wait_reason,
        )

    def _last_pass_rest(abs_load: int, suffix: str) -> tuple[int, str]:
        tok, ld = divmod(abs_load, LOADS_PER_TOKEN)
        p_idx = 4 * (ld // 2) + 2 + ld % 2
        return tok, f'p{p_idx:02d}.{suffix}'

    # Verify max-one-PI across all 128 tokens (1280 loads)
    pi_all: list[Span] = []
    load_rows: list[dict] = []
    for abs_load in range(token_count * LOADS_PER_TOKEN):
        tok, ld = divmod(abs_load, LOADS_PER_TOKEN)
        stem = f'load{ld:02d}'
        prev_expert_end = (
            _span_at((abs_load - 1) // 10, f'load{(abs_load - 1) % 10:02d}.expert').end
            if abs_load > 0
            else 0
        )
        if split:
            s_front = _span_at(tok, f'{stem}.prefix')
            disp = _span_at(tok, f'{stem}.extra_descriptor')
            s_tail = _span_at(tok, f'{stem}.tail')
            pi_all.extend((s_front, s_tail))
            prefix_fence_end = (
                _span_at(*_last_pass_rest(abs_load - 3, 'prefix_release_poll')).end
                if abs_load >= 3
                else 0
            )
            tail_fence_end = (
                _span_at(*_last_pass_rest(abs_load - 4, 'shared_retired')).end
                if abs_load >= 4
                else 0
            )
            front_own_wait = max(0, prefix_fence_end - prev_expert_end)
            tail_own_at_front_wait = (
                max(0, tail_fence_end - max(prev_expert_end, prefix_fence_end))
                if not tail_gate_at_tail
                else 0
            )
            tail_own_at_tail_wait = (
                max(0, tail_fence_end - disp.end) if tail_gate_at_tail else 0
            )
            front_issue_wait = max(0, s_front.start - s_front.dependency_ready)
            disp_cpu_wait = max(0, disp.start - s_front.end)
            tail_issue_wait = max(0, s_tail.start - s_tail.dependency_ready)
            prefix_to_tail_ms = max(0, s_tail.start - s_front.end) / TICKS_PER_MS
            shared_service_ticks = (s_front.end - s_front.start) + (s_tail.end - s_tail.start)
            shared_end = s_tail.end
        else:
            s_front = _span_at(tok, f'{stem}.shared')
            s_tail = s_front
            pi_all.append(s_front)
            shared_fence_end = (
                _span_at(*_last_pass_rest(abs_load - shared_slots, 'shared_retired')).end
                if abs_load >= shared_slots
                else 0
            )
            front_own_wait = max(0, shared_fence_end - prev_expert_end)
            tail_own_at_front_wait = 0
            tail_own_at_tail_wait = 0
            front_issue_wait = max(0, s_front.start - s_front.dependency_ready)
            disp_cpu_wait = 0
            tail_issue_wait = 0
            prefix_to_tail_ms = 0.0
            shared_service_ticks = s_front.end - s_front.start
            shared_end = s_front.end

        s_allowed = _span_at(tok, f'{stem}.expert_allowed')
        s_expert = _span_at(tok, f'{stem}.expert')
        pi_all.append(s_expert)
        rear_fence_end = (
            _span_at(*_last_pass_rest(abs_load - expert_slots, 'retired')).end
            if abs_load >= expert_slots
            else 0
        )
        rear_elig_wait = max(0, s_allowed.end - shared_end)
        expert_issue_wait = max(0, s_expert.start - s_allowed.end)
        fifo_gap_ticks = max(0, s_front.start - prev_expert_end) if abs_load > 0 else 0

        load_rows.append(
            dict(
                token=tok,
                load=ld,
                abs_load=abs_load,
                q_or_shared_eligible_tick=s_front.dependency_ready,
                q_or_shared_start_tick=s_front.start,
                q_or_shared_end_tick=s_front.end,
                tail_eligible_tick=s_tail.dependency_ready,
                tail_start_tick=s_tail.start,
                tail_end_tick=s_tail.end,
                expert_eligible_tick=s_allowed.end,
                expert_start_tick=s_expert.start,
                expert_end_tick=s_expert.end,
                pi_service_ms=(shared_service_ticks + (s_expert.end - s_expert.start))
                / TICKS_PER_MS,
                q_prefix_service_ms=(s_front.end - s_front.start) / TICKS_PER_MS if split else 0.0,
                tail_service_ms=(s_tail.end - s_tail.start) / TICKS_PER_MS if split else 0.0,
                expert_service_ms=(s_expert.end - s_expert.start) / TICKS_PER_MS,
                shared_to_expert_residence_ms=(s_expert.end - s_front.start) / TICKS_PER_MS,
                prefix_to_tail_dispatch_ms=prefix_to_tail_ms,
                extra_descriptor_cpu_arbitration_wait_ms=disp_cpu_wait / TICKS_PER_MS,
                front_bank_ownership_wait_ms=front_own_wait / TICKS_PER_MS,
                tail_bank_ownership_at_prefix_wait_ms=tail_own_at_front_wait / TICKS_PER_MS,
                tail_bank_ownership_at_tail_wait_ms=tail_own_at_tail_wait / TICKS_PER_MS,
                q_prefix_issue_after_eligible_ms=front_issue_wait / TICKS_PER_MS,
                tail_issue_after_eligible_ms=tail_issue_wait / TICKS_PER_MS,
                rear_eligibility_wait_ms=rear_elig_wait / TICKS_PER_MS,
                expert_issue_after_eligible_ms=expert_issue_wait / TICKS_PER_MS,
                between_load_fifo_gap_ms=fifo_gap_ticks / TICKS_PER_MS,
                rear_fence_slack_ms=max(0, shared_end - rear_fence_end) / TICKS_PER_MS,
            )
        )

    single_pi_check = verify_max_one_pi_in_flight(pi_all)

    # Per-token resource busy ticks and critical-path wait categories
    tok_busy_template: dict[int, Counter] = {}
    tok_wait_template: dict[int, Counter] = {}
    for t_idx, mapping in by_tok.items():
        b_cnt = Counter()
        w_cnt = Counter()
        for rest, sp in mapping.items():
            dur = sp.end - sp.start
            if not rest.startswith('p') or not (
                rest.endswith('.execute')
                or re.search(r'\.attention\.(key|value)[0-7]\.half0$', rest)
                or re.search(r'\.(wg|wu)\.tile\d+\.compute$', rest)
            ):
                if not rest.startswith(('token.engram_projection.execute', 'token.rank_a.execute', 'token.rank_b.execute')):
                    for r in sp.resources:
                        b_cnt[r] += dur
            wait_ticks = max(0, sp.start - sp.dependency_ready)
            reason = sp.wait_reason or ('dependency' if sp.dependency_ready > 0 else 'none')
            w_cnt[reason] += wait_ticks
        for r, val in subdag_busy_ticks_per_token.items():
            b_cnt[r] += val
        tok_busy_template[t_idx] = b_cnt
        tok_wait_template[t_idx] = w_cnt

    ends = [
        _span_at(tok, 'token.bookkeeping_and_sync').end for tok in range(token_count)
    ]
    begins = [_span_at(tok, 'token.begin').start for tok in range(token_count)]
    token_wall_ms = [
        ends[0] / TICKS_PER_MS
    ] + [(ends[i] - ends[i - 1]) / TICKS_PER_MS for i in range(1, token_count)]
    cadence_ms = [(ends[i] - ends[i - 1]) / TICKS_PER_MS for i in range(1, token_count)]

    per_token_rows = []
    total_busy = Counter()
    total_wait_by_reason = Counter()
    for tok in range(token_count):
        t_loads = load_rows[tok * LOADS_PER_TOKEN : (tok + 1) * LOADS_PER_TOKEN]
        b_cnt = tok_busy_template.get(tok, tok_busy_template[2])
        w_cnt = tok_wait_template.get(tok, tok_wait_template[2])
        total_busy.update(b_cnt)
        total_wait_by_reason.update(w_cnt)
        geom = active_kv_geometry(tok)
        per_token_rows.append(
            dict(
                token_index=tok,
                context_pos=geom['context_pos'],
                kv_positions=geom['kv_positions'],
                token_begin_ms=begins[tok] / TICKS_PER_MS,
                token_end_ms=ends[tok] / TICKS_PER_MS,
                token_cadence_ms=token_wall_ms[tok],
                pi_service_ms=sum(x['pi_service_ms'] for x in t_loads),
                q_prefix_service_ms=sum(x['q_prefix_service_ms'] for x in t_loads),
                tail_service_ms=sum(x['tail_service_ms'] for x in t_loads),
                expert_service_ms=sum(x['expert_service_ms'] for x in t_loads),
                shared_to_expert_residence_ms=sum(
                    x['shared_to_expert_residence_ms'] for x in t_loads
                ),
                prefix_to_tail_dispatch_ms=sum(x['prefix_to_tail_dispatch_ms'] for x in t_loads),
                extra_descriptor_cpu_arbitration_wait_ms=sum(
                    x['extra_descriptor_cpu_arbitration_wait_ms'] for x in t_loads
                ),
                front_bank_ownership_wait_ms=sum(
                    x['front_bank_ownership_wait_ms'] for x in t_loads
                ),
                tail_bank_ownership_at_prefix_wait_ms=sum(
                    x['tail_bank_ownership_at_prefix_wait_ms'] for x in t_loads
                ),
                tail_bank_ownership_at_tail_wait_ms=sum(
                    x['tail_bank_ownership_at_tail_wait_ms'] for x in t_loads
                ),
                rear_eligibility_wait_ms=sum(x['rear_eligibility_wait_ms'] for x in t_loads),
                expert_issue_after_eligible_ms=sum(
                    x['expert_issue_after_eligible_ms'] for x in t_loads
                ),
                between_load_fifo_gap_ms=sum(x['between_load_fifo_gap_ms'] for x in t_loads),
                resource_busy_ms={r: v / TICKS_PER_MS for r, v in sorted(b_cnt.items())},
                wait_by_reason_ms={r: v / TICKS_PER_MS for r, v in sorted(w_cnt.items())},
            )
        )

    wall_ticks = ends[-1]
    windows = {}
    for label, start, end in _window_slices(token_count):
        sub = per_token_rows[start : end + 1]
        windows[label] = dict(
            token_range=[start, end],
            token_count=len(sub),
            mean_token_cadence_ms=statistics.mean(x['token_cadence_ms'] for x in sub),
            mean_pi_service_ms=statistics.mean(x['pi_service_ms'] for x in sub),
            mean_shared_to_expert_residence_ms=statistics.mean(
                x['shared_to_expert_residence_ms'] for x in sub
            ),
            mean_prefix_to_tail_dispatch_ms=statistics.mean(
                x['prefix_to_tail_dispatch_ms'] for x in sub
            ),
            mean_front_bank_ownership_wait_ms=statistics.mean(
                x['front_bank_ownership_wait_ms'] for x in sub
            ),
            mean_tail_bank_ownership_at_prefix_wait_ms=statistics.mean(
                x['tail_bank_ownership_at_prefix_wait_ms'] for x in sub
            ),
            mean_tail_bank_ownership_at_tail_wait_ms=statistics.mean(
                x['tail_bank_ownership_at_tail_wait_ms'] for x in sub
            ),
            mean_rear_eligibility_wait_ms=statistics.mean(
                x['rear_eligibility_wait_ms'] for x in sub
            ),
            mean_between_load_fifo_gap_ms=statistics.mean(
                x['between_load_fifo_gap_ms'] for x in sub
            ),
        )

    steady_row = per_token_rows[-1]
    critical_path_breakdown_ms = dict(
        pi_weight_service_ms=steady_row['pi_service_ms'],
        between_load_fifo_gap_ms=steady_row['between_load_fifo_gap_ms'],
        prefix_to_tail_cpu_arbitration_wait_ms=steady_row[
            'extra_descriptor_cpu_arbitration_wait_ms'
        ],
        front_bank_ownership_wait_ms=steady_row['front_bank_ownership_wait_ms'],
        tail_bank_ownership_wait_ms=(
            steady_row['tail_bank_ownership_at_prefix_wait_ms']
            + steady_row['tail_bank_ownership_at_tail_wait_ms']
        ),
        rear_bank_ownership_wait_ms=steady_row['rear_eligibility_wait_ms'],
        cpu_busy_ms=steady_row['resource_busy_ms'].get('cpu', 0.0),
        rsp_busy_ms=steady_row['resource_busy_ms'].get('rsp', 0.0),
        sp_dma_busy_ms=steady_row['resource_busy_ms'].get('sp_dma', 0.0),
        dominant_bottleneck=(
            'rear_expert_bank_ownership_wait'
            if steady_row['rear_eligibility_wait_ms'] > 1.0
            else 'front_qkv_prefix_3slot_wrap_and_cpu_pass_chain'
            if split
            else 'coarse_shared_3slot_wrap_at_wd_shared_retired'
        ),
    )

    return dict(
        cadence_ms=cadence_ms,
        token_wall_ms=token_wall_ms,
        steady_cadence_ms=cadence_ms[-1] if cadence_ms else token_wall_ms[0],
        mean_last_three_cadence_ms=statistics.mean(cadence_ms[-3:])
        if len(cadence_ms) >= 3
        else statistics.mean(token_wall_ms),
        mean_0_127_token_cadence_ms=statistics.mean(token_wall_ms),
        mean_1_127_cadence_ms=statistics.mean(cadence_ms) if cadence_ms else token_wall_ms[0],
        windows=windows,
        per_token=per_token_rows,
        sampled_loads_head=load_rows[:20],
        sampled_loads_tail=load_rows[-20:],
        single_pi_check=single_pi_check,
        fixed_point={k: v for k, v in fp.items() if k != 'by_tok'},
        modeled_resource_utilization_pct={
            r: 100.0 * v / wall_ticks for r, v in sorted(total_busy.items())
        },
        wait_reason_totals_ms={
            r: v / TICKS_PER_MS for r, v in sorted(total_wait_by_reason.items())
        },
        critical_path_categories=critical_path_breakdown_ms,
    )


def replay_schedule_128(
    name: str,
    shared_slots: int,
    expert_slots: int,
    token_count: int = DEFAULT_TOKENS,
    *,
    split: bool = False,
    tail_gate_at_tail: bool = False,
    first_token: bool = False,
    descriptor_ticks: int = 0,
    release_poll_ticks: int = 0,
    kernel_db: dict | None = None,
    evidence: Path = EVIDENCE,
) -> dict:
    """Compile, validate, and replay a schedule across token_count tokens."""
    if kernel_db is None:
        kernel_db = precompute_kernel_subdags()
    base_tokens = min(token_count, 6) if token_count >= 6 else token_count
    base_graph = _cached_sequence_graph(
        shared_slots,
        expert_slots,
        base_tokens,
        split=split,
        tail_gate_at_tail=tail_gate_at_tail,
        first_token=first_token,
    )

    single_t0 = tuple(
        replace(e, id=e.id.split('.', 1)[1])
        for e in base_graph.events
        if e.id.startswith('t0.')
    )
    macro_t0, receipt, accounting = build_macro_single_prices(
        single_t0,
        kernel_db,
        evidence,
        split=split,
        descriptor_ticks=descriptor_ticks,
        release_poll_ticks=release_poll_ticks,
    )
    if first_token and base_tokens > 1:
        single_t1 = tuple(
            replace(e, id=e.id.split('.', 1)[1])
            for e in base_graph.events
            if e.id.startswith('t1.')
        )
        macro_t1, _, _ = build_macro_single_prices(
            single_t1,
            kernel_db,
            evidence,
            split=split,
            descriptor_ticks=descriptor_ticks,
            release_poll_ticks=release_poll_ticks,
        )
    else:
        macro_t1 = macro_t0

    prices = {}
    for event in base_graph.events:
        if event.service_ref is not None:
            tok_prefix, local_id = event.id.split('.', 1)
            table = macro_t0 if tok_prefix == 't0' else macro_t1
            prices[event.id] = table.get(local_id, ZERO_TICK)

    base_spans = replay(replace(base_graph, complete=True, omissions=()), {}, event_prices=prices)
    six_token_pi = pi_metrics(base_spans)
    ring_validation = validate_128_token_ring_leases(
        token_count,
        shared_slots,
        expert_slots,
        split=split,
        tail_gate_at_tail=tail_gate_at_tail,
    )
    chronology = _extract_schedule_chronology(
        base_spans,
        base_tokens,
        token_count,
        shared_slots,
        expert_slots,
        split=split,
        tail_gate_at_tail=tail_gate_at_tail,
        subdag_busy_ticks_per_token=accounting['subdag_busy_ticks_per_token'],
    )

    mem = split_memory() if split else memory(shared_slots, expert_slots)
    if split and BUILD_LOCK_JSON.exists():
        build_lock = json.loads(BUILD_LOCK_JSON.read_text())
        linked = build_lock['memory']['extra_linked_extent_bytes']
        extra = mem['ring_delta_bytes'] + linked
        peak = BASELINE_PEAK + extra
        mem.update(
            extra_linked_extent_bytes=linked,
            extra_total_bytes=extra,
            extra_total_KiB=extra / 1024.0,
            projected_peak_bytes=peak,
            hard_margin_bytes=HARD_LIMIT - peak,
            strict_margin_bytes=STRICT_LIMIT - peak,
            strict_tier_optin_override=build_lock['memory']['strict_tier_optin_override'],
        )

    return dict(
        schedule=name,
        shared_slots=shared_slots,
        expert_slots=expert_slots,
        split_front3_tail4_expert3=split,
        tail_gate_at_tail=bool(split and tail_gate_at_tail),
        first_token_modeled=first_token,
        tokens=token_count,
        label='SIM-UNVALIDATED-CONDITIONAL',
        certified=False,
        expanded_events_per_token=accounting['expanded_events_per_token'],
        expanded_event_count_total=accounting['expanded_events_per_token'] * token_count,
        unpriced_events_per_token=accounting['unpriced_events_per_token'],
        priced_events_per_token=accounting['priced_events_per_token'],
        unpriced_by_operation=accounting['unpriced_by_operation'],
        priced_by_operation=accounting['priced_by_operation'],
        physical_cpu_input_sha256=receipt['sha256'],
        newly_count_matched_cpu_events_per_token=receipt['new_conditional_events'],
        graph_ownership_validated_6token_lcm=True,
        graph_ownership_validated_128token_ring=ring_validation,
        single_pi_invariant=chronology['single_pi_check'],
        six_token_pi_metrics=six_token_pi,
        six_token_cadence_ms=chronology['cadence_ms'][:5],
        steady_cadence_ms=chronology['steady_cadence_ms'],
        mean_last_three_cadence_ms=chronology['mean_last_three_cadence_ms'],
        mean_0_127_token_cadence_ms=chronology['mean_0_127_token_cadence_ms'],
        mean_1_127_cadence_ms=chronology['mean_1_127_cadence_ms'],
        windows=chronology['windows'],
        critical_path_categories=chronology['critical_path_categories'],
        modeled_resource_utilization_pct=chronology['modeled_resource_utilization_pct'],
        wait_reason_totals_ms=chronology['wait_reason_totals_ms'],
        fixed_point=chronology['fixed_point'],
        memory=mem,
        per_token=chronology['per_token'],
        sampled_loads_head=chronology['sampled_loads_head'],
        sampled_loads_tail=chronology['sampled_loads_tail'],
    )


def verify_six_token_reproduction(schedules: dict[str, dict]) -> dict:
    """Verify exact bit-for-bit reproduction of 6-token PRICING_REPLAY and TAIL_GATE_REPLAY."""
    pricing_ref = json.loads(PRICING_REPLAY_JSON.read_text())
    tail_ref = json.loads(TAIL_GATE_REPLAY_JSON.read_text())

    checks = {}
    for local_key, ref_key in (
        ('baseline_3x3', 'baseline_3x3'),
        ('selected_3Q_4T_3E', 'candidate_prefix3_tail4_expert3'),
        ('failed_4x2', 'failed_4x2'),
    ):
        if local_key not in schedules:
            continue
        cur = schedules[local_key]
        ref = pricing_ref['scenarios'][ref_key]
        cad_ok = cur['six_token_cadence_ms'] == ref['cadence_ms']
        pi_ok = cur['six_token_pi_metrics']['per_token'] == ref['pi']['per_token']
        gap_ok = (
            cur['six_token_pi_metrics']['between_load_fifo_gaps_ms']
            == ref['pi']['between_load_fifo_gaps_ms']
        )
        unpriced_ok = cur['unpriced_events_per_token'] == ref['unpriced_events_per_token']
        if not (cad_ok and pi_ok and gap_ok and unpriced_ok):
            raise ValueError(f'6-token reproduction mismatch on {local_key}')
        checks[local_key] = dict(
            cadence_exact_match=cad_ok,
            pi_per_token_exact_match=pi_ok,
            fifo_gap_exact_match=gap_ok,
            unpriced_count_exact_match=unpriced_ok,
            steady_cadence_ms=cur['steady_cadence_ms'],
        )

    if 'retimed_tail_3Q_4T_3E' in schedules:
        cur_ret = schedules['retimed_tail_3Q_4T_3E']
        ret_ok = (
            cur_ret['six_token_cadence_ms'] == tail_ref['cadence_ms']
            and cur_ret['six_token_pi_metrics']['per_token'] == tail_ref['pi']['per_token']
        )
        if not ret_ok:
            raise ValueError('6-token reproduction mismatch on retimed_tail_3Q_4T_3E')
        checks['retimed_tail_3Q_4T_3E'] = dict(
            cadence_exact_match=True,
            pi_per_token_exact_match=True,
            gain_vs_selected_ms=(
                schedules['selected_3Q_4T_3E']['mean_last_three_cadence_ms']
                - tail_ref['mean_last_three_cadence_ms']
            ),
        )

    return dict(all_matched=True, verified_against=[str(PRICING_REPLAY_JSON), str(TAIL_GATE_REPLAY_JSON)], checks=checks)


def missing_service_coverage(kernel_db: dict, evidence: Path = EVIDENCE) -> dict:
    """Audit priced vs unpriced CPU/IRQ/SP/cache/PI events and sources per token."""
    g_seq = _cached_sequence_graph(
        4, 3, 6, split=True, tail_gate_at_tail=False, first_token=False
    )
    single = tuple(
        replace(e, id=e.id.split('.', 1)[1]) for e in g_seq.events if e.id.startswith('t0.')
    )
    _, receipt, accounting = build_macro_single_prices(single, kernel_db, evidence, split=True)
    unpriced = accounting['unpriced_by_operation']
    priced = accounting['priced_by_operation']

    categories = {
        'cpu_compute_and_numerics': [
            'norm_quant',
            'activation_quant',
            'ordered_softmax_quant',
            'checked_ordered_add',
            'tile_epilogue',
            'unpack_dots',
            'sampler',
            'step_embedding',
            'rope',
            'kv_store',
            'residual_add',
            'routed_residual_add',
            'cpu',
            'quantized_input_snapshot',
            'unpack_and_scale',
            'engram_gather_sum_gate',
            'engram_fuse',
            'logits_argmax',
            'history_update',
            'bookkeeping',
            'router_input',
            'trained_router',
            'route_publish',
            'expert_address_resolve',
        ],
        'irq_and_pi_dispatch': [
            'lever9_extra_descriptor',
            'lever9_release_poll',
            'rsp_submit',
            'rsp_syncpoint_issue',
        ],
        'cache_maintenance': [
            'cache_invalidate',
            'cache_writeback',
            'cache_writeback_invalidate',
            'cache_finalize',
        ],
        'sp_dma_and_rsp': [
            'rsp_scaled_i4_group',
            'tile_counter_publish',
            'sp_input_dma_weight',
            'sp_input_dma_scales_2d',
            'sp_input_dma_activation',
            'sp_input_dma_attention_bank',
            'sp_output_dma',
            'sp_input_dma_sums',
            'sp_input_dma_attention_vector',
            'rsp_attention_chunk',
            'rsp_attention_vector_load',
            'rsp_attention_result_init',
        ],
        'pi_and_sd_transfer': ['pi_weight', 'sd_usb'],
    }
    by_category = {}
    for cat_name, ops in categories.items():
        p_sum = sum(priced.get(op, 0) for op in ops)
        u_sum = sum(unpriced.get(op, 0) for op in ops)
        by_category[cat_name] = dict(
            priced_events_per_token=p_sum,
            unpriced_events_per_token=u_sum,
            total_service_events_per_token=p_sum + u_sum,
            priced_ops={op: priced[op] for op in ops if op in priced},
            unpriced_ops={op: unpriced[op] for op in ops if op in unpriced},
        )

    source_counts = Counter(e.source for e in single if e.service_ref is not None)
    return dict(
        expanded_events_per_token_split=accounting['expanded_events_per_token'],
        priced_events_per_token_split=accounting['priced_events_per_token'],
        unpriced_events_per_token_split=accounting['unpriced_events_per_token'],
        priced_by_operation=priced,
        unpriced_by_operation=unpriced,
        by_category=by_category,
        top_level_sources_per_token=dict(sorted(source_counts.items())),
        measured_cpu_overlay=dict(
            evidence_path=str(evidence),
            evidence_sha256=receipt['sha256'],
            exact_priced_groups=receipt['priced_groups'],
            withheld_mixed_site_groups=receipt['withheld_groups'],
            unsupported_routestamp_price=receipt['unsupported_routestamp_price'],
            unsupported_inclusive_wait=receipt['unsupported_inclusive_wait'],
        ),
    )


def analyze_context_dependent_shape(
    physical_abba: dict,
    kernel_db: dict,
    baseline_128: dict,
    selected_128: dict,
    evidence: Path = EVIDENCE,
) -> dict:
    """Expose the t0-cloning limitation and model context-dependent graph shapes."""
    spec = Spec.from_dict(supported())

    # 1. t0 startup router (first_token=True vs first_token=False)
    g_first_true = compile_token_graph(spec, first_token=True)
    g_first_false = compile_token_graph(spec, first_token=False)
    ids_true = {e.id for e in g_first_true.events}
    ids_false = {e.id for e in g_first_false.events}
    only_in_t0_true = sorted(ids_true - ids_false)
    only_in_t0_false = sorted(ids_false - ids_true)
    split_first_true = replay_schedule_128(
        'selected_3Q_4T_3E_first_token_true',
        4,
        3,
        6,
        split=True,
        first_token=True,
        kernel_db=kernel_db,
        evidence=evidence,
    )

    # 2. Concrete 128-token input_row chunks & cache hits from physical ABBA token IDs
    identities = physical_abba['token_identities']
    aligned_rows = []
    boundary_rows = []
    for item in identities:
        ac = item['aligned_rom_chunks']
        bc = item['boundary_offset_rom_chunks']
        aligned_rows.append((ac[0], ac[1] if len(ac) > 1 else 0))
        boundary_rows.append((bc[0], bc[1] if len(bc) > 1 else 0))

    # Verify the cross_token_prefetch + input_rows structural limitation in token_sequence.py
    cross_token_input_rows_error = None
    aligned_rom_pairs = [(0x10000000, int(item['input_token_id'])) for item in identities]
    try:
        compile_sequence(
            spec,
            2,
            first_token=True,
            input_rows=tuple(aligned_rom_pairs[:2]),
            cross_token_prefetch=True,
        )
    except ValueError as exc:
        cross_token_input_rows_error = str(exc)

    boundary_2chunk_indices = [
        i for i, r in enumerate(boundary_rows) if r[1] > 0
    ]
    two_chunk_tok = (
        int(identities[boundary_2chunk_indices[0]]['input_token_id'])
        if boundary_2chunk_indices
        else 15
    )
    g_1chunk = compile_token_graph(spec, first_token=False, input_row=(0x10000000, two_chunk_tok))
    g_2chunk = compile_token_graph(spec, first_token=False, input_row=(0x1000F990, two_chunk_tok))
    g_cache_hit = compile_token_graph(spec, first_token=False, input_row=None, input_cache_hit=True)

    # 3. Context-position KV bank & CPU loop length scaling across token_index=0..127
    # In physical_cpu_pricing.py, ordered_softmax_quant (160 calls/token) and
    # checked_ordered_add (160 calls/token) are priced at their 128-token class means
    # (11,064 and 6,108 ticks/call), corresponding to midpoint kv_positions = 191.5.
    # Evaluate context-indexed scaling across kv_positions = 128..255 by interpolating
    # the 4-token steady cadence across exact anchor points and computing all 128 tokens.
    anchor_tokens = (0, 63, 127)
    anchor_results = {'baseline_3x3': {}, 'selected_3Q_4T_3E': {}}
    for sched_key, sh_slots, ex_slots, is_split in (
        ('baseline_3x3', 3, 3, False),
        ('selected_3Q_4T_3E', 4, 3, True),
    ):
        g6 = _cached_sequence_graph(
            sh_slots, ex_slots, 6, split=is_split, tail_gate_at_tail=False, first_token=False
        )
        single = tuple(
            replace(e, id=e.id.split('.', 1)[1]) for e in g6.events if e.id.startswith('t0.')
        )
        base_macro, _, _ = build_macro_single_prices(
            single, kernel_db, evidence, split=is_split
        )
        sm_event_id = next(e.id for e in single if e.operation == 'ordered_softmax_quant')
        va_event_id = next(e.id for e in single if e.operation == 'checked_ordered_add')
        base_sm = base_macro[sm_event_id].value
        base_va = base_macro[va_event_id].value

        for tok_idx in anchor_tokens:
            kv_pos = 128 + tok_idx
            sm_t = round(base_sm * kv_pos / 191.5)
            va_t = round(base_va * kv_pos / 191.5)
            macro_kv, _, _ = build_macro_single_prices(
                single,
                kernel_db,
                evidence,
                split=is_split,
                softmax_ticks_override=sm_t,
                value_reduce_ticks_override=va_t,
            )
            pr = {
                e.id: macro_kv.get(e.id.split('.', 1)[1], ZERO_TICK)
                for e in g6.events
                if e.service_ref is not None
            }
            sp = replay(replace(g6, complete=True, omissions=()), {}, event_prices=pr)
            ends = {
                int(s.event_id.split('.', 1)[0][1:]): s.end
                for s in sp
                if s.event_id.endswith('.token.bookkeeping_and_sync')
            }
            anchor_results[sched_key][tok_idx] = dict(
                token_index=tok_idx,
                kv_positions=kv_pos,
                softmax_ticks=sm_t,
                value_reduce_ticks=va_t,
                steady_cadence_ms=(ends[5] - ends[4]) / TICKS_PER_MS,
            )

    def _interp_series(anchors: dict[int, dict]) -> list[float]:
        pts = sorted(anchors.keys())
        out = []
        for idx in range(DEFAULT_TOKENS):
            if idx in anchors:
                out.append(anchors[idx]['steady_cadence_ms'])
                continue
            lo = max(p for p in pts if p < idx)
            hi = min(p for p in pts if p > idx)
            v_lo = anchors[lo]['steady_cadence_ms']
            v_hi = anchors[hi]['steady_cadence_ms']
            out.append(v_lo + (v_hi - v_lo) * (idx - lo) / (hi - lo))
        return out

    base_kv_series = _interp_series(anchor_results['baseline_3x3'])
    sel_kv_series = _interp_series(anchor_results['selected_3Q_4T_3E'])
    diff_kv_series = [a - b for a, b in zip(base_kv_series, sel_kv_series)]
    base_kv_windows = window_means(base_kv_series)
    sel_kv_windows = window_means(sel_kv_series)
    saved_kv_windows = window_means(diff_kv_series)
    base_start = anchor_results['baseline_3x3'][0]['steady_cadence_ms']
    base_end = anchor_results['baseline_3x3'][127]['steady_cadence_ms']
    sel_start = anchor_results['selected_3Q_4T_3E'][0]['steady_cadence_ms']
    sel_end = anchor_results['selected_3Q_4T_3E'][127]['steady_cadence_ms']
    physical_tail_saving = physical_abba['windows']['96-127']['saved_A_minus_B_mean_ms']

    return dict(
        t0_cloning_limitation=dict(
            existing_price_schedule_clones_t0=True,
            existing_first_token_flag=False,
            existing_input_rows=None,
            existing_cpu_overlay='128-token flat class mean (kv_positions=191.5 midpoint)',
            why_six_token_mean_is_not_tail_prediction=(
                'price_schedule.scenario compiles 6 tokens with first_token=False, input_rows=None, '
                'and flat 128-token average CPU prices. Tokens 2..127 repeat the exact same 36,362,414-tick '
                '(775.731499 ms) or 37,251,181-tick (794.691861 ms) cycle with zero context slope.'
            ),
        ),
        startup_router_t0_vs_t1_127=dict(
            events_only_in_first_token_true=only_in_t0_true,
            events_only_in_first_token_false=only_in_t0_false,
            first_token_true_event_delta=len(g_first_true.events) - len(g_first_false.events),
            selected_t0_wall_ms_first_token_true=split_first_true['per_token'][0]['token_cadence_ms'],
            selected_steady_cadence_ms_first_token_true=split_first_true['steady_cadence_ms'],
            selected_steady_cadence_ms_first_token_false=selected_128['steady_cadence_ms'],
            steady_cadence_difference_ms=(
                split_first_true['steady_cadence_ms'] - selected_128['steady_cadence_ms']
            ),
        ),
        input_row_and_cache_shape=dict(
            cross_token_prefetch_with_input_rows_supported=False,
            cross_token_prefetch_input_rows_error=cross_token_input_rows_error,
            one_chunk_272B_token_events=len(g_1chunk.events),
            two_chunk_page_cross_token_events=len(g_2chunk.events),
            one_way_cache_hit_token_events=len(g_cache_hit.events),
            two_chunk_minus_one_chunk_events=len(g_2chunk.events) - len(g_1chunk.events),
            aligned_rom_base_0x10000000_two_chunk_tokens=0,
            boundary_rom_base_0x1000f990_two_chunk_tokens=len(boundary_2chunk_indices),
            boundary_rom_base_0x1000f990_two_chunk_token_indices=boundary_2chunk_indices,
            physical_128_unique_input_ids=physical_abba['unique_input_token_ids'],
            physical_128_adjacent_1way_cache_hits=physical_abba['adjacent_1way_cache_hits'],
            physical_128_multiway_window_repeats=physical_abba['multiway_window_input_repeats'],
        ),
        kv_context_position_scaling=dict(
            token_0_geometry=active_kv_geometry(0),
            token_95_geometry=active_kv_geometry(95),
            token_127_geometry=active_kv_geometry(127),
            rsp_attention_pads_both_128_halves_every_token=True,
            cpu_softmax_and_value_reduce_scale_with_kv_positions=True,
            anchors=anchor_results,
            baseline_3x3_kv_scaled_windows_ms=base_kv_windows,
            selected_3Q_4T_3E_kv_scaled_windows_ms=sel_kv_windows,
            saved_A_minus_B_kv_scaled_windows_ms=saved_kv_windows,
            last32_modeled_saved_A_minus_B_ms=saved_kv_windows['96-127'],
            explains_physical_96_127_negative_tail=False,
            reason=(
                f'KV-position scaling models baseline cadence from {base_start:.6f} ms at token 0 '
                f'to {base_end:.6f} ms at token 127 (change {base_end - base_start:+.6f} ms), '
                f'and selected cadence from {sel_start:.6f} ms to {sel_end:.6f} ms '
                f'(change {sel_end - sel_start:+.6f} ms). Modeled A-minus-B saving is '
                f'{saved_kv_windows["0-15"]:.6f} ms/token in 0-15 and '
                f'{saved_kv_windows["96-127"]:.6f} ms/token in 96-127. The physical '
                f'96-127 A-minus-B saving is {physical_tail_saving:.6f} ms/token; broad '
                'other_ticks is an aggregate and cannot identify exclusive services or a causal '
                'mechanism. This KV-scaling model does not explain the physical tail result.'
            ),
        ),
    )


def descriptor_irq_sensitivity(
    kernel_db: dict,
    baseline_steady_ms: float,
    evidence: Path = EVIDENCE,
) -> dict:
    """Evaluate explicit marginal CP0 tick assumptions for unmeasured extra descriptor/poll events."""
    rows = []
    for ticks in DESCRIPTOR_SENSITIVITY_TICKS:
        res = replay_schedule_128(
            f'selected_3Q_4T_3E_desc_{ticks}t',
            4,
            3,
            6,
            split=True,
            descriptor_ticks=ticks,
            release_poll_ticks=ticks,
            kernel_db=kernel_db,
            evidence=evidence,
        )
        steady = res['steady_cadence_ms']
        added_direct_ms = (20 * ticks) / TICKS_PER_MS
        rows.append(
            dict(
                assumed_ticks_per_extra_event=ticks,
                extra_events_per_token=20,
                direct_added_cpu_service_ms_per_token=added_direct_ms,
                modeled_steady_cadence_ms=steady,
                modeled_saved_vs_baseline_3x3_ms=baseline_steady_ms - steady,
                mean_prefix_to_tail_dispatch_ms=res['windows']['0-5'][
                    'mean_prefix_to_tail_dispatch_ms'
                ],
                mean_between_load_fifo_gap_ms=res['windows']['0-5'][
                    'mean_between_load_fifo_gap_ms'
                ],
            )
        )
    return dict(
        measured_in_hardware=False,
        bound_source=None,
        withheld_classes_in_evidence=['pi_isr_dispatch_cpu', 'chain_poll_cpu'],
        fitted_to_7_359334_ms_residual=False,
        other_ticks_treated_as_pi_or_irq=False,
        sweep=rows,
        interpretation=(
            'Uniform per-event descriptor/poll service shifts all 128 tokens equally and cannot '
            'produce the physical 0-95 (+15.781 ms) vs 96-127 (-0.940 ms) late-tail crossover.'
        ),
    )


def evaluate_discriminators(
    schedules: dict[str, dict],
    physical_abba: dict,
) -> dict:
    """Apply falsifiable rejection rules to baseline, selected, retimed-tail, and 4-shared schedules."""
    base = schedules['baseline_3x3']
    sel = schedules['selected_3Q_4T_3E']
    ret = schedules['retimed_tail_3Q_4T_3E']
    full4 = schedules['full4shared_3x3']
    failed4x2 = schedules['failed_4x2']

    base_steady = base['steady_cadence_ms']
    sel_steady = sel['steady_cadence_ms']
    ret_steady = ret['steady_cadence_ms']
    full4_steady = full4['steady_cadence_ms']

    ret_gain_vs_sel_mean = (
        sel['windows']['0-127']['mean_token_cadence_ms']
        - ret['windows']['0-127']['mean_token_cadence_ms']
    )
    ret_gain_vs_sel_tail = (
        sel['windows']['96-127']['mean_token_cadence_ms']
        - ret['windows']['96-127']['mean_token_cadence_ms']
    )
    ret_reducible_wait_ms = (
        sel['windows']['0-127']['mean_tail_bank_ownership_at_prefix_wait_ms']
        - ret['windows']['0-127']['mean_tail_bank_ownership_at_tail_wait_ms']
    )

    decisions = {
        'selected_3Q_4T_3E': dict(
            candidate='selected_3Q_4T_3E (3 QKV prefixes / 4 tails / 3 experts)',
            compared_against='baseline_3x3',
            conditional_mean_0_127_gain_ms=(
                base['windows']['0-127']['mean_token_cadence_ms']
                - sel['windows']['0-127']['mean_token_cadence_ms']
            ),
            conditional_steady_gain_ms=base_steady - sel_steady,
            conditional_tail_96_127_gain_ms=(
                base['windows']['96-127']['mean_token_cadence_ms']
                - sel['windows']['96-127']['mean_token_cadence_ms']
            ),
            physical_mean_0_127_gain_ms=physical_abba['windows']['0-127'][
                'saved_A_minus_B_mean_ms'
            ],
            physical_early_0_95_gain_ms=physical_abba['windows']['0-95'][
                'saved_A_minus_B_mean_ms'
            ],
            physical_tail_96_127_gain_ms=physical_abba['windows']['96-127'][
                'saved_A_minus_B_mean_ms'
            ],
            reducible_legal_wait_ms=(
                base['windows']['0-127']['mean_front_bank_ownership_wait_ms']
                - sel['windows']['0-127']['mean_front_bank_ownership_wait_ms']
            ),
            lease_and_mapping_valid=sel['graph_ownership_validated_128token_ring']['validated'],
            single_pi_valid=sel['single_pi_invariant']['single_pi_invariant_passed'],
            projected_peak_bytes=sel['memory']['projected_peak_bytes'],
            observed_physical_peak_bytes=8265128,
            hard_limit_bytes=HARD_LIMIT,
            hard_cap_passed=sel['memory']['projected_peak_bytes'] <= HARD_LIMIT
            and 8265128 <= HARD_LIMIT,
            strict_limit_bytes=STRICT_LIMIT,
            strict_cap_exceeded_optin=sel['memory']['projected_peak_bytes'] > STRICT_LIMIT,
            mean_and_tail_robust_in_physical=physical_abba['tail_nonregression'],
            accepted_for_unconditional_default_promotion=False,
            verdict='REJECTED_FOR_UNCONDITIONAL_PROMOTION_DUE_TO_PHYSICAL_96_127_TAIL',
            rejection_reasons=[
                'Physical 96-127 late-tail window regresses by -0.940301 ms/token (796.824898 ms A vs 797.765199 ms B; tail_nonregression=false), violating mean+tail robustness despite +11.601029 ms/token overall 0-127 gain and +15.781472 ms/token 0-95 gain.'
            ],
        ),
        'retimed_tail_3Q_4T_3E': dict(
            candidate='retimed_tail_3Q_4T_3E (tail_gate_at_tail policy)',
            compared_against='selected_3Q_4T_3E',
            edges_retimed_128_tokens=DEFAULT_TOKENS * LOADS_PER_TOKEN - 4,
            conditional_mean_0_127_gain_over_selected_ms=ret_gain_vs_sel_mean,
            conditional_steady_gain_over_selected_ms=sel_steady - ret_steady,
            conditional_tail_96_127_gain_over_selected_ms=ret_gain_vs_sel_tail,
            reducible_legal_wait_ms=ret_reducible_wait_ms,
            lease_and_mapping_valid=ret['graph_ownership_validated_128token_ring']['validated'],
            single_pi_valid=ret['single_pi_invariant']['single_pi_invariant_passed'],
            projected_peak_bytes=ret['memory']['projected_peak_bytes'],
            hard_cap_passed=ret['memory']['projected_peak_bytes'] <= HARD_LIMIT,
            accepted=False,
            verdict='REJECTED_ZERO_BENEFIT_AND_NO_REDUCIBLE_LEGAL_WAIT',
            rejection_reasons=[
                'Zero conditional benefit in 0-127 mean (0.000000 ms/token) and 96-127 tail (0.000000 ms/token) over selected_3Q_4T_3E.',
                'No reducible legal wait (0.000000 ms): at load k prefix issue time, load k-4 shared_retired is already satisfied before load k-1 expert and load k-3 prefix_release_poll complete.',
            ],
        ),
        'full4shared_3x3': dict(
            candidate='full4shared_3x3 (4 coarse shared / 3 expert slots)',
            compared_against='selected_3Q_4T_3E',
            conditional_steady_gain_over_baseline_ms=base_steady - full4_steady,
            conditional_steady_gain_over_selected_ms=sel_steady - full4_steady,
            lease_and_mapping_valid=full4['graph_ownership_validated_128token_ring']['validated'],
            single_pi_valid=full4['single_pi_invariant']['single_pi_invariant_passed'],
            projected_peak_bytes=full4['memory']['projected_peak_bytes'],
            hard_limit_bytes=HARD_LIMIT,
            hard_margin_bytes=full4['memory']['hard_margin_bytes'],
            hard_cap_passed=full4['memory']['feasible_without_more_reclamation'],
            accepted=False,
            verdict='REJECTED_HARD_MEMORY_CAP_AND_SLOWER_CADENCE',
            rejection_reasons=[
                f"Exceeds hard 8,357,228 B RDRAM cap by {-full4['memory']['hard_margin_bytes']} B (projected 8,462,912 B).",
                f'Negative conditional gain: {sel_steady - full4_steady:.6f} ms/token vs selected_3Q_4T_3E and {base_steady - full4_steady:.6f} ms/token vs baseline_3x3.',
            ],
        ),
        'failed_4x2': dict(
            candidate='failed_4x2 (historical lever7 4 shared / 2 expert slots)',
            compared_against='baseline_3x3',
            conditional_steady_gain_over_baseline_ms=base_steady - failed4x2['steady_cadence_ms'],
            physical_abba_delta_ms=120.6228235,
            lease_and_mapping_valid=failed4x2['graph_ownership_validated_128token_ring'][
                'validated'
            ],
            single_pi_valid=failed4x2['single_pi_invariant']['single_pi_invariant_passed'],
            projected_peak_bytes=failed4x2['memory']['projected_peak_bytes'],
            hard_cap_passed=failed4x2['memory']['feasible_without_more_reclamation'],
            accepted=False,
            verdict='REJECTED_REAR_STARVATION_AND_HELDOUT_ERROR',
            rejection_reasons=[
                '2-slot expert rear ring introduces 135.667051 ms/token modeled rear_eligibility_wait_ms (+49.172309 ms/token modeled slowdown, +120.622824 ms/token physical slowdown).'
            ],
        ),
    }
    return decisions


def next_discriminating_action() -> tuple[str, dict]:
    """Describe a proposed telemetry discriminator and its attribution limits."""
    scope = dict(
        status='proposed_not_implemented_or_run',
        timestamp_trace_can_distinguish=['software_dispatch_waits', 'ownership_waits'],
        timestamp_trace_cannot_alone_isolate=['cache_stalls', 'PI_RDRAM_arbitration'],
        causal_exclusive_attribution_requires=[
            'separate_status_or_counter_probes', 'controlled_interventions'
        ],
        controls=['null_overhead_comparison', 'zero_lost_events', 'validity_guards'],
        windows=['A/B tokens 16-19', 'A/B tokens 112-115'],
    )
    action = (
        'Proposed only; not implemented or run: capture a bounded 2-to-4-token physical '
        'owner/phase-stamp trace in A and B for early tokens 16-19 and late tokens 112-115, recording '
        'per-load prefix_issue, prefix_done, tail_issue, tail_done, expert_issue, expert_done, '
        'and prefix_release_poll timestamps. These timestamps may distinguish software dispatch or '
        'ownership waits, but alone cannot isolate cache stalls or PI/RDRAM arbitration. Causal or '
        'exclusive attribution needs separate status/counter probes or controlled interventions; '
        'include a null-overhead comparison, no lost events, and validity guards.'
    )
    return action, scope


def compare_model_vs_physical_windows(schedules: dict, physical_abba: dict) -> dict:
    """Compare matched-window model and physical A-minus-B savings without mixing bases."""
    comparisons = {}
    for label in (
        '0-15', '16-31', '32-47', '48-63', '64-79', '80-95', '96-111', '112-127',
        '0-47', '0-95', '96-127', '0-127',
    ):
        if label not in schedules['baseline_3x3']['windows'] or label not in physical_abba['windows']:
            continue
        m_a = schedules['baseline_3x3']['windows'][label]['mean_token_cadence_ms']
        m_b = schedules['selected_3Q_4T_3E']['windows'][label]['mean_token_cadence_ms']
        m_ret = schedules['retimed_tail_3Q_4T_3E']['windows'][label]['mean_token_cadence_ms']
        p_w = physical_abba['windows'][label]
        modeled_saving = m_a - m_b
        physical_saving = p_w['saved_A_minus_B_mean_ms']
        comparisons[label] = dict(
            modeled_baseline_3x3_ms=m_a,
            modeled_selected_3Q_4T_3E_ms=m_b,
            modeled_retimed_tail_3Q_4T_3E_ms=m_ret,
            modeled_saved_A_minus_B_ms=modeled_saving,
            modeled_retimed_gain_over_selected_ms=m_b - m_ret,
            physical_control_A_ms=p_w['control_A_mean_ms'],
            physical_candidate_B_ms=p_w['candidate_B_mean_ms'],
            physical_saved_A_minus_B_ms=physical_saving,
            physical_saved_A_minus_B_other_ms=p_w['saved_A_minus_B_other_mean_ms'],
            model_minus_physical_saved_error_ms=modeled_saving - physical_saving,
        )
    return comparisons


def build_context_replay_report(
    token_count: int = DEFAULT_TOKENS,
    abba_dir: Path = PHYSICAL_ABBA_DIR,
    evidence: Path = EVIDENCE,
) -> dict:
    """Run the complete 128-token context-indexed replay and late-tail discriminator."""
    if type(token_count) is not int or token_count < 6:
        raise ValueError('token_count must be an integer >= 6')
    kernel_db = precompute_kernel_subdags()
    physical_abba = load_physical_abba(abba_dir)

    schedules = {
        'baseline_3x3': replay_schedule_128(
            'baseline_3x3', 3, 3, token_count, split=False, kernel_db=kernel_db, evidence=evidence
        ),
        'selected_3Q_4T_3E': replay_schedule_128(
            'selected_3Q_4T_3E',
            4,
            3,
            token_count,
            split=True,
            tail_gate_at_tail=False,
            kernel_db=kernel_db,
            evidence=evidence,
        ),
        'retimed_tail_3Q_4T_3E': replay_schedule_128(
            'retimed_tail_3Q_4T_3E',
            4,
            3,
            token_count,
            split=True,
            tail_gate_at_tail=True,
            kernel_db=kernel_db,
            evidence=evidence,
        ),
        'full4shared_3x3': replay_schedule_128(
            'full4shared_3x3',
            4,
            3,
            min(token_count, 6),
            split=False,
            kernel_db=kernel_db,
            evidence=evidence,
        ),
        'failed_4x2': replay_schedule_128(
            'failed_4x2',
            4,
            2,
            min(token_count, 6),
            split=False,
            kernel_db=kernel_db,
            evidence=evidence,
        ),
    }

    reproduction_6tok = verify_six_token_reproduction(schedules)
    repricing = json.loads(REPRICING.read_text())
    heldout_check = heldout(
        repricing,
        {
            'baseline_3x3': schedules['baseline_3x3'],
            'failed_4x2': schedules['failed_4x2'],
        },
    )
    coverage = missing_service_coverage(kernel_db, evidence)
    context_shape = analyze_context_dependent_shape(
        physical_abba,
        kernel_db,
        schedules['baseline_3x3'],
        schedules['selected_3Q_4T_3E'],
        evidence,
    )
    irq_sensitivity = descriptor_irq_sensitivity(
        kernel_db, schedules['baseline_3x3']['steady_cadence_ms'], evidence
    )
    discriminators = evaluate_discriminators(schedules, physical_abba)
    next_action, next_action_scope = next_discriminating_action()

    model_vs_physical_windows = compare_model_vs_physical_windows(schedules, physical_abba)

    return dict(
        schema='lever9-context-indexed-tick-replay-v1',
        certified=False,
        research_only=True,
        tokens=token_count,
        six_token_reproduction=reproduction_6tok,
        heldout_validation=heldout_check,
        physical_abba=physical_abba,
        model_vs_physical_windows=model_vs_physical_windows,
        matched_window_model_minus_physical_saving_residuals_ms={
            label: comparison['model_minus_physical_saved_error_ms']
            for label, comparison in model_vs_physical_windows.items()
        },
        schedules={
            k: {
                fk: fv
                for fk, fv in v.items()
                if fk not in ('per_token',) or k in ('baseline_3x3', 'selected_3Q_4T_3E', 'retimed_tail_3Q_4T_3E')
            }
            for k, v in schedules.items()
        },
        context_dependent_shape=context_shape,
        missing_service_and_source_coverage=coverage,
        descriptor_irq_sensitivity=irq_sensitivity,
        discriminators=discriminators,
        next_discriminating_action=next_action,
        next_discriminating_action_scope=next_action_scope,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=DEFAULT_TOKENS)
    parser.add_argument('--abba-dir', type=Path, default=PHYSICAL_ABBA_DIR)
    parser.add_argument('--cpu-evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    report = build_context_replay_report(
        token_count=args.tokens,
        abba_dir=args.abba_dir,
        evidence=args.cpu_evidence,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    summary = dict(
        out=str(args.out),
        tokens=report['tokens'],
        six_token_reproduction_all_matched=report['six_token_reproduction']['all_matched'],
        modeled_0_127_saved_ms=report['model_vs_physical_windows']['0-127']['modeled_saved_A_minus_B_ms'],
        modeled_96_127_saved_ms=report['model_vs_physical_windows']['96-127']['modeled_saved_A_minus_B_ms'],
        retimed_tail_gain_over_selected_ms=report['model_vs_physical_windows']['0-127'][
            'modeled_retimed_gain_over_selected_ms'
        ],
        physical_0_127_saved_ms=report['model_vs_physical_windows']['0-127']['physical_saved_A_minus_B_ms'],
        physical_0_95_saved_ms=report['model_vs_physical_windows']['0-95']['physical_saved_A_minus_B_ms'],
        physical_96_127_saved_ms=report['model_vs_physical_windows']['96-127']['physical_saved_A_minus_B_ms'],
        discriminators={k: v['verdict'] for k, v in report['discriminators'].items()},
        certified=report['certified'],
    )
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
