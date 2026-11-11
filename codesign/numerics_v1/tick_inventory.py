"""Project the partial steady-state Tick DAG into auditable numerics groups.

Event counts describe the model, not instruction counts; prices are conditional
service predictions and cannot be added into an overlapped token wall time.
"""
from collections import defaultdict
from dataclasses import asdict

from codesign.tick_e2e.g3_recipe import compile_g3_reference
from codesign.tick_e2e.service_catalog import price_graph

# Only classify a format/location where the cited source makes that boundary
# explicit; the CPU/RSP aggregate resource alone does not select SU vs VU or
# FPU vs integer. Values are per modeled event, not primitive operation types.
FACTS = {
    'q6_to_float': ('VR4300 FPU and integer', 's32 Q6 -> f32', 'CPU buffers; cache state unknown'),
    'tile_epilogue': ('VR4300 FPU and integer', 's32 Q6 -> f32', 'RDRAM raw buffer; cache state after invalidate not modeled'),
    'ordered_softmax_quant': ('VR4300 FPU and integer', 'f32 -> s16', 'CPU weights buffer; cache state unknown'),
    'sampler': ('VR4300 integer', 's32 logits, s64 ranking', 'CPU logits and seen bitmap; cache state unknown'),
    'sp_output_dma': ('SP DMA', 's32 Q6', 'DMEM -> RDRAM'),
    'pi_weight': ('PI DMA', 'packed weights; exact format varies', 'cart SDRAM -> RDRAM'),
    'cache_invalidate': ('VR4300 cache management', 'not applicable', 'CPU cache / RDRAM'),
    'cache_writeback': ('VR4300 cache management', 'not applicable', 'CPU cache -> RDRAM'),
    'cache_writeback_invalidate': ('VR4300 cache management', 'not applicable', 'CPU cache / RDRAM'),
    'rsp_submit': ('VR4300 integer', 'command words', 'command queue; cache state unknown'),
    'rsp_syncpoint_issue': ('VR4300 integer', 'synchronization', 'command queue; cache state unknown'),
    'rsp_syncpoint_wait': ('UNKNOWN', 'synchronization', 'syncpoint; cache state unknown'),
    'checked_ordered_add': ('VR4300 integer', 's32 + s32 via s64 -> s32', 'CPU dot buffers; cache state unknown'),
    'unpack_dots': ('VR4300 integer', 'planar u16 halves -> s32', 'CPU raw and dot buffers; cache state unknown'),
    'unpack_and_scale': ('VR4300 FPU and integer', 'planar u16 halves -> s32 Q6 -> f32', 'CPU raw and dot buffers; cache state unknown'),
    'activation_quant': ('VR4300 FPU and integer', 'f32 -> s16 codes, s32 sums', 'CPU activation buffers; cache state unknown'),
    'norm_quant': ('VR4300 FPU and integer', 'f32 -> s16 codes, s32 sums', 'CPU activation buffers; cache state unknown'),
    'logits_conversion': ('VR4300 FPU and integer', 's32 Q6 -> f32; s32 argmax', 'CPU logits buffer; cache state unknown'),
    'trained_router': ('VR4300 FPU and integer', 'f32 logits and gate; u8 route ids', 'CPU router assets, scratch and outputs; cache state unknown'),
    'counter_init_issue': ('VR4300 integer', 'command words', 'command queue; cache state unknown'),
    'counter_init_complete': ('RSP (SU/VU unresolved)', 'counter', 'DMEM saved state'),
    'tile_counter_publish': ('RSP (SU/VU unresolved)', 'counter', 'DMEM saved state'),
    'sampler_history': ('VR4300 integer', 'u8 bitset', 'CPU history bitmap; cache state unknown'),
}


FORMAT_SOURCES = {
    'checked_ordered_add': 'benchmarks/n64/g3_champ16k_runtime_v1/attention_pipeline.h:g3_attention_pipeline',
    'unpack_dots': 'benchmarks/n64/heldout_x5_v6/x5v6_common.h:unpack_dots',
    'unpack_and_scale': 'benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_expert_cached',
    'activation_quant': 'benchmarks/n64/kernels/norm_quant.c:t64_quantize_act',
    'norm_quant': 'benchmarks/n64/kernels/norm_quant.c:t64_norm_quant',
    'logits_conversion': 'benchmarks/n64/g3_champ16k_runtime_v1/rank_head.h:g3_rank_head',
    'trained_router': 'benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route',
    'counter_init_issue': 'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue',
    'counter_init_complete': 'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue',
    'tile_counter_publish': 'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue',
    'sampler_history': 'benchmarks/n64/g3_champ16k_runtime_v1/t75_sampler.c:t64_t75_observe',
}


def summarize(graph=None, pricing=None):
    graph = compile_g3_reference() if graph is None else graph
    pricing = price_graph(graph) if pricing is None else pricing
    groups = defaultdict(list)
    for e in graph.events:
        groups[(e.operation, e.resources, e.source)].append(e)
    rows = []
    for (op, resources, source), events in sorted(groups.items()):
        fallback = {('cpu',): 'VR4300 (integer/FPU unresolved)',
                    ('rsp',): 'RSP (SU/VU unresolved)',
                    ('sp_dma',): 'SP DMA', ('pi',): 'PI DMA',
                    (): 'dependency fence (no service)'}.get(resources, 'UNKNOWN')
        unit, fmt, memory = FACTS.get(op, (fallback, 'UNKNOWN', 'UNKNOWN'))
        values = [pricing.prices[e.id] for e in events if e.id in pricing.prices]
        prices = [asdict(v) for v in values]
        row = {'operation': op, 'resources': list(resources), 'source': source,
               'unit': unit, 'format': fmt, 'operand_location': memory,
               'format_source': FORMAT_SOURCES.get(op, source if op in FACTS else None),
               'count_per_token': len(events), 'event_examples': [e.id for e in events[:3]],
               'priced_event_count': len(values), 'unpriced_event_count': len(events)-len(values),
               'cost_kind': 'conditional Tick service predictions' if values else 'UNPRICED',
               'sum_priced_cp0_ticks': sum(p['value'] for p in prices) if prices else None,
               'price_provenance': [list(x) for x in sorted({(p['evidence_class'], p['source'], p['calibration_domain'], p['uncertainty']) for p in prices})]}
        # Fences have no service by construction, not a zero-cost calibrated service.
        row['no_service_count'] = sum(e.service_ref is None for e in events)
        row['unpriced_event_count'] -= row['no_service_count']
        rows.append(row)
    return {'graph_complete': graph.complete, 'omissions': list(graph.omissions),
            'total_events': len(graph.events), 'priced_events': len(pricing.prices),
            'semantics': 'steady-state partial Tick DAG; event counts are not primitive instruction counts',
            'groups': rows}
