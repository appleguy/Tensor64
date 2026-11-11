"""Conditional Tick router-softmax comparison, not a full-token recipe.

Inputs: ten CPU f32 logits in RDRAM. Outputs: one CPU f32 selected gate.
The RSP path is a candidate, not an implemented or route-equivalent kernel.
The graph models serialization only; it makes no assumptions about costs,
quality, scratch ownership beyond the slice, or concurrent token scheduling.
"""
from codesign.tick_e2e.event_ir import Event, Graph
from codesign.tick_e2e.inventory import Quantity

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/trained_router.h:g3_trained_route'
GROUP = 'router_gate'


def router_gate_slice():
    def event(id, op, deps, resource, service, choice, unit, fmt, size=None):
        return Event(id, op, deps, (resource,), SOURCE, service_ref=service,
                     alt_group=GROUP, alt_choice=choice, unit=unit, number_format=fmt, size=size)
    cpu = 'cpu_f32'
    rsp = 'rsp_q8_8'
    events = (
        Event('input', 'router_logits_ready', (), (), SOURCE),
        event('cpu.gate', 'router_softmax_gate', ('input',), 'cpu', 'gate.cpu_f32', cpu, 'VR4300 FPU', 'f32'),
        event('rsp.quant', 'float_to_fixed', ('input',), 'cpu', 'gate.quant', rsp, 'VR4300 FPU and integer', 'f32 -> s16 Q8.8'),
        event('rsp.writeback', 'cache_writeback', ('rsp.quant',), 'cpu', 'gate.writeback', rsp, 'VR4300 cache management', 's16 Q8.8'),
        event('rsp.submit', 'rsp_submit', ('rsp.writeback',), 'cpu', 'gate.submit', rsp, 'VR4300 integer', 'command words'),
        event('rsp.table_dma', 'sp_table_dma', ('rsp.submit',), 'sp_dma', 'gate.table_dma', rsp, 'SP DMA', 'u32 Q0.24', Quantity(1032, 'byte', 'SOURCE-CODE', SOURCE)),
        event('rsp.dma_in', 'sp_input_dma', ('rsp.table_dma',), 'sp_dma', 'gate.dma_in', rsp, 'SP DMA', 's16 Q8.8', Quantity(24, 'byte', 'SOURCE-CODE', SOURCE)),
        event('rsp.gate', 'router_softmax_gate', ('rsp.dma_in',), 'rsp', 'gate.rsp_fixed', rsp, 'RSP', 's16 Q8.8 -> u32 Q16.16'),
        event('rsp.dma_out', 'sp_output_dma', ('rsp.gate',), 'sp_dma', 'gate.dma_out', rsp, 'SP DMA', 'u32 Q16.16', Quantity(8, 'byte', 'SOURCE-CODE', SOURCE)),
        event('rsp.wait', 'rsp_syncpoint_wait', ('rsp.dma_out',), 'cpu', 'gate.wait', rsp, 'VR4300 integer', 'synchronization'),
        event('rsp.invalidate', 'cache_invalidate', ('rsp.wait',), 'cpu', 'gate.invalidate', rsp, 'VR4300 cache management', 'u32 Q16.16'),
        event('rsp.dequant', 'fixed_to_float', ('rsp.invalidate',), 'cpu', 'gate.dequant', rsp, 'VR4300 FPU and integer', 'u32 Q16.16 -> f32'),
        Event('output', 'router_gate_ready', ('cpu.gate', 'rsp.dequant'), (), SOURCE),
    )
    # Complete only for this abstract isolated gate slice; not a token graph.
    return Graph(events, complete=True)
