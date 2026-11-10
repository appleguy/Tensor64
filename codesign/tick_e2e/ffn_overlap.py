"""Unpriced G3 FFN overlap recipe, from the guest's queued expert pair.

The expert gate/up RSP commands are submitted before the shared SwiGLU, then
joined before shared down. Their raw results remain live until the later
requantization check and expert epilogue. Internal SP DMA is deliberately
opaque; no synthetic exposed-DMA penalty is promoted to physical service.
"""
from dataclasses import dataclass

from .event_ir import Lease

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/ffn_overlap.h:g3_ffn_overlap,g3_ffn_expert_cached'


@dataclass(frozen=True)
class PendingExpert:
    prefix: str
    gate_raw: str
    up_raw: str
    prepare: str
    syncpoint: str
    gate_done: str
    up_done: str


def submit(builder, prefix: str, snapshot: str) -> PendingExpert:
    gate_raw, up_raw = prefix + '.eg.raw@0', prefix + '.eu.raw@0'
    activation = prefix + '.expert_activation@0'
    wb = builder.add(prefix + '.expert_wb_act', 'cpu', deps=(snapshot,), kind='cache_writeback', source=SOURCE, reads=(activation,))
    sums = builder.add(prefix + '.expert_wb_sums', 'cpu', deps=(wb,), kind='cache_writeback', source=SOURCE, reads=(activation,))
    prepare = builder.add(prefix + '.expert_raw_prepare', 'cpu', deps=(sums,), kind='cache_writeback_invalidate', source=SOURCE)
    eg = builder.add(prefix + '.eg.submit', 'cpu', deps=(prepare,), kind='rsp_submit', source=SOURCE)
    eg_done = builder.add(prefix + '.eg.execute', 'rsp', deps=(eg,), kind='rsp_command_opaque',
                          source=SOURCE, reads=(activation,), writes=(gate_raw,))
    eu = builder.add(prefix + '.eu.submit', 'cpu', deps=(eg,), kind='rsp_submit', source=SOURCE)
    eu_done = builder.add(prefix + '.eu.execute', 'rsp', deps=(eu, eg_done), kind='rsp_command_opaque',
                          source=SOURCE, reads=(activation,), writes=(up_raw,))
    builder.extra_leases.append(Lease(prefix + '.expert_activation', 0, wb, eu_done))
    sync = builder.add(prefix + '.expert_syncpoint', 'cpu', deps=(eu,), kind='rsp_syncpoint_issue', source=SOURCE)
    return PendingExpert(prefix, gate_raw, up_raw, prepare, sync, eg_done, eu_done)


def consume(builder, pending: PendingExpert, requant: str) -> str:
    p = pending.prefix
    gate_inv = builder.add(p + '.eg.invalidate', 'cpu', deps=(requant, pending.gate_done),
                           kind='cache_invalidate', source=SOURCE, reads=(pending.gate_raw,))
    gate = builder.add(p + '.eg.unpack', 'cpu', deps=(gate_inv,), kind='unpack_and_scale',
                       source=SOURCE, reads=(pending.gate_raw,))
    up_inv = builder.add(p + '.eu.invalidate', 'cpu', deps=(gate, pending.up_done),
                         kind='cache_invalidate', source=SOURCE, reads=(pending.up_raw,))
    up = builder.add(p + '.eu.unpack', 'cpu', deps=(up_inv,), kind='unpack_and_scale',
                     source=SOURCE, reads=(pending.up_raw,))
    builder.extra_leases.extend((Lease(p + '.eg.raw', 0, pending.prepare, gate),
                                 Lease(p + '.eu.raw', 0, pending.prepare, up)))
    return up
