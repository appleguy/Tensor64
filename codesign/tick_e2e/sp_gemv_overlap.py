"""Source-order SP GEMV DMA prefetch DAG, with ping-pong DMEM leases.

DMA completion and RSP computation are distinct: the next weight transfer is
issued before, but need not complete before, the current group's computation.
No duration, contention, or physical speedup is inferred. The output is an
incomplete kernel graph, not a complete token schedule.
"""
from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .sp_gemv import SOURCE


def expand(prefix: str, rows: int, cols: int) -> Graph:
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError('kernel id required')
    if (type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
            or rows % 32 or cols % 64 or rows * 4 > 65536):
        raise ValueError('unsupported batch GEMV geometry')
    groups, chunks = cols // 64, rows // 32
    events, leases = [], []
    generation = [0, 0]

    def add(name, op, deps=(), resource=None, size=None, reads=(), writes=()):
        key = prefix + '.' + name
        events.append(Event(key, op, tuple(dict.fromkeys(deps)), (resource,) if resource else (), SOURCE,
                            'sp.overlap.' + key if resource else None,
                            Quantity(size, 'byte', 'SOURCE-CODE', SOURCE) if size is not None else None,
                            reads, writes))
        return key

    begin = add('begin', 'external_input')
    dma = add('sums', 'sp_input_dma_sums', (begin,), 'sp_dma', 4 * groups)
    if groups <= 8:
        dma = add('activation_cached', 'sp_input_dma_activation', (dma,), 'sp_dma', 128 * groups)
    boundary = dma
    for chunk in range(chunks):
        p = f'chunk{chunk}'
        group_id = [None] * groups
        bank_gen = [None] * groups

        def weight(group, deps):
            nonlocal dma
            slot = group % 2
            gen = generation[slot]; generation[slot] += 1
            key = f'{prefix}.weight{slot}@{gen}'
            bank_gen[group] = (slot, gen, key)
            dma = add(f'{p}.weight{group}', 'sp_input_dma_weight', (*deps, dma), 'sp_dma', 1024, writes=(key,))
            group_id[group] = dma

        weight(0, (boundary,))
        dma = add(p + '.scales', 'sp_input_dma_scales_2d', (dma,), 'sp_dma', 8 * groups)
        last_compute = dma
        for group in range(groups):
            # DMAIn for wide activation blocks until the queue is idle.
            if groups > 8:
                dma = add(f'{p}.activation{group}', 'sp_input_dma_activation', (last_compute, dma), 'sp_dma', 128)
            ready = add(f'{p}.ready{group}', 'dma_wait_idle', (last_compute, dma, group_id[group]))
            if group + 1 < groups:
                issue = add(f'{p}.prefetch_issue{group + 1}', 'sp_dma_issue', (ready,))
                weight(group + 1, (issue,))
            else:
                issue = ready
            slot, gen, key = bank_gen[group]
            compute = add(f'{p}.compute{group}', 'rsp_scaled_i4_group', (issue, group_id[group]), 'rsp', reads=(key,))
            leases.append(Lease(f'{prefix}.weight{slot}', gen, group_id[group], compute))
            last_compute = compute
        boundary = add(p + '.output', 'sp_output_dma', (last_compute, dma), 'sp_dma', 128)
        dma = boundary
    add('complete', 'fence', (boundary,))
    return Graph(tuple(events), tuple(leases), omissions=(
        'SP DMA/DMEM contention and physical service durations',
        'other DMEM regions and cross-kernel buffer ownership',
        'guest cache and interrupt interactions',
    ))
