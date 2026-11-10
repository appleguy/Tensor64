"""Conservative SP DMA expansion for the source scaled-i4 batch command.

The guest can select a scheduled body with the same DMA geometry. This graph
serializes transfers and compute rather than guessing the DMA/compute overlap;
it is a functional scenario, not a latency or occupancy prediction. It does not
model global DMEM ownership across commands.
"""
from .event_ir import Event, Graph
from .inventory import Quantity

SOURCE = 'benchmarks/n64/kernels/rsp_scaled_i4.S:ScaledGemv_Batch'


def expand(prefix: str, rows: int, cols: int) -> Graph:
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError('kernel id required')
    if (type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
            or rows % 32 or cols % 64 or rows * 4 > 65536):
        raise ValueError('unsupported batch GEMV geometry')
    groups = cols // 64
    chunks = rows // 32
    events = []
    previous = None

    def add(name, operation, resource=None, size=None):
        nonlocal previous
        key = f'{prefix}.{name}'
        events.append(Event(key, operation, (previous,) if previous else (),
                            (resource,) if resource else (), SOURCE,
                            f'sp.gemv.{key}' if resource else None,
                            Quantity(size, 'byte', 'SOURCE-CODE', SOURCE) if size is not None else None))
        previous = key

    add('begin', 'external_input')
    add('sums', 'sp_input_dma_sums', 'sp_dma', 4 * groups)
    if groups <= 8:
        add('activation_cached', 'sp_input_dma_activation', 'sp_dma', 128 * groups)
    for chunk in range(chunks):
        p = f'chunk{chunk}'
        add(p + '.weight0', 'sp_input_dma_weight', 'sp_dma', 1024)
        # One 2D transfer, eight bytes per K group, with row-dependent pitch.
        add(p + '.scales', 'sp_input_dma_scales_2d', 'sp_dma', 8 * groups)
        for group in range(groups):
            if groups > 8:
                add(f'{p}.activation{group}', 'sp_input_dma_activation', 'sp_dma', 128)
            if group + 1 < groups:
                add(f'{p}.weight{group + 1}', 'sp_input_dma_weight', 'sp_dma', 1024)
            add(f'{p}.compute{group}', 'rsp_scaled_i4_group', 'rsp')
        add(p + '.output', 'sp_output_dma', 'sp_dma', 128)
    add('complete', 'fence')
    return Graph(tuple(events), omissions=(
        'actual asynchronous DMA and compute overlap',
        'cross-kernel DMEM ownership and guest cache lifetimes',
    ))
