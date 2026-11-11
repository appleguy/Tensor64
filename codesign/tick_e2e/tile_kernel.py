"""Unpriced, source-backed G3 fenced tile GEMV micro-DAG.

This isolated kernel represents output-DMA-before-counter and ordered CPU
consumption. It is not a replacement for the full G3 graph: individual input
DMA groups, RSP instructions, and external ownership are not yet represented.
"""
from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/tile_epilogue.h:g3_tile_epilogue'


def tiled_gemv(prefix: str, rows: int, cols: int) -> Graph:
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError('kernel id required')
    if (type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
            or rows % 32 or cols % 64 or rows * 4 > 65536):
        raise ValueError('unsupported G3 fenced tile geometry')
    def ident(name):
        return prefix + '.' + name
    activation = ident('activation@0')
    dmem = ident('dmem@0')
    events = []
    leases = []
    def add(name, op, deps=(), resources=(), *, reads=(), writes=(), size=None):
        key = ident(name)
        events.append(Event(key, op, tuple(ident(x) for x in deps), resources, SOURCE,
                            f'g3tile.{key}' if resources else None, size, reads, writes))
        return key
    add('input', 'external_input')
    add('init_issue', 'counter_init_issue', ('input',), ('cpu',))
    add('init_done', 'counter_init_complete', ('init_issue',), ('rsp',), writes=(dmem,))
    add('activation_writeback', 'cache_writeback', ('init_done',), ('cpu',), reads=(activation,),
        size=Quantity(cols * 2, 'byte', 'SOURCE-CODE', SOURCE))
    add('sums_writeback', 'cache_writeback', ('activation_writeback',), ('cpu',), reads=(activation,),
        size=Quantity((cols // 64) * 4, 'byte', 'SOURCE-CODE', SOURCE))
    add('submit', 'rsp_submit', ('sums_writeback',), ('cpu',))
    previous = 'submit'
    previous_epi = None
    for index in range(rows // 32):
        tile = f'tile{index}'
        raw = ident(tile + '.raw@0')
        add(tile + '.compute', 'rsp_tile_compute', (previous,), ('rsp',), reads=(activation, dmem))
        byte_count = Quantity(32 * 4, 'byte', 'SOURCE-CODE', SOURCE)
        add(tile + '.dma', 'sp_output_dma', (tile + '.compute',), ('sp_dma',), writes=(raw,), size=byte_count)
        add(tile + '.counter', 'tile_counter_publish', (tile + '.dma',), ('rsp',), writes=(dmem,))
        add(tile + '.invalidate', 'cache_invalidate', (tile + '.counter',), ('cpu',), reads=(raw,), size=byte_count)
        deps = (tile + '.invalidate',) if previous_epi is None else (tile + '.invalidate', previous_epi)
        add(tile + '.epilogue', 'tile_epilogue', deps, ('cpu',), reads=(raw,), size=byte_count)
        leases.append(Lease(ident(tile + '.raw'), 0, ident(tile + '.dma'), ident(tile + '.epilogue')))
        previous, previous_epi = tile + '.counter', tile + '.epilogue'
    add('rsp_done', 'rsp_command_done', (previous,), ('rsp',), reads=(dmem,))
    add('complete', 'fence', ('rsp_done', previous_epi))
    leases.append(Lease(ident('dmem'), 0, ident('init_done'), ident('rsp_done')))
    leases.append(Lease(ident('activation'), 0, ident('input'), ident('rsp_done')))
    return Graph(tuple(events), tuple(leases), omissions=(
        'input weight and activation DMA suboperations',
        'cross-kernel DMEM and activation ownership',
        'external cache and interrupt interactions',
    ))
