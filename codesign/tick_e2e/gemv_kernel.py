"""Unpriced G3 non-tiled RSP GEMV command and guest cache/data lifetimes.

Internal SP DMA and command execution overlap are opaque; this is a functional
operation graph, not a physically priced occupancy model.
"""
from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:rsp_gemv'
EPI_SOURCE = 'benchmarks/n64/e2e_decoder_v1/e2e_core.c:gemv_with_quant'
DOT_BYTES = 65536  # benchmarks/n64/heldout_x5_v6/x5v6_common.h:DOT_BYTES


def gemv(prefix: str, rows: int, cols: int, *, convert: bool = True) -> Graph:
    if not isinstance(prefix, str) or not prefix.strip() or type(convert) is not bool:
        raise ValueError('kernel id and conversion mode required')
    if (type(rows) is not int or type(cols) is not int or rows <= 0 or cols <= 0
            or rows % 32 or cols % 64 or rows * 4 > DOT_BYTES):
        raise ValueError('unsupported G3 GEMV geometry')
    def ident(name):
        return prefix + '.' + name
    activation, raw = ident('activation@0'), ident('raw@0')
    events = []
    def add(name, op, deps=(), resources=(), *, reads=(), writes=(), size=None, source=SOURCE):
        key = ident(name)
        events.append(Event(key, op, tuple(ident(x) for x in deps), resources, source,
                            f'g3gemv.{key}' if resources else None, size, reads, writes))
    add('input', 'external_input')
    add('activation_writeback', 'cache_writeback', ('input',), ('cpu',), reads=(activation,),
        size=Quantity(cols * 2, 'byte', 'SOURCE-CODE', SOURCE))
    add('sums_writeback', 'cache_writeback', ('activation_writeback',), ('cpu',), reads=(activation,),
        size=Quantity((cols // 64) * 4, 'byte', 'SOURCE-CODE', SOURCE))
    add('submit', 'rsp_submit', ('sums_writeback',), ('cpu',))
    add('execute', 'rsp_command_opaque', ('submit',), ('rsp',), reads=(activation,), writes=(raw,),
        size=Quantity(rows * 4, 'byte', 'SOURCE-CODE', SOURCE))
    add('invalidate', 'cache_invalidate', ('execute',), ('cpu',), reads=(raw,),
        size=Quantity(rows * 4, 'byte', 'SOURCE-CODE', SOURCE))
    add('unpack', 'unpack_dots', ('invalidate',), ('cpu',), reads=(raw,),
        size=Quantity(rows * 4, 'byte', 'SOURCE-CODE', SOURCE))
    last = 'unpack'
    if convert:
        add('convert', 'q6_to_float', ('unpack',), ('cpu',), source=EPI_SOURCE)
        last = 'convert'
    add('complete', 'fence', (last,))
    leases = (Lease(ident('activation'), 0, ident('input'), ident('execute')),
              Lease(ident('raw'), 0, ident('execute'), ident('unpack')))
    return Graph(tuple(events), leases, omissions=(
        'GEMV internal SP DMA and RSP arbitration',
        'cross-kernel activation and raw-buffer ownership',
    ))
