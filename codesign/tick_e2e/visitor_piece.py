"""Source-derived cart piece transfers for one explicitly selected token.

This is a conditional scenario, not a measurement or an exhaustive tokenizer
model. The exact asset and cartridge base must be supplied and hash pinned.
"""
from dataclasses import replace
import hashlib
import struct

from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:cart_read'
READER = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_reader.c:visitor_cart_piece'


def piece_transfers(blob, sha256, rom_offset, token_id):
    """Return (piece bytes, PI DMA geometry) using the reader's bounded format."""
    if not isinstance(blob, bytes) or hashlib.sha256(blob).hexdigest() != sha256:
        raise ValueError('tokenizer asset hash mismatch')
    if type(rom_offset) is not int or type(token_id) is not int or rom_offset < 0 or token_id < 0:
        raise ValueError('invalid cartridge offset or token')
    base = 0x10000000 + rom_offset
    if base < 0x10000000 or base + len(blob) > 0x13fe0000 or (base < 0x13900000 and base + len(blob) > 0x13800000):
        raise ValueError('asset overlaps prohibited cartridge window')
    if len(blob) < 36:
        raise ValueError('short tokenizer header')
    magic, count, merges, slots, byte_off, index_off, pool_off, hash_off = struct.unpack_from('>8s7I', blob)
    if (magic != b'T64TOKC1' or not 0 < count < 0xffffffff or slots < 32 or slots & (slots - 1)
            or slots > 0xffffffff // 16 or merges > slots // 2 or byte_off != 36
            or index_off != byte_off + 1024 or count > (0xffffffff - index_off) // 8
            or pool_off != index_off + count * 8 or hash_off < pool_off or hash_off % 512
            or hash_off > len(blob) or slots * 16 > len(blob) - hash_off or token_id >= count):
        raise ValueError('invalid tokenizer geometry or token')
    special_off = hash_off + slots * 16
    if special_off > len(blob) - 4:
        raise ValueError('missing special token header')
    special_count, = struct.unpack_from('>I', blob, special_off)
    if special_count > (len(blob) - special_off - 4) // 4:
        raise ValueError('invalid special token table')
    off, length = struct.unpack_from('>II', blob, index_off + token_id * 8)
    if off > hash_off - pool_off or length > hash_off - pool_off - off or length > 128:
        raise ValueError('piece outside asset or staging capacity')
    transfers = []
    for kind, offset, remaining in (('index', index_off + token_id * 8, 8),
                                    ('piece', pool_off + off, length)):
        while remaining:
            aligned = (base + offset) & ~1
            skip = base + offset - aligned
            take = min(remaining, 512 - skip, 0x10000 - (aligned & 0xffff) - skip)
            dma = (skip + take + 1) & ~1
            if (take <= 0 or aligned < 0x10000000 or aligned + dma > 0x13fe0000 or
                    (aligned < 0x13900000 and aligned + dma > 0x13800000)):
                raise ValueError('invalid PI bounce geometry')
            transfers.append({'kind': kind, 'rom_address': aligned, 'dma_bytes': dma,
                              'copy_bytes': take, 'skip_bytes': skip})
            offset += take
            remaining -= take
    return blob[pool_off + off:pool_off + off + length], tuple(transfers)


def expand_piece(graph, transfers):
    """Expand PI DMA and bounce ownership; CPU/cache work stays unpriced."""
    names = {e.id for e in graph.events}
    target = next((e for e in graph.events if e.id == 'visitor.piece_lookup'), None)
    if target is None or target.operation != 'cart_piece_lookup_opaque' or not transfers:
        raise ValueError('requires unexpanded visitor piece lookup and transfers')
    prefix = 'visitor.piece_dma'
    if any(name.startswith(prefix + '.') for name in names):
        raise ValueError('piece DMA already expanded')
    acquire, release, lease_key = prefix + '.acquire', prefix + '.release', prefix + '.bounce@0'
    events = [Event(acquire, 'fence', target.prerequisites, (), SOURCE)]
    previous = acquire
    for i, transfer in enumerate(transfers):
        dma, copied = transfer.get('dma_bytes'), transfer.get('copy_bytes')
        address, skip = transfer.get('rom_address'), transfer.get('skip_bytes')
        if (type(dma) is not int or not 0 < dma <= 512 or dma % 2 or
                type(copied) is not int or copied <= 0 or type(skip) is not int or skip not in (0, 1) or
                dma != ((skip + copied + 1) & ~1) or type(address) is not int or address % 2 or
                address < 0x10000000 or address + dma > 0x13fe0000 or
                (address & 0xffff) + dma > 0x10000 or
                (address < 0x13900000 and address + dma > 0x13800000) or
                transfer.get('kind') not in ('index', 'piece')):
            raise ValueError('invalid piece DMA geometry')
        prep, pi, copy = (f'{prefix}.{i}.{name}' for name in ('prepare', 'pi', 'copy'))
        events.append(Event(prep, 'cart_cache_prepare', (previous,), ('cpu',), SOURCE, prep))
        events.append(Event(pi, 'cart_piece_pi', (prep,), ('pi',), SOURCE, pi,
                            Quantity(dma, 'byte', 'SOURCE-CODE', SOURCE), writes=(lease_key,)))
        events.append(Event(copy, 'cart_cache_invalidate_copy', (pi,), ('cpu',), SOURCE, copy,
                            reads=(lease_key,)))
        previous = copy
    events.append(Event(release, 'fence', (previous,), (), SOURCE))
    target = replace(target, operation='cart_piece_remainder_opaque', prerequisites=(release,))
    original = tuple(target if e.id == target.id else e for e in graph.events)
    return Graph(original + tuple(events), graph.leases + (Lease(prefix + '.bounce', 0, acquire, release),),
                 omissions=graph.omissions + ('conditional piece CPU/cache service and buffer integration',))
