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
    kinds = [t.get('kind') for t in transfers]
    if ('index' not in kinds or kinds != sorted(kinds, key=lambda k: 0 if k == 'index' else 1)):
        raise ValueError('invalid piece transfer order')
    acquire, release, lease_key = prefix + '.acquire', prefix + '.release', prefix + '.bounce@0'
    events = [Event(acquire, 'fence', target.prerequisites, (), SOURCE)]
    previous = acquire
    output_key = prefix + '.output@0'
    has_output = any(t.get('kind') == 'piece' for t in transfers)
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
                            reads=(lease_key,),
                            writes=(output_key,) if transfer['kind'] == 'piece' else ()))
        previous = copy
    if (sum(t['copy_bytes'] for t in transfers if t['kind'] == 'index') != 8 or
            sum(t['copy_bytes'] for t in transfers if t['kind'] == 'piece') > 128):
        raise ValueError('piece transfer exceeds destination capacity')
    events.append(Event(release, 'fence', (previous,), (), SOURCE))
    target = replace(target, operation='cart_piece_remainder_opaque', prerequisites=(release,))
    original = tuple(target if e.id == target.id else
                     replace(e, reads=e.reads + (output_key,))
                     if has_output and e.id == 'visitor.sanitize_piece' else e
                     for e in graph.events)
    leases = (Lease(prefix + '.bounce', 0, acquire, release),)
    if has_output:
        if 'visitor.sanitize_piece' not in names:
            raise ValueError('piece output requires sanitizer')
        leases += (Lease(prefix + '.output', 0, acquire, 'visitor.sanitize_piece'),)
    return Graph(original + tuple(events), graph.leases + leases,
                 omissions=graph.omissions + ('conditional piece CPU/cache service and buffer integration',))


def piece_from_capture(build_dir, capture_dir, token_index):
    """Bind a physical capture's chosen output to the actual ROM and asset.

    Transfer splits are source-derived and checked against aggregate counters;
    counters do not establish per-transfer times, addresses, or runtime overlap.
    """
    import json
    import re
    from pathlib import Path
    build, capture = Path(build_dir), Path(capture_dir)
    identity = json.loads((build / 'build_identity.json').read_text())
    inputs = json.loads((capture / 'inputs.json').read_text())
    result = json.loads((capture / 'result.json').read_text())
    if (result.get('passed') is not True or identity.get('cart_tokenizer') is not True or
            identity.get('cart_tokenizer_trace') is not True or
            inputs.get('rom') != identity.get('rom_sha256') or
            result.get('rom_sha256') != identity.get('rom_sha256') or
            inputs.get('elf') != identity.get('elf_sha256')):
        raise ValueError('capture and cart build identities disagree')
    def file_hash(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                h.update(block)
        return h.hexdigest()
    elf = build / 'build/obj/e2e_decoder_v1.elf'
    rom = build / 'build/e2e_decoder_v1.z64'
    if file_hash(elf) != identity['elf_sha256'] or file_hash(rom) != identity['rom_sha256']:
        raise ValueError('build artifact hash mismatch')
    asset = (build / 'build/obj/fsroot/visitor_tok.bin').read_bytes()
    layout = identity['cart_layout']['visitor_tok.bin']
    offset, size = layout['rom_offset'], layout['bytes']
    if type(offset) is not int or offset < 0 or type(size) is not int or size != len(asset):
        raise ValueError('invalid tokenizer layout')
    with rom.open('rb') as f:
        f.seek(offset)
        if f.read(size) != asset:
            raise ValueError('ROM does not contain asset at declared offset')
    decode_re = re.compile(r'^VISITOR,TOK_DECODE,id=(\d+),bytes=(\d+),pi_ticks=(\d+),pi_reads=(\d+),pi_bytes=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+),hex=([0-9a-f]*)$')
    token_re = re.compile(r'^VISITOR,TOKEN,index=(\d+),id=(\d+),answer=')
    lines = result.get('lines')
    if not isinstance(lines, list) or any(not isinstance(line, str) for line in lines):
        raise ValueError('invalid capture transcript')
    decoded = [m.groups() for line in lines if (m := decode_re.match(line))]
    tokens = [tuple(map(int, m.groups())) for line in lines if (m := token_re.match(line))]
    if (type(token_index) is not int or token_index < 0 or len(decoded) != len(tokens) or
            len(tokens) != result.get('tokens') or token_index >= len(tokens) or
            any(i != index or int(row[0]) != ident for index, (row, (i, ident)) in enumerate(zip(decoded, tokens)))):
        raise ValueError('missing or inconsistent physical token trace')
    ident, length, ticks, reads, nbytes, wall, rate = map(int, decoded[token_index][:7])
    piece, transfers = piece_transfers(asset, identity['cart_tokenizer_sha256'], offset, ident)
    if (rate <= 0 or piece.hex() != decoded[token_index][7] or len(piece) != length or
            len(transfers) != reads or sum(item['dma_bytes'] for item in transfers) != nbytes):
        raise ValueError('source-derived transfers disagree with physical capture')
    return {'token_index': token_index, 'token_id': ident, 'piece': piece,
            'transfers': transfers, 'observed_pi_ticks': ticks, 'observed_wall_ticks': wall,
            'ticks_per_second': rate, 'rom_sha256': identity['rom_sha256'],
            'capture': str(capture), 'synthetic_untrained': result.get('synthetic_untrained')}
