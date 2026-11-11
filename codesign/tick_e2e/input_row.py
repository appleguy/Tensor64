"""Source-backed cache-miss input-row PI handoff for a concrete token.

This represents the successful, cache-miss/chain-quiesce path. An address is a
scenario input, not a calibrated timing or evidence that a ROM asset is valid.
"""
from dataclasses import replace

from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_read_input'
CHUNK_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/input_row.h:g3_input_chunk'
ROW_BYTES = 272
ROW_BUFFER_BYTES = 320
VOCAB = 16384


def chunks(rom_base: int, token: int) -> tuple[int, ...]:
    if (type(rom_base) is not int or type(token) is not int or not 0 <= token < VOCAB
            or rom_base % 16 or not 0x10000000 <= rom_base
            or rom_base + VOCAB * ROW_BYTES > 0x13fe0000
            or (rom_base < 0x13900000 and rom_base + VOCAB * ROW_BYTES > 0x13800000)):
        raise ValueError('invalid G3 row image address or token')
    address = rom_base + token * ROW_BYTES
    first = min(ROW_BYTES, 65536 - (address & 65535))
    return (first,) if first == ROW_BYTES else (first, ROW_BYTES - first)


def expand_cache_miss(graph: Graph, *, rom_base: int, token: int, handoff: str = 'irq') -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    if handoff not in ('irq', 'polled_idle'):
        raise ValueError('handoff must be irq or polled_idle')
    sizes = chunks(rom_base, token)
    by = {e.id: e for e in graph.events}
    names = ('token.sd_usb', 'token.input_cache_prepare', 'token.input_pi',
             'token.input_cache_invalidate', 'token.input_decode')
    if (any(n not in by for n in names) or 'token.input_chain_quiesce' in by
            or by['token.sd_usb'].operation != 'sd_usb'):
        raise ValueError('expected unexpanded G3 input path')
    pi = by['token.input_pi']
    if pi.operation != 'input_pi' or pi.size is None or pi.size.value != ROW_BYTES:
        raise ValueError('invalid input transfer')
    region = 'input.row'
    ref = region + '@0'
    if any(l.region == region for l in graph.leases):
        raise ValueError('duplicate input row ownership')
    handoff_id = 'token.input_chain_quiesce' if handoff == 'irq' else 'token.input_polled_idle_check'
    operation = 'chain_quiesce' if handoff == 'irq' else 'input_polled_idle_check'
    quiesce = Event(handoff_id, operation, by['token.sd_usb'].prerequisites,
                    ('cpu',), SOURCE, 'g3.' + handoff_id)
    by['token.sd_usb'] = replace(by['token.sd_usb'], prerequisites=(quiesce.id,))
    prepare = by['token.input_cache_prepare']
    by[prepare.id] = replace(prepare, reads=prepare.reads + (ref,),
                             size=Quantity(ROW_BUFFER_BYTES, 'byte', 'SOURCE-CODE', SOURCE))
    reset_snapshot = Event('token.input_reset_snapshot', 'pi_reset_snapshot', (by['token.sd_usb'].id,),
                           ('cpu',), SOURCE, 'g3.input_reset_snapshot')
    by[prepare.id] = replace(by[prepare.id], prerequisites=(reset_snapshot.id,))
    previous = prepare.id
    transfers = []
    for index, n in enumerate(sizes):
        key = f'token.input_pi_chunk{index}'
        transfers.append(Event(key, 'input_pi_chunk', (previous,), ('pi',), CHUNK_SOURCE,
                               'g3.' + key, Quantity(n, 'byte', 'SOURCE-CODE', CHUNK_SOURCE), writes=(ref,)))
        check = f'token.input_reset_check{index}'
        transfers.append(Event(check, 'pi_reset_check', (key,), ('cpu',), SOURCE,
                               'g3.input_reset_check'))
        previous = check
    by[pi.id] = replace(pi, operation='fence', prerequisites=(previous,), resources=(), service_ref=None, size=None)
    inv = by['token.input_cache_invalidate']
    by[inv.id] = replace(inv, reads=inv.reads + (ref,),
                         size=Quantity(ROW_BUFFER_BYTES, 'byte', 'SOURCE-CODE', SOURCE))
    decode = by['token.input_decode']
    by[decode.id] = replace(decode, reads=decode.reads + (ref,))
    restore = Event('token.input_chain_restore', 'chain_restore', (decode.id,), ('cpu',), SOURCE,
                    'g3.token.input_chain_restore')
    result = []
    for e in graph.events:
        e = by[e.id]
        if handoff == 'irq' and e.id not in names and decode.id in e.prerequisites:
            e = replace(e, prerequisites=tuple(restore.id if d == decode.id else d for d in e.prerequisites))
        result.append(e)
    result.extend((quiesce, reset_snapshot, *transfers))
    if handoff == 'irq':
        result.append(restore)
    lease = Lease(region, 0, prepare.id, decode.id)
    return replace(graph, events=tuple(result), leases=graph.leases + (lease,), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'input row cache and SD/IRQ policy alternatives',
                       'input image address and successful PI/reset scenario certification',
                       'selected input handoff policy and idle or quiescent state certification',
                   ))))


def expand_cache_hit(graph: Graph, *, input_priority: bool = False) -> Graph:
    """Model a caller-certified hit in the primary row cache, not cache policy.

    The cached row is an external state assumption; no SD drain or PI transfer
    is imposed on the hit. The pending SD job remains required by Engram.
    """
    if not isinstance(graph, Graph) or type(input_priority) is not bool:
        raise TypeError('graph and boolean input_priority required')
    by = {e.id: e for e in graph.events}
    names = ('token.sd_usb', 'token.input_cache_prepare', 'token.input_pi',
             'token.input_cache_invalidate', 'token.input_decode')
    if (any(n not in by for n in names) or by['token.sd_usb'].operation != 'sd_usb'
            or by['token.input_pi'].operation != 'input_pi'
            or any(l.region == 'input.row' for l in graph.leases)):
        raise ValueError('expected unexpanded G3 input path')
    present = Event('token.input_cached_row', 'external_input',
                    ('token.begin', 'token.input_id'), (), SOURCE)
    ref = 'input.row@0'
    prepare, pi, inv, decode = (by[n] for n in names[1:])
    prepare = replace(prepare, operation='fence', prerequisites=(present.id,),
                      resources=(), service_ref=None, size=None)
    pi = replace(pi, operation='fence', resources=(), service_ref=None, size=None)
    inv = replace(inv, operation='fence', resources=(), service_ref=None, size=None)
    decode = replace(decode, reads=decode.reads + (ref,))
    replacements = {e.id: e for e in (prepare, pi, inv, decode)}
    extra = (present,)
    if input_priority:
        release = Event('token.input_priority_release', 'input_priority_release', (decode.id,),
                        ('cpu',), SOURCE, 'g3.input_priority_release')
        for event in graph.events:
            if event.id not in replacements and decode.id in event.prerequisites:
                replacements[event.id] = replace(event, prerequisites=tuple(
                    release.id if dep == decode.id else dep for dep in event.prerequisites))
        extra += (release,)
    return replace(graph, events=tuple(replacements.get(e.id, e) for e in graph.events) + extra,
                   leases=graph.leases + (Lease('input.row', 0, present.id, decode.id),),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'input cache hit state and replacement policy certification',
                       'input priority release and SD/IRQ policy alternatives',
                   ))))
