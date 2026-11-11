"""Source KV-overlay half-command DMA expansion; unpriced and optional overlap."""
from dataclasses import replace
import re

from .event_ir import Event, Graph, Lease
from .inventory import Quantity

SOURCE = 'benchmarks/n64/kernels/rsp_attention_kv.S:KeyDot_Run,ValueDot_Run'


def expand_half(graph: Graph, command: str, *, overlap: bool = False) -> Graph:
    if type(overlap) is not bool:
        raise TypeError('overlap must be boolean')
    if not isinstance(graph, Graph) or not isinstance(command, str):
        raise TypeError('graph and attention command required')
    match = re.fullmatch(r'p(?:0[0-9]|1[0-9])\.attention\.(key|value)[0-7]\.(half0|execute)', command)
    if not match:
        raise ValueError('unknown attention half-command')
    original = next((e for e in graph.events if e.id == command), None)
    if original is None or original.operation != 'rsp_command_opaque':
        raise ValueError('missing or already expanded attention command')
    kind = match.group(1)
    count, bank_bytes, input_bytes, output_bytes = (16, 512, 128, 512) if kind == 'key' else (8, 1024, 256, 256)
    source = SOURCE
    nested = []
    previous = None
    inner_leases = []

    def add(name, operation, resource, size=None, *, reads=(), writes=()):
        nonlocal previous
        key = command + '.sp.' + name
        deps = original.prerequisites if previous is None else (previous,)
        nested.append(Event(key, operation, deps, (resource,), source, 'sp.attention.' + key,
                            Quantity(size, 'byte', 'SOURCE-CODE', source) if size is not None else None,
                            reads, writes))
        previous = key
        return key

    # Key query input has no guest-buffer lease yet. Value weights do.
    if not overlap:
        add('input', 'sp_input_dma_attention_vector', 'sp_dma', input_bytes, reads=original.reads)
        refs = [command + '.sp.bank0@0']
        banks = [add('bank0', 'sp_input_dma_attention_bank', 'sp_dma', bank_bytes, writes=(refs[0],))]
        for i in range(count):
            if i + 1 < count:
                ref = f'{command}.sp.bank{(i + 1) % 2}@{(i + 1) // 2}'
                refs.append(ref)
                banks.append(add(f'bank{i+1}', 'sp_input_dma_attention_bank', 'sp_dma', bank_bytes,
                                 writes=(ref,)))
            compute = add(f'compute{i}', 'rsp_attention_chunk', 'rsp', reads=(refs[i],))
            inner_leases.append(Lease(f'{command}.sp.bank{i % 2}', i // 2, banks[i], compute))
        output = add('output', 'sp_output_dma', 'sp_dma', output_bytes, writes=original.writes)
    else:
        # DMAInAsync starts the next bank before current-bank computation.
        # The issue fence does not wait for DMA completion; the following
        # iteration's DMAWaitIdle does. DMEM contention is not priced here.
        def emit(name, op, deps, resource=None, size=None, reads=(), writes=()):
            key = command + '.sp.' + name
            nested.append(Event(key, op, tuple(dict.fromkeys(deps)), (resource,) if resource else (),
                                source, 'sp.attention.' + key if resource else None,
                                Quantity(size, 'byte', 'SOURCE-CODE', source) if size is not None else None,
                                reads, writes))
            return key
        inp = emit('input', 'sp_input_dma_attention_vector', original.prerequisites,
                   'sp_dma', input_bytes, reads=original.reads)
        bank = []; refs = []
        first = command + '.sp.bank0@0'
        bank.append(emit('bank0', 'sp_input_dma_attention_bank', (inp,), 'sp_dma', bank_bytes, writes=(first,)))
        refs.append(first)
        prev = inp
        for i in range(count):
            ready = emit(f'ready{i}', 'dma_wait_idle', (prev, bank[i]))
            if i + 1 < count:
                issue = emit(f'prefetch_issue{i+1}', 'sp_dma_issue', (ready,))
                slot, gen = (i + 1) % 2, (i + 1) // 2
                ref = f'{command}.sp.bank{slot}@{gen}'
                bank.append(emit(f'bank{i+1}', 'sp_input_dma_attention_bank', (issue,),
                                 'sp_dma', bank_bytes, writes=(ref,)))
                refs.append(ref)
            else:
                issue = ready
            prev = emit(f'compute{i}', 'rsp_attention_chunk', (issue, bank[i]), 'rsp', reads=(refs[i],))
            inner_leases.append(Lease(f'{command}.sp.bank{i % 2}', i // 2, bank[i], prev))
        output = emit('output', 'sp_output_dma', (prev, bank[-1]), 'sp_dma', output_bytes,
                      writes=original.writes)
    input_id = command + '.sp.input'
    # KA is DMEM-backed throughout ValueDot; KeyDot loads KA into vector
    # registers before issuing its first bank. KO is distinct output DMEM.
    vector_region = command + '.sp.vector'
    output_region = command + '.sp.result'
    vector_ref, result_ref = vector_region + '@0', output_region + '@0'
    setup_id = command + ('.sp.vector_load' if kind == 'key' else '.sp.result_init')
    setup = Event(setup_id, 'rsp_attention_vector_load' if kind == 'key' else 'rsp_attention_result_init',
                  (input_id,), ('rsp',), source, 'sp.attention.' + setup_id,
                  reads=(vector_ref,) if kind == 'key' else (),
                  writes=(result_ref,) if kind == 'value' else ())
    modified = []
    for e in nested:
        if e.id == input_id:
            e = replace(e, writes=e.writes + (vector_ref,))
        if e.id == command + '.sp.bank0':
            e = replace(e, prerequisites=tuple(setup_id if d == input_id else d for d in e.prerequisites))
        if re.fullmatch(re.escape(command) + r'\.sp\.compute\d+', e.id):
            e = replace(e, reads=e.reads + ((vector_ref, result_ref) if kind == 'value' else ()),
                        writes=e.writes + (result_ref,))
        if e.id == output:
            e = replace(e, reads=e.reads + (result_ref,))
        modified.append(e)
        if e.id == input_id:
            modified.append(setup)
    nested = modified
    inner_leases.extend((
        Lease(vector_region, 0, input_id, setup_id if kind == 'key' else command + f'.sp.compute{count-1}'),
        Lease(output_region, 0, command + '.sp.compute0' if kind == 'key' else setup_id, output),
    ))
    dmem = tuple(x for x in original.writes if x.startswith('scratch.sp_dmem@'))
    nested = [replace(e, writes=e.writes + dmem) if e.id == input_id else e for e in nested]
    done = replace(original, operation='fence', prerequisites=(output,), resources=(), service_ref=None)
    events = []
    for e in graph.events:
        if e.id == command:
            events.extend(nested)
            events.append(done)
        else:
            events.append(e)
    leases = tuple(replace(l, acquire=output) if l.region == 'scratch.raw' and l.acquire == command
                   else replace(l, acquire=input_id) if l.region == 'scratch.sp_dmem' and l.acquire == command
                   else l for l in graph.leases)
    return replace(graph, events=tuple(events), leases=leases + tuple(inner_leases), complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'actual asynchronous DMA and compute overlap',
                       'attention query and KV bank buffer ownership',
                   ))))
