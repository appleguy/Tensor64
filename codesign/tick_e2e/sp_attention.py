"""Source KV-overlay half-command DMA expansion; serialized, unpriced."""
from dataclasses import replace
import re

from .event_ir import Event, Graph
from .inventory import Quantity

SOURCE = 'benchmarks/n64/kernels/rsp_attention_kv.S:KeyDot_Run,ValueDot_Run'


def expand_half(graph: Graph, command: str) -> Graph:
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

    def add(name, operation, resource, size=None, *, reads=(), writes=()):
        nonlocal previous
        key = command + '.sp.' + name
        deps = original.prerequisites if previous is None else (previous,)
        nested.append(Event(key, operation, deps, (resource,), source, 'sp.attention.' + key,
                            Quantity(size, 'byte', 'SOURCE-CODE', source) if size is not None else None,
                            reads, writes))
        previous = key
        return key

    # Key query input is not yet represented by a guest-buffer lease. Value
    # weights do have one and are read by this input DMA.
    add('input', 'sp_input_dma_attention_vector', 'sp_dma', input_bytes, reads=original.reads)
    add('bank0', 'sp_input_dma_attention_bank', 'sp_dma', bank_bytes)
    for i in range(count):
        if i + 1 < count:
            add(f'bank{i+1}', 'sp_input_dma_attention_bank', 'sp_dma', bank_bytes)
        add(f'compute{i}', 'rsp_attention_chunk', 'rsp')
    output = add('output', 'sp_output_dma', 'sp_dma', output_bytes, writes=original.writes)
    done = replace(original, operation='fence', prerequisites=(output,), resources=(), service_ref=None)
    events = []
    for e in graph.events:
        if e.id == command:
            events.extend(nested)
            events.append(done)
        else:
            events.append(e)
    leases = tuple(replace(l, acquire=output) if l.region == 'scratch.raw' and l.acquire == command else l
                   for l in graph.leases)
    return replace(graph, events=tuple(events), leases=leases, complete=False,
                   omissions=tuple(dict.fromkeys(graph.omissions + (
                       'actual asynchronous DMA and compute overlap',
                       'attention query and KV bank buffer ownership',
                   ))))
