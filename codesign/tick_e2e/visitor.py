"""Optional visitor boundaries for a conditional G3 single-token scenario.

Cart BPE and piece lookup have data-dependent CPU/PI suboperations; the opaque
service events intentionally have no resource claims and cannot be scheduled.
The returned graph remains partial until those operations are expanded using a
specific tokenizer trace. EOS and redraw are explicit caller-selected paths.
"""
from dataclasses import replace

from .event_ir import Event, Graph

TOKENIZER_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_encode.c:visitor_cart_encode'
CART_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c:demo_token_bytes,cart_read'
BACKEND_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_backend.c:visitor_backend_next'
GUEST_SOURCE = 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_guest_driver.inc:visitor_guest_step'
DRAW_SOURCE = 'benchmarks/n64/convention_demo_v1/main.c:draw'


def attach_visitor(graph: Graph, *, encode_prompt: bool, eos: bool, redraw: bool) -> Graph:
    if any(type(x) is not bool for x in (encode_prompt, eos, redraw)):
        raise ValueError('visitor scenario flags must be boolean')
    if graph.complete:
        raise ValueError('visitor expansion requires unpriced partial graph')
    names = {event.id for event in graph.events}
    required = {'token.begin', 'token.input_id', 'token.sample_t75', 'token.bookkeeping_and_sync'}
    if not required <= names or any(x.startswith('visitor.') for x in names):
        raise ValueError('expected a single unmodified token graph')
    events = list(graph.events)
    sample_i = next(i for i, event in enumerate(events) if event.id == 'token.sample_t75')
    sample = events[sample_i]
    # The visitor driver quiesces the chain before returning q6 to its sampler.
    events.append(Event('visitor.chain_quiesce', 'chain_quiesce_opaque',
                        sample.prerequisites, (), GUEST_SOURCE, 'visitor.chain_quiesce'))
    events[sample_i] = replace(sample, prerequisites=('visitor.chain_quiesce',))
    if encode_prompt:
        pos = next(i for i, event in enumerate(events) if event.id == 'token.input_id')
        if events[pos].operation != 'external_input':
            raise ValueError('prompt encoding requires an external input token')
        events[pos] = replace(events[pos], operation='fence',
                              prerequisites=('visitor.prompt_encode',), source=TOKENIZER_SOURCE)
        events.extend((
            Event('visitor.prompt_bytes', 'external_input', (), (), TOKENIZER_SOURCE),
            Event('visitor.prompt_encode', 'tokenizer_encode_opaque',
                  ('token.begin', 'visitor.prompt_bytes'), (), TOKENIZER_SOURCE,
                  'visitor.prompt_encode'),
        ))
    output = 'token.bookkeeping_and_sync'
    if not eos:
        # visitor_cart_pi explicitly requires a quiescent model PI/SD scheduler.
        events.append(Event('visitor.piece_lookup', 'cart_piece_lookup_opaque',
                            (output, 'token.sample_t75'), (), CART_SOURCE,
                            'visitor.piece_lookup'))
        events.append(Event('visitor.sanitize_piece', 'sanitize_piece',
                            ('visitor.piece_lookup',), ('cpu',), BACKEND_SOURCE,
                            'visitor.sanitize_piece'))
        output = 'visitor.sanitize_piece'
    if redraw:
        events.append(Event('visitor.draw', 'visitor_draw', (output,), ('cpu',),
                            DRAW_SOURCE, 'visitor.draw'))
        output = 'visitor.draw'
    events.append(Event('visitor.done', 'fence', (output,), (), BACKEND_SOURCE))
    omissions = tuple(x for x in graph.omissions if x != 'optional UI and tokenizer execution')
    if encode_prompt or not eos:
        omissions += ('visitor tokenizer data-dependent PI/CPU decomposition',)
    omissions += ('visitor chain-quiesce PI/CPU decomposition',)
    if redraw:
        omissions += ('visitor display and interrupt resource coverage',)
    return Graph(tuple(events), graph.leases, omissions=omissions)
