"""CP-SAT choice between unit/format variants of a numerics row.

Variants follow codesign/numerics_v1/float_alternatives.json: float on the CPU
FPU versus fixed point on the RSP, the latter paying conversion events and
CPU<->RSP handoffs. Prices here are explicit caller inputs; the defaults are
SYNTHETIC placeholders, not SIM-TICK or MEASURED-PHYS numbers.
"""
from dataclasses import dataclass

from .cpsat import solve
from .event_ir import Conversion, Event, FixedPointFormat, Graph, Handoff
from .inventory import Quantity

SYNTHETIC = 'SYNTHETIC'
SOURCE = 'codesign/numerics_v1/float_alternatives.json variant table'


@dataclass(frozen=True)
class Row:
    name: str          # float_alternatives.json op
    float_format: str
    fixed_format: str
    fixed_point: FixedPointFormat
    in_bytes: int      # CPU -> RSP handoff payload
    out_bytes: int     # RSP -> CPU handoff payload


Q8_8 = FixedPointFormat(True, 16, 8, 0, 'nearest_ties_even', 'saturate')
Q16 = FixedPointFormat(True, 32, 16, 0, 'nearest_ties_even', 'saturate')

ROWS = (
    Row('router_gate', 'f32', 'q8.8 -> q16.16', Q8_8, 40, 4),
    Row('rms_norm', 'f32', 's11 codes -> q16', Q16, 1024, 1024),
    Row('attention_softmax', 'f32', 'q8.8 -> q0.16', Q8_8, 64, 32),
)


def price(ticks, note='synthetic input'):
    return Quantity(ticks, 'cp0_tick', SYNTHETIC, f'{SOURCE}; {note}')


def default_prices(rows=ROWS):
    """SYNTHETIC per-variant prices; override any key to test a decision."""
    out = {}
    for r in rows:
        out[f'{r.name}.float'] = price(100)
        out[f'{r.name}.rsp'] = price(30)
        for k in ('conv_in', 'conv_out', 'send', 'recv'):
            out[f'{r.name}.{k}'] = price(10)
    return out


def build_graph(rows=ROWS) -> Graph:
    """One alt_group per row (choice 'cpu_float' or 'rsp_fixed'); rows run in sequence."""
    events, prev = [], ()
    for r in rows:
        n, g = r.name, r.name
        events.append(Event(f'{n}.float', n, prev, ('cpu',), 'variant_choice', f'{n}.float',
                            unit='VR4300 FPU', number_format=r.float_format, alt_group=g, alt_choice='cpu_float'))
        conv_in = Event(f'{n}.conv_in', n + '_convert', prev, ('cpu',), 'variant_choice', f'{n}.conv_in',
                        unit='VR4300 FPU', number_format=r.fixed_format, fixed_point=r.fixed_point,
                        conversion=Conversion('VR4300 FPU', r.float_format, r.fixed_format, r.in_bytes),
                        alt_group=g, alt_choice='rsp_fixed')
        send = Event(f'{n}.send', n + '_handoff', (conv_in.id,), ('sp_dma',), 'variant_choice', f'{n}.send',
                     handoff=Handoff('cpu', 'rsp', r.fixed_format, r.in_bytes), alt_group=g, alt_choice='rsp_fixed')
        work = Event(f'{n}.rsp', n, (send.id,), ('rsp',), 'variant_choice', f'{n}.rsp',
                     unit='RSP', number_format=r.fixed_format, fixed_point=r.fixed_point,
                     alt_group=g, alt_choice='rsp_fixed')
        recv = Event(f'{n}.recv', n + '_handoff', (work.id,), ('sp_dma',), 'variant_choice', f'{n}.recv',
                     handoff=Handoff('rsp', 'cpu', r.fixed_format, r.out_bytes), alt_group=g, alt_choice='rsp_fixed')
        conv_out = Event(f'{n}.conv_out', n + '_convert', (recv.id,), ('cpu',), 'variant_choice', f'{n}.conv_out',
                         unit='VR4300 FPU', number_format=r.float_format,
                         conversion=Conversion('VR4300 FPU', r.fixed_format, r.float_format, r.out_bytes),
                         alt_group=g, alt_choice='rsp_fixed')
        events += [conv_in, send, work, recv, conv_out]
        join = Event(f'{n}.join', n + '_join', (f'{n}.float', conv_out.id), (), 'variant_choice')
        events.append(join)
        prev = (join.id,)
    return Graph(tuple(events), complete=True)


def choose(prices=None, rows=ROWS, **kw):
    """Return ({row: 'cpu_float'|'rsp_fixed'}, makespan_ticks, ScheduleResult) under prices."""
    result = solve(build_graph(rows), default_prices(rows) if prices is None else prices, **kw)
    if result.status not in ('OPTIMAL', 'FEASIBLE'):
        raise ValueError(f'variant model {result.status}')
    return dict(result.choices), result.makespan, result
