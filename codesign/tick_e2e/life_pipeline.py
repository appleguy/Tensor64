"""Neural Life's existing tiled Tick example as canonical Tick event IR.

Caller-provided durations describe whole phases in CP0 ticks. They are not
inferred from PROFILE's wall intervals and do not establish an N64 prediction.
The model retains the example's single outstanding RSPQ command.
"""
from .event_ir import Event, Graph
from .inventory import Quantity


def build_life_pipeline(*, tiles: int, pack: int, dma_in: int, rsp: int,
                        dma_out: int, scatter: int, buffer_depth: int,
                        prefetch_distance: int):
    """Build a priced fixed candidate for the existing CP-SAT and Tick replay.

    A staging buffer is live from pack issue until scatter completes. The
    modulo reuse dependency prevents a later tile from overwriting it. Prefetch
    distance bounds how many tile preparations can get ahead of RSPQ issue;
    zero disables overlap, one permits the next tile after previous issue.
    Geometry, chunking and CPU/RSP split must be priced by the caller.
    """
    if type(tiles) is not int or tiles < 1:
        raise ValueError('tiles must be positive')
    if type(buffer_depth) is not int or buffer_depth < 1:
        raise ValueError('buffer depth must be positive')
    if type(prefetch_distance) is not int or prefetch_distance < 0:
        raise ValueError('prefetch distance must be nonnegative')
    durations = dict(pack=pack, dma_in=dma_in, rsp=rsp, dma_out=dma_out, scatter=scatter)
    if any(type(value) is not int or value < 0 for value in durations.values()):
        raise ValueError('durations must be nonnegative integer ticks')
    events, prices = [], {}
    resources = {'pack': ('cpu',), 'dma_in': ('sp_dma', 'rdram'),
                 'rsp': ('rsp',), 'dma_out': ('sp_dma', 'rdram'), 'scatter': ('cpu',)}

    def add(phase, tile, deps):
        name = f'{phase}:{tile}'
        events.append(Event(name, phase, tuple(dict.fromkeys(deps)), resources[phase],
                            'life_tick_example', service_ref=name))
        prices[name] = Quantity(durations[phase], 'cp0_tick', 'SIM-UNVALIDATED',
                                'caller-supplied Life phase duration')

    for tile in range(tiles):
        deps = []
        if tile:
            deps.append(f'pack:{tile-1}')
        if tile >= buffer_depth:
            deps.append(f'scatter:{tile-buffer_depth}')
        if tile and not prefetch_distance:
            deps.append(f'scatter:{tile-1}')
        elif tile >= prefetch_distance > 0:
            deps.append(f'dma_in:{tile-prefetch_distance}')
        add('pack', tile, deps)
        deps = [f'pack:{tile}']
        if tile:
            deps.append(f'scatter:{tile-1}')
        add('dma_in', tile, deps)
        add('rsp', tile, [f'dma_in:{tile}'])
        add('dma_out', tile, [f'rsp:{tile}'])
        add('scatter', tile, [f'dma_out:{tile}'])
    return Graph(tuple(events), complete=True), prices
