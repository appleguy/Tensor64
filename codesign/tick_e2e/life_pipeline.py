"""Neural Life's existing tiled Tick example as canonical Tick event IR.

Caller-provided durations describe whole phases in CP0 ticks. They are not
inferred from PROFILE's wall intervals and do not establish an N64 prediction.
The model retains the example's single outstanding RSPQ command.
"""
from .event_ir import Event, Graph
from .inventory import Quantity


def build_life_pipeline(*, tiles: int, pack: int, dma_in: int, rsp: int,
                        dma_out: int, scatter: int, buffer_depth: int,
                        prefetch_distance: int, source_order: bool = False):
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
    if type(source_order) is not bool:
        raise ValueError('source_order must be boolean')
    if source_order and (buffer_depth != 2 or prefetch_distance != 1):
        raise ValueError('source ordering requires two buffers and one-tile prefetch')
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
            deps.append(f'submit:{tile-prefetch_distance}')
        add('pack', tile, deps)
        deps = [f'pack:{tile}']
        if tile:
            deps.append(f'scatter:{tile-1}')
        events.append(Event(f'submit:{tile}', 'submit_fence', tuple(deps), (),
                            'life_rsp_step_band'))
        add('dma_in', tile, [f'submit:{tile}'])
        add('rsp', tile, [f'dma_in:{tile}'])
        add('dma_out', tile, [f'rsp:{tile}'])
        scatter_deps = [f'dma_out:{tile}']
        if source_order and tile + 1 < tiles:
            scatter_deps.append(f'pack:{tile+1}')
        add('scatter', tile, scatter_deps)
    return Graph(tuple(events), complete=True), prices


def build_v18_band(*, pack: int, dma_in: int, rsp: int, dma_out: int, scatter: int):
    """Build one V18 five-band fine step with the checked-in 64x8 ABI.

    Source: experiments/neural_life/rsp_fine.h and V18 main.c's
    life_rsp_step_band. Two input/output pairs reserve 5,696 bytes. The
    individual service durations remain caller supplied and unvalidated.
    A band ends after six tiles; palette/painting and other frame work are
    outside this graph, and the graph is not a full-frame model.
    """
    return build_life_pipeline(tiles=6, pack=pack, dma_in=dma_in, rsp=rsp,
                               dma_out=dma_out, scatter=scatter,
                               buffer_depth=2, prefetch_distance=1,
                               source_order=True)


def compare_life_candidates(candidates, *, staging_bytes_per_buffer, staging_budget_bytes,
                            time_limit_seconds=10.0):
    """Evaluate explicitly priced candidate dictionaries without extrapolation.

    Each candidate supplies name and build_life_pipeline arguments. Candidates
    must describe equivalent work before their timings can be compared. The
    budget accounts only for staging buffers, not other N64 memory use. Tick
    uses its own issue policy; its result is not the CP-SAT witness replay.
    """
    from .cpsat import solve
    from .replay import replay

    if (type(staging_bytes_per_buffer) is not int or staging_bytes_per_buffer <= 0 or
            type(staging_budget_bytes) is not int or staging_budget_bytes < 0):
        raise ValueError('invalid staging budget')
    if not candidates or len({c['name'] for c in candidates}) != len(candidates):
        raise ValueError('candidates must have unique names')
    reports = []
    for candidate in candidates:
        params = dict(candidate)
        name = params.pop('name')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('candidate name must be nonempty')
        graph, prices = build_life_pipeline(**params)
        staging_bytes = params['buffer_depth'] * staging_bytes_per_buffer
        if staging_bytes > staging_budget_bytes:
            reports.append(dict(name=name, status='STAGING_BUDGET_EXCEEDED',
                                staging_bytes=staging_bytes, evidence='SIM-UNVALIDATED'))
            continue
        result = solve(graph, prices, time_limit_seconds=time_limit_seconds)
        report = dict(name=name, status=result.status, staging_bytes=staging_bytes,
                      evidence='SIM-UNVALIDATED')
        if result.makespan is not None:
            spans = replay(graph, prices)
            tick_end = max((span.end for span in spans), default=0)
            busy = {resource: sum(span.end - span.start for span in spans
                                  if resource in span.resources)
                    for resource in ('cpu', 'rsp', 'sp_dma', 'rdram')}
            cpu = [(s.start, s.end) for s in spans if 'cpu' in s.resources]
            rsp = [(s.start, s.end) for s in spans if 'rsp' in s.resources]
            overlap = i = j = 0
            while i < len(cpu) and j < len(rsp):
                a_start, a_end = cpu[i]
                b_start, b_end = rsp[j]
                overlap += max(0, min(a_end, b_end) - max(a_start, b_start))
                if a_end <= b_end:
                    i += 1
                else:
                    j += 1
            report.update(cpsat_makespan_ticks=result.makespan,
                          cpsat_bound_ticks=result.objective_bound,
                          cpsat_optimal=result.optimal, tick_makespan_ticks=tick_end,
                          tick_gap_to_bound_ticks=tick_end-result.objective_bound,
                          tick_busy_ticks=busy,
                          tick_utilization={r: value/tick_end if tick_end else 0.0
                                            for r, value in busy.items()},
                          tick_cpu_rsp_overlap_ticks=overlap)
        reports.append(report)
    return reports
