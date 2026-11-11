"""Compose source-backed token graphs with globally rotating ring ownership.

By default the sequence waits for token completion before starting the next.
An opt-in ring-prefetch sensitivity allows only first-ring weight loads to
issue after their prior-token buffer retirees, without waiting for input.
External input edges are replaced with the prior token's sampler, history and route outputs.
"""
from __future__ import annotations

from dataclasses import replace
import re

from . import g3_recipe
from .compiler import compile_token_graph
from .event_ir import Graph, Lease
from .spec import Spec

_RING = re.compile(r'ring(\d+)\.(shared|expert)@(\d+)')
LOADS_PER_TOKEN = 10  # 5 groups x 2 source-backed layers


def _region(ref: str, token: int, scratch_base: dict[str, int]) -> str:
    name, sep, generation = ref.rpartition('@')
    if sep and name.startswith('resident.'):
        return ref
    if sep and name in scratch_base:
        return f'{name}@{scratch_base[name] + int(generation)}'
    match = _RING.fullmatch(ref)
    if not match:
        # Kernel-local activation/raw/DMEM lifetimes are namespaced rather
        # than accidentally aliased to another token's scratch allocation.
        return f't{token}.{ref}'
    slot, phase, generation = int(match[1]), match[2], int(match[3])
    absolute_load = token * LOADS_PER_TOKEN + generation * g3_recipe.RING_SLOTS + slot
    return f'ring{absolute_load % g3_recipe.RING_SLOTS}.{phase}@{absolute_load // g3_recipe.RING_SLOTS}'


def compile_sequence(spec: Spec, count: int, *, first_token: bool = True, sd_job: bool = False,
                     input_rows: tuple[tuple[int, int], ...] | None = None,
                     full_dma: bool = False, dma_overlap: bool = False,
                     reuse_input_cache: bool = False, resident_assets: bool = False,
                     cache_hit_priority: bool = False, input_handoff: str = 'irq',
                     cross_token_prefetch: bool = False, expanded_g3: bool = False) -> Graph:
    if type(count) is not int or count < 1:
        raise ValueError('token count must be a positive integer')
    if type(first_token) is not bool:
        raise ValueError('first_token must be boolean')
    if type(cross_token_prefetch) is not bool or type(expanded_g3) is not bool:
        raise TypeError('cross_token_prefetch and expanded_g3 must be boolean')
    if expanded_g3 and full_dma:
        raise ValueError('expanded_g3 and full_dma cannot both expand the graph')
    if type(sd_job) is not bool:
        raise TypeError('sd_job must be boolean')
    if cross_token_prefetch and (sd_job or input_rows is not None):
        raise ValueError('cross-token prefetch does not yet model input/SD handoff')
    if input_rows is not None and (not isinstance(input_rows, tuple) or len(input_rows) != count
                                   or any(not isinstance(row, tuple) or len(row) != 2 for row in input_rows)):
        raise ValueError('input_rows must provide one scenario per token')
    if type(reuse_input_cache) is not bool:
        raise TypeError('reuse_input_cache must be boolean')
    if input_handoff not in ('irq', 'polled_idle'):
        raise ValueError('invalid input handoff')
    if input_handoff != 'irq' and input_rows is None:
        raise ValueError('input handoff scenario requires concrete input rows')
    if type(cache_hit_priority) is not bool:
        raise TypeError('cache_hit_priority must be boolean')
    if cache_hit_priority and not reuse_input_cache:
        raise ValueError('cache-hit priority requires cache reuse')
    if reuse_input_cache and input_rows is None:
        raise ValueError('cache reuse requires concrete input rows')
    options = dict(sd_job=sd_job, full_dma=full_dma, dma_overlap=dma_overlap,
                   resident_assets=resident_assets)
    if input_rows is None:
        graphs = [compile_token_graph(spec, first_token=first_token, **options)]
        if count > 1:
            graphs.append(compile_token_graph(spec, first_token=False, **options))
    else:
        graphs = [compile_token_graph(spec, first_token=first_token if i == 0 else False,
                                      input_row=None if reuse_input_cache and i > 0 and row == input_rows[i - 1] else row,
                                      input_cache_hit=reuse_input_cache and i > 0 and row == input_rows[i - 1],
                                      input_priority=cache_hit_priority and i > 0 and row == input_rows[i - 1],
                                      input_handoff=('irq' if reuse_input_cache and i > 0 and row == input_rows[i - 1]
                                                     else input_handoff),
                                      **options)
                  for i, row in enumerate(input_rows)]
    if expanded_g3:
        # Diagnostic only: expand before namespacing, so geometry and priced
        # operation IDs remain those of the source-backed single-token DAG.
        from .full_expansion import expand_all
        graphs = [expand_all(g, overlap=True) for g in graphs]
    events = []; leases = []; scratch_base = {'scratch.raw': 0, 'scratch.kdots': 0, 'scratch.sp_dmem': 0}
    if input_rows is not None:
        scratch_base['input.row'] = 0
    if sd_job:
        scratch_base.update({f'sd.row{i}': 0 for i in range(8)})
    for token in range(count):
        graph = graphs[token] if input_rows is not None else graphs[0] if token == 0 else graphs[1]
        prefix = f't{token}.'
        for event in graph.events:
            dependencies = tuple(prefix + x for x in event.prerequisites)
            operation = event.operation
            if token:
                prior = f't{token - 1}.'
                boundary = {
                    'token.begin': 'token.bookkeeping_and_sync',
                    'token.prior_routes_published': 'token.next_routes_published',
                    'token.input_id': 'token.sample_t75',
                    'token.input_history': 'token.history_observe',
                }
                if event.id.startswith('token.asset_ready.'):
                    dependencies += ('t0.' + event.id,)
                    operation = 'fence'
                if event.id == 'token.input_cached_row':
                    dependencies += (prior + 'token.input_decode',)
                    operation = 'fence'
                if event.id in boundary:
                    dependencies += (prior + boundary[event.id],)
                    if operation == 'external_input':
                        operation = 'fence'
                if cross_token_prefetch:
                    # The last three ring loads of the previous token occupy
                    # the exact slots reused by this token's first three.
                    # Weight addressing needs prior published routes, not this
                    # token's sampled input; each phase waits for its own slot.
                    m = re.fullmatch(r'load(\d\d)\.(shared|expert_allowed)', event.id)
                    if m and int(m[1]) < g3_recipe.RING_SLOTS:
                        previous_load = LOADS_PER_TOKEN - g3_recipe.RING_SLOTS + int(m[1])
                        previous_pass = 4 * (previous_load // 2) + 2 + previous_load % 2
                        release = ('shared_retired' if m[2] == 'shared' and not g3_recipe.WHOLE_SLOT_RELEASE else 'retired')
                        dependencies = tuple(x for x in dependencies if x != prefix + 'token.input_decode')
                        dependencies += (prefix + 'token.prior_routes_published',
                                         prior + f'p{previous_pass:02d}.{release}')
            # The interrupt chain finalizes both phases before the next load.
            # The PI mutex alone permits a later shared transfer to overtake a
            # deferred expert phase when its previous slot is still in use.
            if cross_token_prefetch:
                load = re.fullmatch(r'load(\d\d)\.shared', event.id)
                if load:
                    index = int(load[1])
                    if index:
                        dependencies += (prefix + f'load{index - 1:02d}.expert',)
                    elif token:
                        dependencies += (f't{token - 1}.load09.expert',)
            events.append(replace(event, id=prefix + event.id, operation=operation,
                                  prerequisites=dependencies,
                                  service_ref=(prefix + event.service_ref if event.service_ref else None),
                                  triggered_by=(prefix + event.triggered_by if event.triggered_by else None),
                                  alt_group=(prefix + event.alt_group if event.alt_group else None),
                                  reads=tuple(_region(x, token, scratch_base) for x in event.reads),
                                  writes=tuple(_region(x, token, scratch_base) for x in event.writes)))
        for lease in graph.leases:
            if lease.region.startswith('resident.'):
                continue
            ref = _region(f'{lease.region}@{lease.generation}', token, scratch_base)
            region, gen = ref.rsplit('@', 1)
            leases.append(Lease(region, int(gen), prefix + lease.acquire, prefix + lease.release))
        for name in scratch_base:
            scratch_base[name] += sum(lease.region == name for lease in graph.leases)
    if resident_assets:
        for lease in graphs[0].leases:
            if lease.region.startswith('resident.'):
                leases.append(Lease(lease.region, 0, 't0.' + lease.acquire,
                                    f't{count - 1}.' + lease.release))
    omissions = tuple(dict.fromkeys(x for graph in graphs for x in graph.omissions
                                   if x != 'cross-token ring ownership and scheduling'))
    # Both scenarios remain partial; neither models all arbitration and waits.
    omissions += (('cross-token prefetch timing / runtime arbitration not captured',)
                  if cross_token_prefetch else ('cross-token prefetch alternatives',))
    if cache_hit_priority:
        omissions += ('input priority behavior on cache misses and alternate policies',)
    return Graph(tuple(events), tuple(leases), omissions=omissions)
