"""Successful source-backed setup load of the combined G3 head asset.

The ROM address is scenario input from DFS, not placement certification. This
models the head's actual load_asset DMA chunk boundaries and cache invalidate;
allocation, DFS lookup, chunk setup and PI timing remain unpriced.
"""
from dataclasses import replace

from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .resident_assets import ASSET_EXTENTS, ROUTER_BYTES

SOURCE = 'benchmarks/n64/heldout_x5_v6/x5v6_common.h:load_asset'


def stage_head(graph: Graph, *, rom_base: int) -> Graph:
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    a, b = ASSET_EXTENTS['head_a'][0], ASSET_EXTENTS['head_b'][0]
    total = a + b
    if (type(rom_base) is not int or rom_base < 0x10000000
            or rom_base + total > 0x13fe0000
            or (rom_base < 0x13900000 and rom_base + total > 0x13800000)):
        raise ValueError('invalid G3 head image address')
    by = {e.id: e for e in graph.events}
    leases = [l for l in graph.leases if l.region in ('resident.head_a', 'resident.head_b')]
    if len(leases) != 2 or len({l.region for l in leases}) != 2:
        raise ValueError('expected both resident head slices')
    leases.sort(key=lambda l: l.region)
    witnesses = [by[l.acquire] for l in leases]
    if any(e.operation != 'external_input' or e.prerequisites or e.resources for e in witnesses):
        raise ValueError('expected unstaged resident setup witnesses')
    if any(e.id.startswith('head_setup.') for e in graph.events):
        raise ValueError('head setup already present')
    refs = tuple(f'{l.region}@{l.generation}' for l in leases)
    prior_setup = (('norm_setup.convert',) if 'norm_setup.convert' in by else
                   ('engram_setup.invalidate',) if 'engram_setup.invalidate' in by else ())
    lookup = Event('head_setup.dfs_lookup', 'setup_dfs_lookup', prior_setup, ('cpu',), SOURCE,
                   'g3.setup_dfs_lookup')
    alloc = Event('head_setup.allocation', 'setup_allocation', (lookup.id,), ('cpu',), SOURCE,
                  'g3.setup_allocation')
    previous = alloc.id
    transfers = []
    done = 0
    while done < total:
        size = min(total - done, 65536 - ((rom_base + done) & 65535))
        writes = tuple(ref for ref, start, end in ((refs[0], 0, a), (refs[1], a, total))
                       if done < end and done + size > start)
        key = f'head_setup.pi{len(transfers) // 2}'
        prep = f'head_setup.chunk_prepare{len(transfers) // 2}'
        transfers.append(Event(prep, 'setup_chunk_prepare', (previous,), ('cpu',), SOURCE,
                               'g3.setup_chunk_prepare'))
        transfers.append(Event(key, 'head_setup_pi_chunk', (prep,), ('pi',), SOURCE,
                               'g3.head_setup_pi_chunk', Quantity(size, 'byte', 'SOURCE-CODE', SOURCE),
                               writes=writes))
        previous = key
        done += size
    inv = Event('head_setup.invalidate', 'cache_invalidate', (previous,), ('cpu',), SOURCE,
                'g3.head_setup_cache_invalidate',
                Quantity((total + 63) & ~63, 'byte', 'SOURCE-CODE', SOURCE), reads=refs)
    replacements = {e.id: replace(e, operation='fence', prerequisites=(inv.id,)) for e in witnesses}
    head_a = next(l for l in leases if l.region == 'resident.head_a')
    suffix = 'token.asset_ready.head_a'
    if not head_a.acquire.endswith(suffix):
        raise ValueError('unrecognized resident witness')
    begin_id = head_a.acquire[:-len(suffix)] + 'token.begin'
    if begin_id not in by:
        raise ValueError('missing token start')
    begin = by[begin_id]
    replacements[begin_id] = replace(begin, prerequisites=begin.prerequisites + (inv.id,))
    return replace(graph, events=tuple(replacements.get(e.id, e) for e in graph.events)
                   + (lookup, alloc, *transfers, inv),
                   leases=tuple(replace(l, acquire=alloc.id) if l in leases else l for l in graph.leases),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'head setup DFS address, allocator and successful PI scenario certification',
                       'head setup cache and PI service prices',
                   ))))


def stage_engram(graph: Graph, *, rom_base: int) -> Graph:
    """Model successful main() load_asset of engram_kv_fused.bin before cases."""
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    size = ASSET_EXTENTS['engram'][0]
    # DFS provides a nonzero uint32 address; this load has no G3-specific ROM
    # aperture/alignment checks. Overflow cannot describe a valid image.
    if type(rom_base) is not int or rom_base <= 0 or rom_base + size > 0x100000000:
        raise ValueError('invalid Engram DFS image address')
    by = {e.id: e for e in graph.events}
    leases = [l for l in graph.leases if l.region == 'resident.engram']
    if len(leases) != 1:
        raise ValueError('expected resident Engram matrix')
    lease = leases[0]
    witness = by[lease.acquire]
    if (witness.operation != 'external_input' or witness.prerequisites or witness.resources
            or any(e.id.startswith('engram_setup.') for e in graph.events)):
        raise ValueError('expected unstaged Engram setup witness')
    ref = f'{lease.region}@{lease.generation}'
    lookup = Event('engram_setup.dfs_lookup', 'setup_dfs_lookup', (), ('cpu',), SOURCE,
                   'g3.setup_dfs_lookup')
    alloc = Event('engram_setup.allocation', 'setup_allocation', (lookup.id,), ('cpu',), SOURCE,
                  'g3.setup_allocation')
    previous = alloc.id
    transfers = []
    done = 0
    while done < size:
        chunk = min(size - done, 65536 - ((rom_base + done) & 65535))
        key = f'engram_setup.pi{len(transfers) // 2}'
        prep = f'engram_setup.chunk_prepare{len(transfers) // 2}'
        transfers.append(Event(prep, 'setup_chunk_prepare', (previous,), ('cpu',), SOURCE,
                               'g3.setup_chunk_prepare'))
        transfers.append(Event(key, 'engram_setup_pi_chunk', (prep,), ('pi',), SOURCE,
                               'g3.engram_setup_pi_chunk', Quantity(chunk, 'byte', 'SOURCE-CODE', SOURCE),
                               writes=(ref,)))
        previous = key
        done += chunk
    inv = Event('engram_setup.invalidate', 'cache_invalidate', (previous,), ('cpu',), SOURCE,
                'g3.engram_setup_cache_invalidate',
                Quantity((size + 63) & ~63, 'byte', 'SOURCE-CODE', SOURCE), reads=(ref,))
    suffix = 'token.asset_ready.engram'
    if not witness.id.endswith(suffix):
        raise ValueError('unrecognized Engram witness')
    begin_id = witness.id[:-len(suffix)] + 'token.begin'
    if begin_id not in by:
        raise ValueError('missing token start')
    begin = by[begin_id]
    changes = {witness.id: replace(witness, operation='fence', prerequisites=(inv.id,)),
               begin_id: replace(begin, prerequisites=begin.prerequisites + (inv.id,))}
    if 'head_setup.dfs_lookup' in by:
        head = by['head_setup.dfs_lookup']
        changes[head.id] = replace(head, prerequisites=head.prerequisites + (inv.id,))
    return replace(graph, events=tuple(changes.get(e.id, e) for e in graph.events) + (lookup, alloc, *transfers, inv),
                   leases=tuple(replace(l, acquire=alloc.id) if l == lease else l for l in graph.leases),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'Engram setup DFS address, allocator and successful PI scenario certification',
                       'Engram setup cache and PI service prices',
                   ))))


def stage_router(graph: Graph, *, rom_base: int) -> Graph:
    """Model the successful trained-router load, endian conversion and setup route."""
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    # Pinned G3 export validation checks this exact file extent.
    size = ROUTER_BYTES
    extent_source = 'benchmarks/n64/g3_champ16k_runtime_v1/validate_export.py:validate'
    if type(rom_base) is not int or rom_base <= 0 or rom_base + size > 0x100000000:
        raise ValueError('invalid router DFS image address')
    by = {e.id: e for e in graph.events}
    leases = [l for l in graph.leases if l.region == 'resident.router']
    if len(leases) != 1 or 'head_setup.invalidate' not in by:
        raise ValueError('router setup requires resident router and staged head')
    lease = leases[0]
    witness = by[lease.acquire]
    if (witness.operation != 'external_input' or witness.prerequisites or witness.resources
            or any(e.id.startswith('router_setup.') for e in graph.events)):
        raise ValueError('expected unstaged router setup witness')
    ref = f'{lease.region}@{lease.generation}'
    lookup = Event('router_setup.dfs_lookup', 'setup_dfs_lookup', ('head_setup.invalidate',),
                   ('cpu',), SOURCE, 'g3.setup_dfs_lookup')
    alloc = Event('router_setup.allocation', 'setup_allocation', (lookup.id,), ('cpu',), SOURCE,
                  'g3.setup_allocation')
    previous = alloc.id
    transfers = []
    done = 0
    while done < size:
        chunk = min(size - done, 65536 - ((rom_base + done) & 65535))
        index = len(transfers) // 2
        prep = f'router_setup.chunk_prepare{index}'
        transfers.append(Event(prep, 'setup_chunk_prepare', (previous,), ('cpu',), SOURCE,
                               'g3.setup_chunk_prepare'))
        key = f'router_setup.pi{index}'
        transfers.append(Event(key, 'router_setup_pi_chunk', (prep,), ('pi',), SOURCE,
                               'g3.router_setup_pi_chunk', Quantity(chunk, 'byte', 'SOURCE-CODE', SOURCE),
                               writes=(ref,)))
        previous = key
        done += chunk
    inv = Event('router_setup.invalidate', 'cache_invalidate', (previous,), ('cpu',), SOURCE,
                'g3.router_setup_cache_invalidate',
                Quantity((size + 63) & ~63, 'byte', 'SOURCE-CODE', extent_source), reads=(ref,))
    setup_source = 'benchmarks/n64/g3_champ16k_runtime_v1/guest_binding.h:g3_setup,g3_router_native'
    native = Event('router_setup.native', 'router_native', (inv.id,), ('cpu',), setup_source,
                   'g3.router_native', reads=(ref,), writes=(ref,))
    route = Event('router_setup.initial_route', 'trained_router_setup', (native.id,), ('cpu',), setup_source,
                  'g3.router_setup_initial_route', reads=(ref,))
    suffix = 'token.asset_ready.router'
    if not witness.id.endswith(suffix):
        raise ValueError('unrecognized router witness')
    begin_id = witness.id[:-len(suffix)] + 'token.begin'
    if begin_id not in by:
        raise ValueError('missing token start')
    begin = by[begin_id]
    changes = {witness.id: replace(witness, operation='fence', prerequisites=(route.id,)),
               begin_id: replace(begin, prerequisites=begin.prerequisites + (route.id,))}
    initial_id = witness.id[:-len(suffix)] + 'token.setup_routes_published'
    if initial_id in by:
        initial = by[initial_id]
        if initial.operation != 'external_input':
            raise ValueError('unexpected setup route state')
        changes[initial_id] = replace(initial, operation='fence', prerequisites=(route.id,))
    return replace(graph, events=tuple(changes.get(e.id, e) for e in graph.events)
                   + (lookup, alloc, *transfers, inv, native, route),
                   leases=tuple(replace(l, acquire=alloc.id) if l == lease else l for l in graph.leases),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'router setup DFS address, allocator and successful PI scenario certification',
                       'router setup CPU, cache and PI service prices',
                   ))))


def stage_engram_norms(graph: Graph, *, rom_base: int) -> Graph:
    """Load raw big-endian norms and convert into the distinct resident array."""
    if not isinstance(graph, Graph):
        raise TypeError('graph required')
    size = 2 * 512 * 4
    if type(rom_base) is not int or rom_base <= 0 or rom_base + size > 0x100000000:
        raise ValueError('invalid Engram norms DFS image address')
    by = {e.id: e for e in graph.events}
    leases = [l for l in graph.leases if l.region == 'resident.engram_norms']
    if len(leases) != 1 or 'engram_setup.invalidate' not in by:
        raise ValueError('norm setup requires resident norms and staged Engram')
    lease = leases[0]
    witness = by[lease.acquire]
    if (witness.operation != 'external_input' or witness.prerequisites or witness.resources
            or any(e.id.startswith('norm_setup.') for e in graph.events)):
        raise ValueError('expected unstaged norm setup witness')
    source = 'benchmarks/n64/heldout_x5_v6/x5v6_main.c:main'
    lookup = Event('norm_setup.dfs_lookup', 'setup_dfs_lookup', ('engram_setup.invalidate',),
                   ('cpu',), SOURCE, 'g3.setup_dfs_lookup')
    alloc = Event('norm_setup.raw_allocation', 'setup_allocation', (lookup.id,), ('cpu',), SOURCE,
                  'g3.setup_allocation')
    raw_ref = 'setup.engram_norms_raw@0'
    dst_ref = f'{lease.region}@{lease.generation}'
    previous = alloc.id
    transfers = []
    done = 0
    while done < size:
        chunk = min(size - done, 65536 - ((rom_base + done) & 65535))
        index = len(transfers) // 2
        prep = f'norm_setup.chunk_prepare{index}'
        transfers.append(Event(prep, 'setup_chunk_prepare', (previous,), ('cpu',), SOURCE,
                               'g3.setup_chunk_prepare'))
        key = f'norm_setup.pi{index}'
        transfers.append(Event(key, 'norm_setup_pi_chunk', (prep,), ('pi',), SOURCE,
                               'g3.norm_setup_pi_chunk', Quantity(chunk, 'byte', 'SOURCE-CODE', SOURCE),
                               writes=(raw_ref,)))
        previous = key
        done += chunk
    inv = Event('norm_setup.invalidate', 'cache_invalidate', (previous,), ('cpu',), SOURCE,
                'g3.norm_setup_cache_invalidate', Quantity(size, 'byte', 'SOURCE-CODE', source), reads=(raw_ref,))
    dest = Event('norm_setup.native_allocation', 'setup_allocation', (inv.id,), ('cpu',), source,
                 'g3.norm_setup_native_allocation')
    convert = Event('norm_setup.convert', 'norms_native_conversion', (dest.id,), ('cpu',), source,
                    'g3.norms_native_conversion', reads=(raw_ref,), writes=(dst_ref,))
    suffix = 'token.asset_ready.engram_norms'
    if not witness.id.endswith(suffix):
        raise ValueError('unrecognized Engram norms witness')
    begin_id = witness.id[:-len(suffix)] + 'token.begin'
    if begin_id not in by:
        raise ValueError('missing token start')
    begin = by[begin_id]
    # The source never frees norms_raw after converting it. Keep its allocation
    # live through the observation horizon, not merely through its last read.
    release_suffix = 'token.engram_apply'
    if not lease.release.endswith(release_suffix):
        raise ValueError('unrecognized Engram norms lifetime')
    raw_end = lease.release[:-len(release_suffix)] + 'token.bookkeeping_and_sync'
    if raw_end not in by:
        raise ValueError('missing final token bookkeeping')
    changes = {witness.id: replace(witness, operation='fence', prerequisites=(convert.id,)),
               begin_id: replace(begin, prerequisites=begin.prerequisites + (convert.id,))}
    if 'head_setup.dfs_lookup' in by:
        head = by['head_setup.dfs_lookup']
        changes[head.id] = replace(head, prerequisites=head.prerequisites + (convert.id,))
    return replace(graph, events=tuple(changes.get(e.id, e) for e in graph.events)
                   + (lookup, alloc, *transfers, inv, dest, convert),
                   leases=tuple(replace(l, acquire=dest.id) if l == lease else l for l in graph.leases)
                   + (Lease('setup.engram_norms_raw', 0, alloc.id, raw_end),),
                   complete=False, omissions=tuple(dict.fromkeys(graph.omissions + (
                       'Engram norms setup DFS address, allocations and successful PI scenario certification',
                       'Engram norms setup CPU, cache and PI service prices',
                       'raw Engram norms allocation remains live beyond the observed token sequence',
                   ))))
