"""Manifest-driven ring candidates for the existing CP-SAT/placement/Tick path.

The caller supplies the actual compute DAG, consumer IDs, routes, prices and
tensor extents. This module adds transfer/ownership structure, never estimates
kernel timing or changes recurrent activation order. All reports remain
SIM-UNVALIDATED. A descriptor chunk is not automatically a smaller live buffer:
real chunk streaming requires separate blocks with exact consumers; a second
visit that reloads a block must appear as another block and pays again.
"""
from dataclasses import dataclass, replace
from collections import defaultdict

from .cpsat import Candidate
from .event_ir import Event, Graph, Lease
from .inventory import Quantity
from .placement import Buffer
from .spec import UnpricedService

SOURCE = 'ring_pipeline.py:explicit source consumer manifest'


@dataclass(frozen=True)
class RingBlock:
    """One materialization, retained through every declared consumer.

    Repeated blocks may name the same tensor/range: they are separate refills.
    wire_bytes includes codec metadata and padding; decoded size includes the
    scales/metadata consumed by the kernel. Route/address dependencies gate
    only this block, allowing route-independent shared blocks to issue early.
    """
    name: str
    tensor: str
    pool: str
    offset: int
    size: int
    wire_bytes: int
    consumers: tuple[str, ...]
    ready_after: tuple[str, ...] = ()
    transform: str = 'direct'


@dataclass(frozen=True)
class RingConfig:
    slots: tuple[tuple[str, int], ...]
    descriptor_bytes: int
    lookahead: int
    order: str = 'fifo'
    issue_sequence: tuple[str, ...] = ()
    resident: tuple[str, ...] = ()
    ready_groups: tuple[tuple[str, ...], ...] = ()
    retire_groups: tuple[tuple[str, ...], ...] = ()
    alignment: int = 16


def descriptor_sizes(size, limit):
    """Exact nonempty descriptor sizes, including the final tail."""
    if type(size) is not int or size <= 0 or type(limit) is not int or limit <= 0:
        raise ValueError('descriptor size and limit must be positive integers')
    return tuple(min(limit, size - offset) for offset in range(0, size, limit))


def build_candidate(name, compute, compute_prices, blocks, config, *, tensor_bytes,
                    price, capacity, work_id, base_buffers=(), memory_spaces=None,
                    resident_ready=None):
    """Bind a checked consumer manifest to static ring arrays and CP-SAT.

    price(operation, block, descriptor_index, byte_count) must return a priced
    Quantity for issue, pi, finalize and any explicit copy/decode. CPU cache
    costs are charged only when supplied; a required zero must be explicit.

    lookahead caps outstanding materializations in manifest order. FIFO follows
    manifest order; explicit order requires a permutation of streamed block IDs.
    Enumerate legal permutations as candidates: completion-to-issue edges keep
    one actual PI command outstanding without inventing a pending hardware queue.
    ready_groups impose whole-layer readiness;
    retire_groups impose whole-slot retirement. Removing either group is an
    explicit scheduling experiment, not a change to compute dependencies.

    Resident tensors require an explicit ready event in the supplied compute
    graph: loading them is either present there or a declared scenario boundary.
    base_buffers accounts for the remaining RDRAM/DMEM/IMEM footprint, including
    codec working memory. Standalone RSP decode is rejected: its SP-DMA/DMEM
    work must be represented by an actual kernel graph, not a scalar price.
    Extent checks do not prove consumer coverage, numerical equivalence, linked
    addresses or hardware DMA geometry; a source adapter must establish those.
    """
    if not isinstance(compute, Graph) or not isinstance(config, RingConfig):
        raise ValueError('checked compute graph and RingConfig are required')
    blocks = tuple(blocks)
    ids = {e.id for e in compute.events}
    if any(x.startswith('ring.') for x in ids):
        raise ValueError('ring. event namespace is reserved')
    if (not blocks or len({b.name for b in blocks}) != len(blocks)
            or any(not isinstance(b, RingBlock) for b in blocks)):
        raise ValueError('unique RingBlock materializations are required')
    slots = dict(config.slots)
    if (len(slots) != len(config.slots) or
            any(not isinstance(k, str) or not k or type(v) is not int or v < 1
                for k, v in slots.items()) or
            type(config.lookahead) is not int or config.lookahead < 1 or
            type(config.alignment) is not int or config.alignment < 1 or
            config.order not in ('fifo', 'explicit')):
        raise ValueError('invalid slots, lookahead, alignment or issue order')
    descriptor_sizes(1, config.descriptor_bytes)
    if config.descriptor_bytes % config.alignment:
        raise ValueError('descriptor boundaries must preserve buffer alignment')
    resident = set(config.resident)
    if len(resident) != len(config.resident) or not resident <= set(tensor_bytes):
        raise ValueError('unknown or duplicate resident tensor')
    resident_ready = {} if resident_ready is None else dict(resident_ready)
    if set(resident_ready) != resident or any(x not in ids for x in resident_ready.values()):
        raise ValueError('resident tensors require explicit ready events')
    for tensor, size in tensor_bytes.items():
        if not isinstance(tensor, str) or not tensor or type(size) is not int or size < 1:
            raise ValueError('invalid complete tensor extent')
    names = {b.name for b in blocks}
    for groups in (config.ready_groups, config.retire_groups):
        if any(not group or len(set(group)) != len(group) or not set(group) <= names
               for group in groups):
            raise ValueError('readiness/retirement group references unknown block')
    retiring = [key for group in config.retire_groups for key in group]
    if len(retiring) != len(set(retiring)):
        raise ValueError('retirement groups must be disjoint physical cohorts')
    for b in blocks:
        if (any(not isinstance(x, str) or not x for x in (b.name, b.tensor, b.pool))
                or b.tensor not in tensor_bytes or b.pool not in slots
                or type(b.offset) is not int or b.offset < 0
                or type(b.size) is not int or b.size <= 0
                or b.offset + b.size > tensor_bytes[b.tensor]
                or type(b.wire_bytes) is not int or b.wire_bytes <= 0
                or not isinstance(b.consumers, tuple) or not b.consumers
                or len(set(b.consumers)) != len(b.consumers)
                or not set(b.consumers) <= ids or not set(b.ready_after) <= ids
                or b.transform not in ('direct', 'copy', 'decode_cpu')
                or (b.transform in ('direct', 'copy') and b.wire_bytes != b.size)):
            raise ValueError('invalid block geometry, consumers or transform')
    # Every supplied compute cost is retained. Missing compute prices are
    # rejected by the existing solver; this builder never zero-fills them.
    prices = dict(compute_prices)
    events = []
    dependencies = {e.id: set(e.prerequisites) if e.prerequisites else {'ring.begin'}
                    for e in compute.events}
    reads = {e.id: set(e.reads) for e in compute.events}
    leases = list(compute.leases)
    buffers = list(base_buffers)
    spaces = ({b.name: 'rdram' for b in buffers} if memory_spaces is None
              else dict(memory_spaces))
    if set(spaces) != {b.name for b in buffers}:
        raise ValueError('base buffer memory-space mapping mismatch')
    events.append(Event('ring.begin', 'fence', (), (), SOURCE))
    # Permanent array allocations prevent CP-SAT from overlapping physically
    # distinct slot arrays just because this finite trace has disjoint lifetimes.
    def reserve(key, size):
        buffers.append(Buffer(key, size, config.alignment, 'ring.begin', 'ring.end'))
        spaces[key] = 'rdram'

    for tensor in sorted(resident):
        reserve('ring.resident.' + tensor, tensor_bytes[tensor])
        leases.append(Lease('ring.resident.' + tensor, 0,
                            resident_ready[tensor], 'ring.end'))
    streamed = [b for b in blocks if b.tensor not in resident]
    stream_names = [b.name for b in streamed]
    sequence = stream_names if config.order == 'fifo' else list(config.issue_sequence)
    if (len(sequence) != len(stream_names) or set(sequence) != set(stream_names)
            or (config.order == 'fifo' and config.issue_sequence)):
        raise ValueError('explicit PI issue order must name every streamed block once')
    predecessor = dict(zip(sequence[1:], sequence))
    block_by_name = {b.name: b for b in blocks}
    widths = {pool: max((b.size for b in streamed if b.pool == pool), default=0)
              for pool in slots}
    wire_widths = {pool: max((b.wire_bytes for b in streamed
                             if b.pool == pool and b.transform != 'direct'), default=0)
                   for pool in slots}
    align = lambda size: ((size + config.alignment - 1) // config.alignment) * config.alignment
    for pool, count in slots.items():
        if widths[pool]:
            widths[pool] = align(widths[pool])
            reserve('ring.array.' + pool, count * widths[pool])
        if wire_widths[pool]:
            wire_widths[pool] = align(wire_widths[pool])
            reserve('ring.encoded.' + pool, count * wire_widths[pool])
    ready = {b.name: ('ring.' + b.name + '.ready') for b in blocks}
    release = {b.name: ('ring.' + b.name + '.release') for b in blocks}
    group_consumers = {b.name: set(b.consumers) for b in blocks}
    for group in config.retire_groups:
        consumers = set().union(*(group_consumers[x] for x in group))
        for key in group:
            group_consumers[key].update(consumers)
    count_by_pool = defaultdict(int)
    prior_slot = {}
    issued_blocks = []
    pi_bytes = pi_descriptors = transformed_bytes = 0

    def add_service(key, operation, resources, deps, block, index, size, *, write=()):
        q = price(operation, block, index, size)
        if not isinstance(q, Quantity) or q.unit != 'cp0_tick':
            raise UnpricedService(key)
        prices[key] = q
        events.append(Event(key, operation, tuple(sorted(set(deps))), resources,
                            SOURCE, key, Quantity(size, 'byte', 'DIAGNOSTIC-ASSUMPTION',
                                                  'explicit transfer manifest'),
                            writes=write))
        return key

    for b in blocks:
        prefix = 'ring.' + b.name
        if b.tensor in resident:
            region = 'ring.resident.' + b.tensor + '@0'
            events.append(Event(ready[b.name], 'resident_ready',
                                tuple(sorted({resident_ready[b.tensor], *b.ready_after})),
                                (), SOURCE))
        else:
            n = count_by_pool[b.pool]
            slot, generation = n % slots[b.pool], n // slots[b.pool]
            count_by_pool[b.pool] += 1
            storage = f'ring.slot.{b.pool}.{slot}'
            region = f'{storage}@{generation}'
            deps = {'ring.begin', *b.ready_after}
            if storage in prior_slot:
                deps.add(prior_slot[storage])
            if len(issued_blocks) >= config.lookahead:
                deps.add(release[issued_blocks[-config.lookahead]])
            issued_blocks.append(b.name)
            if b.name in predecessor:
                previous_block = block_by_name[predecessor[b.name]]
                if config.order == 'fifo':
                    deps.add(ready[previous_block.name])
                else:
                    tail = len(descriptor_sizes(previous_block.wire_bytes, config.descriptor_bytes)) - 1
                    deps.add(f'ring.{previous_block.name}.pi{tail}')
            acquire = prefix + '.acquire'
            events.append(Event(acquire, 'slot_acquire', tuple(sorted(deps)), (), SOURCE))
            previous = acquire
            encoded = f'{storage}.encoded@{generation}'
            destination = region if b.transform == 'direct' else encoded
            for j, size in enumerate(descriptor_sizes(b.wire_bytes, config.descriptor_bytes)):
                issue = add_service(f'{prefix}.issue{j}', 'issue', ('cpu',),
                                    (previous,), b, j, size)
                previous = add_service(f'{prefix}.pi{j}', 'pi', ('pi',),
                                       (issue,), b, j, size, write=(destination,))
                pi_bytes += size
                pi_descriptors += 1
            if b.transform != 'direct':
                previous = add_service(prefix + '.transform', b.transform, ('cpu',),
                                       (previous,), b, 0, b.size, write=(region,))
                events[-1] = replace(events[-1], reads=(encoded,))
                leases.append(Lease(storage + '.encoded', generation, acquire, previous))
                transformed_bytes += b.wire_bytes + b.size
            previous = add_service(prefix + '.finalize', 'finalize', ('cpu',),
                                   (previous,), b, 0, b.size)
            events.append(Event(ready[b.name], 'data_ready', (previous,), (), SOURCE))
            leases.append(Lease(storage, generation, acquire, release[b.name]))
            prior_slot[storage] = release[b.name]
        for consumer in b.consumers:
            dependencies[consumer].add(ready[b.name])
            reads[consumer].add(region)
        events.append(Event(release[b.name], 'last_consumer_release',
                            tuple(sorted(group_consumers[b.name])), (), SOURCE))
    for group in config.ready_groups:
        group_ready = {ready[key] for key in group}
        for b in blocks:
            if b.name in group:
                for consumer in b.consumers:
                    dependencies[consumer].update(group_ready)
    events.extend(replace(e, prerequisites=tuple(sorted(dependencies[e.id])),
                          reads=tuple(sorted(reads[e.id]))) for e in compute.events)
    events.append(Event('ring.end', 'fence',
                        tuple(sorted(ids | set(release.values()) | set(ready.values()))),
                        (), SOURCE))
    # A real cyclic eviction plan (e.g. too few slots to retain recurrent
    # tensors) fails here. Never delete a consumer/reuse edge to make it fit.
    graph = Graph(tuple(events), tuple(leases), compute.complete, compute.omissions)
    if type(capacity) is int:
        if any(space != 'rdram' for space in spaces.values()):
            raise ValueError('multiple memory spaces require explicit capacity mapping')
        capacity = {'rdram': capacity}
    candidate = Candidate(name, graph, prices, tuple(buffers), capacity, work_id, spaces)
    stats = dict(evidence='SIM-UNVALIDATED', pi_bytes=pi_bytes,
                 pi_descriptors=pi_descriptors, transform_read_write_bytes=transformed_bytes,
                 resident_tensor_bytes=sum(tensor_bytes[x] for x in resident),
                 ring_array_bytes=sum(slots[p] * widths[p] for p in slots),
                 encoded_staging_bytes=sum(slots[p] * wire_widths[p] for p in slots),
                 scope='explicit consumer manifest; descriptor chunking retains block capacity')
    return candidate, stats
