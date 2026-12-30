"""Static event-order RDRAM placement; not a timed schedule or deployment layout.

Events are a *chosen* topological order. Lifetimes include both endpoints, so
reuse at the release event itself is forbidden. Cart choices account for bytes,
not a presumed transfer frequency, destination buffer, or execution time.
"""
from dataclasses import dataclass

from ortools.sat.python import cp_model


@dataclass(frozen=True)
class LinkedCodeEvidence:
    elf: str
    map_file: str
    tool_prefix: str
    elf_sha256: str
    map_sha256: str
    symbol: str
    expected_address: int


@dataclass(frozen=True)
class LinkedDataEvidence:
    elf: str
    map_file: str
    tool_prefix: str
    elf_sha256: str
    map_sha256: str
    symbol: str
    map_source: str
    alignment: int


@dataclass(frozen=True)
class Buffer:
    name: str
    size: int
    align: int
    birth: str
    last_use: str
    movable: bool = False
    fixed_address: int | None = None
    code: bool = False
    storage: str | None = None
    code_evidence: LinkedCodeEvidence | None = None
    data_evidence: LinkedDataEvidence | None = None


def _validate(graph, order, buffers, capacity):
    ids = {e.id for e in graph.events}
    if len(order) != len(ids) or set(order) != ids:
        raise ValueError('order must contain every event exactly once')
    pos = {event: i for i, event in enumerate(order)}
    if any(pos[d] >= pos[e.id] for e in graph.events for d in e.prerequisites):
        raise ValueError('order violates dependency')
    if type(capacity) is not int or capacity <= 0:
        raise ValueError('invalid capacity')
    names = set()
    geometries = {}
    leases = {f'{lease.region}@{lease.generation}': lease for lease in graph.leases}
    for b in buffers:
        if not isinstance(b, Buffer) or not b.name or b.name in names:
            raise ValueError('invalid or duplicate buffer')
        names.add(b.name)
        if (type(b.size) is not int or b.size <= 0 or type(b.align) is not int or b.align <= 0
                or b.birth not in pos or b.last_use not in pos or pos[b.birth] > pos[b.last_use]
                or type(b.movable) is not bool or type(b.code) is not bool):
            raise ValueError('invalid buffer geometry or lifetime')
        if b.fixed_address is not None and (type(b.fixed_address) is not int or b.fixed_address < 0
                                             or b.fixed_address % b.align):
            raise ValueError('invalid fixed address')
        if b.storage is not None:
            if not isinstance(b.storage, str) or not b.storage or b.movable:
                raise ValueError('storage identity requires a mandatory buffer')
            lease = leases.get(b.name)
            if (lease is None or lease.region != b.storage or
                    (b.birth, b.last_use) != (lease.acquire, lease.release)):
                raise ValueError('buffer does not match graph lease: ' + b.name)
            geometry = (b.size, b.align)
            if b.storage in geometries and geometries[b.storage] != geometry:
                raise ValueError('storage geometry changes between generations')
            geometries[b.storage] = geometry
        if b.code:
            if b.movable or b.fixed_address is None or not isinstance(b.code_evidence, LinkedCodeEvidence):
                raise ValueError('code relocation requires a checked linker layout')
            evidence = b.code_evidence
            if evidence.elf is not None:
                checked = linked_code_buffer(elf=evidence.elf, map_file=evidence.map_file,
                                             tool_prefix=evidence.tool_prefix, elf_sha256=evidence.elf_sha256,
                                             map_sha256=evidence.map_sha256, symbol=evidence.symbol,
                                             expected_address=evidence.expected_address,
                                             birth=b.birth, last_use=b.last_use)
                if b != checked:
                    raise ValueError('code buffer differs from checked linker layout')
        elif b.code_evidence is not None:
            raise ValueError('code evidence requires a code buffer')
        if b.data_evidence is not None:
            evidence = b.data_evidence
            if not isinstance(evidence, LinkedDataEvidence) or b.code or b.movable:
                raise ValueError('linked data requires fixed non-code buffer')
            checked = linked_data_buffer(elf=evidence.elf, map_file=evidence.map_file,
                                         tool_prefix=evidence.tool_prefix, elf_sha256=evidence.elf_sha256,
                                         map_sha256=evidence.map_sha256, symbol=evidence.symbol,
                                         map_source=evidence.map_source, alignment=evidence.alignment,
                                         birth=b.birth, last_use=b.last_use)
            if (b.size, b.align, b.fixed_address) != (checked.size, checked.align, checked.fixed_address):
                raise ValueError('data buffer differs from checked linker layout')
            if b.storage is None and b != checked:
                raise ValueError('data buffer differs from checked linker layout')
    for name, lease in leases.items():
        if lease.region in geometries and name not in names:
            raise ValueError('missing graph lease buffer: ' + name)
    return pos


class StaticPlacementUnavailable(ValueError):
    """The static solver did not prove an optimal address assignment."""


def solve(graph, order, buffers, capacity, *, time_limit_seconds=None):
    """Minimize cart bytes, returning a static witness (None means cart)."""
    pos = _validate(graph, order, buffers, capacity)
    m = cp_model.CpModel()
    xs, ys, addresses, resident = [], [], {}, {}
    storage_addresses = {}
    for i, b in enumerate(buffers):
        present = m.new_bool_var(f'resident_{i}')
        if not b.movable:
            m.add(present == 1)
        q = m.new_int_var(0, capacity // b.align, f'align_{i}')
        a = m.new_int_var(0, capacity, f'address_{i}')
        m.add(a == q * b.align)
        if b.storage is not None:
            if b.storage in storage_addresses:
                m.add(a == storage_addresses[b.storage])
            else:
                storage_addresses[b.storage] = a
        m.add(a + b.size <= capacity).only_enforce_if(present)
        if b.fixed_address is not None:
            m.add(a == b.fixed_address).only_enforce_if(present)
        x = m.new_optional_fixed_size_interval_var(a, b.size, present, f'x_{i}')
        y = m.new_optional_fixed_size_interval_var(pos[b.birth], pos[b.last_use] - pos[b.birth] + 1, present, f'y_{i}')
        xs.append(x); ys.append(y); addresses[b.name] = a; resident[b.name] = present
    if xs:
        m.add_no_overlap_2d(xs, ys)
    m.minimize(sum(b.size * (1 - resident[b.name]) for b in buffers))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    if time_limit_seconds is not None:
        solver.parameters.max_time_in_seconds = time_limit_seconds
    status = solver.solve(m)
    if status != cp_model.OPTIMAL:
        raise StaticPlacementUnavailable('placement not proven optimal: ' + solver.status_name(status))
    result = {b.name: solver.value(addresses[b.name]) if solver.value(resident[b.name]) else None for b in buffers}
    verify(graph, order, buffers, capacity, result)
    return result


def verify(graph, order, buffers, capacity, placement):
    """Independently check bounds, alignment, selected alternatives and aliases."""
    pos = _validate(graph, order, buffers, capacity)
    if set(placement) != {b.name for b in buffers}:
        raise ValueError('placement buffer set mismatch')
    storage_addresses = {}
    for i, a in enumerate(buffers):
        x = placement[a.name]
        if x is None:
            if not a.movable:
                raise ValueError('mandatory buffer is not resident')
            continue
        if (type(x) is not int or x < 0 or x % a.align or x + a.size > capacity
                or (a.fixed_address is not None and x != a.fixed_address)):
            raise ValueError('invalid address: ' + a.name)
        if a.storage is not None:
            if a.storage in storage_addresses and storage_addresses[a.storage] != x:
                raise ValueError('storage address changes between generations: ' + a.storage)
            storage_addresses[a.storage] = x
        for b in buffers[:i]:
            y = placement[b.name]
            if (y is not None and pos[a.birth] <= pos[b.last_use] and pos[b.birth] <= pos[a.last_use]
                    and x < y + b.size and y < x + a.size):
                raise ValueError('live address alias: ' + a.name + ', ' + b.name)
    return sum(b.size for b in buffers if placement[b.name] is None)


def buffers_from_leases(graph, geometry):
    """Bind explicitly supplied region geometry to IR leases, by generation.

    geometry maps region names to (size, alignment). No size is inferred from
    traffic. Generations use the same physical address for each region.
    """
    regions = {lease.region for lease in graph.leases}
    if not set(geometry) <= regions:
        raise ValueError('geometry references unknown region')
    result = []
    for lease in graph.leases:
        if lease.region in geometry:
            size, align = geometry[lease.region]
            result.append(Buffer(f'{lease.region}@{lease.generation}', size, align,
                                 lease.acquire, lease.release, storage=lease.region))
    return result


def _check_visitor_partition(ledger, error):
    """Require a checked static partition of an existing visitor layout."""
    from codesign.rdram_placer.check_ledger import check_ledger

    version = ledger.get('ledger_version')
    if version == 'visitor-v2':
        if 'candidate_layout_scope' in ledger:
            raise ValueError(error)
        expected = 'PASS_LEDGER_V2_LIMITED'
    elif version in (None, 'visitor-v1'):
        expected = 'PASS_PARTITION_ONLY'
    else:
        raise ValueError(error)
    if check_ledger(ledger)['verdict'] != expected:
        raise ValueError(error)
    return version


def visitor_static_buffers(ledger, birth, last_use, *, reserve_heap=False):
    """Bind the resolved visitor partition; report aggregate HEAP separately.

    The partition checker proves the input coverage, not runtime heap layouts.
    Existing linked addresses are preserved; MOVE annotations are hypotheses,
    not permission to relocate code or static data. If reserve_heap is true,
    the whole opaque heap is also reserved as an obstacle, not placed as arenas.
    """
    from codesign.rdram_placer.check_ledger import BASE
    _check_visitor_partition(ledger, 'invalid visitor ledger partition')
    buffers = []
    heap = None
    for i, row in enumerate(ledger['rows']):
        if row['name'] == 'HEAP':
            heap = {'name': 'HEAP', 'size_bytes': row['size_bytes'],
                    'sampled_used_bytes': row['sampled_used_bytes'],
                    'reason': 'aggregate heap; individual arena addresses unresolved'}
            if reserve_heap:
                buffers.append(Buffer('ledger.opaque_heap', row['size_bytes'], 1,
                                      birth, last_use, fixed_address=row['start'] - BASE))
            continue
        buffers.append(Buffer(f'ledger.{i}.{row["name"]}', row['size_bytes'], 1,
                              birth, last_use, fixed_address=row['start'] - BASE))
    return buffers, heap


def attach_residency_alternative(graph, *, name, consumer, size, source, staging=None):
    """Insert an explicit caller-bound resident/cart choice before a consumer.

    A cart fetch has a byte count but no invented duration. Its destination
    can optionally write an explicit existing staging lease, which the consumer
    must read. Geometry and actual placement still require verification. The
    caller must establish that this operation and byte count represent the asset.
    """
    from dataclasses import replace
    from .event_ir import Event, Graph
    from .inventory import Quantity
    if not isinstance(name, str) or not name or type(size) is not int or size <= 0:
        raise ValueError('invalid residency alternative')
    events = {e.id: e for e in graph.events}
    if consumer not in events or not isinstance(source, str) or not source:
        raise ValueError('unknown consumer or source')
    group = 'placement.' + name
    r, c = group + '.resident', group + '.cart'
    if r in events or c in events or any(e.alt_group == group for e in graph.events):
        raise ValueError('duplicate placement alternative')
    target = events[consumer]
    if target.alt_group is not None:
        raise ValueError('consumer is already an alternative')
    if staging is not None:
        if (not isinstance(staging, Buffer) or staging.movable or not staging.storage or
                type(staging.size) is not int or staging.size < size or
                staging.name not in target.reads):
            raise ValueError('invalid or unconsumed staging lease')
        matching = [lease for lease in graph.leases
                    if f'{lease.region}@{lease.generation}' == staging.name]
        if (len(matching) != 1 or matching[0].region != staging.storage or
                (matching[0].acquire, matching[0].release) != (staging.birth, staging.last_use)):
            raise ValueError('staging buffer does not match graph lease')
    resident = Event(r, 'resident', target.prerequisites, (), source,
                     alt_group=group, alt_choice='resident')
    cart = Event(c, 'cart_fetch', target.prerequisites, ('pi',), source,
                 service_ref=c, size=Quantity(size, 'byte', 'STATIC', source),
                 writes=(staging.name,) if staging is not None else (),
                 alt_group=group, alt_choice='cart')
    target = replace(target, prerequisites=target.prerequisites + (r, c))
    new_events = tuple(target if e.id == consumer else e for e in graph.events) + (resident, cart)
    # A bound staging lease still needs a checked address and priced services;
    # this graph transformation alone does not constitute a runnable schedule.
    omission = ('placement cart fetch destination lease unresolved: ' if staging is None else
                'placement cart fetch requires checked placement and pricing: ') + name
    return Graph(new_events, graph.leases, False, graph.omissions + (omission,))


def residency_choices(buffers, placement):
    """Convert movable placement results into alternative choices."""
    if set(placement) != {b.name for b in buffers}:
        raise ValueError('placement buffer set mismatch')
    return {'placement.' + b.name: 'cart' if placement[b.name] is None else 'resident'
            for b in buffers if b.movable}


def verify_timed_placement(graph, prices, witness, order, buffers, capacity, placement):
    """Check a static placement against an independently verified timed schedule.

    Event-order placement alone does not serialize independent graph branches.
    If addresses alias, the previous release must finish before the next
    acquisition starts in the actual schedule. Alternative presence and cart
    staging are not handled here and are rejected rather than assumed safe.
    """
    from .verify_schedule import verify_schedule
    verify(graph, order, buffers, capacity, placement)
    if any(e.alt_group is not None for e in graph.events):
        raise ValueError('timed placement requires a fixed graph without alternatives')
    if any(placement[b.name] is None for b in buffers):
        raise ValueError('cart placement requires a verified staging lease')
    makespan = verify_schedule(graph, prices, witness)
    for i, a in enumerate(buffers):
        x = placement[a.name]
        for b in buffers[:i]:
            y = placement[b.name]
            if x < y + b.size and y < x + a.size:
                # Half-open time intervals; each release event must have
                # completed before the other acquisition begins.
                if not (witness[a.last_use].end <= witness[b.birth].start or
                        witness[b.last_use].end <= witness[a.birth].start):
                    raise ValueError('timed live address alias: ' + a.name + ', ' + b.name)
    return makespan


def verify_residency_choices(graph, buffers, placement, choices):
    """Check that placement alternatives match the graph and witness.

    This validates only the selection and transfer byte count, not the
    unresolved consumer mapping or an RDRAM destination for the transfer.
    """
    expected = residency_choices(buffers, placement)
    if choices != expected:
        raise ValueError('residency choices disagree with placement')
    for b in buffers:
        if not b.movable:
            continue
        group = 'placement.' + b.name
        events = [e for e in graph.events if e.alt_group == group]
        resident = [e for e in events if e.alt_choice == 'resident']
        cart = [e for e in events if e.alt_choice == 'cart']
        if (len(events) != 2 or len(resident) != 1 or len(cart) != 1 or
                resident[0].operation != 'resident' or resident[0].resources or
                resident[0].service_ref is not None or cart[0].operation != 'cart_fetch' or
                cart[0].resources != ('pi',) or cart[0].service_ref is None or
                resident[0].prerequisites != cart[0].prerequisites or
                cart[0].size is None or cart[0].size.unit != 'byte' or
                cart[0].size.value != b.size):
            raise ValueError('invalid graph residency alternatives: ' + group)
        consumers = [e for e in graph.events if e.alt_group is None and
                     resident[0].id in e.prerequisites and cart[0].id in e.prerequisites]
        if len(consumers) != 1:
            raise ValueError('residency alternatives require exactly one common consumer: ' + group)
        if cart[0].writes:
            stage = [x for x in buffers if x.name in cart[0].writes]
            if (len(cart[0].writes) != 1 or len(stage) != 1 or stage[0].movable or
                    stage[0].storage is None or stage[0].size < b.size or
                    placement[stage[0].name] is None or stage[0].name not in consumers[0].reads):
                raise ValueError('invalid cart staging buffer: ' + group)
    groups = {e.alt_group for e in graph.events if e.alt_group and e.alt_group.startswith('placement.')}
    if groups != set(expected):
        raise ValueError('unbound placement alternative')


def linked_code_buffer(*, elf, map_file, tool_prefix, elf_sha256, map_sha256,
                       symbol, expected_address, birth, last_use):
    """Bind code to an already linked, hash-pinned ELF and GNU ld map.

    A new code location is admissible only after relinking; this does not model
    copying code, relocations, cache maintenance, or certify the I-cache hotset.
    Addresses are KSEG0 virtual addresses on input and RDRAM-relative on output.
    """
    import hashlib
    import re
    import subprocess
    from pathlib import Path
    from benchmarks.n64.g3_champ16k_runtime_v1.rdram_ledger import sections, contributions

    elf, map_file = Path(elf), Path(map_file)
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(elf) != elf_sha256 or digest(map_file) != map_sha256:
        raise ValueError('ELF or map hash mismatch')
    if not isinstance(symbol, str) or not symbol or type(expected_address) is not int:
        raise ValueError('invalid code identity')
    section_text = subprocess.check_output([tool_prefix + 'readelf', '-W', '-S', str(elf)], text=True)
    allocated = sections(section_text)
    executable = set()
    pattern = re.compile(r'^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+(\S+)')
    for line in section_text.splitlines():
        match = pattern.match(line)
        if match and 'A' in match[2] and 'X' in match[2]:
            executable.add(match[1])
    rows = contributions(map_file.read_text(), allocated)
    nm = subprocess.check_output([tool_prefix + 'nm', '-S', '--defined-only', str(elf)], text=True)
    matches = []
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[3] == symbol and fields[2] in ('t', 'T', 'w', 'W'):
            matches.append((int(fields[0], 16), int(fields[1], 16)))
    if len(matches) != 1:
        raise ValueError('missing or ambiguous code symbol')
    address, size = matches[0]
    if address != expected_address or size <= 0 or not 0x80000000 <= address < 0x80800000:
        raise ValueError('code symbol does not match expected RDRAM location')
    covering = [row for row in rows if row['section'] in executable and
                row['start'] <= address and address + size <= row['end']]
    if len(covering) != 1:
        raise ValueError('map lacks unique executable contribution covering symbol')
    evidence = LinkedCodeEvidence(str(elf), str(map_file), tool_prefix, elf_sha256,
                                  map_sha256, symbol, expected_address)
    return Buffer('code.' + symbol, size, 1, birth, last_use,
                  fixed_address=address - 0x80000000, code=True, code_evidence=evidence)


def visitor_move_bindings(graph, ledger):
    """Bind legacy visitor MOVE rows to source-backed cart consumer boundaries.

    These are mappings, not transfer events: the cart format changes table
    representation and the number and size of lookups are data dependent.
    Bounce, hash cache, output and stack scratch addresses are not inferred.
    """
    version = _check_visitor_partition(ledger, 'invalid visitor ledger')
    if version == 'visitor-v2' and ledger['tokenizer_location'] != 'rdram':
        raise ValueError('visitor legacy tokenizer MOVE inventory incomplete')
    ids = {e.id for e in graph.events}
    definitions = {
        '.rodata.demo_merges': (('visitor.prompt_encode',), 'visitor_cart_pair',
                                ('bounce[512]', 'cart.block[512]')),
        '.rodata.demo_byte_ids': (('visitor.prompt_encode',), 'visitor_cart_byte_id',
                                 ('bounce[512]', 'stack.raw[4]')),
        '.rodata.demo_token_offsets': (('visitor.prompt_encode', 'visitor.piece_lookup'), 'visitor_cart_piece',
                                      ('bounce[512]', 'stack.raw[8]', 'stack.special[512]', 'piece[128]')),
        '.rodata.demo_token_pool': (('visitor.prompt_encode', 'visitor.piece_lookup'), 'visitor_cart_piece',
                                   ('bounce[512]', 'stack.raw[8]', 'stack.special[512]', 'piece[128]')),
    }
    by_name = {}
    for row in ledger['rows']:
        if row['name'] in definitions:
            criterion = row.get('criterion', '')
            movable = (criterion == 'MOVE:cart-sdram' if version == 'visitor-v2'
                       else criterion.startswith('MOVE:'))
            if row['name'] in by_name or not movable:
                raise ValueError('ambiguous or non-movable visitor ledger row')
            by_name[row['name']] = row
    if set(by_name) != set(definitions):
        raise ValueError('visitor legacy tokenizer MOVE inventory incomplete')
    result = []
    for name, (events, consumer, buffers) in definitions.items():
        row = by_name[name]
        result.append({'ledger_row': name, 'legacy_bytes': row['size_bytes'],
                       'events': tuple(event for event in events if event in ids),
                       'consumer': consumer, 'staging': buffers,
                       # cart.block is an interior member of the full static
                       # cart object; stack scratch is not statically placed.
                       'static_symbols': (('bounce', 'cart') if consumer == 'visitor_cart_pair' else
                                          ('bounce', 'cart', 'piece') if consumer == 'visitor_cart_piece' else
                                          ('bounce', 'cart')),
                       'source': ('benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_reader.c',
                                  'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_pi.c'),
                       'transfer_bytes': None,
                       'reason': 'cart layout and lookup counts are data dependent'})
    # Diagnostic logging is dropped, not fetched; it has no cart transfer.
    logs = [r for r in ledger['rows'] if r['name'] == '.bss.hw_log']
    if len(logs) != 1 or logs[0].get('criterion') != 'MOVE:drop-in-production':
        raise ValueError('missing diagnostic MOVE row')
    result.append({'ledger_row': '.bss.hw_log', 'legacy_bytes': logs[0]['size_bytes'],
                   'events': (), 'consumer': None, 'staging': (), 'transfer_bytes': 0,
                   'reason': 'proposed removal; no fetch'})
    return tuple(result)


def verify_icache_pairs(graph, order, buffers, capacity, placement, forbidden_pairs):
    """Check explicitly specified hot code pairs for direct-mapped I-cache alias.

    Coverage of hot functions and call edges is a caller obligation; rejecting
    a conflict is conservative at function granularity and no runtime cache
    maintenance or indirect-call completeness is implied.
    """
    from scripts.audit_icache_hotset import lines_of
    verify(graph, order, buffers, capacity, placement)
    by_name = {b.name: b for b in buffers}
    seen = set()
    for pair in forbidden_pairs:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                pair[0] == pair[1] or any(name not in by_name for name in pair)):
            raise ValueError('invalid I-cache pair')
        a, b = pair
        key = frozenset(pair)
        if key in seen:
            raise ValueError('duplicate I-cache pair')
        seen.add(key)
        if not by_name[a].code or not by_name[b].code:
            raise ValueError('I-cache pair requires linker-checked code')
        left = lines_of(0x80000000 + placement[a], by_name[a].size)
        right = lines_of(0x80000000 + placement[b], by_name[b].size)
        if left & right:
            raise ValueError('I-cache index conflict: ' + a + ', ' + b)


def verify_placement_alternatives(graph, order, buffers, capacity, placement, choices):
    """Check static addresses and graph choices together, not as a schedule.

    In particular, a cart staging buffer must itself have a valid resident
    address and a graph-matching lease; this does not price a PI event or
    validate the order against a concurrent timed schedule.
    """
    cart_bytes = verify(graph, order, buffers, capacity, placement)
    verify_residency_choices(graph, buffers, placement, choices)
    return cart_bytes


def linked_data_buffer(*, elf, map_file, tool_prefix, elf_sha256, map_sha256,
                       symbol, map_source, alignment, birth, last_use):
    """Bind a static data object to a hash-pinned ELF and ld-map contribution.

    This binds only the full symbol, never interior pointers or dynamic heap
    allocations. The requested alignment must agree with the linked address.
    """
    import hashlib
    import subprocess
    from pathlib import Path
    from benchmarks.n64.g3_champ16k_runtime_v1.rdram_ledger import sections, contributions
    elf, map_file = Path(elf), Path(map_file)
    if (hashlib.sha256(elf.read_bytes()).hexdigest() != elf_sha256 or
            hashlib.sha256(map_file.read_bytes()).hexdigest() != map_sha256):
        raise ValueError('ELF or map hash mismatch')
    if (not isinstance(symbol, str) or not symbol or not isinstance(map_source, str) or not map_source or
            type(alignment) is not int or alignment <= 0):
        raise ValueError('invalid linked data identity')
    sec = sections(subprocess.check_output([tool_prefix + 'readelf', '-W', '-S', str(elf)], text=True))
    rows = contributions(map_file.read_text(), sec)
    nm = subprocess.check_output([tool_prefix + 'nm', '-S', '--defined-only', str(elf)], text=True)
    found = []
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) == 4 and fields[3] == symbol and fields[2] in ('b', 'B', 'd', 'D', 'r', 'R', 's', 'S'):
            found.append((int(fields[0], 16), int(fields[1], 16)))
    if len(found) != 1:
        raise ValueError('missing or ambiguous data symbol')
    address, size = found[0]
    if not 0x80000000 <= address < 0x80800000 or size <= 0 or address % alignment:
        raise ValueError('invalid linked data location or alignment')
    covering = [r for r in rows if r['source'] == map_source and r['start'] <= address and
                address + size <= r['end'] and r['section'] not in ('.text', '.intvectors')]
    if len(covering) != 1:
        raise ValueError('map lacks unique data contribution from expected source')
    evidence = LinkedDataEvidence(str(elf), str(map_file), tool_prefix, elf_sha256, map_sha256,
                                  symbol, map_source, alignment)
    return Buffer('data.' + symbol, size, alignment, birth, last_use,
                  fixed_address=address - 0x80000000, data_evidence=evidence)


def bind_ledger_data_buffers(ledger, buffers, replacements):
    """Replace exact static partition rows with matching ELF-bound symbols.

    Never overlay a symbol on its containing row: replacement prevents double
    accounting. Partial contributions and symbols from another ELF are rejected.
    """
    from codesign.rdram_placer.check_ledger import BASE
    version = _check_visitor_partition(ledger, 'invalid visitor ledger')
    by_name = {b.name: b for b in buffers}
    if len(by_name) != len(buffers):
        raise ValueError('duplicate input buffers')
    seen = set()
    for row_name, b in replacements:
        if row_name in seen or not isinstance(b, Buffer) or not isinstance(b.data_evidence, LinkedDataEvidence):
            raise ValueError('invalid or repeated linked data replacement')
        seen.add(row_name)
        matches = [(i, row) for i, row in enumerate(ledger['rows']) if row['name'] == row_name]
        if len(matches) != 1:
            raise ValueError('ambiguous ledger row')
        i, row = matches[0]
        if version == 'visitor-v2' and (
                row.get('section') not in ('.rodata', '.bss', '.sbss', '.data', '.sdata')
                or b.movable or b.code or b.storage is not None):
            raise ValueError('linked data replacement requires a static data row')
        old_name = f'ledger.{i}.{row_name}'
        old = by_name.get(old_name)
        if (old is None or old.size != row['size_bytes'] or old.movable or
                old.fixed_address != row['start'] - BASE or
                b.data_evidence.elf_sha256 != ledger['elf_sha256'] or
                b.data_evidence.map_source != row.get('source') or
                b.size != row['size_bytes'] or b.fixed_address != row['start'] - BASE or
                (b.birth, b.last_use) != (old.birth, old.last_use) or b.name in by_name):
            raise ValueError('linked data does not exactly match ledger row')
        del by_name[old_name]
        by_name[b.name] = b
    return list(by_name.values())


def bind_linked_data_to_lease(lease_buffer, linked_buffer):
    """Bind a full linked static object to one graph-validated lease generation.

    If a region has multiple generations, bind every one to the same symbol.
    This does not prove reuse outside those declared lifetimes is safe.
    """
    from dataclasses import replace
    if (not isinstance(lease_buffer, Buffer) or not lease_buffer.storage or lease_buffer.movable or
            not isinstance(linked_buffer, Buffer) or not isinstance(linked_buffer.data_evidence, LinkedDataEvidence) or
            (lease_buffer.size, lease_buffer.align) != (linked_buffer.size, linked_buffer.align)):
        raise ValueError('linked data does not match lease geometry')
    return replace(lease_buffer, fixed_address=linked_buffer.fixed_address,
                   data_evidence=linked_buffer.data_evidence)


def verify_static_subleases(graph, order, buffers, capacity, placement, bindings):
    """Verify leases backed by permanent linked objects, without double counting.

    bindings maps region -> (linked buffer name, byte offset, size, alignment).
    The permanent object remains reserved for its full declared lifetime; only
    explicitly supplied regions are checked. This validates an event order,
    not concurrent timed execution.
    """
    verify(graph, order, buffers, capacity, placement)
    pos = {name: i for i, name in enumerate(order)}
    by_name = {b.name: b for b in buffers}
    by_region = {}
    for lease in graph.leases:
        by_region.setdefault(lease.region, []).append(lease)
    claims = []
    for region, binding in bindings.items():
        if region not in by_region or not isinstance(binding, (tuple, list)) or len(binding) != 4:
            raise ValueError('invalid or unknown static sublease')
        name, offset, size, align = binding
        b = by_name.get(name)
        if (b is None or b.data_evidence is None or b.storage is not None or b.movable or
                type(offset) is not int or offset < 0 or type(size) is not int or size <= 0 or
                type(align) is not int or align <= 0 or offset + size > b.size or
                (placement[name] + offset) % align):
            raise ValueError('invalid linked static sublease geometry')
        for lease in by_region[region]:
            if pos[b.birth] > pos[lease.acquire] or pos[b.last_use] < pos[lease.release]:
                raise ValueError('static backing does not cover sublease lifetime')
            key = f'{region}@{lease.generation}'
            for event in graph.events:
                if key in event.writes and event.size is not None and event.size.value > size:
                    raise ValueError('sublease too small for write')
            claims.append((placement[name] + offset, size, pos[lease.acquire], pos[lease.release], key))
    for i, (addr, size, birth, end, key) in enumerate(claims):
        for other_addr, other_size, other_birth, other_end, other_key in claims[:i]:
            if (birth <= other_end and other_birth <= end and addr < other_addr + other_size and
                    other_addr < addr + size):
                raise ValueError('static sublease overlap: ' + key + ', ' + other_key)


def _joint_spaces(graph, order, buffers, capacity, memory_spaces):
    """Validate explicitly assigned disjoint physical address spaces."""
    if memory_spaces is None:
        _validate(graph, order, buffers, capacity)
        return {b.name: 'rdram' for b in buffers}, {'rdram': capacity}
    if (not isinstance(capacity, dict) or not capacity or
            any(k not in ('rdram', 'dmem', 'imem') or type(v) is not int or v <= 0
                for k, v in capacity.items()) or
            any(capacity.get(k, 0) > 4096 for k in ('dmem', 'imem')) or
            not isinstance(memory_spaces, dict) or
            set(memory_spaces) != {b.name for b in buffers} or
            any(v not in capacity for v in memory_spaces.values())):
        raise ValueError('invalid joint memory spaces')
    _validate(graph, order, buffers, max(capacity.values()))
    identities = {}
    for b in buffers:
        space = memory_spaces[b.name]
        if space != 'rdram' and (b.code_evidence is not None or b.data_evidence is not None):
            raise ValueError('linked RDRAM evidence cannot establish another memory space')
        if b.storage is not None:
            if b.storage in identities and identities[b.storage] != space:
                raise ValueError('storage changes memory space between generations')
            identities[b.storage] = space
    return memory_spaces, capacity


def verify_joint_placement(graph, prices, witness, buffers, capacity, placement, *,
                           event_prices=None, memory_spaces=None, forbidden_icache_pairs=None):
    """Verify a fixed-choice schedule and address leases without solver state."""
    from graphlib import TopologicalSorter
    from .verify_schedule import verify_schedule
    if event_prices is not None:
        if prices:
            raise ValueError('provide service-ref or event-id prices, not both')
        from dataclasses import replace
        graph = replace(graph, events=tuple(replace(e, service_ref=e.id)
                        if e.service_ref is not None else e for e in graph.events))
        prices = event_prices
    order = tuple(TopologicalSorter({e.id: e.prerequisites for e in graph.events}).static_order())
    spaces, capacities = _joint_spaces(graph, order, buffers, capacity, memory_spaces)
    if any(e.alt_group is not None for e in graph.events) or any(b.movable for b in buffers):
        raise ValueError('joint verification requires fixed choices and resident buffers')
    if set(placement) != {b.name for b in buffers}:
        raise ValueError('placement buffer set mismatch')
    makespan = verify_schedule(graph, prices, witness)
    storage = {}
    for i, a in enumerate(buffers):
        x = placement[a.name]
        if (type(x) is not int or x < 0 or x % a.align or x + a.size > capacities[spaces[a.name]] or
                (a.fixed_address is not None and x != a.fixed_address)):
            raise ValueError('invalid address: ' + a.name)
        if witness[a.birth].start > witness[a.last_use].end:
            raise ValueError('invalid timed lifetime: ' + a.name)
        if a.storage is not None:
            if a.storage in storage and storage[a.storage] != x:
                raise ValueError('storage address changes between generations: ' + a.storage)
            storage[a.storage] = x
        for b in buffers[:i]:
            y = placement[b.name]
            if (spaces[a.name] == spaces[b.name] and x < y + b.size and y < x + a.size and
                    witness[a.birth].start <= witness[b.last_use].end and
                    witness[b.birth].start <= witness[a.last_use].end):
                raise ValueError('timed live address alias: ' + a.name + ', ' + b.name)
    if forbidden_icache_pairs:
        from scripts.audit_icache_hotset import lines_of
        by_name = {b.name: b for b in buffers}
        for pair in forbidden_icache_pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError('invalid I-cache pair')
            a, b = pair
            if a not in by_name or b not in by_name:
                raise ValueError('unknown buffer in I-cache pair')
            if not by_name[a].code or not by_name[b].code:
                raise ValueError('I-cache pair requires linker-checked code')
            left = lines_of(0x80000000 + placement[a], by_name[a].size)
            right = lines_of(0x80000000 + placement[b], by_name[b].size)
            if left & right:
                raise ValueError('I-cache index conflict: ' + a + ', ' + b)
    return makespan


def reserved_bytes(buffers, *, memory_spaces=None):
    """Count explicit allocation capacities once per physical storage identity.

    This is a static reservation ledger, not the peak of a dynamically packed
    schedule. Each allocation includes its alignment padding. Distinct named
    allocations are reserved separately even when CP-SAT can alias their timed
    lifetimes; actual placement address extents are reported separately.
    """
    buffers = tuple(buffers)
    if any(not isinstance(b, Buffer) for b in buffers):
        raise ValueError('reservation requires Buffer objects')
    names = {b.name for b in buffers}
    if len(names) != len(buffers):
        raise ValueError('duplicate buffer name')
    spaces = ({name: 'rdram' for name in names} if memory_spaces is None
              else dict(memory_spaces))
    if set(spaces) != names or any(s not in ('rdram', 'dmem', 'imem') for s in spaces.values()):
        raise ValueError('invalid reservation memory spaces')
    allocations = {}
    for b in buffers:
        if (not isinstance(b, Buffer) or b.movable or type(b.size) is not int or b.size <= 0
                or type(b.align) is not int or b.align <= 0):
            raise ValueError('reservation requires fixed resident buffer geometry')
        key = ('storage', b.storage) if b.storage is not None else ('buffer', b.name)
        geometry = (spaces[b.name], b.size, b.align, b.fixed_address)
        if key in allocations and allocations[key] != geometry:
            raise ValueError('storage reservation geometry changes between generations')
        allocations[key] = geometry
    result = {space: 0 for space in set(spaces.values())}
    for space, size, align, address in allocations.values():
        if address is not None and (type(address) is not int or address < 0 or address % align):
            raise ValueError('invalid fixed reservation address')
        result[space] += ((size + align - 1) // align) * align
    return result
